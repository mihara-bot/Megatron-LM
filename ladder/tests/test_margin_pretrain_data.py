"""Check the training data views and the R2 pretrain -> SFT -> evaluation graph."""

import json
import shlex
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from ladder.margin import pretrain_data as data
from ladder.margin import report_pretrain_data as report
from ladder.margin import run_pretrain_data as sweep


@pytest.mark.parametrize("epochs", data.REPEATS.values())
def test_replay_prefix_and_resume(epochs):
    original = np.arange(250)[::-1]
    original.flags.writeable = False
    order = data.repeat_order(original, 200, epochs, 1234)
    size = 200 // epochs
    np.testing.assert_array_equal(order[:size], original[:size])
    np.testing.assert_array_equal(order[200:], original[200:])
    for epoch in order[:200].reshape(epochs, size):
        np.testing.assert_array_equal(np.sort(epoch), np.sort(original[:size]))
    assert not np.array_equal(order[:size], order[size : 2 * size])
    restart = data.repeat_order(original, 200, epochs, 1234)
    np.testing.assert_array_equal(order[157:], restart[157:])
    with pytest.raises(ValueError):
        data.repeat_order(original, 201, epochs, 1234)


def test_noise_is_document_local_nested_and_lookahead_consistent():
    original = np.arange(128 * 400 + 37, dtype=np.int32)
    original[183] = 151645
    original.flags.writeable = False
    source = SimpleNamespace(
        sequence_lengths=[len(original)],
        get=lambda idx, offset, length: original[offset : offset + length],
    )
    lower = data.NoisyDocuments(source, 10, 1234).get(0)
    reader = data.NoisyDocuments(source, 30, 1234)
    higher = reader.get(0)
    assert np.any(lower != original) and np.any(higher != lower)
    for left, right in ((0, 4097), (4096, 8193), (113, 291), (127, 128), (50000, len(original))):
        np.testing.assert_array_equal(reader.get(0, left, right - left), higher[left:right])
    np.testing.assert_array_equal(reader.get(0, 209), higher[209:])
    np.testing.assert_array_equal(higher[-37:], original[-37:])
    np.testing.assert_array_equal(higher[128:256], original[128:256])
    for i in range(0, len(original) - 127, 128):
        win = slice(i, i + 128)
        before = original[win].reshape(32, 4)
        after = higher[win].reshape(32, 4)
        np.testing.assert_array_equal(before, after[np.argsort(after[:, 0])])
        if not np.array_equal(original[win], lower[win]):
            np.testing.assert_array_equal(lower[win], higher[win])


@pytest.mark.parametrize("cache_id", [data.CACHE_ID, data.PUBLIC_CACHE_ID])
def test_frozen_sampler_accepts_both_locations_only(cache_id):
    train = SimpleNamespace(
        unique_description_hash=cache_id, dataset=object(), shuffle_index=range(data.SAMPLES),
        config=SimpleNamespace(add_extra_token_to_sequence=True),
    )
    data.install(train, "noise10")
    assert isinstance(train.dataset, data.NoisyDocuments)
    train.unique_description_hash = "other-sampler"
    with pytest.raises(ValueError, match="original Qwen3"):
        data.install(train, "noise10")


def test_matrix_and_deps(monkeypatch):
    monkeypatch.setenv("MARGIN_DATA", "noise50")
    monkeypatch.setenv("INIT_SEED", "987")
    env = sweep.environment()
    assert "MARGIN_DATA" not in env and "INIT_SEED" not in env
    graph, paths = {}, set()
    for name, deps, overrides, options in sweep.jobs((*data.REPEATS, *data.NOISE)):
        assert name not in graph and set(deps) <= graph.keys()
        assert "--kill-on-invalid-dep=yes" in options
        graph[name] = overrides
        if name.startswith("tpp50-"):
            assert overrides["RUN"] == graph[deps[0]]["RUN"]
            assert overrides["MARGIN_DATA"] == graph[deps[0]]["MARGIN_DATA"]
        if name.startswith("sft-"):
            _, condition, pair = name.split("-")
            assert overrides["PRETRAIN_RUN"] == graph[deps[0]]["RUN"]
            assert "MARGIN_DATA" not in overrides
            path = report.run_name(condition, pair)
            assert path not in paths
            paths.add(path)
        if name.startswith("eval-"):
            assert graph[deps[0]] == overrides
        if name.startswith("report-"):
            assert set(deps) == {f"eval-{name[7:]}-{pair}" for pair in sweep.omi.PAIRS}
    assert len(paths) == 63


@pytest.mark.parametrize("condition,pair", [("noise30", "FR"), ("rep10", "R0"), ("rep5", "0F")])
def test_train_commands_and_checkpoint_handoff(tmp_path, condition, pair):
    env = sweep.environment()
    env.update(VENV="", DRY_RUN="1", OUT_ROOT=str(tmp_path))
    jobs = {key: params for key, _, params, _ in sweep.jobs([condition])}
    (tmp_path / "stats.json").write_text(
        json.dumps(
            dict(
                examples=500000,
                epochs=1,
                rows_out=500000,
                seq_len=4096,
                pipeline=dict(examples_per_step=200),
            )
        )
    )
    (tmp_path / "valid.parquet").touch()
    (tmp_path / "valid_stats.json").write_text('{"rows_out":2000}')

    def command(job, script):
        opts = {**env, **jobs[job], "SFT_DATA_DIR": str(tmp_path)}
        log = subprocess.check_output(["bash", script], cwd=sweep.REPO, env=opts, text=True)
        return shlex.split(log.splitlines()[-1])

    key = condition + "-" + pair[0]
    main = command("main-" + key, "ladder/train.sh")
    branch = command("tpp50-" + key, "ladder/train.sh")
    sft = command("sft-" + key + pair[1], "ladder/sft/train_sft.sh")
    for cmd, end in ((main, "22000"), (branch, "27500")):
        assert cmd[:2] == ["-m", "ladder.margin.pretrain_data"]
        assert cmd[cmd.index("--exit-interval") + 1] == end
        assert cmd[cmd.index("--train-iters") + 1] == "55000"
        assert ("--token-margin-reverse" in cmd) == (pair[0] == "R")
    assert branch[branch.index("--load") + 1] == main[main.index("--save") + 1]
    assert sft[sft.index("--pretrained-checkpoint") + 1] == branch[branch.index("--save") + 1]
    assert sft[sft.index("--train-iters") + 1] == "2500"
    assert ("--token-margin-reverse" in sft) == (pair[1] == "R")
    assert sft[sft.index("--save") + 1] == str(
        tmp_path / "sft" / report.run_name(condition, pair) / "ckpt"
    )


def test_fixed_sft_interaction():
    def scores(delta):
        return {
            (p, t): {m: 40 + (delta if p == "R0" else 0) for m in report.METRICS}
            for t in report.TASKS
            for p in sweep.omi.PAIRS
        }

    rows = list(report.effects("rep10", scores(-1), scores(2)))
    assert {r["interaction_pp"] for r in rows if r["contrast"] == "R0-F0"} == {3}
    assert {r["interaction_pp"] for r in rows if r["contrast"] == "RF-FF"} == {0}
