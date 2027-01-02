"""Check the training data views and the R2 pretrain -> SFT -> evaluation graph."""

import csv
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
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


@pytest.mark.parametrize("low,high", [(10, 30), (30, 50)])
def test_noise_is_document_local_nested_and_lookahead_consistent(low, high):
    original = np.arange(128 * 400 + 37, dtype=np.int32)
    original[183] = 151645
    original.flags.writeable = False
    source = SimpleNamespace(
        sequence_lengths=[len(original)],
        get=lambda idx, offset, length: original[offset : offset + length],
    )
    lower = data.NoisyDocuments(source, low, 1234).get(0)
    reader = data.NoisyDocuments(source, high, 1234)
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


def test_random_documents_nested_rates_and_shared_content(monkeypatch):
    monkeypatch.setattr(data, "SAMPLES", 1)
    original = np.arange(32, dtype=np.int32)
    original[-1] = 151645
    original.flags.writeable = False
    source = SimpleNamespace(get=lambda idx, offset, length: original)
    train = SimpleNamespace(
        unique_description_hash=data.PUBLIC_CACHE_ID,
        config=SimpleNamespace(add_extra_token_to_sequence=True),
        shuffle_index=np.array([0]),
    )
    previous = {}
    for rate in (5, 10, 20, 30):
        train.dataset = source
        reader = data.install(train, f"randdoc{rate}").dataset
        changed = {}
        for idx in range(4096):
            doc = reader.get(idx)
            if np.array_equal(doc, original):
                continue
            assert doc[-1] == original[-1]
            assert np.all((doc[:-1] >= 0) & (doc[:-1] < data.FIRST_SPECIAL))
            changed[idx] = doc
        assert len(changed) / 4096 == pytest.approx(rate / 100, abs=0.025)
        assert previous.keys() < changed.keys()
        for idx, doc in previous.items():
            np.testing.assert_array_equal(changed[idx], doc)
        previous = changed


def test_random_document_slices_resume_and_preserve_specials():
    tokens = np.arange(10003, dtype=np.int32)
    tokens[[11, 4132, -1]] = [151643, 151644, 151645]
    tokens.flags.writeable = False

    def get(idx, offset, length):
        return tokens[offset : None if length is None else offset + length]

    source = SimpleNamespace(get=get)
    reader = data.RandomDocuments(source, 100, 1234)
    doc = reader.get(42)
    assert doc.dtype == tokens.dtype and doc.shape == tokens.shape
    special = tokens >= data.FIRST_SPECIAL
    np.testing.assert_array_equal(doc[special], tokens[special])
    assert np.all((doc[~special] >= 0) & (doc[~special] < data.FIRST_SPECIAL))
    assert np.mean(doc[~special] != tokens[~special]) > 0.99
    assert not np.array_equal(doc, reader.get(43))
    assert not np.array_equal(doc, data.RandomDocuments(source, 100, 2345).get(42))
    restart = data.RandomDocuments(source, 100, 1234)
    for start, stop in ((8192, None), (4096, 8193), (0, 4097), (17, 711), (128, 128)):
        length = None if stop is None else stop - start
        np.testing.assert_array_equal(restart.get(42, start, length), doc[start:stop])


@pytest.mark.parametrize("cache_id", [data.CACHE_ID, data.PUBLIC_CACHE_ID])
def test_frozen_sampler_accepts_both_locations_only(cache_id):
    train = SimpleNamespace(
        unique_description_hash=cache_id,
        dataset=object(),
        shuffle_index=range(data.SAMPLES),
        config=SimpleNamespace(add_extra_token_to_sequence=True),
    )
    data.install(train, "noise10")
    assert isinstance(train.dataset, data.NoisyDocuments)
    train.unique_description_hash = "other-sampler"
    with pytest.raises(ValueError, match="original Qwen3"):
        data.install(train, "noise10")


def test_private_indices_are_verified_before_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    env = sweep.environment()
    source = tmp_path / "ckpts/data_cache"
    source.mkdir(parents=True)
    target = Path(env["PRETRAIN_DATA_CACHE"])
    ids, hashes = {}, {}
    for split in ("train", "valid"):
        info = {"dataset_path": "old", "tokenizer": {"tokenizer_path": "old"}}
        prefix = source / f"old-GPTDataset-{split}"
        Path(f"{prefix}-description.txt").write_text(json.dumps(info))
        info["dataset_path"] = env[split.upper() + "_DATA"]
        info["tokenizer"]["tokenizer_path"] = env["TOKENIZER"]
        public = hashlib.md5(json.dumps(info, indent=4).encode(), usedforsecurity=False).hexdigest()
        ids[split] = ("old", public)
        hashes[split] = {"sample": hashlib.sha256(split.encode()).hexdigest()}
        Path(f"{prefix}-sample_index.npy").write_text(split)
    monkeypatch.setattr(sweep, "CACHE_IDS", ids)
    monkeypatch.setattr(sweep, "INDEX_HASHES", hashes)

    sweep.prepare_indices(env)
    assert not target.exists()
    original = source / "old-GPTDataset-train-sample_index.npy"
    original.write_text("wrong")
    with pytest.raises(ValueError, match="Changed historical input"):
        sweep.prepare_indices(env, publish=True)
    assert not target.exists()
    original.write_text("train")
    sweep.prepare_indices(env, publish=True)
    sweep.prepare_indices(env, publish=True)
    private = target / f"{ids['train'][1]}-GPTDataset-train-sample_index.npy"
    assert private.read_text() == "train"
    private.write_text("wrong")
    assert original.read_text() == "train"
    with pytest.raises(ValueError, match="Changed historical input"):
        sweep.prepare_indices(env)


def test_matrix_and_deps(monkeypatch):
    monkeypatch.setenv("MARGIN_DATA", "noise50")
    monkeypatch.setenv("INIT_SEED", "987")
    env = sweep.environment()
    assert "MARGIN_DATA" not in env and "INIT_SEED" not in env
    graph, paths = {}, set()
    for name, deps, overrides, options in sweep.jobs(sweep.CONDITIONS):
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
    assert len(paths) == 99


def test_followup_graph_and_cli():
    def preview(*args):
        cmd = [sys.executable, "-m", "ladder.margin.run_pretrain_data", *args]
        lines = subprocess.check_output(cmd, cwd=sweep.REPO, text=True).splitlines()
        return [line.split("\t")[0] for line in lines]

    conditions = ("rep2", "rep5", "rep20", "noise10", "noise50")
    jobs = list(sweep.jobs(conditions, sft_zero_only=True))
    assert len(jobs) == len({job[0] for job in jobs}) == 65
    assert preview("--sft-zero-only") == [job[0] for job in jobs]
    assert len(preview("--sft-zero-only", "--conditions", "rep5", "rep5")) == 13
    assert len(preview()) == 50
    random_docs = ("randdoc5", "randdoc10", "randdoc20", "randdoc30")
    random_jobs = preview("--random-docs")
    assert random_jobs == preview("--conditions", *random_docs)
    assert len(random_jobs) == len(set(random_jobs)) == 100
    assert len(preview("--random-docs", "--sft-zero-only")) == 52
    full = {job[0]: job for job in sweep.jobs(conditions)}
    for name, deps, env, opts in jobs:
        if name.startswith("report-"):
            _, condition, suffix = name.split("-")
            assert suffix == "sft0" and name not in full
            assert deps == [f"eval-{condition}-{p}" for p in ("00", "F0", "R0")]
            assert f"report_pretrain_data {condition} --sft-zero-only" in opts[-1]
        else:
            assert full[name] == (name, deps, env, opts)
            if name.startswith(("sft-", "eval-")):
                assert env["SFT_MARGIN_D"] == env["SFT_MARGIN_REVERSE"] == "0"
                assert env["EXPECTED_STEP"] == "2500"


@pytest.mark.parametrize(
    "condition,pair",
    [
        ("noise30", "FR"),
        ("rep10", "R0"),
        ("rep5", "0F"),
        ("rep20", "F0"),
        ("noise50", "R0"),
        ("randdoc20", "RF"),
    ],
)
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
        assert cmd[cmd.index("--data-cache-path") + 1] == env["PRETRAIN_DATA_CACHE"]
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


def test_followup_report_only_requires_three_arms(tmp_path, monkeypatch):
    clean = {(p, t): {m: 40 for m in report.METRICS} for p in sweep.omi.PAIRS for t in report.TASKS}
    monkeypatch.setattr(report, "baseline", lambda: clean)
    root = tmp_path / "evals"
    for pair, value in (("00", 0.2), ("F0", 0.3), ("R0", 0.4)):
        run = report.run_name("rep2", pair)
        for tasks in (["gsm8k", "math"], ["harp_multi"]):
            folder = root / run / ("iter_2500_" + "_".join(tasks) + "_T0.6")
            folder.mkdir(parents=True)
            metrics = {}
            for task in tasks:
                (folder / (task + ".jsonl")).touch()
                metrics[task + "/num_problems"] = dict(gsm8k=1319, math=5000, harp_multi=154)[task]
                metrics.update({task + "/" + m: value for m in report.METRICS})
            summary = dict(
                tasks=tasks,
                num_samples=64,
                seed=1234,
                max_problems=0,
                top_p=0.95,
                temperature=0.6,
                greedy=True,
                model=run + "/hf/iter_2500",
                metrics=metrics,
            )
            (folder / "summary.json").write_text(json.dumps(summary))

    report.report(root, "rep2", sft_zero_only=True)
    out = tmp_path / "reports/rep2/sft0"
    with (out / "scores_pct.csv").open() as f:
        scores = list(csv.DictReader(f))
    with (out / "contrasts_pp.csv").open() as f:
        contrasts = list(csv.DictReader(f))
    assert len(scores) == 9 and {r["pair"] for r in scores} == {"00", "F0", "R0"}
    assert len(contrasts) == 36
    assert {r["contrast"]: float(r["interaction_pp"]) for r in contrasts} == {
        "R0-F0": 10,
        "R0-00": 20,
        "F0-00": 10,
    }
    assert not (out.parent / "scores_pct.csv").exists()
    with pytest.raises(FileNotFoundError):
        report.report(root, "rep2")
    (folder / "harp_multi.jsonl").unlink()
    with pytest.raises(ValueError, match="Incomplete harp_multi"):
        report.report(root, "rep2", sft_zero_only=True)
