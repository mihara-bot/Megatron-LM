"""Exercise the pure OMI2 sweep offline, including the actual training argument builder."""

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest

from ladder.margin import prepare_omi2_scaling as prep
from ladder.margin import report_omi2_scaling as report
from ladder.margin import run_omi2_scaling as scale


def test_graph_and_idle_dependencies():
    jobs, paths = {}, set()
    for key, parents, env, args in scale.jobs(scale.SEEDS, repeat=True):
        assert key not in jobs and set(parents) <= jobs.keys()
        assert "--qos=polaris_idle" in args and "--kill-on-invalid-dep=yes" in args
        jobs[key] = (parents, env)
        if key.startswith("sft-"):
            assert parents == [env["SEED"] + "-data", env["SEED"] + "-restore-" + key[-2]]
            path = (env["PRETRAIN_RUN"], env["SFT_TAG"], env["SFT_MARGIN_D"], env["SFT_MARGIN_REVERSE"])
            assert path not in paths
            paths.add(path)
        if key.startswith("eval-"):
            assert parents == ["sft-" + key[5:]] and jobs[parents[0]][1] == env
    assert len(paths) == 162
    assert len(jobs["1234-report-main-3x3"][0]) == 45
    assert set(jobs["1234-report-repeat-3x3"][0]) == {
        f"eval-1234-{spec}-{pair}" for spec in ("50k-e10", "500k-e1") for pair in scale.PAIRS
    }
    assert len(list(scale.jobs([1234]))) == 95


@pytest.mark.parametrize("pair,n,epochs", [(p, 5000, 1) for p in scale.PAIRS] + [("FR", 50000, 10)])
def test_train_dry_run(tmp_path, pair, n, epochs):
    env = {**scale.environment(), **scale.settings(1234, n, epochs, pair)}
    env.update(VENV="", DRY_RUN="1", OUT_ROOT=str(tmp_path), SFT_DATA_DIR=str(tmp_path))
    (tmp_path / "stats.json").write_text(json.dumps(dict(examples=n, epochs=epochs, rows_out=n*epochs, seq_len=4096,
                                                        pipeline=dict(examples_per_step=scale.GBS))))
    (tmp_path / "valid.parquet").touch()
    (tmp_path / "valid_stats.json").write_text('{"rows_out":2000}')
    log = subprocess.check_output(["bash", "ladder/sft/train_sft.sh"], env=env, cwd=scale.REPO, text=True)
    cmd = shlex.split(log.splitlines()[-1])
    assert cmd[cmd.index("--train-iters") + 1] == env["EXPECTED_STEP"] == ("2500" if epochs == 10 else "25")
    assert cmd[cmd.index("--lm-head-feature-norm") + 1] == "sfn"
    assert cmd[cmd.index("--soft-feature-norm-weight") + 1] == "1e-3"
    assert cmd[cmd.index("--token-margin") + 1] == ("0" if pair[1] == "0" else "0.02")
    assert ("--token-margin-reverse" in cmd) == (pair[1] == "R")
    suffix = {"0": "_B_d0", "F": "_B_d0.02", "R": "_B_rev_d0.02"}[pair[1]]
    assert cmd[cmd.index("--save") + 1].endswith(env["SFT_TAG"] + suffix + "/ckpt")
    assert cmd[cmd.index("--pretrained-checkpoint") + 1] == str(tmp_path / "runs" / env["PRETRAIN_RUN"] / "ckpt/tpp50")
    assert ("_rev_" in env["PRETRAIN_RUN"]) == (pair[0] == "R")


@pytest.mark.parametrize("seed", [1234, 2345])
def test_restore_only_tpp50(tmp_path, monkeypatch, seed):
    run = scale.pretrain(seed, "R")
    monkeypatch.setenv("SEED", str(seed))
    monkeypatch.setenv("PRETRAIN_RUN", run)
    monkeypatch.setenv("OUT_ROOT", str(tmp_path))
    root = Path("ckpts/runs") / run
    prefix = root / "ckpt/tpp50"
    if seed == 1234:
        root = root / "ckpt"
    files = {"latest_checkpointed_iteration.txt": b"27500", "iter_0027500/.metadata": b"test"}
    records = [dict(path=str(prefix / name), bytes=len(b), sha256=hashlib.sha256(b).hexdigest(),
                    mode=0o600, mtime_ns=1) for name, b in files.items()]
    payload = json.dumps(dict(roots=[str(root)], files=records, directories=[])).encode()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(scale, "INDEX_B", digest)
    monkeypatch.setattr(scale.polaris_archive, "INDEX_SHA256", digest)

    def get(key, dest, *flags, archive):
        if key == "index.json":
            dest.write_bytes(payload)
            return
        assert key == str(prefix) + "/" and flags == ("--recursive",)
        for name, content in files.items():
            (dest / name).parent.mkdir(exist_ok=True)
            (dest / name).write_bytes(content)

    monkeypatch.setattr(scale.polaris_archive, "_get", get)
    scale.restore()
    scale.restore()
    assert (tmp_path / "runs" / run / "ckpt/tpp50/iter_0027500/.metadata").read_bytes() == b"test"


def test_nested_data_and_budget(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")

    class Tokenizer:
        name_or_path = "fake"
        eos_token_id = 1

        def __call__(self, texts, **kwargs):
            return {"input_ids": [list(s) for s in texts]}

    monkeypatch.setattr(prep.sft, "megatron_check", lambda *args: None)
    rows = [dict(problem=str(i), generated_solution="42") for i in range(50000)]
    prep.write_split(tmp_path, rows[:200], 42, [200], Tokenizer(), valid=True)
    prep.write_split(tmp_path, rows, 1234, [5000, 50000], Tokenizer())
    small = pq.read_table(tmp_path / scale.tag(5000, 1) / "train.parquet")
    large = pq.read_table(tmp_path / scale.tag(50000, 1) / "train.parquet")
    assert small.equals(large.slice(0, 5000))
    folder = tmp_path / scale.tag(50000, 10)
    ids = pq.read_table(folder / "train.parquet", columns=["sample_id"])["sample_id"].to_pylist()
    assert ids[:50000] == large["sample_id"].to_pylist()
    assert len(ids) == 500000 and all(len(set(ids[i:i+50000])) == 50000 for i in range(0, 500000, 50000))
    assert json.loads((folder / "stats.json").read_text())["supervised_tokens"] == 1500000


def test_paired_report(tmp_path):
    values = {"00": 10, "0F": 20, "0R": 15, "F0": 25, "FF": 30, "FR": 50, "R0": 40, "RF": 60, "RR": 35}
    for n, epochs in [(n, 1) for n in scale.SIZES] + [(50000, 10)]:
        data = tmp_path / "1234" / scale.tag(n, epochs)
        data.mkdir(parents=True)
        (data / "stats.json").write_text(json.dumps(dict(seed=1234, examples=n, rows_out=n*epochs, epochs=epochs,
                                                       supervised_tokens=2*n*epochs)))
        for pair, value in values.items():
            score = (value - (5 if epochs == 10 else 0)) / 100
            env = scale.settings(1234, n, epochs, pair)
            suffix = {"0": "_B_d0", "F": "_B_d0.02", "R": "_B_rev_d0.02"}[pair[1]]
            run = env["PRETRAIN_RUN"] + "_tpp50_sft_" + env["SFT_TAG"] + suffix
            it = "iter_" + env["EXPECTED_STEP"]
            for tasks in [["gsm8k", "math"], ["harp_multi"]]:
                dest = tmp_path / run / (it + "_" + "_".join(tasks) + "_T0.6")
                dest.mkdir(parents=True)
                metrics = {}
                for task in tasks:
                    (dest / (task + ".jsonl")).touch()
                    metrics[task + "/num_problems"] = dict(gsm8k=1319, math=5000, harp_multi=154)[task]
                    metrics.update({task + "/" + k: score for k in report.METRICS})
                summary = dict(tasks=tasks, num_samples=64, seed=1234, max_problems=0, top_p=.95, temperature=.6,
                               greedy=True, model=run + "/hf/" + it, metrics=metrics)
                (dest / "summary.json").write_text(json.dumps(summary))
    scores, gaps = report.collect(tmp_path, tmp_path, 1234, False)
    assert len(scores) == 135 and len(gaps) == 60
    assert all(row["interaction"] == 10 and row["RF_minus_0F"] == 40 for row in gaps)
    assert all(row["interaction_FR"] == 20 and row["FR_minus_RF"] == -10 for row in gaps)
    scores, _ = report.collect(tmp_path, tmp_path, 1234, True)
    deltas = report.matched_deltas(scores)
    assert len(deltas) == 27
    assert all(r["steps"] == 2500 and r["pass@1"] == pytest.approx(5) for r in deltas)


def test_submission_is_idle_and_idempotent(tmp_path, monkeypatch):
    submitted = []

    def scheduler(args, **kwargs):
        if args[0] == "squeue":
            return ""
        if args[0] == "sacct":
            return "".join(f"{i}|COMPLETED\n" for i in range(1, len(submitted) + 1))
        assert args[0] == "sbatch" and "--qos=polaris_idle" in args
        submitted.append(args)
        return str(len(submitted))

    monkeypatch.setattr(subprocess, "check_output", scheduler)
    for _ in range(2):
        scale.submit_jobs(scale.jobs([1234]), scale.environment(), tmp_path, "omisc-", retry_failed=True)
    assert len(submitted) == 95
    assert "--dependency=afterok:1:2" in submitted[4]
    assert "--dependency=afterok:5" in submitted[5]
    assert "--dependency=afterok:" + ":".join(map(str, range(6, 95, 2))) in submitted[-1]


def test_extend_completed_five_arm_journal(tmp_path, monkeypatch):
    old = ["1234-data", "1234-restore-0", "1234-restore-F", "1234-restore-R"]
    old.extend(f"{stage}-1234-{n}k-e1-{arm}" for n in (5, 20, 50, 100, 500)
               for arm in ("00", "0F", "FF", "R0", "RF") for stage in ("sft", "eval"))
    old.append("1234-report-main")
    (tmp_path / "jobs.tsv").write_text("".join(f"{name}\t{i}\n" for i, name in enumerate(old, 1)))
    submitted = {}

    def scheduler(args, **kwargs):
        if args[0] == "squeue":
            return ""
        if args[0] == "sacct":
            return "".join(f"{i}|COMPLETED\n" for i in args[args.index("-j") + 1].split(","))
        assert args[0] == "sbatch"
        name = args[args.index("-J") + 1]
        assert name not in submitted
        submitted[name] = [a for a in args if a.startswith("--dependency=")]
        return str(len(old) + len(submitted))

    monkeypatch.setattr(subprocess, "check_output", scheduler)
    for _ in range(2):
        scale.submit_jobs(scale.jobs([1234], repeat=True), scale.environment(), tmp_path, "omisc-", retry_failed=True)
    assert len(submitted) == 60
    assert sum(name.startswith("omisc-sft-") for name in submitted) == 29
    assert sum(name.startswith("omisc-eval-") for name in submitted) == 29
    assert not any("omisc-" + name in submitted for name in old)
    assert submitted["omisc-sft-1234-500k-e1-FR"] == []
    for label, count in (("main", 20), ("repeat", 13)):
        dep, = submitted[f"omisc-1234-report-{label}-3x3"]
        assert dep.count(":") == count
