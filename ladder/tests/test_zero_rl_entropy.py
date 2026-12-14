"""CPU coverage for strict calibration, entropy matching and paired evaluation."""

import hashlib
import json
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from ladder.rl import run_zero_entropy as launch
from ladder.rl import zero_entropy as worker
from ladder.sft.eval import eval_vllm


def scan_rows():
    for arm, entropies in zip(launch.ARMS, [(1, 2), (0.5, 1.05), (0.95, 3)]):
        for t, entropy, mix in zip([0.5, 1.0], entropies, [0.02, 0.04]):
            yield dict(arm=arm, temperature=t, entropy=entropy, mix8=mix, mean_tokens=100)


def test_selection_and_infeasible_grid():
    rows = list(scan_rows())
    assert launch.select(rows, "pilot", 0.01, 0.25) == {"r0.05": 1.0}
    assert launch.select(rows, "matched", 0.01, 0.25) == {"d0": 0.5, "f0.05": 1.0, "r0.05": 0.5}
    with pytest.raises(ValueError, match="spread"):
        launch.select(rows, "matched", 0.03, 0.25)
    with pytest.raises(ValueError, match="no temperature"):
        launch.select(rows, "pilot", 0.05, 0.25)


def test_study_and_native_training(tmp_path, monkeypatch):
    root = tmp_path / "logs"
    monkeypatch.setattr(launch, "LOGS", root)
    submitted = []
    monkeypatch.setattr(launch, "submit_jobs", lambda *a, **kw: submitted.append(a))
    out, data = tmp_path / "ckpts", tmp_path / "data"
    args = ["--temperatures", "0.5", "1", "--out-root", str(out), "--data-root", str(data)]
    launch.main(["scan", *args])
    assert not root.exists() and not submitted
    for file in launch.pilot.missing(launch.ARMS, out, data):
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("27500")
    launch.main(["scan", *args, "--submit"])
    scan = submitted[-1][0]
    assert len(scan) == 8 and set(scan[-1][1]) == {name for name, *_ in scan[:-1]}
    study = root / "v1"
    with pytest.raises(SystemExit):
        launch.main(["pilot", *args, "--submit"])
    worker.write_table(study / "scan.csv", list(scan_rows()))
    for path in (study / "pairs.jsonl", study / "tasks.yaml", data / "rlvr/gsm8k.json"):
        path.parent.mkdir(exist_ok=True)
        path.touch()
    runs = []
    for phase, steps, temp in [("pilot", 100, "1.0"), ("matched", 500, "0.5")]:
        launch.main([phase, *args, "--submit"])
        graph, env, case, _ = submitted[-1]
        assert case == study / phase
        name, _, overrides, options = next(job for job in graph if job[0] == "train-r0.05")
        assert options[-1].endswith(" entropy-train")
        cmd_env = {**env, **overrides, "DRY_RUN": "1"}
        text = subprocess.check_output(
            ["bash", launch.pilot.WORKER.split()[1], "entropy-train"],
            env=cmd_env,
            text=True,
            cwd=launch.pilot.REPO,
        )
        cmd = shlex.split(
            next(line for line in text.splitlines() if "torch.distributed.run" in line)
        )
        assert cmd[cmd.index("--rl-default-temperature") + 1] == temp
        assert "--grpo-match-rollout-temperature" in cmd
        assert cmd[cmd.index("--train-iters") + 1] == str(steps)
        assert "sfn_rev_d0.05" in cmd[cmd.index("--pretrained-checkpoint") + 1]
        runs.append(cmd[cmd.index("--save") + 1])
        assert graph[-1][0] == "report" and "final-r0.05" in graph[-1][1]
    assert runs[0] != runs[1] and all("/zero_m0_" not in r for r in runs)
    with pytest.raises(SystemExit):
        launch.main(["matched", *args, "--steps", "100", "--submit"])
    assert len(submitted) == 3


def test_control_matches_job_9469(tmp_path):
    pytest.importorskip("yaml")
    worker.prepare_control(tmp_path, {"train": [], "validation": []})
    docs = list(map(json.loads, (tmp_path / "pairs.jsonl").read_text().splitlines()))
    assert Counter(int(d["answer"]) for d in docs) == {x: 5 for x in range(21, 101)}
    # Canonical question, answer, template and pair columns from the original control.
    digest = hashlib.sha256(json.dumps(docs, sort_keys=True).encode()).hexdigest()
    assert digest == "59cf5c9864e4493ee29a86cfd76de5234f73d6955da2803203f5e5d47841efd5"
    cfg = eval_vllm.load_config(str(tmp_path / "tasks.yaml"), "/data")
    test, paired = cfg["tasks"]
    problems = eval_vllm.problems_from_docs(paired, docs, cfg["prompt_template"], 0)
    assert len(problems) == 400 and problems[0].gold == "50" and problems[1].gold == "97"
    assert test.prompt_template == paired.prompt_template and test.stop == paired.stop


def test_strict_mix_and_paired_metrics(tmp_path):
    docs = list(worker.pairs())[:2]
    task = worker.PAIR_TASK
    rows = []
    for i, doc in enumerate(docs):
        for j in range(-1, 16):
            # One strict hit per prompt. All unboxed answers are lenient hits only.
            value = doc["answer"] if j != 1 else docs[1 - i]["answer"]
            boxed = j in (0, 1) or (j == -1 and i == 0)
            rows.append(
                dict(
                    task=task,
                    gold=doc["answer"],
                    index=i,
                    sample=j,
                    correct=j != 1,
                    boxed=boxed,
                    extracted=value,
                    text="\\boxed{" + value + "}" if boxed else value,
                    finish_reason="stop",
                    token_stats={"n": 2, "fork": 1, "nll": 3},
                )
            )
    path = tmp_path / f"{task}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = worker.measurements(tmp_path, task, 2, 16, Counter({50: 100, 97: 2}), docs)
    assert result["strict1"] == result["swapped1"] == 1 / 16
    assert result["both16"] == 1 and result["both_greedy"] == result["net1"] == 0
    assert result["rare_n"] == 1 and result["rare1"] == 1 / 16
    scan = [dict(r, task=worker.SCAN_TASK) for r in rows if r["sample"] >= 0]
    path = tmp_path / f"{worker.SCAN_TASK}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in scan))
    result = worker.measurements(tmp_path, worker.SCAN_TASK, 2, 16)
    assert result["mix8"] == 0.5 and result["entropy"] == 1.5
    with path.open("a") as stream:
        stream.write(json.dumps(scan[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        worker.measurements(tmp_path, worker.SCAN_TASK, 2, 16)


def test_evaluation_and_cache_separation(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_PYTHON", "/env/bin/python")
    monkeypatch.setenv("DATA_ROOT", "/data")
    calls = []

    def evaluate(command, check):
        calls.append(command)
        assert "--sampling-logprobs" in command and "--no-greedy" in command
        assert command[command.index("--temperature") + 1] == "0.7"
        summary = dict(
            model=str(tmp_path),
            temperature=0.7,
            top_p=1,
            seed=1234,
            greedy=False,
            tasks=[worker.SCAN_TASK],
            num_samples=64,
            max_problems=1024,
            token_stats=True,
            logprobs_mode="processed_logprobs",
        )
        (tmp_path / "summary.json").write_text(json.dumps(summary))

    monkeypatch.setattr(worker.subprocess, "run", evaluate)
    worker.evaluate(tmp_path, tmp_path, tmp_path, 0.7, scan=True)
    worker.evaluate(tmp_path, tmp_path, tmp_path, 0.7, scan=True)
    with pytest.raises(ValueError, match="temperature"):
        worker.evaluate(tmp_path, tmp_path, tmp_path, 1.0, scan=True)
    assert len(calls) == 1
