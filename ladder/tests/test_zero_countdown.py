"""CPU tests for Countdown Zero-RL. No Slurm, GPU, checkpoints or model downloads."""

import asyncio
import csv
import json
import random
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from ladder.rl import run_zero_countdown as launch
from ladder.rl.zero_countdown import ARMS, STEPS, TEMPERATURES, calibration, data, metrics, report
from ladder.sft.countdown.countdown_solver import solve
from ladder.sft.eval.math_grader import countdown_gold
from ladder.sft.prepare_sft_data import render_template


def problems():
    return [
        dict(
            id=str(i),
            nums=[2, 3, 5],
            target=t,
            num_solutions=i + 1,
            block=0,
            classes=sorted(solve([2, 3, 5], t, integer=False)),
        )
        for i, t in enumerate((10, 13))
    ]


def test_matched_targets_and_exclusions():
    held = {((2, 3, 5), 13)}
    excluded = {(2, 3, 7)}
    pool = data.candidates(held, excluded, 10, 20)
    docs = data.matched(pool, random.Random(7), 3)
    assert len(docs) == 12
    assert Counter(d["target"] for d in docs if d["num_solutions"] == 1) == Counter(
        d["target"] for d in docs if d["num_solutions"] == 2
    )
    for i, j in metrics.partners(docs).items():
        d = docs[i]
        nums = tuple(sorted(d["nums"]))
        assert nums not in excluded and (nums, d["target"]) not in held
        assert d["nums"] == docs[j]["nums"] and d["target"] != docs[j]["target"]
        assert len(d["classes"]) == d["num_solutions"] == len(solve(nums, d["target"]))


def test_select_sparse_arms_and_reject_missing_signal():
    rows = []
    for arm in ARMS:
        for t in TEMPERATURES:
            for n in (1, 2):
                mix = 0.002 if arm == "r005" else 0.02
                rows.append(
                    dict(
                        arm=arm,
                        T=t,
                        classes=n,
                        tokens=100 * n,
                        hits=5,
                        solved=2,
                        entropy=0.25 if t == 0.7 else t + (arm == "f005"),
                        mix8=mix,
                    )
                )
    plan = calibration.choose(rows)
    assert plan["sparse"] == ["r005"] and plan["entropy_range"] == 0
    assert {v["T"] for v in plan["arms"].values()} == {0.7}
    with pytest.raises(ValueError, match="both strata"):
        calibration.choose(rows[1:])
    for row in rows:
        if row["arm"] == "r005":
            row["mix8"] = 0
    with pytest.raises(ValueError, match="No mixed groups"):
        calibration.choose(rows)


def test_strict_regrading_and_swapped_target(tmp_path):
    path = tmp_path / "samples.jsonl"
    docs = problems()
    answers = [r"\boxed{2+3+5}", r"\boxed{2*5+3}", r"\boxed{3*5-2}", r"2+3+5 = 10 so \boxed{10}"]
    lines = []
    for i, d in enumerate(docs):
        for j in range(-1, 64):
            lines.append(
                json.dumps(
                    dict(
                        index=i,
                        sample=j,
                        task="countdown_test",
                        gold=countdown_gold(d["nums"], d["target"]),
                        text=answers[j % 4],
                        finish_reason="stop",
                        token_stats=dict(n=100, nll=25),
                    )
                )
            )
    path.write_text("\n".join(lines))
    a, b = metrics.read_samples(path, docs, "countdown_test", True)
    assert a.metrics["hits"] == b.metrics["swap_hits"] == 16
    assert b.metrics["hits"] == a.metrics["swap_hits"] == 32
    assert a.metrics["net1"] == -0.25 and b.metrics["net1"] == 0.25
    assert a.metrics["greedy"] == 0 and b.metrics["both64"] == 1
    assert b.metrics["different_if_two_correct"] == pytest.approx(16 / 31)
    assert len(a.prefix(4096)) == 40
    path.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.read_samples(path, docs, "countdown_test", True)


def test_baseline_resampling_and_paired_support(tmp_path):
    docs = problems()

    def draws(code):
        sols = (code,) * 64
        stats = metrics.statistics(sols)
        stats.update(greedy=0, swap1=0, net1=0, both_targets64=0, box=1, cut=0, tokens=64, nll=8)
        return metrics.Draws(sols, (1,) * 64, stats)

    old, new = docs[1]["classes"]
    base = [draws(None), draws(old)]
    post = [draws(docs[0]["classes"][0]), draws(new)]
    data_by_step = {(a, 0.7, s): post if a == "r002" and s else base for a in ARMS for s in STEPS}
    report.comparison(docs, data_by_step, dict.fromkeys(ARMS, 0.7), tmp_path)
    with (tmp_path / "paired.csv").open() as f:
        rows = {
            r["metric"]: r
            for r in csv.DictReader(f)
            if r["left"] == "r002"
            and r["right"] == "d0"
            and r["mode"] == "fixed"
            and r["step"] == "2000"
            and r["classes"] == "0"
        }
    assert float(rows["common_replay1_gain"]["diff"]) == -1
    assert float(rows["second32_gain"]["diff"]) == 1
    assert float(rows["first32_gain"]["diff"]) == 1
    assert rows["first32_gain"]["n"] == "1" and rows["first32_gain"]["lo"] == ""


def test_repeated_training_visits(tmp_path):
    doc = problems()[1]
    a, b = doc["classes"]
    trace = tmp_path / "trace-1.jsonl"
    draws = [[None] * 8, [a] * 8, [a, b] * 4]
    lines = [
        json.dumps([i, doc["id"], sol, True, "stop"]) + "\n"
        for i, group in enumerate(draws)
        for sol in group
    ]
    trace.write_text("".join(lines))
    first, second, third = report.visits([doc] * 3, tmp_path)
    assert first["first"] == 0 and second["first"] == 1
    assert third["second"] == 1 and third["replay"] == 4
    trace.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="7 draws"):
        list(report.visits([doc] * 3, tmp_path))


def test_preview_and_native_training(tmp_path, monkeypatch):
    study = tmp_path / "logs"
    monkeypatch.setattr(launch, "LOGS", study)
    launch.main([])
    assert not study.exists()
    study.mkdir()
    plan = {"arms": {"r005": {"T": 0.5}}}
    (study / "plan.json").write_text(json.dumps(plan))
    jobs = {name: (deps, env) for name, deps, env, _ in launch.jobs(tmp_path, "test")}
    deps, arm_env = jobs["train-r005"]
    assert set(deps) == {"smoke-d0", "base-r005"}
    runs = tmp_path / "runs"
    env = dict(launch.environment(study, runs, tmp_path, tmp_path), **arm_env, DRY_RUN="1")
    ckpt = Path(env["INIT_CKPT"])
    ckpt.mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("27500")
    text = subprocess.check_output(
        [sys.executable, "-m", "ladder.rl.zero_countdown.worker", "train"],
        cwd=launch.pilot.REPO,
        env=env,
        text=True,
    )
    cmd = shlex.split(next(line for line in text.splitlines() if "torch.distributed.run" in line))
    assert cmd[cmd.index("--rl-default-temperature") + 1] == "0.5"
    assert cmd[cmd.index("--save") + 1] == str(runs / "r005/ckpt")
    assert "--grpo-match-rollout-temperature" in cmd
    assert "--grpo-filter-groups-with-same-reward" not in cmd


def test_registered_agent_trace_and_validation(tmp_path, monkeypatch):
    pytest.importorskip("pydantic")
    from ladder.rl import gsm8k_agent
    from megatron.rl.agent.weighted_multi_task import WeightedMultiTask

    docs = problems()
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(dict(train=docs, validation=docs)))
    monkeypatch.setenv("RL_DATA", str(path))
    monkeypatch.setenv("RL_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(gsm8k_agent, "_training_context", lambda: (None, 8, 8))
    config = yaml.safe_load(Path(data.__file__).with_name("agent.yaml").read_text())
    agent = WeightedMultiTask.from_config(config).agents[0]
    prompt, gold = asyncio.run(agent.get_prompt())
    task = data.task_template()
    problem = render_template(task["problem_template"], docs[1])
    assert prompt == render_template(task["prompt_template"], {"problem": problem})
    assert "classes" not in prompt and gold["pos"] == 1
    assert asyncio.run(agent.get_reward(r"\boxed{2*5+3}", gold, "stop")) == 1
    _, validation = asyncio.run(agent.evaluation_prompts(1, True))[0]
    assert (
        asyncio.run(agent.get_reward(r"2+3+5 = 10 therefore \boxed{10}", validation, "stop")) == 0
    )
    trace = json.loads(next(tmp_path.glob("trace-*.jsonl")).read_text())
    assert trace[:2] == [1, "1"] and trace[2] in docs[1]["classes"]
