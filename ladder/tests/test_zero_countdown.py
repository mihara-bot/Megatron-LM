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
from ladder.rl.zero_countdown import (
    ARMS,
    LONG_ARMS,
    STEPS,
    TEMPERATURES,
    calibration,
    checkpoints,
    data,
    metrics,
    report,
    worker,
)
from ladder.rl.zero_countdown.pairs import family, paired_training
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


def test_pairs_stay_in_update_and_repeat_across_epochs():
    def generate(epochs=4):
        pool = data.candidates(set(), data.RESERVED, 10, 36)
        return paired_training(pool, random.Random(2), steps=2, epochs=epochs)

    rows = generate(8)
    assert rows[:128] == generate() and len(rows) == 256
    assert rows[:128] != rows[128:]
    original = {r["id"]: r for r in rows[:32]}
    assert len(original) == 32
    for i in range(0, len(rows), 32):
        epoch = rows[i : i + 32]
        assert {r["id"]: r for r in epoch} == original
        assert len({tuple(sorted(r["nums"])) for r in epoch}) == 16
        for batch in (epoch[:16], epoch[16:]):
            assert sum(len(r["classes"]) == 2 for r in batch) == 2
            for a, b in zip(batch[::2], batch[1::2]):
                assert a["nums"] == b["nums"] and a["target"] != b["target"]
                assert set(map(family, a["classes"])).isdisjoint(map(family, b["classes"]))
                for d in (a, b):
                    assert d["classes"] == sorted(solve(d["nums"], d["target"], integer=False))
    with pytest.raises(ValueError, match="training pairs"):
        paired_training([], random.Random(2), steps=1)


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
    assert metrics.signed_mix(0, 64) == 0
    assert metrics.signed_mix(0, 1) == pytest.approx(8 / 64)
    assert metrics.signed_mix(1, 63) == pytest.approx(8 / 64)
    assert a.metrics["signed_mix8"] > a.metrics["mix8"]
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
        stats.update(
            greedy=0,
            greedy_swap=0,
            swap1=0,
            net1=0,
            both_targets64=0,
            box=1,
            cut=0,
            tokens=64,
            nll=8,
        )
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
    assert rows["other_first32_gain"]["n"] == "0"
    assert rows["other_common_replay1_gain"]["n"] == "0"

    # Only the three trained arms may contribute to the zero-step anchor and contrasts.
    subset = {(a, 0.7, s): post if a == "f005" and s else base for a in LONG_ARMS for s in (0, 500)}
    report.comparison(docs, subset, dict.fromkeys(LONG_ARMS, 0.7), tmp_path, (0, 500))
    with (tmp_path / "paired.csv").open() as f:
        gains = {
            (r["left"], r["right"]): float(r["diff"])
            for r in csv.DictReader(f)
            if r["metric"] == "pass16_gain" and r["step"] == "500" and r["classes"] == "0"
        }
    assert gains == {("f005", "d0"): 0.5, ("r005", "d0"): 0, ("f005", "r005"): 0.5}


def test_long_run_keeps_and_scores_every_epoch(tmp_path, monkeypatch):
    steps = checkpoints("contrastive", 4000, long_run=True)
    assert steps == tuple(range(0, 4001, 500))
    with pytest.raises(ValueError):
        checkpoints("v1", 2000, long_run=True)
    with pytest.raises(ValueError):
        checkpoints("contrastive", 500, long_run=True)

    jobs = {
        name: (parents, env)
        for name, parents, env, _ in launch.jobs(
            tmp_path, "test", "contrastive", 4000, long_run=True, seed=72
        )
    }
    assert set(jobs["report"][0]) == {"post-d0", "post-f005", "post-r005"}
    assert all(int(jobs["train-" + a][1]["RL_RETAIN_INTERVAL"]) == 500 for a in LONG_ARMS)
    runs = tmp_path / "runs"
    plan = dict(design="contrastive", arms={a: {"T": 0.7} for a in LONG_ARMS}, steps=steps)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    balanced = launch.study_settings(LONG_ARMS, tmp_path, runs, tmp_path, steps)
    study = dict(plan, seed=72, balanced=balanced)
    (tmp_path / "study.json").write_text(json.dumps(study))
    for k, v in dict(
        jobs["post-r005"][1], CD_STUDY=str(tmp_path), CD_RUNS=str(runs), SLURM_JOB_ID="123"
    ).items():
        monkeypatch.setenv(k, v)
    calls = []
    monkeypatch.setattr(worker.diagnostic, "load_test", lambda path: None)
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "evaluate", lambda *args: calls.append(args))
    worker.main("post")
    assert len(calls) == len({c[2] for c in calls}) == 2 * len(steps)
    for s in steps:
        paths = {
            d for d, m, p, t, i in calls if i == s and str(m) == balanced["models"]["r005"][str(s)]
        }
        assert paths == {tmp_path / "data", tmp_path / "balanced/data"}
    plan["steps"] = [0, 500]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan"):
        worker.main("post")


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


@pytest.mark.parametrize("design,steps,t", [("v1", 2000, 0.5), ("contrastive", 500, 0.7)])
def test_preview_and_native_training(tmp_path, monkeypatch, design, steps, t):
    study = tmp_path / "logs"
    monkeypatch.setattr(launch, "LOGS", study)
    launch.main(["--design", design, "--steps", str(steps)])
    assert not study.exists()
    study.mkdir()
    plan = {"arms": {"r005": {"T": t}}}
    if design != "v1":
        plan.update(design=design, steps=[0, 250, 500])
    (study / "plan.json").write_text(json.dumps(plan))
    jobs = {
        name: (deps, env) for name, deps, env, _ in launch.jobs(tmp_path, "test", design, steps)
    }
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
    assert cmd[cmd.index("--rl-default-temperature") + 1] == str(t)
    assert cmd[cmd.index("--train-iters") + 1] == str(steps)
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


@pytest.mark.parametrize("design, wrong_reward", [("paired", 0), ("contrastive", -1)])
def test_target_blind_policy_and_validation(tmp_path, monkeypatch, design, wrong_reward):
    pytest.importorskip("pydantic")
    from ladder.rl import gsm8k_agent
    from ladder.rl.zero_countdown.agent import CDZeroAgent
    from megatron.rl.agent.api import EvaluationResponse
    from megatron.rl.inference import LLMChatMessage

    docs = problems()
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(dict(train=docs, validation=docs, design=design)))
    monkeypatch.setenv("RL_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(gsm8k_agent, "_training_context", lambda: (None, 0, 8))
    agent = CDZeroAgent(dataset_file=path, max_k=1)
    answer = r"\boxed{2+3+5}"
    rewards = []
    for d in docs:
        prompt, gold = asyncio.run(agent.get_prompt())
        assert gold["row"] == d and "classes" not in prompt
        rewards.append(asyncio.run(agent.get_reward(answer, gold, "stop")))
        for _ in range(7):
            # A bare value with a supporting equation is never a hit or a swap.
            assert asyncio.run(agent.get_reward(r"2+3+5 = 10 so \boxed{10}", gold, "stop")) == 0
    assert rewards == [1, wrong_reward]
    a, b = report.visits(docs, tmp_path, design)
    assert a["hits"] == b["swap_hits"] == 1 and b["hits"] == 0
    assert b["mixed"] == (design == "contrastive")
    assert a["reward"] + b["reward"] == (1 + wrong_reward) / 8

    prompt, gold = asyncio.run(agent.evaluation_prompts(2, True))[1]
    assert asyncio.run(agent.get_reward(answer, gold, "stop")) == 0
    msg = LLMChatMessage(role="assistant", content=answer)
    result = gsm8k_agent.GSM8KResult(
        prompt=prompt,
        problem_id="1",
        response=[msg],
        reward=[0],
        pass_at={1: 0},
        greedy_response=msg,
        greedy_reward=0,
        generated_tokens=5,
        finish="stop_word",
        missing_box=False,
        lenient_correct=False,
    )

    async def rollout(*args):
        return gsm8k_agent.GSM8KEvaluationResponse(results=[result], env_id="cd_zero")

    monkeypatch.setattr(gsm8k_agent.LadderGSM8KAgent, "evaluation", rollout)
    response = asyncio.run(agent.evaluation(prompt, gold, None))
    scores = EvaluationResponse.validate_registered(response.model_dump()).metrics()
    assert scores["greedy_reward"] == scores["pass_at_1"] == [0]
    assert scores["greedy_net1"] == scores["net1"] == [-1]
