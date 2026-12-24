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
    REVERSE_ARMS,
    STEPS,
    TEMPERATURES,
    ablation,
    calibration,
    checkpoints,
    data,
    metrics,
    report,
    reverse_settings,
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


def test_validity_adds_signal_without_test_credit(tmp_path):
    path = tmp_path / "samples.jsonl"
    docs = problems()
    with path.open("w") as f:
        for i, d in enumerate(docs):
            for j in range(64):
                # 5 * (3 - 2) misses both targets, the other answer introduces a fourth number.
                text = r"\boxed{5 * (3 - 2)}" if j == 0 else r"\boxed{(5+3)*(2-1)}"
                row = dict(
                    index=i,
                    sample=j,
                    task="countdown_probe",
                    text=text,
                    gold=countdown_gold(d["nums"], d["target"]),
                    finish_reason="stop",
                    token_stats=dict(n=10, nll=1),
                )
                f.write(json.dumps(row) + "\n")
    for draw in metrics.read_samples(path, docs, "countdown_probe", False):
        m = draw.metrics
        assert m["valid1"] == 1 / 64 and m["four_number_template"] == 63 / 64
        assert m["pass1"] == m["swap1"] == m["signed_mix8"] == 0
        assert m["valid_mix8"] == 8 / 64
    rows = [
        dict(
            arm=a,
            T=t,
            classes=n,
            tokens=100,
            hits=0,
            solved=0,
            entropy=0.5,
            signed_mix8=0,
            valid_mix8=8 / 64,
        )
        for a in REVERSE_ARMS
        for t in (0.5, 0.7)
        for n in (1, 2)
    ]
    selected = calibration.choose(rows, signal="signed_mix8", arms=REVERSE_ARMS, reverse=True)[
        "arms"
    ]
    assert selected["r005_valid"]["mix8"] == 8 / 64
    assert selected["r005_3num"]["T"] == 0.5 and selected["r005_3num"]["mix8"] == 0


def test_reverse_control_requires_matching_seed_and_data(tmp_path):
    new, old = tmp_path / "reverse", tmp_path / "control"
    common = dict(seed=1234, design="contrastive", steps=[0, 500, 1000, 1500, 2000], samples=64)
    for folder, arm in [(new, "r005_valid"), (old, "r005")]:
        (folder / "data").mkdir(parents=True)
        (folder / "balanced/data").mkdir(parents=True)
        for name in (
            "data/data.json",
            "data/test.jsonl",
            "data/test.yaml",
            "balanced/data/test.yaml",
        ):
            (folder / name).write_text("same")
        manifest = dict(
            common,
            arms={arm: "r0.05"},
            temperatures=[0.7],
            balanced=dict(models={arm: {"0": "base"}}),
        )
        if folder == new:
            manifest["reverse"] = reverse_settings()
        (folder / "study.json").write_text(json.dumps(manifest))
    report.check_control(new, old)
    (old / "study.json").write_text(json.dumps(dict(manifest, seed=123)))
    with pytest.raises(ValueError, match="control"):
        report.check_control(new, old)
    (old / "study.json").write_text(json.dumps(manifest))
    (old / "data/data.json").write_text("changed")
    with pytest.raises(ValueError, match="data.json"):
        report.check_control(new, old)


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
            valid1=int(code is not None),
            four_number_template=0,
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


def test_ablation_trace_advantage_shares(tmp_path):
    # The same one correct, one swapped and fourteen other answers are scored both ways.
    docs = problems()
    for design in ("contrastive", "paired"):
        trace = []
        for i, doc in enumerate(docs):
            for j in range(8):
                solution = docs[0]["classes"][0] if i == j == 0 else None
                swapped = i == 1 and j == 0
                reward = int(solution is not None) - int(swapped and design == "contrastive")
                trace.append([i, doc["id"], solution, True, "stop", swapped, reward])
        (tmp_path / "trace-1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
        rows = list(report.visits(docs, tmp_path, design))
        result = ablation.signal(rows, design)
        assert result["swap_hits"] == result["hits"] == 1
        assert result["mixed_no_hit"] == int(design == "contrastive")
        assert result["zero_positive_share"] == pytest.approx(0.5 if design == "contrastive" else 0)
        assert result["other_positive_share"] == 0
        if design == "paired":
            assert ablation.signal(rows[1:], design)["zero_positive_share"] is None


def test_ablation_rejects_wrong_reward_and_shuffled_pairs(tmp_path):
    train = problems() * 4000
    base = dict(train=train, validation=problems(), design="paired")
    (tmp_path / "data.json").write_text(json.dumps(base))
    path = ablation.pool(tmp_path, "contrastive")
    path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="Mismatched reward"):
        ablation.get_pool(tmp_path, "contrastive")
    base["design"] = "contrastive"
    path.write_text(json.dumps(base))
    assert ablation.get_pool(tmp_path, "contrastive") == train
    train.reverse()
    path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="training order"):
        ablation.get_pool(tmp_path, "contrastive")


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


@pytest.mark.parametrize("arm", ["r002", "r005_3num", "r005_valid"])
def test_reverse_rollouts_and_unshaped_validation(tmp_path, monkeypatch, arm):
    pytest.importorskip("pydantic")
    from ladder.rl import gsm8k_agent
    from ladder.rl.zero_countdown.agent import CDZeroAgent

    docs = problems()
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(dict(train=docs, validation=docs, design="contrastive")))
    monkeypatch.setenv("CD_REVERSE", "1")
    monkeypatch.setenv("CD_ARM", arm)
    monkeypatch.setenv("RL_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(gsm8k_agent, "_training_context", lambda: (None, 0, 8))
    agent = CDZeroAgent(dataset_file=path, max_k=1)
    prompt, gold = asyncio.run(agent.get_prompt())
    is_three = arm == "r005_3num"
    assert ("[6, 3, 2]" in prompt) == is_three
    assert ("[8, 3, 6, 2]" in prompt) != is_three
    assert "[3, 5, 7]" in prompt and prompt.count("Problem:") == 3
    data.write_eval_split(tmp_path, "test", docs, three_numbers=is_three)
    task = yaml.safe_load((tmp_path / "test.yaml").read_text())["tasks"]["countdown_test"]
    problem = render_template(task["problem_template"], docs[0])
    assert prompt == render_template(task["prompt_template"], {"problem": problem})
    partial = r"\boxed{2 * (5 - 3)}"
    answers = [
        r"\boxed{2+3+5}",
        r"\boxed{2*5+3}",
        partial,
        r"\boxed{5+5+3}",
        r"\boxed{2+3+5+1}",
        r"2+3+5 = 10 so \boxed{10}",
        "2+3+5",
        r"\boxed{2/(5-3-2)}",
    ]
    bonus = 0.1 if arm == "r005_valid" else 0
    assert [asyncio.run(agent.get_reward(x, gold, "stop")) for x in answers] == [
        1,
        -1,
        bonus,
        0,
        0,
        0,
        0,
        0,
    ]
    _, gold = asyncio.run(agent.get_prompt())
    for x in [partial] + ["invalid"] * 7:
        asyncio.run(agent.get_reward(x, gold, "stop"))
    _, val = asyncio.run(agent.evaluation_prompts(1, True))[0]
    assert asyncio.run(agent.get_reward(partial, val, "stop")) == 0
    assert asyncio.run(agent.get_reward(answers[1], val, "stop")) == 0
    a, b = report.visits(docs, tmp_path, "contrastive", reverse=REVERSE_ARMS[arm])
    assert (a["hits"], a["swap_hits"], a["valid"]) == (1, 1, 3)
    assert a["reward"] == pytest.approx(bonus / 8)
    assert b["mixed"] == bool(bonus) and b["strict_mixed"] == 0 and b["hits"] == 0
    assert b["partial"] == int(bool(bonus))
    with pytest.raises(ValueError):
        list(report.visits(docs, tmp_path, "contrastive"))


def test_reverse_worker_and_study_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "LOGS", tmp_path / "logs")
    launch.main(["--reverse"])
    assert not launch.LOGS.exists()
    with pytest.raises(SystemExit):
        launch.main(["--reverse", "--design", "paired"])
    graph = {
        n: (parents, env)
        for n, parents, env, _ in launch.jobs(
            tmp_path, "test", "contrastive", 4000, long_run=True, reverse=True
        )
    }
    assert set(graph["report"][0]) == {"post-r002", "post-r005_3num", "post-r005_valid"}
    assert "rev_d0.02" in graph["train-r002"][1]["INIT_CKPT"]
    steps = list(range(0, 4001, 500))
    runs = tmp_path / "runs"
    arms = {a: dict(T=spec.temperature) for a, spec in REVERSE_ARMS.items()}
    plan = dict(design="contrastive", steps=steps, reverse=reverse_settings(), arms=arms)
    study = dict(
        plan,
        runs=str(runs),
        seed=1234,
        arms={a: s.pretrain for a, s in REVERSE_ARMS.items()},
        balanced=launch.study_settings(arms, tmp_path, runs, tmp_path, steps),
    )
    (tmp_path / "study.json").write_text(json.dumps(study))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    calls = []
    monkeypatch.setattr(worker.diagnostic, "load_test", lambda path: None)
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "evaluate", lambda *args: calls.append(args))
    for arm in arms:
        for key, val in dict(
            graph["post-" + arm][1], CD_STUDY=str(tmp_path), CD_RUNS=str(runs), SLURM_JOB_ID="1"
        ).items():
            monkeypatch.setenv(key, val)
        calls.clear()
        worker.main("post")
        assert (
            len(calls)
            == len({c[2] for c in calls})
            == len(steps) * (4 if arm == "r005_3num" else 2)
        )
        for folder, model, dest, t, step in calls:
            assert str(model) == study["balanced"]["models"][arm][str(step)]
            assert t == (0.5 if "three_numbers" in folder.parts else 0.7)
    arms["r005_3num"]["T"] = 0.7
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan"):
        worker.main("post")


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
