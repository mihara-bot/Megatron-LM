"""CPU coverage for the zero-RL GSM8K pilot: question pool, launcher graph, stage commands and the GSM8K agent.

The agent tests need megatron.rl (openai and friends); on Polaris put the RL extras on PYTHONPATH as the stage
scripts do: PYTHONPATH=$PWD:/fast/users/zhuangxinlin/envs/megatron-rlvr-extra-033920da3.
"""

import asyncio
import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ladder.rl import prepare_gsm8k, run_gsm8k_grpo, run_zero_rl

REPO = Path(__file__).resolve().parents[2]
needs_rl = pytest.mark.skipif(importlib.util.find_spec("openai") is None,
                              reason="megatron.rl needs openai: add the RL extras to PYTHONPATH")


# ---- question pool -------------------------------------------------------------------------------------------------
def gsm8k_rows(n, prefix):
    return [{"question": f"{prefix} question {i}?", "answer": f"step\n#### {1000 + i:,}"} for i in range(n)]


def test_pool_order_gold_and_test_overlap(monkeypatch):
    monkeypatch.setattr(prepare_gsm8k, "SIZES", {"train": 6, "test": 2})
    train, test = gsm8k_rows(6, "train"), gsm8k_rows(2, "test")
    train[4]["question"] = "  TEST question 1? "          # the same question as test row 1 up to case and spaces
    splits = prepare_gsm8k.build_splits(train, test, seed=42)
    assert sorted(r["id"] for r in splits["train"]) == [0, 1, 2, 3, 5]
    assert [r["id"] for r in splits["train"]] != [0, 1, 2, 3, 5]                       # shuffled ...
    assert splits == prepare_gsm8k.build_splits(train, test, seed=42)                    # ... reproducibly
    assert splits["train"][0]["answer"] == str(1000 + splits["train"][0]["id"])          # "1,003" -> "1003"
    assert splits["validation"] == [{"id": "test0", "question": "test question 0?", "answer": "1000"},
                                    {"id": "test1", "question": "test question 1?", "answer": "1001"}]
    with pytest.raises(ValueError, match="expected 6"):
        prepare_gsm8k.build_splits(train[:5], test, seed=42)


# ---- launcher ------------------------------------------------------------------------------------------------------
def fake_tree(tmp_path, arms=run_zero_rl.DEFAULT_ARMS):
    out_root, data_root = tmp_path / "ckpts", tmp_path / "data"
    for arm in arms:
        run = out_root / "runs" / run_zero_rl.ARMS[arm]
        (run / "ckpt/tpp50").mkdir(parents=True)
        (run / "ckpt/tpp50/latest_checkpointed_iteration.txt").write_text("27500")
        (run / "hf/tpp50_iter27500").mkdir(parents=True)
        (run / "hf/tpp50_iter27500/config.json").write_text("{}")
    for f in run_zero_rl.GSM8K_FILES:
        (data_root / f).parent.mkdir(parents=True, exist_ok=True)
        (data_root / f).write_text("x")
    return out_root, data_root


def test_launcher_graph():
    graph = {name: (parents, env, options) for name, parents, env, options in run_zero_rl.jobs()}
    assert list(graph) == ["data", "probe", "train-d0", "final-d0", "base-d0",
                           "train-f0.05", "final-f0.05", "base-f0.05"]
    parents, env, options = graph["probe"]
    assert parents == ["data"] and env["INIT_NAME"] == "llama3_r2_muon_lr2e-3_sfn_d0_tpp50"
    assert (env["RL_PRESET"], env["RL_STEPS"], env["RL_EVAL_INTERVAL"], env["GPUS_PER_NODE"]) == ("probe", "6", "6", "4")
    for arm, run in (("d0", "llama3_r2_muon_lr2e-3_sfn_d0"), ("f0.05", "llama3_r2_muon_lr2e-3_sfn_d0.05")):
        assert graph["train-" + arm][0] == ["probe"] and graph["final-" + arm][0] == ["train-" + arm]
        assert graph["base-" + arm][0] == ["data"]
        for stage, action in (("train-", "train"), ("final-", "final"), ("base-", "base")):
            _, env, options = graph[stage + arm]
            assert env == {"GPUS_PER_NODE": env["GPUS_PER_NODE"], "INIT_NAME": run + "_tpp50", "INIT_ITER": "27500",
                           "INIT_CKPT": f"/fast/users/zhuangxinlin/ckpts/runs/{run}/ckpt/tpp50",
                           "BASE_MODEL": f"/fast/users/zhuangxinlin/ckpts/runs/{run}/hf/tpp50_iter27500"}
            assert options[-1].endswith("ht-run bash ladder/rl/gsm8k_stage.sh " + action)
            assert "--qos=polaris_idle" in options and "--kill-on-invalid-dep=yes" in options
    assert graph["train-d0"][1]["GPUS_PER_NODE"] == "4" and graph["final-d0"][1]["GPUS_PER_NODE"] == "1"
    assert graph["data"][2][-1] == "bash ladder/rl/gsm8k_stage.sh data"
    names = [name for name, *_ in run_zero_rl.jobs(["r0.05", "d0"], "polaris_std_zhuangxinlin")]
    assert names[2] == "train-r0.05" and names[-1] == "base-d0"


def test_launcher_environment_and_submit(tmp_path, monkeypatch, capsys):
    out_root, data_root = fake_tree(tmp_path)
    env = run_zero_rl.environment(500, out_root, data_root)
    expected = {"CONFIG": "llama3_r2", "HEAD": "sfn", "MARGIN_D": "0", "RL_MARGIN": "0", "RL_FILTER_GROUPS": "1",
                "RL_SEQ_LEN": "1024", "RL_PROMPTS": "16", "RL_LR": "1e-6", "RL_STEPS": "500", "RL_PRESET": "zero",
                "RL_ENV_CONFIG": "ladder/rl/gsm8k_zero.yaml", "RL_DATA": str(data_root / "rlvr/gsm8k.json"),
                "OUT_ROOT": str(out_root), "EVAL_TASK": "gsm8k_fewshot", "NUM_SAMPLES": "16"}
    assert {k: env[k] for k in expected} == expected
    assert run_zero_rl.missing(run_zero_rl.DEFAULT_ARMS, out_root, data_root) == []
    assert len(run_zero_rl.missing(["r0.05"], out_root, data_root)) == 2
    submitted = []
    import ladder.margin.run_r2_margin_matrix as matrix

    monkeypatch.setattr(matrix, "submit_jobs", lambda *a, **k: submitted.append((a, k)))
    base = ["--out-root", str(out_root), "--data-root", str(data_root)]
    run_zero_rl.main(base)
    assert submitted == [] and "MISSING" not in capsys.readouterr().err
    run_zero_rl.main(base + ["--submit", "--steps", "300"])
    (graph, env, logs, prefix), kwargs = submitted[0]
    assert len(graph) == 8 and prefix == "zrl-" and logs == Path("logs/zero_rl_pilot") and env["RL_STEPS"] == "300"
    with pytest.raises(SystemExit):
        run_zero_rl.main(base + ["--arms", "r0.05", "--submit"])
    assert "MISSING" in capsys.readouterr().err and len(submitted) == 1


# ---- stage script --------------------------------------------------------------------------------------------------
def stage_env(tmp_path, launcher=run_zero_rl, **overrides):
    out_root, data_root = tmp_path / "ckpts", tmp_path / "data"
    env = launcher.environment(500, out_root, data_root)
    if launcher is run_zero_rl:
        env.update(run_zero_rl.start("f0.05", out_root))
    env.update({"DRY_RUN": "1", "TOKENIZER": str(tmp_path), "VLLM_PYTHON": "/py", "GPUS_PER_NODE": "4", **overrides})
    for key in ("MASTER_PORT", "SLURM_JOB_ID", "VENV"):   # export_hf.sh activates VENV even under DRY_RUN
        env.pop(key, None)
    return env


def stage(tmp_path, action, launcher=run_zero_rl, **overrides):
    return subprocess.check_output(["bash", "ladder/rl/gsm8k_stage.sh", action], cwd=REPO,
                                   env=stage_env(tmp_path, launcher, **overrides), text=True)


def test_stage_train_command(tmp_path):
    text = stage(tmp_path, "train")
    (train,) = [shlex.split(line) for line in text.splitlines() if "torch.distributed.run" in line]
    flags = {f: train[train.index(f) + 1] for f in (
        "--pretrained-checkpoint", "--save", "--load", "--langrl-env-config", "--seq-length",
        "--inference-max-seq-length", "--grpo-prompts-per-step", "--grpo-group-size", "--global-batch-size",
        "--grpo-logit-margin", "--lm-head-feature-norm", "--token-margin", "--train-iters", "--eval-interval",
        "--rl-prompts-per-eval", "--save-interval", "--save-retain-interval", "--lr")}
    run = f"{tmp_path}/ckpts/rlvr/llama3_r2_muon_lr2e-3_sfn_d0.05_tpp50/gsm8k/zero_m0_lr1e-6_s1024_seed1234"
    assert flags == {
        "--pretrained-checkpoint": f"{tmp_path}/ckpts/runs/llama3_r2_muon_lr2e-3_sfn_d0.05/ckpt/tpp50",
        "--save": f"{run}/ckpt", "--load": f"{run}/ckpt", "--langrl-env-config": "ladder/rl/gsm8k_zero.yaml",
        "--seq-length": "1024", "--inference-max-seq-length": "1024", "--grpo-prompts-per-step": "16",
        "--grpo-group-size": "8", "--global-batch-size": "128", "--grpo-logit-margin": "0",
        "--lm-head-feature-norm": "sfn", "--token-margin": "0", "--train-iters": "500", "--eval-interval": "25",
        "--rl-prompts-per-eval": "256", "--save-interval": "50", "--save-retain-interval": "250", "--lr": "1e-6"}
    assert train.count("--grpo-filter-groups-with-same-reward") == 1 and "--token-margin-reverse" not in train
    (check,) = [shlex.split(line[2:]) for line in text.splitlines() if line.startswith("+ ")]
    assert check == ["python", "-m", "ladder.rl.check_countdown_run", run, "500", "25",
                     "--env-id", "ladder_gsm8k", "--rollouts-per-step", "128"]
    probe = stage(tmp_path, "train", RL_PRESET="probe", RL_STEPS="6")
    assert "/gsm8k/probe_m0_lr1e-6_s1024_seed1234/ckpt" in probe
    # the starting checkpoint's iteration, as Megatron writes it (no final newline)
    iter_file = tmp_path / "ckpts/runs/llama3_r2_muon_lr2e-3_sfn_d0.05/ckpt/tpp50/latest_checkpointed_iteration.txt"
    iter_file.parent.mkdir(parents=True)
    iter_file.write_text("27500")
    assert "torch.distributed.run" in stage(tmp_path, "train")
    iter_file.write_text("22000")
    wrong = subprocess.run(["bash", "ladder/rl/gsm8k_stage.sh", "train"], cwd=REPO, env=stage_env(tmp_path),
                           capture_output=True, text=True)
    assert wrong.returncode == 1 and "is at 22000, expected 27500" in wrong.stderr


def test_train_script_defaults_unchanged_without_filter(tmp_path):
    env = stage_env(tmp_path)
    for key in ("RL_FILTER_GROUPS", "RL_MAX_REQUESTS", "INIT_CKPT", "INIT_NAME", "RL_MARGIN_POSITIVE_ONLY"):
        env.pop(key, None)
    env.update(SFT_RUN="some_sft", RL_PRESET="baseline_dp4")
    argv = shlex.split(subprocess.check_output(["bash", "ladder/rl/train_countdown.sh"], cwd=REPO, env=env,
                                               text=True))
    assert argv[argv.index("--pretrained-checkpoint") + 1] == f"{tmp_path}/ckpts/sft/some_sft/ckpt"
    assert "--grpo-filter-groups-with-same-reward" not in argv
    assert argv[argv.index("--inference-dynamic-batching-max-requests") + 1] == "32"
    assert "/rlvr/some_sft/gsm8k/baseline_dp4_m0_" in argv[argv.index("--save") + 1]
    assert "--grpo-logit-margin-positive-only" not in argv
    for key in ("RL_FILTER_GROUPS", "RL_MARGIN_POSITIVE_ONLY"):
        bad = dict(env, **{key: "yes"})
        assert subprocess.run(["bash", "ladder/rl/train_countdown.sh"], cwd=REPO, env=bad).returncode == 2


def test_stage_eval_commands(tmp_path):
    for action, model, out in (
            ("final", "rlvr/llama3_r2_muon_lr2e-3_sfn_d0.05_tpp50/gsm8k/zero_m0_lr1e-6_s1024_seed1234/hf/iter_500",
             "rlvr/llama3_r2_muon_lr2e-3_sfn_d0.05_tpp50/gsm8k/zero_m0_lr1e-6_s1024_seed1234/gsm8k_eval/final"),
            ("base", "runs/llama3_r2_muon_lr2e-3_sfn_d0.05/hf/tpp50_iter27500",
             "rlvr/llama3_r2_muon_lr2e-3_sfn_d0.05_tpp50/gsm8k/base_eval")):
        text = stage(tmp_path, action)
        (cmd,) = [shlex.split(line[2:]) for line in text.splitlines() if line.startswith("+ ")]
        assert cmd[:4] == ["bash", "ladder/sft/eval/run_isolated.sh", "/py", "ladder/sft/eval/eval_vllm.py"]
        flags = {f: cmd[cmd.index(f) + 1] for f in ("--model", "--output-dir", "--tasks", "--temperature",
                                                    "--top-p", "--num-samples", "--seed")}
        assert flags == {"--model": f"{tmp_path}/ckpts/{model}", "--output-dir": f"{tmp_path}/ckpts/{out}",
                         "--tasks": "gsm8k_fewshot", "--temperature": "1", "--top-p": "1", "--num-samples": "16",
                         "--seed": "1234"}
        assert "--token-stats" in cmd and "--resume" in cmd and "--no-greedy" not in cmd
        if action == "final":
            assert f"{tmp_path}/ckpts/{model}" in text.split("+ bash")[0]      # the HF export comes first
        done = tmp_path / "ckpts" / out
        done.mkdir(parents=True)
        (done / "summary.json").write_text("{}")
        assert f"{done}/summary.json exists" in stage(tmp_path, action)
    assert "+ python -m ladder.rl.prepare_gsm8k" in stage(tmp_path, "data")


# ---- GRPO margin after SFT (run_gsm8k_grpo) ------------------------------------------------------------------------
SFT = "llama3_r2_muon_lr2e-3_sfn_d0_tpp50_sft_omi2_cdhalf50k_multi_x2_ep3_B_d0"


def test_sft_margin_graph_and_environment(tmp_path, monkeypatch, capsys):
    graph = {name: (parents, env) for name, parents, env, _ in run_gsm8k_grpo.jobs()}
    assert list(graph) == ["data", "step0", "probe", "train-zero", "final-zero", "train-plus3", "final-plus3",
                           "train-minus3", "final-minus3", "train-minus3pos", "final-minus3pos"]
    assert graph["step0"][0] == ["data"] and graph["probe"][0] == ["data"]
    assert graph["probe"][1]["RL_MARGIN"] == "-3" and graph["probe"][1]["RL_MARGIN_POSITIVE_ONLY"] == "1"
    margins = {name[6:]: (env["RL_MARGIN"], env["RL_MARGIN_POSITIVE_ONLY"])
               for name, (_, env) in graph.items() if name.startswith("train-")}
    assert margins == {"zero": ("0", "0"), "plus3": ("3", "0"), "minus3": ("-3", "0"), "minus3pos": ("-3", "1")}
    assert all(graph["final-" + k][0] == ["train-" + k] and graph["train-" + k][0] == ["probe"] for k in margins)
    out_root, data_root = tmp_path / "ckpts", tmp_path / "data"
    env = run_gsm8k_grpo.environment(1000, out_root, data_root)
    expected = {"INIT_CKPT": f"{out_root}/sft/{SFT}/ckpt", "INIT_NAME": SFT, "INIT_ITER": "8652",
                "BASE_MODEL": f"{out_root}/sft/{SFT}/hf/iter_8652", "EVAL_TASK": "gsm8k", "NUM_SAMPLES": "32",
                "RL_ENV_CONFIG": "ladder/rl/gsm8k_sft.yaml", "RL_FILTER_GROUPS": "1", "RL_SEQ_LEN": "1024",
                "RL_STEPS": "1000", "HEAD": "sfn", "MARGIN_D": "0", "RL_DATA": str(data_root / "rlvr/gsm8k.json")}
    assert {k: env[k] for k in expected} == expected
    assert len(run_gsm8k_grpo.missing(out_root, data_root)) == 4
    submitted = []
    import ladder.margin.run_r2_margin_matrix as matrix

    monkeypatch.setattr(matrix, "submit_jobs", lambda *a, **k: submitted.append((a, k)))
    base = ["--out-root", str(out_root), "--data-root", str(data_root)]
    with pytest.raises(SystemExit):
        run_gsm8k_grpo.main(base + ["--submit"])
    for f in run_zero_rl.GSM8K_FILES:
        (data_root / f).parent.mkdir(parents=True, exist_ok=True)
        (data_root / f).write_text("x")
    (out_root / "sft" / SFT / "ckpt").mkdir(parents=True)
    (out_root / "sft" / SFT / "ckpt/latest_checkpointed_iteration.txt").write_text("8652")
    (out_root / "sft" / SFT / "hf/iter_8652").mkdir(parents=True)
    (out_root / "sft" / SFT / "hf/iter_8652/config.json").write_text("{}")
    run_gsm8k_grpo.main(base + ["--submit", "--arms", "zero", "minus3pos"])
    (graph, env, logs, prefix), _ = submitted[0]
    assert [name for name, *_ in graph] == ["data", "step0", "probe", "train-zero", "final-zero",
                                            "train-minus3pos", "final-minus3pos"]
    assert prefix == "g8m-" and logs == Path("logs/gsm8k_grpo_margin")


def test_sft_margin_stage_commands(tmp_path):
    text = stage(tmp_path, "train", run_gsm8k_grpo, RL_MARGIN="-3", RL_MARGIN_POSITIVE_ONLY="1")
    (train,) = [shlex.split(line) for line in text.splitlines() if "torch.distributed.run" in line]
    run = f"{tmp_path}/ckpts/rlvr/{SFT}/gsm8k/grpo_m-3pos_lr1e-6_s1024_seed1234"
    flags = {f: train[train.index(f) + 1] for f in ("--pretrained-checkpoint", "--save", "--langrl-env-config",
                                                     "--grpo-logit-margin", "--eval-interval", "--save-interval")}
    assert flags == {"--pretrained-checkpoint": f"{tmp_path}/ckpts/sft/{SFT}/ckpt", "--save": f"{run}/ckpt",
                     "--langrl-env-config": "ladder/rl/gsm8k_sft.yaml", "--grpo-logit-margin": "-3",
                     "--eval-interval": "50", "--save-interval": "100"}
    assert train.count("--grpo-logit-margin-positive-only") == 1
    assert train.count("--grpo-filter-groups-with-same-reward") == 1
    assert f"+ python -m ladder.rl.check_countdown_run {run} 500 50" in text
    both = stage(tmp_path, "train", run_gsm8k_grpo, RL_MARGIN="-3", RL_MARGIN_POSITIVE_ONLY="0")
    assert "--grpo-logit-margin-positive-only" not in both and "/grpo_m-3_lr1e-6_" in both
    (cmd,) = [shlex.split(line[2:]) for line in stage(tmp_path, "base", run_gsm8k_grpo).splitlines()
              if line.startswith("+ ")]
    flags = {f: cmd[cmd.index(f) + 1] for f in ("--model", "--output-dir", "--tasks", "--num-samples")}
    assert flags == {"--model": f"{tmp_path}/ckpts/sft/{SFT}/hf/iter_8652", "--tasks": "gsm8k",
                     "--output-dir": f"{tmp_path}/ckpts/rlvr/{SFT}/gsm8k/base_eval", "--num-samples": "32"}


# ---- GSM8K agent (needs megatron.rl) -------------------------------------------------------------------------------
QUESTION = "Tom has 3 apples and buys 2 more. How many apples does he have?"


def make_agent(tmp_path, monkeypatch, config="gsm8k_zero.yaml", **agent_args):
    import yaml

    from ladder.rl import gsm8k_agent
    from megatron.rl.agent.weighted_multi_task import WeightedMultiTask

    rows = [{"id": 5, "question": QUESTION, "answer": "5"}, {"id": 6, "question": "Two plus two?", "answer": "4"}]
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"train": rows, "validation": rows}))
    tokenizer = SimpleNamespace(tokenize=lambda s: list(s.encode()), eod=1000)
    monkeypatch.setattr(gsm8k_agent, "_training_context", lambda: (tokenizer, 0, 8))
    monkeypatch.setenv("RL_DATA", str(path))
    if agent_args:
        return gsm8k_agent.LadderGSM8KAgent(dataset_file=path, max_k=1, **agent_args), tokenizer
    config = yaml.safe_load((Path(gsm8k_agent.__file__).with_name(config)).read_text())
    return WeightedMultiTask.from_config(config).agents[0], tokenizer


def native_interface(complete):
    from megatron.rl.inference.chat_interface import MegatronChatInterface

    interface = MegatronChatInterface(base_url="http://unused")
    create = AsyncMock(side_effect=complete)
    interface._openai_client = SimpleNamespace(completions=SimpleNamespace(create=create))
    return interface, create


def reply(prompt_ids, text, ids, finish="stop"):
    choice = SimpleNamespace(text=text, prompt_token_ids=prompt_ids, generation_token_ids=ids,
                             generation_log_probs=[-0.5] * len(ids), finish_reason=finish)
    return SimpleNamespace(id="native-id", choices=[choice])


@needs_rl
def test_fewshot_prompt_matches_phase0_task():
    from ladder.rl import gsm8k_agent
    from ladder.sft.eval import eval_vllm

    cfg = eval_vllm.load_config(str(REPO / "ladder/sft/eval/math_passk.yaml"), "/data")
    tasks = {t.name: t for t in cfg["tasks"]}
    assert gsm8k_agent.prompt_template("fewshot") == tasks["gsm8k_train_fewshot"].prompt_template
    assert gsm8k_agent.prompt_template("sft") == cfg["prompt_template"]
    with pytest.raises(ValueError):
        gsm8k_agent.prompt_template("chat")


@needs_rl
def test_fewshot_rollout_stop_words_and_strict_reward(tmp_path, monkeypatch):
    from ladder.rl import gsm8k_agent
    from ladder.sft.prepare_sft_data import render_template
    from megatron.rl import GenericGenerationArgs
    from megatron.rl.agent.api import EvaluationRequest, GroupedRolloutRequest
    from megatron.rl.rl_utils import single_turn_termination_ok

    agent, tokenizer = make_agent(tmp_path, monkeypatch)
    prompt = render_template(gsm8k_agent.prompt_template("fewshot"), {"problem": QUESTION})
    assert prompt.endswith(f"Problem:\n{QUESTION}\n\nSolution:\n") and prompt.count("\\boxed{") == 3
    ids = tokenizer.tokenize(prompt)
    answer = "3 + 2 = 5.\n\nThe answer is \\boxed{5}.\n\nProblem:\n"

    def complete(**kw):
        assert kw["prompt"] == ids and kw["max_tokens"] == min(512, 1024 - len(ids))
        assert kw["stop"] == list(gsm8k_agent.FEWSHOT_STOP)
        assert kw["extra_body"]["include_stop_str_in_output"] is True
        return reply(ids, answer, [7, 8, 9])

    interface, create = native_interface(complete)
    args = GenericGenerationArgs(temperature=1, top_p=1, max_tokens=1024)
    request = GroupedRolloutRequest(num_groups=1, rollouts_per_group=8, inference_interface=interface,
                                    generation_args=args)

    async def exercise():
        group = await agent.prepare_group_rollout(request)
        rollout = await group.build_rollout(await group.run_episode())
        assert rollout.problem_id == "5" and rollout.reward == 1
        assert rollout.trajectory == [ids + [7, 8, 9]] and rollout.logprobs == [[-0.5] * 3]
        # ended by a stop word, not EOS: the generation cap makes Megatron's termination check accept it
        assert rollout.generation_cap == 3
        assert single_turn_termination_ok(rollout, rollout.trajectory[0], 1024, tokenizer.eod)
        assert not single_turn_termination_ok(rollout.model_copy(update={"generation_cap": None}),
                                              rollout.trajectory[0], 1024, tokenizer.eod)
        gold = {"answer": "5"}
        assert await agent.get_reward("3 + 2 = 5, so 5", gold, "stop") == 0          # unboxed: lenient grader only
        assert await agent.get_reward("\\boxed{6}", gold, "stop") == 0
        assert await agent.get_reward("so \\boxed{5}", gold, "length") == 1
        inference_request = interface.prepare_request(prompt, args)
        create.side_effect = None
        create.return_value = reply(ids, "\\boxed{5} and then", [7, 8])                 # "stop" with no stop word
        with pytest.raises(ValueError, match="without EOS or a stop word"):
            await agent.get_rollout_response(request, inference_request)
        create.return_value = reply(ids, "\\boxed{5}", [7, tokenizer.eod])            # EOS
        assert (await agent.get_rollout_response(request, inference_request)).finish_reason == "stop"
        create.return_value = reply(ids, "\\boxed{5}", [7, 8], finish="length")
        assert (await agent.get_rollout_response(request, inference_request)).finish_reason == "length"
        bad = reply(ids, answer, [7, 8, 9])
        bad.choices[0].generation_log_probs.pop()
        create.return_value = bad
        with pytest.raises(ValueError, match="misaligned"):
            await agent.get_rollout_response(request, inference_request)

        # validation: one sampled (temperature 1) and one greedy answer per prompt
        def evaluate(**kw):
            if kw["temperature"] == 0.0:
                return reply(kw["prompt"], "so 5", [3, tokenizer.eod])
            if b"Two plus two" in bytes(kw["prompt"][-40:]):
                return reply(kw["prompt"], "4 4 4", [3] * 5, finish="length")
            return reply(kw["prompt"], answer, [7, 8, 9])

        create.return_value = None
        create.side_effect = evaluate
        metrics = (await agent.run_evaluation(EvaluationRequest(
            inference_interface=interface, num_prompts=2, generation_args=args))).metrics()
        assert metrics == {"pass_at_1": [1.0, 0.0], "greedy_reward": [0.0, 0.0], "lenient_pass_at_1": [1.0, 1.0],
                           "missing_box_rate": [0.0, 1.0], "eos_rate": [0.0, 0.0], "stop_word_rate": [1.0, 0.0],
                           "length_limit_rate": [0.0, 1.0], "correct_output_tokens": [3],
                           "incorrect_output_tokens": [5]}

    asyncio.run(exercise())


@needs_rl
def test_sft_prompt_has_no_stop_words(tmp_path, monkeypatch):
    from megatron.rl import GenericGenerationArgs
    from megatron.rl.agent.api import GroupedRolloutRequest

    from megatron.rl.rl_utils import single_turn_termination_ok

    agent, tokenizer = make_agent(tmp_path, monkeypatch, prompt="sft")
    seen = {}

    def complete(**kw):
        seen.update(kw)
        return reply(kw["prompt"], "\\boxed{5}", [7, tokenizer.eod])

    interface, _ = native_interface(complete)
    request = GroupedRolloutRequest(num_groups=1, rollouts_per_group=8, inference_interface=interface,
                                    generation_args=GenericGenerationArgs(temperature=1, top_p=1, max_tokens=512))

    async def exercise():
        group = await agent.prepare_group_rollout(request)
        rollout = await group.build_rollout(await group.run_episode())
        assert rollout.reward == 1 and rollout.generation_cap is None          # ends in EOS: no cap needed
        capped, _ = make_agent(tmp_path, monkeypatch, prompt="sft", max_new_tokens=8)
        interface._openai_client.completions.create.side_effect = (
            lambda **kw: reply(kw["prompt"], "1 2 3 4 5 6 7 8", list(range(8)), finish="length"))
        group = await capped.prepare_group_rollout(request)
        rollout = await group.build_rollout(await group.run_episode())
        assert rollout.generation_cap == 8 and rollout.reward == 0              # cut at max_new_tokens
        assert single_turn_termination_ok(rollout, rollout.trajectory[0], 512, tokenizer.eod)

    asyncio.run(exercise())
    assert "stop" not in seen and "include_stop_str_in_output" not in seen["extra_body"]
    assert seen["max_tokens"] == 512 - len(seen["prompt"])
    assert bytes(seen["prompt"]).decode().startswith("Solve the following math problem.")
    from ladder.rl import gsm8k_agent

    with pytest.raises(ValueError, match="max_k"):
        gsm8k_agent.LadderGSM8KAgent(dataset_file=tmp_path / "pool.json", prompt="sft", max_k=4)
