"""CPU coverage for the Countdown RLVR data and its native rollout contract."""

import asyncio
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from ladder.rl.prepare_countdown import build_splits, parquet_rows


@pytest.mark.parametrize(
    "preset,gpus,prompts,steps,margin",
    [("smoke", 1, 2, 5, "0"), ("baseline", 4, 16, 100, "1.2"), ("baseline", 4, 16, 100, "-1.2")],
)
def test_launch_config(preset, gpus, prompts, steps, margin):
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "DRY_RUN": "1", "RL_MARGIN": margin}
    for key in ("RL_STEPS", "RL_SEQ_LEN", "HEAD", "MARGIN_D", "MARGIN_REVERSE"):
        env.pop(key, None)
    argv = shlex.split(subprocess.check_output(
        ["bash", "ladder/rl/run_countdown.sh", preset], cwd=repo, env=env, text=True,
    ))
    expected = {
        "--nproc-per-node": gpus, "--grpo-prompts-per-step": prompts, "--grpo-group-size": 8,
        "--global-batch-size": prompts * 8, "--micro-batch-size": 1, "--train-iters": steps,
        "--seq-length": 512, "--inference-max-seq-length": 512, "--max-position-embeddings": 4096,
        "--grpo-logit-margin": margin,
    }
    for flag, value in expected.items():
        assert argv.count(flag) == 1 and argv[argv.index(flag) + 1] == str(value)
    assert argv[argv.index("--load") + 1] == argv[argv.index("--save") + 1]
    assert f"/{preset}_m{margin}_" in argv[argv.index("--save") + 1]
    assert "--lm-head-feature-norm" not in argv


def test_launch_config_feature_norm_head(tmp_path):
    """An SFN SFT checkpoint (Llama3 R2 matrix) is loaded with its head flags; the SFT margin is not reused."""
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "DRY_RUN": "1", "CONFIG": "llama3_r2", "HEAD": "sfn", "MARGIN_D": "0",
           "MARGIN_REVERSE": "0", "HEAD_SCALE": "60", "SFN_WEIGHT": "1e-3", "RL_PRESET": "baseline_dp4",
           "RL_PROMPTS": "16", "GPUS_PER_NODE": "4", "RL_STEPS": "16088", "RL_MARGIN": "-3",
           "SFT_RUN": "llama3_r2_sft", "TOKENIZER": str(tmp_path), "OUT_ROOT": str(tmp_path)}
    env.pop("RL_SEQ_LEN", None)
    argv = shlex.split(subprocess.check_output(
        ["bash", "ladder/rl/train_countdown.sh"], cwd=repo, env=env, text=True,
    ))
    expected = {"--lm-head-feature-norm": "sfn", "--token-margin": "0", "--lm-head-feature-norm-scale": "60",
                "--soft-feature-norm-weight": "1e-3", "--grpo-logit-margin": "-3"}
    for flag, value in expected.items():
        assert argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value
    assert "--token-margin-reverse" not in argv
    assert "/baseline_dp4_m-3_lr1e-6_s512_seed1234/" in argv[argv.index("--save") + 1]


def test_launch_ports_avoid_ephemeral_range(tmp_path):
    """Job 9054's restart failed on HTTP port 42054, which the kernel can hand to any process (ephemeral range)."""
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "DRY_RUN": "1", "RL_PRESET": "baseline", "RL_PROMPTS": "16", "GPUS_PER_NODE": "4",
           "RL_STEPS": "10", "TOKENIZER": str(tmp_path), "OUT_ROOT": str(tmp_path), "MASTER_PORT": "29500"}

    def ports(job_id):
        argv = shlex.split(subprocess.check_output(["bash", "ladder/rl/train_countdown.sh"], cwd=repo,
                                                   env={**env, "SLURM_JOB_ID": str(job_id)}, text=True))
        assert argv[0] == "env" and argv[1].startswith("MEGATRON_RL_INFERENCE_SERVER_PORT=")
        return (int(argv[argv.index("--master-port") + 1]), int(argv[1].split("=")[1]),
                int(argv[argv.index("--inference-coordinator-port") + 1]))

    assert ports(9054) == (10054, 13054, 16054)   # the inherited MASTER_PORT is not used
    assert ports(11999) == (12999, 15999, 18999)  # largest offset: still below 20000 and 32768
    used = [p for job_id in range(9050, 9055) for p in ports(job_id)]
    assert len(set(used)) == len(used)           # jobs sharing a node get distinct ports


def test_qwen_replication_graph_and_eval_commands(tmp_path):
    from ladder.rl.run_qwen3_r2 import REPO, environment, jobs

    graph = {name: (parents, overrides, command) for name, parents, overrides, command in jobs()}
    assert len(graph) == 10
    for label, margin in (("zero", "0"), ("plus3", "3"), ("minus3", "-3")):
        parents, overrides, command = graph[label]
        assert parents == ["step0", "probe"]
        assert overrides == {"RL_MARGIN": margin, "GPUS_PER_NODE": "4"}
        assert "--qos=polaris_std_zhuangxinlin" in command
        assert graph["eval-" + label][0] == [label]

    env = dict(environment(), OUT_ROOT=str(tmp_path), SFT_DATA_DIR=str(tmp_path),
               DRY_RUN="1", VLLM_PYTHON="/bin/echo")
    (tmp_path / "stats.json").write_text(json.dumps({"rows_out": 3 * 312}))
    sft = tmp_path / "sft" / ("qwen3_r2_muon_lr4e-3_tpp50_sft_" + env["SFT_TAG"])
    (sft / "ckpt").mkdir(parents=True)
    (sft / "ckpt/latest_checkpointed_iteration.txt").write_text("3")
    # The worker activates the cluster venv. An empty activation file suffices for
    # command-only tests, including under system Python or Conda.
    activate = tmp_path / "venv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.touch()
    env["VENV"] = str(activate.parents[1])
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    for job, action in (("step0", "step0"), ("eval-minus3", "final")):
        output = subprocess.check_output(["bash", "ladder/rl/qwen3_r2_stage.sh", action],
                                         cwd=REPO, env={**env, **graph[job][1]}, text=True)
        export, evaluate = map(shlex.split, output.splitlines()[-2:])
        assert export[export.index("--ckpt-step") + 1] == ("3" if action == "step0" else "16088")
        ckpt = Path(export[export.index("--load") + 1])
        if action == "step0":
            assert ckpt == sft / "ckpt"
            assert evaluate[-4:] == ["--num-samples", "8", "--max-problems", "256"]
            assert "countdown_rl_validation" in evaluate
        else:
            assert "epoch_m-3_lr1e-6_s512_seed1234" in ckpt.parts
            assert evaluate[-5:] == ["--tasks", "countdown_sft", "countdown_multi", "--num-samples", "32"]
        assert evaluate[evaluate.index("--max-total-tokens") + 1] == "512"


def test_split_exclusions_and_source_range(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [{"nums": [2, 3, 5], "target": t} for t in [10, 11, 12, 13, 14, 15]]
    rows.insert(4, {"nums": [5, 2, 3], "target": 13})
    for name, part in [("a", rows[:3]), ("b", rows[3:])]:
        pq.write_table(pa.Table.from_pylist(part), tmp_path / f"{name}.parquet")
    excluded = tmp_path / "sft.jsonl"
    excluded.write_text(json.dumps({"nums": [3, 2, 5], "target": 10}) + "\n")

    def prepare():
        return build_splits(parquet_rows(tmp_path), [excluded], 2, seed=9, train_end=6)

    split = prepare()
    assert split == prepare()
    ids = [r["id"] for part in split.values() for r in part]
    assert sorted(ids) == [1, 2, 3, 5]
    assert len(split["validation"]) == 2
    with pytest.raises(ValueError, match="source rows"):
        build_splits(iter(rows), [], 1, seed=9, train_end=8)


def test_ladder_agent_rollout_and_resume(tmp_path, monkeypatch):
    from ladder.rl import countdown_agent
    from ladder.sft.countdown.make_countdown_sft import problem_template
    from ladder.sft.prepare_sft_data import PROMPT_TEMPLATE, render_template
    from megatron.rl import GenericGenerationArgs
    from megatron.rl.agent.api import EvaluationRequest, GroupedRolloutRequest
    from megatron.rl.agent.weighted_multi_task import WeightedMultiTask
    from megatron.rl.inference.chat_interface import MegatronChatInterface

    rows = [{"id": i, "nums": [2, 3, 5], "target": 10 + i} for i in range(3)]
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"train": rows, "validation": rows[:1]}))
    consumed_samples = 0
    # An injective tokenization lets the fake endpoint verify the complete prompt,
    # including its final newline and the absence of extra BOS or chat tokens.
    def encode(s):
        return list(s.encode())

    tokenizer = SimpleNamespace(tokenize=encode, eod=9)
    monkeypatch.setattr(countdown_agent, "_training_context", lambda: (tokenizer, consumed_samples, 8))
    expected_prompt = render_template(PROMPT_TEMPLATE, {"problem": render_template(problem_template(), rows[0])})
    ids = encode(expected_prompt)

    def complete(**kw):
        assert kw["prompt"] == ids
        assert kw["max_tokens"] + len(ids) == 512
        choice = SimpleNamespace(text=r"\boxed{2+3+5}", prompt_token_ids=ids,
                                 generation_token_ids=[8, 9], generation_log_probs=[-.3, -.1],
                                 finish_reason="stop")
        return SimpleNamespace(id="native-request-id", choices=[choice])

    interface = MegatronChatInterface(base_url="http://unused")
    create = AsyncMock(side_effect=complete)
    interface._openai_client = SimpleNamespace(completions=SimpleNamespace(create=create))
    request = GroupedRolloutRequest(
        num_groups=2, rollouts_per_group=8, inference_interface=interface,
        generation_args=GenericGenerationArgs(temperature=1, top_p=1, max_tokens=512),
    )
    config_path = Path(countdown_agent.__file__).with_name("countdown.yaml")
    config = yaml.safe_load(config_path.read_text())
    monkeypatch.setenv("RL_DATA", str(path))
    agent = WeightedMultiTask.from_config(config).agents[0]

    async def exercise():
        nonlocal consumed_samples
        group = await agent.prepare_group_rollout(request)
        rollout = await group.build_rollout(await group.run_episode())
        assert rollout.problem_id == "0" and rollout.reward == 1
        assert rollout.trajectory == [ids + [8, 9]]
        assert rollout.generation_mask == [[False] * len(ids) + [True, True]]
        assert rollout.logprobs == [[-.3, -.1]] and rollout.completion_ids == ["native-request-id"]
        _, gold = (await agent.evaluation_prompts(1, validation=True))[0]
        assert await agent.get_reward(r"\boxed{2+3+3}", gold, "stop") == 0
        assert await agent.get_reward(r"2+3+5=10. \boxed{10}", gold, "stop") == 1
        evaluation = await agent.run_evaluation(EvaluationRequest(
            inference_interface=interface, num_prompts=1, generation_args=request.generation_args,
        ))
        assert evaluation.metrics() == {"pass_at_1": [1.0], "greedy_reward": [1.0]}
        assert create.await_args.kwargs["temperature"] == 0.0
        assert create.await_args.kwargs["extra_body"]["top_k"] == 1
        consumed_samples = 8
        resumed = WeightedMultiTask.from_config(config).agents[0]
        assert await resumed.get_prompt() == await agent.get_prompt()
        broken = complete(prompt=ids, max_tokens=512 - len(ids))
        broken.choices[0].generation_log_probs.pop()
        create.side_effect = None
        create.return_value = broken
        with pytest.raises(ValueError, match="misaligned"):
            await group.run_episode()
        diagnostics = yaml.safe_load(config_path.with_name("countdown_diagnostics.yaml").read_text())
        diagnostic_agent = WeightedMultiTask.from_config(diagnostics).agents[0]
        inference_request = interface.prepare_request(expected_prompt, request.generation_args)
        create.return_value = complete(prompt=ids, max_tokens=512 - len(ids))
        reply = await diagnostic_agent.get_rollout_response(request, inference_request)
        assert reply.token_ids[-1] == tokenizer.eod
        create.return_value.choices[0].generation_token_ids[-1] = 10
        with pytest.raises(ValueError, match="EOS"):
            await diagnostic_agent.get_rollout_response(request, inference_request)
        create.return_value.choices[0].finish_reason = "length"
        reply = await diagnostic_agent.get_rollout_response(request, inference_request)
        assert reply.finish_reason == "length"

    asyncio.run(exercise())


def test_online_lengths_use_sampled_response_tokens(tmp_path, monkeypatch):
    from ladder.rl import countdown_agent
    from megatron.rl import GenericGenerationArgs
    from megatron.rl.agent.api import EvaluationRequest
    from megatron.rl.inference import InferenceResponse, LLMChatMessage
    from megatron.rl.inference.chat_interface import MegatronChatInterface

    path = tmp_path / "pool.json"
    rows = [{"id": n, "nums": [2, 3, 5], "target": n} for n in (10, 11)]
    path.write_text(json.dumps({"train": rows, "validation": rows}))
    monkeypatch.setattr(countdown_agent, "_training_context", lambda: (None, 0, 8))
    agent = countdown_agent.LadderCountdownAgent(dataset_file=path, report_lengths=True, max_k=1)

    async def respond(self, request, inference):
        sampled = request.generation_args.temperature == 1
        correct = sampled and "equals 10." in inference.prompt[0].content
        length = (3 if correct else 9) if sampled else 1
        return InferenceResponse(
            response=LLMChatMessage(role="assistant", content=r"\boxed{2+3+5}" if correct else "?"),
            token_ids=[0] * (12 + length), prompt_length=12,
            finish_reason="length" if sampled and not correct else "stop",
        )

    monkeypatch.setattr(countdown_agent.LadderCountdownAgent, "get_rollout_response", respond)
    request = EvaluationRequest(inference_interface=MegatronChatInterface(base_url="http://unused"),
                                num_prompts=2, generation_args=GenericGenerationArgs(temperature=1))
    metrics = asyncio.run(agent.run_evaluation(request)).metrics()
    assert metrics == {"pass_at_1": [1, 0], "greedy_reward": [0, 0],
                       "correct_output_tokens": [3], "incorrect_output_tokens": [9],
                       "missing_box_rate": [0, 1], "length_limit_rate": [0, 1]}


def test_offline_countdown_fixed_prompts_caps_and_solution_classes(tmp_path, monkeypatch):
    from ladder.sft.eval import eval_vllm

    pool = {"train": [{"nums": [99], "target": 99}],
            "validation": [{"nums": [2, 3, 5], "target": 10}, {"nums": [2, 3, 5], "target": 11}]}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    task = {"path": "{data_root}/pool.json", "split": "validation", "expected_size": 2,
            "grader": "countdown", "gold_fields": ["nums", "target"], "problem_template": "Target {target}"}
    config = tmp_path / "tasks.yaml"
    config.write_text(yaml.safe_dump({"tasks": {"countdown_validation": task}}))

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, _):
            return cls()

        def __call__(self, prompt, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": [1] * (10 if "Target 10" in prompt else 15)}

    class Engine:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, params, use_tqdm):
            assert [x["prompt_token_ids"] for x in prompts] == [[1] * 10, [1] * 15]
            assert [(p.n, p.max_tokens, p.top_p, p.temperature) for p in params] == [(2, 22, 1, 1), (2, 17, 1, 1)]
            def completion(text, length, stop):
                return SimpleNamespace(text=text, token_ids=[7] * length, finish_reason=stop)
            return [SimpleNamespace(outputs=[completion(r"\boxed{2+3+5}", 8, "stop"),
                                             completion(r"\boxed{5+(3+2)}", 10, "stop")]),
                    SimpleNamespace(outputs=[completion("?", 17, "length"), completion("?", 5, "stop")])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer))
    out = tmp_path / "eval"
    eval_vllm.main(["--model", str(tmp_path), "--data-root", str(tmp_path), "--config", str(config),
                    "--output-dir", str(out), "--num-samples", "2", "--temperature", "1", "--top-p", "1",
                    "--max-total-tokens", "32", "--no-greedy", "--countdown-diagnostics"])
    metrics = json.loads((out / "summary.json").read_text())["metrics"]
    expected = {"pass@2": .5, "distinct_correct_solutions@2": .5, "length_limit_rate": .25,
                "missing_box_rate": .5, "correct_output_tokens": 9, "incorrect_output_tokens": 11}
    for key, value in expected.items():
        assert metrics[f"countdown_validation/{key}"] == value


def test_checkpoint_gate_detects_truncated_native_shard(tmp_path):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.utils.tensorboard import SummaryWriter

    from ladder.rl.check_countdown_run import check

    ckpt = tmp_path / "ckpt"
    saved = ckpt / "iter_0000012"
    saved.mkdir(parents=True)
    dcp.save({"weight": torch.ones(5)}, checkpoint_id=saved, no_dist=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("12")
    torch.save({"consumed_train_samples": 12 * 128}, saved / "train_state.pt")
    with SummaryWriter(str(tmp_path / "tb")) as writer:
        writer.add_scalar("grad-norm", .1, 12)
        for tag in ("pass_at_1", "length_limit_rate", "missing_box_rate"):
            writer.add_scalar("ladder_countdown_eval_mean_" + tag, .5, 12)
    check(tmp_path, 12, 12)
    next(saved.glob("*.distcp")).write_bytes(b"")
    with pytest.raises(ValueError, match="Truncated checkpoint"):
        check(tmp_path, 12, 12)
