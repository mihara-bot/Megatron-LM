"""CPU coverage for the Countdown RLVR data and its native rollout contract."""

import asyncio
import json
import os
import shlex
import subprocess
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
    env.pop("RL_STEPS", None)
    env.pop("RL_SEQ_LEN", None)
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

    tokenizer = SimpleNamespace(tokenize=encode)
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

    asyncio.run(exercise())
