"""Few-shot native rollouts with exact Countdown rewards and a per-answer trace."""

import json
import os
from pathlib import Path

from ladder.rl.gsm8k_agent import LadderGSM8KAgent
from ladder.rl.zero_countdown import MAX_NEW_TOKENS
from ladder.rl.zero_countdown.data import task_template
from ladder.rl.zero_countdown.metrics import solution
from ladder.sft.eval.math_grader import countdown_gold, grade_countdown
from ladder.sft.prepare_sft_data import render_template


class CDZeroAgent(LadderGSM8KAgent):
    """Reuse the two-example stop tokens, response cap and sampled/greedy evaluation."""

    env_id: str = "cd_zero"

    def __init__(self, **kwargs) -> None:
        super().__init__(prompt="fewshot", max_new_tokens=MAX_NEW_TOKENS, **kwargs)
        task = task_template()
        self._template = task["prompt_template"]
        self._problem = task["problem_template"]
        self._trace = None

    def _example(self, row):
        problem = render_template(self._problem, row)
        return render_template(self._template, {"problem": problem}), {
            "problem_id": str(row["id"]),
            "answer": countdown_gold(row["nums"], row["target"]),
            "row": row,
        }

    async def get_prompt(self, validation=False):
        pos = self._next
        prompt, golden = await super().get_prompt(validation)
        if not validation:
            golden["pos"] = pos
        return prompt, golden

    def _grade(self, response, golden):
        grade = grade_countdown(response, golden["answer"])
        grade["solution"] = solution(grade, golden["row"])
        return grade, float(grade["solution"] is not None)

    async def get_reward(self, response, golden, finish_reason):
        grade, reward = self._grade(response, golden)
        if "pos" in golden:
            if self._trace is None:
                job, rank = os.getenv("SLURM_JOB_ID"), os.getenv("RANK")
                name = f"trace-{job}-{rank}-{os.getpid()}.jsonl"
                self._trace = (Path(os.environ["RL_RUN_DIR"]) / name).open("a", buffering=1)
            record = [
                golden["pos"],
                golden["problem_id"],
                grade["solution"],
                grade["boxed"],
                finish_reason,
            ]
            self._trace.write(json.dumps(record) + "\n")
        return reward
