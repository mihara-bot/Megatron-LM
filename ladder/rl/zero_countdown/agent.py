"""Few-shot native rollouts with exact Countdown rewards and a per-answer trace."""

import json
import os
from pathlib import Path

from ladder.rl.gsm8k_agent import GSM8KEvaluationResponse, GSM8KResult, LadderGSM8KAgent
from ladder.rl.zero_countdown import DESIGNS, MAX_NEW_TOKENS, REVERSE_ARMS
from ladder.rl.zero_countdown.data import task_template
from ladder.rl.zero_countdown.metrics import partners, solution, solves_other, valid_other
from ladder.sft.eval.math_grader import countdown_gold, grade_countdown
from ladder.sft.prepare_sft_data import render_template
from megatron.rl.agent.api import EvaluationResponse


class PairedResult(GSM8KResult):
    swapped: bool
    greedy_swapped: bool
    valid: bool


@EvaluationResponse.register_subclass
class PairedEvaluationResponse(GSM8KEvaluationResponse):
    """Keep the strict validation scores and add target sensitivity for the same completions."""

    type_name: str = "PairedEvaluationResponse"
    results: list[PairedResult]

    def metrics(self):
        metrics = super().metrics()
        metrics["net1"] = [r.reward[0] - r.swapped for r in self.results]
        metrics["greedy_net1"] = [r.greedy_reward - r.greedy_swapped for r in self.results]
        metrics["valid1"] = [int(r.valid) for r in self.results]
        return metrics


class CDZeroAgent(LadderGSM8KAgent):
    """Reuse the two-example stop tokens, response cap and sampled/greedy evaluation."""

    env_id: str = "cd_zero"

    def __init__(self, **kwargs) -> None:
        super().__init__(prompt="fewshot", max_new_tokens=MAX_NEW_TOKENS, **kwargs)
        self._reverse = (
            REVERSE_ARMS[os.environ["CD_ARM"]] if os.getenv("CD_REVERSE") == "1" else None
        )
        task = task_template(three_numbers=bool(self._reverse and self._reverse.three_numbers))
        self._template = task["prompt_template"]
        self._problem = task["problem_template"]
        self._trace = None
        self._design = self._splits.get("design", "v1")
        if self._reverse and self._design != "contrastive":
            raise ValueError("Reverse experiments require contrastive training pairs")
        if self._design not in DESIGNS or os.getenv("CD_DESIGN", self._design) != self._design:
            raise ValueError("Countdown design does not match the dataset")
        if self._design != "v1":
            docs = self._splits["validation"]
            self._twins = {docs[i]["id"]: docs[j] for i, j in partners(docs).items()}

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
            if self._design != "v1":
                # Consecutive rows are a pair. Only the requested target enters the prompt.
                row = golden["row"]
                pool = self._splits["train"]
                other = pool[(pos % len(pool)) ^ 1]
                if row["nums"] != other["nums"] or row["target"] == other["target"]:
                    raise ValueError(f"Missing paired training target at position {pos}")
                golden["other"] = other
        return prompt, golden

    async def evaluation(self, prompt, golden, request):
        response = await super().evaluation(prompt, golden, request)
        if self._design == "v1":
            return response
        other = self._twins[golden["row"]["id"]]
        result = response.results[0]
        text = result.response[0].content
        swapped = solves_other(text, other)
        paired = PairedResult(
            **result.model_dump(),
            swapped=swapped,
            valid=bool(
                result.reward[0]
                or swapped
                or valid_other(grade_countdown(text, golden["answer"]), golden["row"], other)
            ),
            greedy_swapped=solves_other(result.greedy_response.content, other),
        )
        return PairedEvaluationResponse(results=[paired], env_id=self.env_id)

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
            if self._design != "v1":
                swapped = not reward and solves_other(response, golden["other"])
                if swapped and self._design == "contrastive":
                    reward = -1.0
                # Shape training only. Validation remains strict even for the validity arm.
                if self._reverse:
                    partial = not reward and valid_other(grade, golden["row"], golden["other"])
                    if partial:
                        reward = self._reverse.valid_reward
                record.extend([swapped, reward])
                if self._reverse:
                    record.append(partial)
            self._trace.write(json.dumps(record) + "\n")
        return reward
