"""Single-turn Countdown RLVR using the ladder SFT prompt and verifier."""

import json
import os

from ladder.sft.countdown.make_countdown_sft import problem_template
from ladder.sft.eval.math_grader import countdown_gold, grade_countdown
from ladder.sft.prepare_sft_data import PROMPT_TEMPLATE, render_template
from megatron.rl import GenericGenerationArgs
from megatron.rl.agent.api import EvaluationResponse
from megatron.rl.agent.pass_at_evaluation_agent import (
    PassAtEvaluationResponse,
    PassAtEvaluationResult,
)
from megatron.rl.agent.reward_only_agent import RewardOnlyAgent
from megatron.rl.inference import InferenceResponse, LLMChatMessage


def _training_context():
    from megatron.training.global_vars import get_run_config, get_tokenizer, get_train_state

    return get_tokenizer(), get_train_state().consumed_train_samples, get_run_config().rl.grpo_group_size


class CountdownResult(PassAtEvaluationResult):
    generated_tokens: int
    hit_length_limit: bool
    missing_box: bool


@EvaluationResponse.register_subclass
class CountdownEvaluationResponse(PassAtEvaluationResponse):
    type_name: str = "CountdownEvaluationResponse"
    results: list[CountdownResult]

    def metrics(self):
        metrics = super().metrics()
        metrics["length_limit_rate"] = [float(r.hit_length_limit) for r in self.results]
        metrics["missing_box_rate"] = [float(r.missing_box) for r in self.results]
        for correct, label in ((True, "correct"), (False, "incorrect")):
            lengths = [r.generated_tokens for r in self.results if bool(r.reward[0]) == correct]
            if lengths:
                metrics[f"{label}_output_tokens"] = lengths
        return metrics


class LadderCountdownAgent(RewardOnlyAgent):
    env_id: str = "ladder_countdown"
    report_lengths: bool = False

    def __init__(self, dataset_file=None, **kwargs):
        super().__init__(**kwargs)
        if self.report_lengths and self.max_k != 1:
            raise ValueError("Online Countdown length reporting expects one sampled answer per prompt")
        with open(dataset_file or os.environ["RL_DATA"], encoding="utf-8") as f:
            self._splits = json.load(f)
        self._template = problem_template()
        # One group per training question in the single-environment ladder recipe.
        # Start at the next group after a restored optimizer checkpoint.
        self._tokenizer, consumed_samples, group_size = _training_context()
        self._next = consumed_samples // group_size

    def _example(self, row):
        problem = render_template(self._template, row)
        return render_template(PROMPT_TEMPLATE, {"problem": problem}), {
            "problem_id": str(row["id"]),
            "answer": countdown_gold(row["nums"], row["target"]),
        }

    async def get_prompt(self, validation=False):
        pool = self._splits["validation" if validation else "train"]
        row = pool[self._next % len(pool)]
        self._next += 1
        return self._example(row)

    async def evaluation_prompts(self, num_prompts, validation=False):
        pool = self._splits["validation" if validation else "train"]
        return [self._example(row) for row in pool[:num_prompts]]

    async def get_reward(self, response, golden, finish_reason):
        return float(grade_countdown(response, golden["answer"])["correct"])

    async def evaluation(self, prompt, golden, request):
        if not self.report_lengths:
            return await super().evaluation(prompt, golden, request)
        # Keep the actual native token count and termination reason before the generic
        # pass@k result reduces the completion to its text. Only the sampled reply enters these metrics.
        inference_request = request.inference_interface.prepare_request(prompt, request.generation_args)
        sampled = await self.get_rollout_response(request, inference_request)
        grade = grade_countdown(sampled.response.content, golden["answer"])
        reward = float(grade["correct"])
        greedy_args = request.generation_args.add(GenericGenerationArgs(top_k=1, top_p=0.0, temperature=0.0))
        greedy_request = request.model_copy(update={"generation_args": greedy_args})
        greedy = (await self._evaluation(prompt, golden, greedy_request)).results[0]
        result = CountdownResult(
            prompt=greedy.prompt, problem_id=golden["problem_id"], response=[sampled.response],
            reward=[reward], pass_at={1: reward}, greedy_response=greedy.response, greedy_reward=greedy.reward,
            generated_tokens=len(sampled.token_ids) - sampled.prompt_length,
            hit_length_limit=sampled.finish_reason == "length", missing_box=not grade["boxed"],
        )
        return CountdownEvaluationResponse(results=[result], env_id=self.env_id)

    async def get_rollout_response(self, request, inference_request):
        # The SFT prompt is already fully rendered. Send its exact IDs to the native
        # completions endpoint so no chat template can change the model's input.
        prompt = inference_request.prompt[0].content
        prompt_ids = self._tokenizer.tokenize(prompt)
        args = inference_request.generation_args
        remaining = args.max_tokens - len(prompt_ids)
        if remaining < 1:
            raise ValueError(f"Countdown prompt uses {len(prompt_ids)} of {args.max_tokens} tokens")
        reply = await request.inference_interface.openai_client().completions.create(
            model="", prompt=prompt_ids, max_tokens=remaining, temperature=args.temperature,
            top_p=args.top_p, logprobs=0,
            extra_body={"top_k": max(0, args.top_k or 0), "skip_prompt_log_probs": True},
        )
        choice = reply.choices[0]
        generated = choice.generation_token_ids
        if choice.prompt_token_ids != prompt_ids or len(generated) != len(choice.generation_log_probs):
            raise ValueError("Countdown rollout returned misaligned prompt IDs or token logprobs")
        if self.report_lengths and choice.finish_reason == "stop":
            # Countdown uses the completions endpoint with no stop strings. Check the
            # emitted IDs before padding/packing can obscure an EOS mismatch.
            if not generated or generated[-1] != self._tokenizer.eod:
                raise ValueError("Countdown completion stopped without the tokenizer's EOS")
        return InferenceResponse(
            response=LLMChatMessage(role="assistant", content=choice.text),
            raw_text=prompt + choice.text, token_ids=prompt_ids + generated,
            prompt_length=len(prompt_ids), logprobs=choice.generation_log_probs,
            finish_reason=choice.finish_reason, completion_id=reply.id,
        )
