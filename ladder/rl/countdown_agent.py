"""Single-turn Countdown RLVR using the ladder SFT prompt and verifier."""

import json
import os

from ladder.sft.countdown.make_countdown_sft import problem_template
from ladder.sft.eval.math_grader import countdown_gold, grade_countdown
from ladder.sft.prepare_sft_data import PROMPT_TEMPLATE, render_template
from megatron.rl.agent.reward_only_agent import RewardOnlyAgent
from megatron.rl.inference import InferenceResponse, LLMChatMessage


def _training_context():
    from megatron.training.global_vars import get_run_config, get_tokenizer, get_train_state

    return get_tokenizer(), get_train_state().consumed_train_samples, get_run_config().rl.grpo_group_size


class LadderCountdownAgent(RewardOnlyAgent):
    env_id: str = "ladder_countdown"

    def __init__(self, dataset_file=None, **kwargs):
        super().__init__(**kwargs)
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
        return InferenceResponse(
            response=LLMChatMessage(role="assistant", content=choice.text),
            raw_text=prompt + choice.text, token_ids=prompt_ids + generated,
            prompt_length=len(prompt_ids), logprobs=choice.generation_log_probs,
            finish_reason=choice.finish_reason, completion_id=reply.id,
        )
