"""Single-turn GSM8K RLVR with a strict boxed reward: zero-RL from a pretrained model and GRPO after SFT.

prompt "sft" is the ladder SFT prompt (an SFT model ends its answer with EOS); "fewshot" puts the two worked
examples of the task gsm8k_fewshot in ladder/sft/eval/math_passk.yaml before it, for a pretrained model, which
then ends an answer by starting the next "Problem:". The reward is 1 only for a boxed correct answer: the ladder
GSM8K grader alone also accepts the last number of an unboxed text, which a policy could learn to exploit.
"""

import json
import math
import os
from pathlib import Path

from ladder.sft.eval.math_grader import grade_gsm8k
from ladder.sft.prepare_sft_data import PROMPT_TEMPLATE, render_template
from megatron.rl import GenericGenerationArgs
from megatron.rl.agent.api import EvaluationResponse
from megatron.rl.agent.pass_at_evaluation_agent import (
    PassAtEvaluationResponse,
    PassAtEvaluationResult,
)
from megatron.rl.agent.reward_only_agent import RewardOnlyAgent
from megatron.rl.inference import InferenceResponse, LLMChatMessage
from megatron.rl.types import TokenRollout

EVAL_CONFIG = Path(__file__).resolve().parents[1] / "sft" / "eval" / "math_passk.yaml"
# Megatron matches stop words on token IDs, not text. Llama-3 splits ".\n\nProblem:\nA" into
# '.\n\n' 'Problem' ':\n' 'A', so "\nProblem:" (tokens '\n' 'Problem' ':') would never match after an answer.
# These three cover 'Problem' followed by ':', ':\n' or ':\n\n'; 'Problem' without a leading space starts a line
# (or follows punctuation), unlike ' Problem' inside a sentence.
FEWSHOT_STOP = ("Problem:", "Problem:\n", "Problem:\n\n")


def _training_context():
    from megatron.training.global_vars import get_run_config, get_tokenizer, get_train_state

    return get_tokenizer(), get_train_state().consumed_train_samples, get_run_config().rl.grpo_group_size


def prompt_template(style):
    if style == "sft":
        return PROMPT_TEMPLATE
    if style == "fewshot":
        import yaml

        with open(EVAL_CONFIG, encoding="utf-8") as f:
            return yaml.safe_load(f)["tasks"]["gsm8k_fewshot"]["prompt_template"]
    raise ValueError(f"prompt must be sft or fewshot, got {style!r}")


def strict_reward(grade):
    return float(grade["correct"] and grade["boxed"])


class GSM8KResult(PassAtEvaluationResult):
    generated_tokens: int
    finish: str              # eos | stop_word | length
    missing_box: bool
    lenient_correct: bool    # correct by the grader's last-number fallback too


@EvaluationResponse.register_subclass
class GSM8KEvaluationResponse(PassAtEvaluationResponse):
    type_name: str = "GSM8KEvaluationResponse"
    results: list[GSM8KResult]

    def metrics(self):
        metrics = super().metrics()
        metrics["lenient_pass_at_1"] = [float(r.lenient_correct) for r in self.results]
        metrics["missing_box_rate"] = [float(r.missing_box) for r in self.results]
        for finish in ("eos", "stop_word", "length"):
            name = "length_limit_rate" if finish == "length" else f"{finish}_rate"
            metrics[name] = [float(r.finish == finish) for r in self.results]
        for correct, label in ((True, "correct"), (False, "incorrect")):
            lengths = [r.generated_tokens for r in self.results if bool(r.reward[0]) == correct]
            if lengths:
                metrics[f"{label}_output_tokens"] = lengths
        return metrics


class LadderGSM8KAgent(RewardOnlyAgent):
    env_id: str = "ladder_gsm8k"

    def __init__(self, dataset_file=None, prompt="sft", stop=None, max_new_tokens=None, **kwargs):
        super().__init__(**kwargs)
        if self.max_k != 1:
            raise ValueError("Online GSM8K validation samples one answer per prompt (max_k: 1)")
        with open(dataset_file or os.environ["RL_DATA"], encoding="utf-8") as f:
            self._splits = json.load(f)
        self._template = prompt_template(prompt)
        self._stop = list(FEWSHOT_STOP if stop is None and prompt == "fewshot" else stop or ())
        self._max_new_tokens = max_new_tokens
        # One group per training question, as in the Countdown agent. Dynamic sampling
        # (--grpo-filter-groups-with-same-reward) draws a new question for every dropped group, but only kept
        # groups count as consumed samples: a resumed run restarts earlier in the order and repeats some questions.
        self._tokenizer, consumed_samples, group_size = _training_context()
        self._next = consumed_samples // group_size

    def _example(self, row):
        return render_template(self._template, {"problem": row["question"]}), {
            "problem_id": str(row["id"]),
            "answer": str(row["answer"]),
        }

    async def get_prompt(self, validation=False):
        pool = self._splits["validation" if validation else "train"]
        row = pool[self._next % len(pool)]
        self._next += 1
        return self._example(row)

    async def evaluation_prompts(self, num_prompts, validation=False):
        pool = self._splits["validation" if validation else "train"]
        return [self._example(row) for row in pool[:num_prompts]]

    def _grade(self, response, golden):
        """Use the same task-specific reward in rollouts and online validation."""
        grade = grade_gsm8k(response, golden["answer"])
        return grade, strict_reward(grade)

    async def get_reward(self, response, golden, finish_reason):
        return self._grade(response, golden)[1]

    def _finish(self, reply):
        if reply.finish_reason == "length":
            return "length"
        return "eos" if reply.token_ids[-1] == self._tokenizer.eod else "stop_word"

    async def _rollout_from_episode(self, request, episode, golden):
        rollout = await super()._rollout_from_episode(request, episode, golden)
        reply = episode.responses[-1]
        if isinstance(rollout, TokenRollout) and reply.token_ids[-1] != self._tokenizer.eod:
            # Megatron accepts a single-turn answer shorter than the context without a final EOS only when it
            # stops exactly at the rollout's generation cap (rl_utils.single_turn_termination_ok). Here that is an
            # answer cut at max_new_tokens or ended by a stop word (get_rollout_response rejects anything else).
            rollout = rollout.model_copy(update={"generation_cap": len(reply.token_ids) - reply.prompt_length})
        return rollout

    async def evaluation(self, prompt, golden, request):
        # Keep the native token count and how the answer ended before the generic pass@k result reduces the
        # completion to its text. One sampled answer and one greedy answer per validation prompt.
        inference_request = request.inference_interface.prepare_request(prompt, request.generation_args)
        sampled = await self.get_rollout_response(request, inference_request)
        grade, reward = self._grade(sampled.response.content, golden)
        greedy_args = request.generation_args.add(GenericGenerationArgs(top_k=1, top_p=0.0, temperature=0.0))
        greedy_request = request.model_copy(update={"generation_args": greedy_args})
        greedy = (await self._evaluation(prompt, golden, greedy_request)).results[0]
        result = GSM8KResult(
            prompt=greedy.prompt, problem_id=golden["problem_id"], response=[sampled.response],
            reward=[reward], pass_at={1: reward}, greedy_response=greedy.response, greedy_reward=greedy.reward,
            generated_tokens=len(sampled.token_ids) - sampled.prompt_length, finish=self._finish(sampled),
            missing_box=not grade["boxed"], lenient_correct=grade["correct"],
        )
        return GSM8KEvaluationResponse(results=[result], env_id=self.env_id)

    async def get_rollout_response(self, request, inference_request):
        # Send the rendered prompt's exact IDs (no BOS, no chat template) to the native completions endpoint.
        prompt = inference_request.prompt[0].content
        prompt_ids = self._tokenizer.tokenize(prompt)
        args = inference_request.generation_args
        remaining = min(args.max_tokens - len(prompt_ids), self._max_new_tokens or math.inf)
        if remaining < 1:
            raise ValueError(f"GSM8K prompt uses {len(prompt_ids)} of {args.max_tokens} tokens")
        extra = {"top_k": max(0, args.top_k or 0), "skip_prompt_log_probs": True}
        stop = {}
        if self._stop:
            # Keep the stop word's tokens in the answer: the policy is trained on ending its answer the way
            # it is trained on EOS, and the reply's tokens stay exactly what was sampled.
            stop = {"stop": self._stop}
            extra["include_stop_str_in_output"] = True
        reply = await request.inference_interface.openai_client().completions.create(
            model="", prompt=prompt_ids, max_tokens=int(remaining), temperature=args.temperature,
            top_p=args.top_p, logprobs=0, extra_body=extra, **stop,
        )
        choice = reply.choices[0]
        generated = choice.generation_token_ids
        if choice.prompt_token_ids != prompt_ids or len(generated) != len(choice.generation_log_probs):
            raise ValueError("GSM8K rollout returned misaligned prompt IDs or token logprobs")
        if choice.finish_reason == "stop" and not (generated and (
                generated[-1] == self._tokenizer.eod or any(choice.text.endswith(s) for s in self._stop))):
            raise ValueError("GSM8K completion stopped without EOS or a stop word")
        return InferenceResponse(
            response=LLMChatMessage(role="assistant", content=choice.text),
            raw_text=prompt + choice.text, token_ids=prompt_ids + generated,
            prompt_length=len(prompt_ids), logprobs=choice.generation_log_probs,
            finish_reason=choice.finish_reason, completion_id=reply.id,
        )
