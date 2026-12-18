"""Ladder lm-eval tasks for small models: cloze multiple choice and gold-answer bits per byte (ladder/EVAL.md).

lm_eval.sh passes --include_path ladder/eval/tasks, so the YAML files next to this one are ordinary lm-eval tasks;
their !function entries name the functions below. Standard library only (the tests import this file without lm-eval).

At 0.4-1B parameters and TPP 20-100, letter-answer multiple choice (lm-eval's mmlu, commonsense_qa: the model picks
" A" .. " E") and generated answers (GSM8K, MATH, HumanEval, MBPP) sit at chance or at 0. The tasks here measure the
same benchmarks in forms that move with training at that scale:

  ladder_csqa_cloze, ladder_mmlu_cloze   multiple choice scored on the answer text, not its letter (OLMES "rc")
  ladder_{gsm8k,math500,humaneval,mbpp}_bpb   bits per byte of the reference solution given the problem

Every task is 0-shot. Every request has a context without trailing whitespace and a continuation that carries the
separator: lm-eval moves trailing whitespace of the context into the continuation anyway, so this way the bytes
counted below are exactly the bytes the model scores. The YAMLs set target_delimiter to "" so that lm-eval versions
that add a delimiter to loglikelihood targets and those that do not build the same requests.

Metrics (lower is better except acc / acc_norm):
  bits_per_byte  sum over documents of the gold continuation's NLL / ln 2 / its UTF-8 bytes (lm-eval's bits_per_byte
                 aggregation of (loglikelihood, bytes) pairs); no standard error
  bpb_mean       the same per document, then averaged: it has a standard error, for noise estimates
  choice_nll     (multiple choice) mean of -log(the gold choice's share), each choice weighing exp(log-likelihood per
                 UTF-8 byte), as data_mixing/bench_bpb.py; log(number of choices) = chance
  acc, acc_norm  as lm-eval's multiple_choice: argmax of the log-likelihood, and of it per character of the answer
"""

import math
import re
from typing import Callable, Dict, List, Sequence, Tuple

LN2 = math.log(2)


def split_ws(context: str, continuation: str) -> Tuple[str, str]:
    """(context without trailing whitespace, that whitespace + continuation): the pair lm-eval actually scores."""
    stripped = context.rstrip()
    return stripped, context[len(stripped):] + continuation


def first_max(xs: Sequence[float]) -> int:
    """Index of the largest value, the first on a tie (numpy argmax, as lm-eval)."""
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


def gold_bpb(ll: float, continuation: str) -> Dict[str, object]:
    nbytes = len(continuation.encode("utf-8"))
    return {"bits_per_byte": (ll, nbytes), "bpb_mean": -ll / nbytes / LN2}


def mc_metrics(lls: Sequence[float], choices: Sequence[str], gold: int) -> Dict[str, object]:
    """acc, acc_norm, choice_nll, bits_per_byte, bpb_mean of one document from its choices' log-likelihoods. The
    choices carry their leading space (the delimiter); acc_norm divides by the characters without it, as lm-eval's
    standard cloze tasks, whose choices do not include the delimiter."""
    nbytes = [len(c.encode("utf-8")) for c in choices]
    nchars = [max(len(c.lstrip(" ")), 1) for c in choices]
    per_byte = [x / b for x, b in zip(lls, nbytes)]
    m = max(per_byte)
    lse = m + math.log(sum(math.exp(x - m) for x in per_byte))
    return {
        "acc": float(first_max(lls) == gold),
        "acc_norm": float(first_max([x / n for x, n in zip(lls, nchars)]) == gold),
        "choice_nll": lse - per_byte[gold],
        **gold_bpb(lls[gold], choices[gold]),
    }


def make_mc(choices_fn: Callable[[dict], List[str]], gold_fn: Callable[[dict], int]):
    def process(doc, results):
        lls = [r[0] for r in results]   # one (loglikelihood, is_greedy) per choice
        return mc_metrics(lls, choices_fn(doc), gold_fn(doc))
    return process


def make_ll(target_fn: Callable[[dict], str]):
    def process(doc, results):
        ll = results[0][0]                # [(loglikelihood, is_greedy)]
        return gold_bpb(ll, target_fn(doc))
    return process


# ---- CommonsenseQA, cloze (tau/commonsense_qa, validation: 1221) -------------------------------------
def csqa_text(doc) -> str:
    return f"Question: {doc['question'].strip()}\nAnswer:"


def csqa_choices(doc) -> List[str]:
    return [" " + t.strip() for t in doc["choices"]["text"]]


def csqa_gold(doc) -> int:
    return list(doc["choices"]["label"]).index(doc["answerKey"].strip())


process_csqa = make_mc(csqa_choices, csqa_gold)


# ---- MMLU, cloze, all subjects as one task (cais/mmlu "all", test: 14042) ------------------------------
# The prompt of lm-eval's mmlu_continuation (description + question); one task, so one mean over every question.
def mmlu_text(doc) -> str:
    subject = doc["subject"].replace("_", " ")
    return (f"The following are questions (with answers) about {subject}.\n\n"
            f"Question: {doc['question'].strip()}\nAnswer:")


def mmlu_choices(doc) -> List[str]:
    return [" " + str(c).strip() for c in doc["choices"]]


def mmlu_gold(doc) -> int:
    return int(doc["answer"])


process_mmlu = make_mc(mmlu_choices, mmlu_gold)


# ---- GSM8K reference solutions (openai/gsm8k "main", test: 1319) ------------------------------------
CALC = re.compile(r"<<[^<>]*>>")   # calculator annotations: "48/2 = <<48/2=24>>24" -> "48/2 = 24"


def gsm8k_text(doc) -> str:
    return f"Question: {doc['question'].strip()}\nAnswer:"


def gsm8k_target(doc) -> str:
    return " " + CALC.sub("", doc["answer"]).strip()


process_gsm8k = make_ll(gsm8k_target)


# ---- MATH-500 reference solutions (HuggingFaceH4/MATH-500, test: 500) ------------------------------
def math_text(doc) -> str:
    return f"Problem: {doc['problem'].strip()}\nSolution:"


def math_target(doc) -> str:
    return " " + doc["solution"].strip()


process_math = make_ll(math_target)


# ---- HumanEval canonical solutions (openai/openai_humaneval, test: 164) -----------------------------
def humaneval_text(doc) -> str:
    return split_ws(doc["prompt"], "")[0]


def humaneval_target(doc) -> str:
    return split_ws(doc["prompt"], doc["canonical_solution"].rstrip())[1]


process_humaneval = make_ll(humaneval_target)


# ---- MBPP reference code (google-research-datasets/mbpp "full", test: 500) --------------------------
# The task text and its first test as a docstring, then the code (HumanEval style; no few-shot [BEGIN] / [DONE]).
def _mbpp_prompt(doc) -> str:
    return f'"""\n{doc["text"].strip()}\n{doc["test_list"][0].strip()}\n"""\n'


def mbpp_text(doc) -> str:
    return split_ws(_mbpp_prompt(doc), "")[0]


def mbpp_target(doc) -> str:
    code = doc["code"].replace("\r\n", "\n").rstrip()
    return split_ws(_mbpp_prompt(doc), code)[1]


process_mbpp = make_ll(mbpp_target)
