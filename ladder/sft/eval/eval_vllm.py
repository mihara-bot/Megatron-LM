"""Offline pass@k on GSM8K / MATH / AMC-2023 / Countdown of an exported HF model, with vLLM.

The vLLM counterpart of pretrain_LLM_pipeline's offline eval (src/eval/math_passk.py, src/cli/eval_math_passk.py):
same tasks, prompts, graders (math_grader.py, copied), pass@k estimator and summary keys; settings in
math_passk.yaml next to this file. Run on the HF directory written by ladder/export/export_hf.sh (a plain
Llama / Qwen3; a feature-norm head is already folded into lm_head):

    python ladder/sft/eval/eval_vllm.py --model <hf dir> --data-root /fast/users/zhuangxinlin/data \\
        --output-dir <dir> [--tasks gsm8k math] [--num-samples 16] [--max-problems 100] [--temperature 1]

Without --tasks it runs the config's default tasks (those without ``default: false``: gsm8k, math, amc23,
countdown); --tasks names any of them, e.g. math500 or countdown_sft.

Prompts are tokenized here without special tokens (no BOS), as in SFT training and in the pipeline, and given
to vLLM as token ids, so the tokenizer's own BOS default never applies. Each problem gets num_samples sampled
completions (temperature / top_p) and, with greedy, one greedy completion. A task's stop strings end the
completion (vLLM leaves them out of the text, as the pipeline's cut does); a completion is finished when it hit
EOS or a stop string within max_new_tokens. vLLM samples differently from HF generate, so per-sample results
are not identical to the pipeline's, only equal in distribution.

Output (--output-dir): <task>.jsonl (one record per completion, with gold), summary.json (metrics and settings).

--token-stats (for RL planning, ladder/rl/zero_phase0.py) also asks vLLM for the log-probability of every sampled
token and stores per-completion sums in the record's ``token_stats``: token count, summed NLL, the number of fork
tokens (probability below GRPO_FORK_PROB, as rl/fork_token_fraction in megatron/rl/rl_utils.py) and, for each
signed logit margin in TOKEN_STAT_MARGINS, the sum, sum of squares and fork-token sum of the GRPO margin weight
1 / (1 - p + p e^-m). The probabilities are the model's own (vLLM returns them before temperature / top-p), i.e.
what GRPO's old-policy log-probabilities are at sampling temperature 1. With --sampling-logprobs the
probabilities instead include temperature and sampling filters. Generation then runs in chunks of
--chunk-problems problems to bound the memory the per-token log-probabilities take.

--resume (for preemptible jobs) also generates in chunks and appends each finished chunk's records to
<output-dir>/partial/<task>.<greedy|sampled>.jsonl, after a header with the settings (model, sampling, the prompts'
token digest, chunk size). A restart with the same settings reuses those chunks and generates only the rest; other
settings start over. The partial directory is removed once the outputs are written. Resumed chunks are sampled
from a fresh vLLM random stream, so a resumed run equals an uninterrupted one in distribution, not sample by sample.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from math_grader import (  # noqa: E402
    GRADERS,
    countdown_gold,
    gsm8k_gold,
    pass_at_k,
    pass_k_values,
    sympy_available,
)
from prepare_sft_data import PROMPT_TEMPLATE, render_template  # noqa: E402

GRPO_FORK_PROB = 0.9                          # megatron/rl/rl_utils.py GRPO_FORK_PROB
TOKEN_STAT_MARGINS = (-3.0, -1.2, 1.2, 3.0)   # signed GRPO logit margins m (= ±d * 60: d 0.02 and 0.05)


def margin_weight(p: float, margin: float) -> float:
    """GRPO margin weight of a token with old-policy probability p: 1 / (1 - p + p e^-m), the factor by which a
    target-logit margin m scales the log-probability gradient (megatron token_margin_scale)."""
    return 1.0 / (1.0 - p + p * math.exp(-margin))


def margin_key(margin: float) -> str:
    """Metric suffix of a signed margin: -1.2 -> 'm-1.2', 3.0 -> 'm+3'."""
    return f"m{margin:+g}"


def sampled_logprobs(token_ids: Sequence[int], logprobs: Optional[Sequence[Mapping[int, Any]]]) -> List[float]:
    """The log-probability of each sampled token from vLLM's per-position {token id: Logprob} (logprobs=0)."""
    if logprobs is None or len(logprobs) != len(token_ids):
        raise ValueError(f"expected one logprob entry per generated token ({len(token_ids)}), "
                         f"got {None if logprobs is None else len(logprobs)}")
    return [float(step[tok].logprob) for tok, step in zip(token_ids, logprobs)]


def token_stats(logprobs: Sequence[float], margins: Sequence[float] = TOKEN_STAT_MARGINS) -> Dict[str, Any]:
    """Per-completion sums (see the module docstring); token_stat_metrics turns summed rows into rates."""
    import numpy as np

    lp = np.asarray(logprobs, dtype=np.float64)
    p = np.exp(lp)
    fork = p < GRPO_FORK_PROB
    out: Dict[str, Any] = {"n": int(lp.size), "nll": float(-lp.sum()), "fork": int(fork.sum()),
                           "w_sum": [], "w_sq": [], "w_fork": []}
    for m in margins:
        w = 1.0 / (1.0 - p + p * math.exp(-m))
        out["w_sum"].append(float(w.sum()))
        out["w_sq"].append(float((w * w).sum()))
        out["w_fork"].append(float(w[fork].sum()))
    return out


def token_stat_metrics(rows: Sequence[Mapping[str, Any]], margins: Sequence[float] = TOKEN_STAT_MARGINS,
                       prefix: str = "") -> Dict[str, float]:
    """Pool the token_stats of rows: fork_token_fraction, mean_token_nll and, per margin, the fork / confident ratio
    of mean weights (rl/margin_weight_fork over rl/margin_weight_confident in the GRPO logs) and the weights'
    coefficient of variation over tokens. A constant weight is cancelled by Adam, so both measure the part of the
    margin that can change an update (1 and 0 for a constant weight)."""
    stats = [r["token_stats"] for r in rows]
    n = sum(s["n"] for s in stats)
    if n == 0:
        return {}
    fork = sum(s["fork"] for s in stats)
    out = {f"{prefix}fork_token_fraction": fork / n, f"{prefix}mean_token_nll": sum(s["nll"] for s in stats) / n}
    for i, m in enumerate(margins):
        w_sum = sum(s["w_sum"][i] for s in stats)
        w_sq = sum(s["w_sq"][i] for s in stats)
        w_fork = sum(s["w_fork"][i] for s in stats)
        mean = w_sum / n
        out[f"{prefix}margin_weight_cv_{margin_key(m)}"] = math.sqrt(max(w_sq / n - mean * mean, 0.0)) / mean
        if 0 < fork < n:
            out[f"{prefix}margin_weight_fork_over_confident_{margin_key(m)}"] = (
                (w_fork / fork) / ((w_sum - w_fork) / (n - fork)))
    return out


class ChunkJournal:
    """--resume: the graded records of finished generate chunks (module docstring), keyed by first problem index."""

    def __init__(self, path: str, settings: Mapping[str, Any]):
        self.path = path
        self.done: Dict[int, List[Dict[str, Any]]] = {}
        header = json.dumps({"settings": settings}, sort_keys=True)
        kept = []
        if os.path.exists(path):
            # A preemption may cut a multibyte token in the final line. Decode each
            # record separately so a torn tail cannot invalidate earlier chunks.
            with open(path, "rb") as f:
                if f.readline().rstrip(b"\n") == header.encode("utf-8"):
                    for raw in f:
                        try:
                            line = raw.decode("utf-8").rstrip("\n")
                            record = json.loads(line)
                        except ValueError:
                            break
                        self.done[int(record["lo"])] = record["rows"]
                        kept.append(line)
        # Rewrite header + intact chunks atomically, so appends never follow a cut line.
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join([header, *kept]) + "\n")
        os.replace(tmp, path)

    def add(self, lo: int, rows: Sequence[Mapping[str, Any]]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"lo": lo, "rows": list(rows)}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def prompt_digest(prompts: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([p["prompt_token_ids"] for p in prompts]).encode()).hexdigest()


@dataclass(frozen=True)
class EvalTask:
    name: str
    path: str
    grader: str
    problem_field: str
    gold_field: str
    expected_size: int
    max_new_tokens: int
    problem_template: str = ""
    gold_fields: Tuple[str, ...] = ()
    prompt_template: str = ""
    stop: Tuple[str, ...] = ()
    default: bool = True      # run without --tasks; false: only when named
    split: Optional[str] = None


@dataclass(frozen=True)
class MathProblem:
    task: str
    index: int
    prompt: str
    gold: str
    grader: str = ""
    problem_id: Optional[str] = None


def load_config(path: str, data_root: str) -> Dict[str, Any]:
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f)
    tasks = []
    for name, t in raw["tasks"].items():
        grader = str(t.get("grader", "math"))
        if grader not in GRADERS:
            raise ValueError(f"task {name}: grader must be one of {sorted(GRADERS)}, got {grader!r}")
        gold_fields = tuple(str(x) for x in (t.get("gold_fields") or ()))
        if grader == "countdown" and set(gold_fields) != {"nums", "target"}:
            raise ValueError(f"task {name}: the countdown grader needs gold_fields: [nums, target]")
        if grader == "shortest_path" and gold_fields != ("shortest_paths",):
            raise ValueError(f"task {name}: the shortest path grader needs gold_fields: [shortest_paths]")
        tasks.append(EvalTask(
            name=str(name),
            path=str(t["path"]).replace("{data_root}", data_root),
            grader=grader,
            problem_field=str(t.get("problem_field", "problem")),
            gold_field=str(t.get("gold_field", "answer")),
            expected_size=int(t.get("expected_size", 0)),
            max_new_tokens=int(t.get("max_new_tokens", 1024)),
            problem_template=str(t.get("problem_template") or ""),
            gold_fields=gold_fields,
            prompt_template=str(t.get("prompt_template") or ""),
            stop=tuple(str(s) for s in (t.get("stop") or ()) if str(s)),
            default=bool(t.get("default", True)),
            split=t.get("split"),
        ))
    sampling = raw.get("sampling") or {}
    return {
        "tasks": tasks,
        "prompt_template": str(raw.get("prompt_template") or PROMPT_TEMPLATE),
        "temperature": float(sampling.get("temperature", 0.6)),
        "top_p": float(sampling.get("top_p", 0.95)),
        "seed": int(sampling.get("seed", 1234)),
        "greedy": bool(raw.get("greedy", True)),
        "num_samples": int(raw.get("num_samples", 64)),
        "max_problems": int(raw.get("max_problems", 0)),
    }


def read_docs(path: str, split: Optional[str] = None) -> List[Dict]:
    """A .jsonl / .json / .parquet file, or every such file under a directory (hidden entries skipped)."""
    if split is not None:
        with open(path, encoding="utf-8") as f:
            return json.load(f)[split]
    if os.path.isdir(path):
        files = []
        for root, dirs, names in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            files.extend(os.path.join(root, n) for n in names
                         if not n.startswith(".") and n.endswith((".jsonl", ".json", ".parquet")))
        return [doc for f in sorted(files) for doc in read_docs(f)]
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def problems_from_docs(task: EvalTask, docs: Sequence[Mapping], prompt_template: str,
                       max_problems: int) -> List[MathProblem]:
    """pretrain_LLM_pipeline src/eval/math_passk.py problems_from_docs."""
    if task.expected_size and len(docs) != task.expected_size:
        raise ValueError(f"task {task.name}: {task.path} has {len(docs)} problems, expected {task.expected_size}")
    if max_problems > 0:
        docs = docs[:max_problems]
    needed = set(task.gold_fields) if task.gold_fields else {task.gold_field}
    if not task.problem_template:
        needed.add(task.problem_field)
    out = []
    for i, doc in enumerate(docs):
        missing = sorted(f for f in needed if f not in doc)
        if missing:
            raise KeyError(f"task {task.name}: row {i} of {task.path} lacks {missing}; it has {sorted(doc)}")
        if task.grader == "countdown":
            gold = countdown_gold(doc["nums"], doc["target"])
        elif task.gold_fields:
            gold = json.dumps({f: doc[f] for f in task.gold_fields}, sort_keys=True, default=str)
        elif task.grader == "gsm8k":
            gold = gsm8k_gold(str(doc[task.gold_field]))
        else:
            gold = str(doc[task.gold_field])
        problem = render_template(task.problem_template, doc) if task.problem_template else doc[task.problem_field]
        prompt = render_template(task.prompt_template or prompt_template, {"problem": problem})
        out.append(MathProblem(task=task.name, index=i, prompt=prompt, gold=gold, grader=task.grader,
                               problem_id=doc.get("id")))
    return out


def summarize(results: Sequence[Mapping[str, Any]], problems: Mapping[str, Sequence[MathProblem]],
              num_samples: int, greedy: bool, countdown_diagnostics: bool = False) -> Dict[str, float]:
    """pretrain_LLM_pipeline src/eval/math_passk.py summarize (same keys)."""
    metrics: Dict[str, float] = {}
    for task, task_problems in problems.items():
        rows = [r for r in results if r["task"] == task]
        n_prob = len(task_problems)
        metrics[f"{task}/num_problems"] = float(n_prob)
        sampled = [r for r in rows if r["sample"] >= 0]
        if num_samples > 0:
            correct = {p.index: 0 for p in task_problems}
            counts = {p.index: 0 for p in task_problems}
            for r in sampled:
                counts[r["index"]] += 1
                correct[r["index"]] += int(bool(r["correct"]))
            if any(c != num_samples for c in counts.values()):
                raise RuntimeError(f"eval {task}: expected {num_samples} samples for every problem")
            for k in pass_k_values(num_samples):
                metrics[f"{task}/pass@{k}"] = sum(pass_at_k(num_samples, c, k) for c in correct.values()) / n_prob
            if task_problems and task_problems[0].grader == "gsm8k":
                # The GSM8K grader falls back to the last number of the text; the zero-RL reward pays only a boxed
                # correct answer (ladder/rl/gsm8k_agent.py), so report that too
                boxed = {p.index: 0 for p in task_problems}
                for r in sampled:
                    boxed[r["index"]] += int(bool(r["correct"]) and bool(r["boxed"]))
                for k in pass_k_values(num_samples):
                    metrics[f"{task}/boxed_pass@{k}"] = sum(
                        pass_at_k(num_samples, c, k) for c in boxed.values()) / n_prob
            if countdown_diagnostics and task_problems[0].grader == "countdown":
                from countdown.countdown_solver import canonical, parse

                solutions = {p.index: set() for p in task_problems}
                for row in sampled:
                    if row["correct"]:
                        solutions[row["index"]].add(canonical(parse(row["extracted"])))
                metrics[f"{task}/distinct_correct_solutions@{num_samples}"] = sum(map(len, solutions.values())) / n_prob
                metrics[f"{task}/length_limit_rate"] = sum(r["finish_reason"] == "length" for r in sampled) / len(sampled)
                metrics[f"{task}/missing_box_rate"] = sum(not r["boxed"] for r in sampled) / len(sampled)
                for value, label in ((True, "correct"), (False, "incorrect")):
                    lengths = [r["num_tokens"] for r in sampled if bool(r["correct"]) == value]
                    if lengths:
                        metrics[f"{task}/{label}_output_tokens"] = sum(lengths) / len(lengths)
            if task_problems and task_problems[0].grader == "shortest_path":
                found = {p.index: set() for p in task_problems}
                for r in sampled:
                    if r["correct"]:
                        found[r["index"]].add(r["extracted"])
                metrics[f"{task}/solution_coverage"] = sum(
                    len(found[p.index]) / len(json.loads(p.gold)["shortest_paths"])
                    for p in task_problems
                ) / n_prob
            if any("fallback" in r for r in sampled):
                strict = sum(int(bool(r["correct"]) and not r.get("fallback")) for r in sampled)
                metrics[f"{task}/strict_pass@1"] = strict / (n_prob * num_samples)
        if greedy:
            g = [r for r in rows if r["sample"] < 0]
            if len(g) != n_prob:
                raise RuntimeError(f"eval {task}: expected one greedy completion per problem")
            metrics[f"{task}/greedy_acc"] = sum(int(bool(r["correct"])) for r in g) / n_prob
        if rows:
            metrics[f"{task}/finish_rate"] = sum(int(bool(r["finished"])) for r in rows) / len(rows)
            metrics[f"{task}/boxed_rate"] = sum(int(bool(r["boxed"])) for r in rows) / len(rows)
            metrics[f"{task}/mean_tokens"] = sum(int(r["num_tokens"]) for r in rows) / len(rows)
            if any("fallback" in r for r in rows):
                metrics[f"{task}/fallback_rate"] = sum(int(bool(r.get("fallback"))) for r in rows) / len(rows)
            if all("stop_reason" in r for r in rows):
                # vLLM's stop_reason: None at EOS (or the length limit), the stop string that ended the completion
                metrics[f"{task}/eos_rate"] = sum(
                    int(bool(r["finished"]) and r["stop_reason"] is None) for r in rows) / len(rows)
                metrics[f"{task}/stop_string_rate"] = sum(
                    int(bool(r["finished"]) and isinstance(r["stop_reason"], str)) for r in rows) / len(rows)
        with_tokens = [r for r in rows if "token_stats" in r]
        if with_tokens:
            metrics.update(token_stat_metrics(with_tokens, prefix=f"{task}/"))
    return metrics


_UNSET = object()


def grade_completion(task: EvalTask, problem: MathProblem, sample: int, text: str, num_tokens: int,
                     finish_reason: Optional[str], stop_reason: Any = _UNSET,
                     stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    graded = GRADERS[task.grader](text, problem.gold)
    row = {"task": task.name, "index": problem.index, "sample": sample, "num_tokens": int(num_tokens),
           "finished": finish_reason == "stop", "finish_reason": finish_reason, **graded, "text": text}
    if stop_reason is not _UNSET:
        row["stop_reason"] = stop_reason
    if stats is not None:
        row["token_stats"] = stats
    if problem.problem_id is not None:
        row["problem_id"] = problem.problem_id
    return row


HF_PACKAGES = ("transformers", "tokenizers")


def local_hf_versions() -> Dict[str, Optional[str]]:
    """transformers / tokenizers versions of this (the vLLM) environment; None for a missing package."""
    from importlib.metadata import PackageNotFoundError, version

    out: Dict[str, Optional[str]] = {}
    for pkg in HF_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def compare_hf_versions(model_dir: str, local: Mapping[str, Optional[str]]
                        ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """The export's transformers / tokenizers versions (export_meta.json, written in the Megatron environment that
    also tokenized the SFT data) and how this environment's differ: (exported or None, ["pkg A (export) vs B (here)"]).
    None when the model has no export_meta.json (a reference model) or an export predating the record."""
    path = os.path.join(model_dir, "export_meta.json")
    if not os.path.isfile(path):
        return None, []
    with open(path) as f:
        exported = json.load(f).get("hf_versions")
    if not exported:
        return None, []
    diff = [f"{pkg} {exported.get(pkg)} (export) vs {local.get(pkg)} (here)"
            for pkg in HF_PACKAGES if exported.get(pkg) != local.get(pkg)]
    return dict(exported), diff


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported HF model directory")
    parser.add_argument("--config", default=os.path.join(HERE, "math_passk.yaml"))
    parser.add_argument("--data-root", required=True, help="replaces {data_root} in the task paths")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="tasks of the config to run (default: its default tasks)")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None, help="of the sampled completions")
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-total-tokens", type=int, help="cap prompt plus generation for each question")
    parser.add_argument("--countdown-diagnostics", action="store_true")
    parser.add_argument("--token-stats", action="store_true",
                        help="per-token log-probability statistics of the sampled completions (module docstring)")
    parser.add_argument("--sampling-logprobs", action="store_true",
                        help="use the sampling distribution for --token-stats (vLLM processed_logprobs)")
    parser.add_argument("--chunk-problems", type=int, default=64,
                        help="with --token-stats or --resume: problems per vLLM generate call")
    parser.add_argument("--resume", action="store_true",
                        help="keep finished chunks under <output-dir>/partial and reuse them after a restart")
    parser.add_argument("--no-greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--allow-hf-version-mismatch", action="store_true",
                        help="warn instead of failing when transformers / tokenizers differ from the export's")
    args = parser.parse_args(argv)
    if args.sampling_logprobs and not args.token_stats:
        parser.error("--sampling-logprobs requires --token-stats")
    if args.chunk_problems < 1:
        parser.error("--chunk-problems must be positive")

    hf_versions = local_hf_versions()
    export_hf_versions, hf_diff = compare_hf_versions(args.model, hf_versions)
    if export_hf_versions is None:
        print(f"[eval] {args.model}: no hf_versions in export_meta.json (reference model or older export); "
              f"transformers / tokenizers here: {hf_versions}", flush=True)
    elif hf_diff:
        msg = ("transformers / tokenizers differ from the Megatron environment the model was exported in: "
               + "; ".join(hf_diff) + ". Rebuild the vLLM environment with ladder/env/setup_vllm_env.sh (it pins "
               "them to the Megatron environment's), or pass --allow-hf-version-mismatch (ALLOW_HF_MISMATCH=1)")
        if not args.allow_hf_version_mismatch:
            raise SystemExit(msg)
        print(f"[eval] warning: {msg}", flush=True)

    cfg = load_config(args.config, args.data_root)
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.top_p is not None:
        cfg["top_p"] = args.top_p
    tasks = [t for t in cfg["tasks"] if (t.name in args.tasks if args.tasks else t.default)]
    if args.tasks and len(tasks) != len(set(args.tasks)):
        raise SystemExit(f"unknown task in {args.tasks}; the config has {[t.name for t in cfg['tasks']]}")
    num_samples = cfg["num_samples"] if args.num_samples is None else args.num_samples
    max_problems = cfg["max_problems"] if args.max_problems is None else args.max_problems
    greedy = cfg["greedy"] and not args.no_greedy
    seed = cfg["seed"] if args.seed is None else args.seed
    problems = {t.name: problems_from_docs(t, read_docs(t.path, t.split), cfg["prompt_template"], max_problems)
                for t in tasks}

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine_options = {"logprobs_mode": "processed_logprobs"} if args.sampling_logprobs else {}
    llm = LLM(model=args.model, tokenizer=args.model, dtype=args.dtype, seed=seed, **engine_options,
              tensor_parallel_size=args.tensor_parallel_size,
              gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True)
    start = time.time()
    results: List[Dict[str, Any]] = []
    for task in tasks:
        task_problems = problems[task.name]
        prompts = [{"prompt_token_ids": tokenizer(p.prompt, add_special_tokens=False)["input_ids"]}
                   for p in task_problems]
        stop = list(task.stop) or None
        runs = []
        if greedy:
            runs.append((-1, dict(n=1, temperature=0.0)))
        if num_samples > 0:
            runs.append((0, dict(n=num_samples, temperature=cfg["temperature"], top_p=cfg["top_p"])))
        for first_sample, sampling in runs:
            t0 = time.time()
            with_stats = args.token_stats and first_sample >= 0
            if with_stats:
                sampling = dict(sampling, logprobs=0)   # the sampled token's log-probability only
            if args.max_total_tokens is None:
                params = SamplingParams(**sampling, max_tokens=task.max_new_tokens, stop=stop)
            else:
                params = []
                for prompt in prompts:
                    limit = min(task.max_new_tokens, args.max_total_tokens - len(prompt["prompt_token_ids"]))
                    if limit < 1:
                        raise ValueError(f"{task.name}: prompt exhausts the {args.max_total_tokens}-token budget")
                    params.append(SamplingParams(**sampling, max_tokens=limit, stop=stop))
            chunk = args.chunk_problems if (with_stats or args.resume) else max(len(prompts), 1)
            journal = None
            if args.resume:
                run = "greedy" if first_sample < 0 else "sampled"
                settings = {"model": os.path.abspath(args.model), "task": task.name, "run": run,
                            "sampling": sampling, "max_new_tokens": task.max_new_tokens, "stop": stop,
                            "max_total_tokens": args.max_total_tokens, "seed": seed, "chunk": chunk,
                            "token_stats": with_stats, "prompts": prompt_digest(prompts)}
                settings.update(engine_options)
                journal = ChunkJournal(os.path.join(args.output_dir, "partial", f"{task.name}.{run}.jsonl"), settings)
                if journal.done:
                    print(f"[eval] {task.name} {run}: reusing {len(journal.done)} finished chunks", flush=True)
            for lo in range(0, len(prompts), chunk):
                if journal is not None and lo in journal.done:
                    results.extend(journal.done[lo])
                    continue
                chunk_params = params[lo:lo + chunk] if isinstance(params, list) else params
                outputs = llm.generate(prompts[lo:lo + chunk], chunk_params, use_tqdm=False)
                rows = []
                for problem, out in zip(task_problems[lo:lo + chunk], outputs):
                    for j, comp in enumerate(out.outputs):
                        sample = -1 if first_sample < 0 else j
                        stats = token_stats(sampled_logprobs(comp.token_ids, comp.logprobs)) if with_stats else None
                        rows.append(grade_completion(task, problem, sample, comp.text, len(comp.token_ids),
                                                     comp.finish_reason, getattr(comp, "stop_reason", None), stats))
                results.extend(rows)
                if journal is not None:
                    journal.add(lo, rows)
            kind = "greedy" if first_sample < 0 else f"{num_samples} samples"
            print(f"[eval] {task.name} {kind}: {len(task_problems)} problems, {time.time() - t0:.0f}s", flush=True)

    metrics = summarize(results, problems, num_samples, greedy, args.countdown_diagnostics)
    metrics["eval_seconds"] = time.time() - start
    metrics["sympy_equivalence"] = float(sympy_available())
    os.makedirs(args.output_dir, exist_ok=True)
    by_key = {(p.task, p.index): p for ps in problems.values() for p in ps}
    for task in tasks:
        rows = sorted((r for r in results if r["task"] == task.name), key=lambda r: (r["index"], r["sample"]))
        with open(os.path.join(args.output_dir, f"{task.name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({**r, "gold": by_key[(task.name, r["index"])].gold}, ensure_ascii=False) + "\n")
    import vllm

    summary = {"metrics": metrics, "model": os.path.abspath(args.model), "backend": "vllm",
               "vllm_version": getattr(vllm, "__version__", "?"), "hf_versions": hf_versions,
               "export_hf_versions": export_hf_versions, "num_samples": num_samples, "greedy": greedy,
               "max_problems": max_problems, "temperature": cfg["temperature"], "top_p": cfg["top_p"],
               "seed": seed, "tasks": [t.name for t in tasks], "max_total_tokens": args.max_total_tokens,
               "token_stats": args.token_stats}
    summary.update(engine_options)
    if args.token_stats:
        summary.update(token_stats_margins=list(TOKEN_STAT_MARGINS), fork_prob=GRPO_FORK_PROB)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if args.resume:
        shutil.rmtree(os.path.join(args.output_dir, "partial"), ignore_errors=True)
    for key in sorted(metrics):
        print(f"{key}: {metrics[key]:.4f}")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
