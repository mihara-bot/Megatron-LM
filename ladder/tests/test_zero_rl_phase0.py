"""CPU tests for zero-RL phase 0: the token statistics of eval_vllm.py, the GSM8K training-set tasks, the launcher,
its job script and the report.

    python -m pytest ladder/tests/test_zero_rl_phase0.py -p no:cacheprovider -o addopts=""

No GPU, vLLM, Megatron or tokenizer: vLLM and transformers are replaced by fakes where eval_vllm.main runs.
"""
import itertools
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "ladder" / "sft"))
sys.path.insert(0, str(REPO / "ladder" / "sft" / "eval"))

import eval_vllm  # noqa: E402
import prepare_sft_data as prep  # noqa: E402
from ladder.rl import zero_phase0  # noqa: E402
from ladder.rl import zero_phase0_report as rep  # noqa: E402


# ---- margin weights and token statistics ---------------------------------------------------------------------
@pytest.mark.parametrize("m,p,w", [(-1.2, 0.99, 0.303), (-1.2, 0.5, 0.463), (-1.2, 0.1, 0.812),
                                   (-3, 0.99, 0.050), (-3, 0.1, 0.344), (1.2, 0.99, 3.245), (3, 0.99, 16.866)])
def test_margin_weight_values(m, p, w):
    # the numbers quoted in the zero-RL analysis (2026-12-11)
    assert eval_vllm.margin_weight(p, m) == pytest.approx(w, abs=5e-4)


def test_margin_weight_is_the_margin_gradient_ratio():
    # target-logit gradient of CE is -(1 - p); with the target logit lowered by m it is -(1 - q),
    # q = p e^-m / (1 - p + p e^-m); the weight is their ratio
    for p in (0.01, 0.3, 0.7, 0.99):
        for m in (-3, -1.2, 0.0, 1.2, 3):
            q = p * math.exp(-m) / (1 - p + p * math.exp(-m))
            assert eval_vllm.margin_weight(p, m) == pytest.approx((1 - q) / (1 - p))
    assert eval_vllm.margin_key(-1.2) == "m-1.2" and eval_vllm.margin_key(3.0) == "m+3"


def test_token_stats_match_explicit_sums():
    probs = [0.99, 0.5, 0.1, 0.95, 0.89]
    s = eval_vllm.token_stats([math.log(p) for p in probs])
    assert s["n"] == 5 and s["fork"] == 3                     # 0.5, 0.1, 0.89 < 0.9
    assert s["nll"] == pytest.approx(-sum(map(math.log, probs)))
    for i, m in enumerate(eval_vllm.TOKEN_STAT_MARGINS):
        w = [eval_vllm.margin_weight(p, m) for p in probs]
        assert s["w_sum"][i] == pytest.approx(sum(w))
        assert s["w_sq"][i] == pytest.approx(sum(x * x for x in w))
        assert s["w_fork"][i] == pytest.approx(sum(x for x, p in zip(w, probs) if p < 0.9))


def test_token_stat_metrics_pool_rows():
    a = [0.99, 0.5, 0.1]
    b = [0.97, 0.98, 0.3]
    rows = [{"token_stats": eval_vllm.token_stats([math.log(p) for p in x])} for x in (a, b)]
    out = eval_vllm.token_stat_metrics(rows, prefix="t/")
    probs = a + b
    assert out["t/fork_token_fraction"] == pytest.approx(3 / 6)
    assert out["t/mean_token_nll"] == pytest.approx(-sum(map(math.log, probs)) / 6)
    for m in eval_vllm.TOKEN_STAT_MARGINS:
        w = [eval_vllm.margin_weight(p, m) for p in probs]
        fork = [x for x, p in zip(w, probs) if p < 0.9]
        conf = [x for x, p in zip(w, probs) if p >= 0.9]
        key = eval_vllm.margin_key(m)
        assert out[f"t/margin_weight_cv_{key}"] == pytest.approx(statistics.pstdev(w) / statistics.mean(w))
        assert out[f"t/margin_weight_fork_over_confident_{key}"] == pytest.approx(
            statistics.mean(fork) / statistics.mean(conf))
    # a constant probability: constant weight (CV 0), no fork / confident split
    same = eval_vllm.token_stat_metrics([{"token_stats": eval_vllm.token_stats([math.log(0.95)] * 4)}])
    assert same["margin_weight_cv_m-3"] == pytest.approx(0.0, abs=1e-9)
    assert not any("fork_over_confident" in k for k in same)
    assert eval_vllm.token_stat_metrics([{"token_stats": eval_vllm.token_stats([])}]) == {}


def test_sampled_logprobs():
    steps = [{7: SimpleNamespace(logprob=-0.1)}, {3: SimpleNamespace(logprob=-2.0), 9: SimpleNamespace(logprob=-1.0)}]
    assert eval_vllm.sampled_logprobs([7, 3], steps) == [-0.1, -2.0]
    with pytest.raises(ValueError):
        eval_vllm.sampled_logprobs([7, 3, 5], steps)
    with pytest.raises(ValueError):
        eval_vllm.sampled_logprobs([7], None)


def gsm8k_problems(n):
    task = eval_vllm.EvalTask(name="gsm8k_train", path="x", grader="gsm8k", problem_field="question",
                              gold_field="answer", expected_size=0, max_new_tokens=8)
    docs = [{"question": f"q{i}", "answer": f"... #### {i + 1}"} for i in range(n)]
    return task, eval_vllm.problems_from_docs(task, docs, prep.PROMPT_TEMPLATE, 0)


def test_summarize_endings_and_token_metrics():
    task, (p,) = gsm8k_problems(1)
    stats = eval_vllm.token_stats([math.log(0.5), math.log(0.99)])
    rows = [eval_vllm.grade_completion(task, p, 0, "\\boxed{1}", 2, "stop", None, stats),          # EOS, right
            eval_vllm.grade_completion(task, p, 1, "so 1", 2, "stop", "\nProblem:", stats),       # stop string
            eval_vllm.grade_completion(task, p, 2, "and 7", 2, "length", None, stats),            # length limit
            eval_vllm.grade_completion(task, p, 3, "\\boxed{2}", 2, "stop", None, stats)]
    m = eval_vllm.summarize(rows, {"gsm8k_train": [p]}, num_samples=4, greedy=False)
    assert m["gsm8k_train/pass@1"] == pytest.approx(2 / 4)    # the unboxed "so 1" counts (last number)
    assert m["gsm8k_train/boxed_pass@1"] == pytest.approx(1 / 4)    # ... but not for the strict reward
    assert m["gsm8k_train/boxed_pass@4"] == pytest.approx(1.0)
    assert m["gsm8k_train/boxed_rate"] == pytest.approx(2 / 4)
    assert m["gsm8k_train/eos_rate"] == pytest.approx(2 / 4)
    assert m["gsm8k_train/stop_string_rate"] == pytest.approx(1 / 4)
    assert m["gsm8k_train/fork_token_fraction"] == pytest.approx(0.5)
    assert "gsm8k_train/margin_weight_fork_over_confident_m-3" in m
    # records without stop_reason / token_stats (older evals): no new metrics
    old = [eval_vllm.grade_completion(task, p, j, "\\boxed{1}", 2, "stop") for j in range(4)]
    assert "stop_reason" not in old[0] and "token_stats" not in old[0]
    m_old = eval_vllm.summarize(old, {"gsm8k_train": [p]}, num_samples=4, greedy=False)
    assert not any(k.endswith(("eos_rate", "fork_token_fraction")) for k in m_old)


# ---- eval_vllm.main with fake vLLM / transformers ------------------------------------------------------------------
class FakeLLM:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def generate(self, prompts, params, use_tqdm=False):
        FakeLLM.calls.append((len(prompts), params))
        outs = []
        for i, _ in enumerate(prompts):
            sp = params[i] if isinstance(params, list) else params
            comps = []
            for j in range(sp.kwargs["n"]):
                ids = [11, 12, 2]
                logprobs = None
                if sp.kwargs.get("logprobs") == 0:
                    logprobs = [{t: SimpleNamespace(logprob=lp)} for t, lp in zip(ids, (-0.01, -1.5, -0.05))]
                stop_reason = "\nProblem:" if j == 1 else None
                comps.append(SimpleNamespace(text="x = \\boxed{1}" if j == 0 else "1", token_ids=ids,
                                             logprobs=logprobs, finish_reason="stop", stop_reason=stop_reason))
            outs.append(SimpleNamespace(outputs=comps))
        return outs


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize("processed", [False, True])
def test_main_token_stats_in_chunks(tmp_path, monkeypatch, processed):
    pytest.importorskip("yaml")
    vllm = types.ModuleType("vllm")
    engines = []

    def build_llm(**kwargs):
        engines.append(kwargs)
        return FakeLLM(**kwargs)

    vllm.LLM, vllm.SamplingParams, vllm.__version__ = build_llm, FakeSamplingParams, "fake"
    transformers = types.ModuleType("transformers")
    tok = lambda text, add_special_tokens=False: {"input_ids": [5, 6, 7]}  # noqa: E731
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda path: tok)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    FakeLLM.calls = []
    data = tmp_path / "toy.jsonl"
    data.write_text("".join(json.dumps({"question": f"q{i}", "answer": "#### 1"}) + "\n" for i in range(3)))
    config = tmp_path / "config.yaml"   # JSON is YAML
    config.write_text(json.dumps({"tasks": {"toy": {"path": "{data_root}/toy.jsonl", "problem_field": "question",
                                                    "gold_field": "answer", "grader": "gsm8k", "max_new_tokens": 8,
                                                    "stop": ["\nProblem:"]}}}))
    out = tmp_path / "out"
    eval_vllm.main(["--model", str(tmp_path), "--config", str(config), "--data-root", str(tmp_path),
                    "--output-dir", str(out), "--tasks", "toy", "--num-samples", "2", "--temperature", "1",
                    "--top-p", "1", "--no-greedy", "--token-stats", "--chunk-problems", "2",
                    *(["--sampling-logprobs"] if processed else [])])
    assert [n for n, _ in FakeLLM.calls] == [2, 1]
    params = FakeLLM.calls[0][1]
    assert params.kwargs["logprobs"] == 0 and params.kwargs["temperature"] == 1 and params.kwargs["top_p"] == 1
    assert params.kwargs["stop"] == ["\nProblem:"]
    rows = [json.loads(line) for line in (out / "toy.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and all(r["token_stats"]["n"] == 3 and r["token_stats"]["fork"] == 1 for r in rows)
    assert [r["stop_reason"] for r in rows[:2]] == [None, "\nProblem:"]
    summary = json.loads((out / "summary.json").read_text())
    assert engines[0].get("logprobs_mode") == summary.get("logprobs_mode") == (
        "processed_logprobs" if processed else None
    )
    assert summary["token_stats"] and summary["token_stats_margins"] == list(eval_vllm.TOKEN_STAT_MARGINS)
    met = summary["metrics"]
    assert met["toy/fork_token_fraction"] == pytest.approx(1 / 3)
    assert met["toy/eos_rate"] == pytest.approx(0.5) and met["toy/stop_string_rate"] == pytest.approx(0.5)
    assert met["toy/pass@1"] == pytest.approx(1.0)
    # without --token-stats: one generate call, no logprobs requested, records unchanged apart from stop_reason
    FakeLLM.calls = []
    eval_vllm.main(["--model", str(tmp_path), "--config", str(config), "--data-root", str(tmp_path),
                    "--output-dir", str(tmp_path / "plain"), "--tasks", "toy", "--num-samples", "2",
                    "--no-greedy"])
    (n, params), = FakeLLM.calls
    assert n == 3 and "logprobs" not in params.kwargs
    row = json.loads((tmp_path / "plain" / "toy.jsonl").read_text().splitlines()[0])
    assert "token_stats" not in row


class Preempted(Exception):
    pass


def test_main_resume_after_preemption(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams, vllm.__version__ = FakeSamplingParams, "fake"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda path: (lambda text, add_special_tokens=False: {"input_ids": [len(text)]}))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    data = tmp_path / "toy.jsonl"
    data.write_text("".join(json.dumps({"question": "q" * (i + 1), "answer": "#### 1"}) + "\n" for i in range(5)))
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({"tasks": {"toy": {"path": "{data_root}/toy.jsonl", "problem_field": "question",
                                                    "gold_field": "answer", "grader": "gsm8k", "max_new_tokens": 8}}}))
    out = tmp_path / "out"
    argv = ["--model", str(tmp_path), "--config", str(config), "--data-root", str(tmp_path), "--output-dir", str(out),
            "--tasks", "toy", "--num-samples", "2", "--no-greedy", "--token-stats", "--resume", "--chunk-problems", "2"]

    class Killed(FakeLLM):           # preempted during the second generate call
        def generate(self, prompts, params, use_tqdm=False):
            if len(FakeLLM.calls) == 1:
                raise Preempted
            return super().generate(prompts, params, use_tqdm)

    FakeLLM.calls = []
    vllm.LLM = Killed
    with pytest.raises(Preempted):
        eval_vllm.main(argv)
    journal = out / "partial" / "toy.sampled.jsonl"
    assert len(journal.read_text().splitlines()) == 2             # header + chunk 0
    with open(journal, "a") as f:
        f.write('{"lo": 2, "rows": [{"tas')                       # a job killed while writing chunk 2
    FakeLLM.calls = []
    vllm.LLM = FakeLLM
    eval_vllm.main(argv)
    assert [n for n, _ in FakeLLM.calls] == [2, 1]                # chunks 2 and 4 only
    rows = [json.loads(line) for line in (out / "toy.jsonl").read_text().splitlines()]
    assert [(r["index"], r["sample"]) for r in rows] == [(i, j) for i in range(5) for j in range(2)]
    assert json.loads((out / "summary.json").read_text())["metrics"]["toy/num_problems"] == 5
    assert not (out / "partial").exists()
    # different settings (here the temperature) never reuse another run's chunks
    FakeLLM.calls = []
    vllm.LLM = Killed
    with pytest.raises(Preempted):
        eval_vllm.main(argv + ["--temperature", "1"])
    FakeLLM.calls = []
    vllm.LLM = FakeLLM
    eval_vllm.main(argv + ["--temperature", "0.5"])
    assert [n for n, _ in FakeLLM.calls] == [2, 2, 1]


def test_gsm8k_train_tasks():
    pytest.importorskip("yaml")
    cfg = eval_vllm.load_config(str(REPO / "ladder/sft/eval/math_passk.yaml"), "/data")
    tasks = {t.name: t for t in cfg["tasks"]}
    zero, few = tasks["gsm8k_train"], tasks["gsm8k_train_fewshot"]
    for t in (zero, few):
        assert t.path == "/data/gsm8k/main/train-00000-of-00001.parquet" and t.expected_size == 7473
        assert (t.grader, t.problem_field, t.gold_field, t.max_new_tokens) == ("gsm8k", "question", "answer", 512)
        assert t.stop == ("\nProblem:",) and not t.default
    assert zero.prompt_template == ""
    doc = {"question": "Tom has 3 apples and buys 2 more. How many apples does he have?", "answer": "3+2=5\n#### 5"}
    (pz,) = eval_vllm.problems_from_docs(dataclass_replace(zero), [doc], cfg["prompt_template"], 0)
    (pf,) = eval_vllm.problems_from_docs(dataclass_replace(few), [doc], cfg["prompt_template"], 0)
    assert pz.prompt == prep.render_template(prep.PROMPT_TEMPLATE, {"problem": doc["question"]})
    # the few-shot prompt: the SFT instruction line, two worked examples, then exactly the SFT prompt's tail
    assert pf.prompt.startswith(prep.PROMPT_TEMPLATE.split("\n")[0] + "\n\nProblem:\n")
    assert pf.prompt.endswith(pz.prompt.split("\n\n", 1)[1])
    assert pf.prompt.count("Problem:\n") == 3 and pf.prompt.count("\\boxed{") == 3   # instruction + 2 answers
    assert "\\boxed{22}" in pf.prompt and "\\boxed{65}" in pf.prompt and pz.gold == pf.gold == "5"
    # the zero-RL test task: the same template and stop on the test split
    test = tasks["gsm8k_fewshot"]
    assert test.path == "/data/gsm8k/main/test-00000-of-00001.parquet" and test.expected_size == 1319
    assert (test.prompt_template, test.stop, test.grader, test.default) == (few.prompt_template, few.stop, "gsm8k", False)


def dataclass_replace(task):
    import dataclasses

    return dataclasses.replace(task, expected_size=0)


def test_fewshot_examples_are_correct():
    pytest.importorskip("yaml")
    import re

    cfg = eval_vllm.load_config(str(REPO / "ladder/sft/eval/math_passk.yaml"), "/data")
    (few,) = [t for t in cfg["tasks"] if t.name == "gsm8k_train_fewshot"]
    steps = re.findall(r"(\d+(?: [-+*/] \d+)+) = (\d+)", few.prompt_template)
    assert len(steps) == 6
    for expr, value in steps:
        assert eval(expr) == int(value)   # noqa: S307 (digits and + - * / only)


# ---- report arithmetic ---------------------------------------------------------------------------------------
def test_mixed_fraction_and_pass_at_k_by_enumeration():
    for n in range(1, 7):
        for c in range(n + 1):
            answers = [1] * c + [0] * (n - c)
            for g in range(1, n + 1):
                draws = list(itertools.combinations(range(n), g))
                mixed = sum(0 < sum(answers[i] for i in d) < g for d in draws) / len(draws)
                some = sum(any(answers[i] for i in d) for d in draws) / len(draws)
                assert rep.mixed_fraction(n, c, g) == pytest.approx(mixed)
                assert rep.pass_at_k(n, c, g) == pytest.approx(some)
    with pytest.raises(ValueError):
        rep.mixed_fraction(4, 5, 2)


def write_task(root, model, task, correct_samples, n=16, problems=4, stop_reasons=None):
    """correct_samples: {problem index: set of correct sample indices}."""
    d = root / model / task
    d.mkdir(parents=True)
    with open(d / f"{task}.jsonl", "w") as f:
        for i in range(problems):
            for j in range(n):
                ok = j in correct_samples.get(i, ())
                lps = [math.log(0.99), math.log(0.5 if ok else 0.3)]
                finish, stop = ("length", None) if j == n - 1 else ("stop", (stop_reasons or {}).get(j))
                f.write(json.dumps({"task": task, "index": i, "sample": j, "correct": ok, "boxed": ok and j % 2 == 0,
                                    "finished": finish == "stop", "finish_reason": finish, "stop_reason": stop,
                                    "num_tokens": 2, "token_stats": eval_vllm.token_stats(lps)}) + "\n")
    (d / "summary.json").write_text(json.dumps({"tasks": [task], "num_samples": n, "metrics": {},
                                                "token_stats_margins": list(eval_vllm.TOKEN_STAT_MARGINS)}))


def test_report_metrics(tmp_path):
    # problem 0 never solved, 1 once in the first half, 2 once in the second half, 3 in samples 0..11
    pattern = {1: {0}, 2: {15}, 3: set(range(12))}
    write_task(tmp_path, "r2_sfn_d0", "gsm8k_train", pattern, stop_reasons={1: "\nProblem:"})
    write_task(tmp_path, "r2_sft_d0_B_d0", "gsm8k_train", {i: set(range(16)) for i in range(4)})
    results = rep.collect(tmp_path)
    assert rep.order(results) == [("r2_sfn_d0", "gsm8k_train"), ("r2_sft_d0_B_d0", "gsm8k_train")]
    m = results[("r2_sfn_d0", "gsm8k_train")][1]
    assert m["problems"] == 4 and m["pass@1"] == pytest.approx(14 / 64)
    assert m["boxed_pass@1"] == pytest.approx((1 + 0 + 6) / 64)        # even sample indices only
    assert m["solved"] == pytest.approx(3 / 4)
    mix8 = [0.0, rep.mixed_fraction(16, 1, 8), rep.mixed_fraction(16, 1, 8), rep.mixed_fraction(16, 12, 8)]
    assert m["mix@8"] == pytest.approx(sum(mix8) / 4)
    assert m["answers_per_useful_group@8"] == pytest.approx(8 / (sum(mix8) / 4))
    # pool: solved in samples 0..7 -> problems 1 and 3; on samples 8..15 they have 0 and 4 correct of 8
    assert m["pool_share"] == pytest.approx(2 / 4)
    assert m["pool_mix@8"] == pytest.approx((0.0 + 1.0) / 2) and "pool_mix@16" not in m
    assert m["eos_rate"] == pytest.approx(4 * 14 / 64) and m["stop_string_rate"] == pytest.approx(4 / 64)
    assert m["length_rate"] == pytest.approx(4 / 64)
    assert m["fork_token_fraction"] == pytest.approx(0.5)
    assert m["correct_fork_token_fraction"] == m["wrong_fork_token_fraction"] == pytest.approx(0.5)
    assert m["correct_mean_token_nll"] < m["wrong_mean_token_nll"]
    # the last sample of every problem hit the length limit: "cut", the rest "ended" (problem 2's only correct
    # answer is cut, so 13 correct ended answers: problem 1 sample 0 and problem 3 samples 0..11)
    assert m["cut_token_share"] == pytest.approx(4 / 64) and m["cut_fork_token_fraction"] == pytest.approx(0.5)
    wrong_nll = -(math.log(0.99) + math.log(0.3)) / 2
    right_nll = -(math.log(0.99) + math.log(0.5)) / 2
    assert m["ended_mean_token_nll"] == pytest.approx((13 * right_nll + 47 * wrong_nll) / 60)
    assert m["cut_mean_token_nll"] == pytest.approx((right_nll + 3 * wrong_nll) / 4)
    assert "ended_margin_weight_cv_m-1.2" in m and "cut_margin_weight_cv_m-1.2" in m
    sft = results[("r2_sft_d0_B_d0", "gsm8k_train")][1]
    assert sft["mix@8"] == 0.0 and math.isinf(sft["answers_per_useful_group@8"])
    rep.main(["--root", str(tmp_path)])
    text = (tmp_path / "report.md").read_text()
    assert "| r2_sfn_d0 | gsm8k_train | 4 | 21.9 |" in text and "inf" in text
    header = (tmp_path / "table.csv").read_text().splitlines()[0].split(",")
    assert header[:2] == ["model", "task"] and "pool_mix@8" in header


def test_report_rejects_incomplete_tasks(tmp_path):
    write_task(tmp_path, "m", "gsm8k_train", {}, n=4, problems=2)
    path = tmp_path / "m" / "gsm8k_train" / "gsm8k_train.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError):
        rep.collect(tmp_path)


# ---- launcher and job script ---------------------------------------------------------------------------------
def fake_tree(tmp_path, rungs=("r2",), reference_iters=(100, 8652, 999)):
    out_root, data_root = tmp_path / "ckpts", tmp_path / "data"
    for rung in rungs:
        for _, run, it in zero_phase0.PRETRAINED[rung]:
            d = out_root / "runs" / run / "hf" / f"tpp50_iter{it}"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
    for it in reference_iters:
        d = out_root / "sft" / zero_phase0.REFERENCE[1] / "hf" / f"iter_{it}"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
    for f in zero_phase0.DATA_FILES:
        (data_root / f).parent.mkdir(parents=True, exist_ok=True)
        (data_root / f).write_text("x")
    return out_root, data_root


def test_launcher_plan(tmp_path):
    out_root, data_root = fake_tree(tmp_path)
    graph = list(zero_phase0.jobs(["r2"], out_root, "polaris_idle", 8))
    assert [name for name, *_ in graph] == ["r2_sfn_d0", "r2_sfn_f0.02", "r2_sfn_f0.05", "r2_sfn_r0.02",
                                           "r2_sfn_r0.05", "r2_sft_d0_B_d0"]
    for name, deps, env, options in graph:
        assert deps == [] and "--gpus-per-node=1" in options and "--qos=polaris_idle" in options
        assert options[-1] == "srun --ntasks=1 ht-run bash ladder/rl/zero_phase0_stage.sh"
        assert env["OUT_DIR"].endswith(f"logs/zero_rl_phase0/{name}")
    assert graph[0][2]["MODEL"].endswith("runs/llama3_r2_muon_lr2e-3_sfn_d0/hf/tpp50_iter27500")
    assert graph[3][2]["MODEL"].endswith("runs/llama3_r2_muon_lr2e-3_sfn_rev_d0.02/hf/tpp50_iter27500")
    assert graph[0][2]["TASKS"] == "gsm8k_train gsm8k_train_fewshot"
    ref = graph[-1][2]
    assert ref["MODEL"].endswith("_ep3_B_d0/hf/iter_8652") and ref["TASKS"] == "gsm8k_train countdown_rl_validation"
    assert zero_phase0.missing_models(env["MODEL"] for *_, env, _ in graph) == []
    assert zero_phase0.missing_data(data_root) == []
    r1 = [name for name, *_ in zero_phase0.jobs(["r2", "r1"], out_root, "q", 8)]
    assert len(r1) == 11 and r1[5] == "r1_plain" and r1[-1] == "r2_sft_d0_B_d0"
    assert zero_phase0.missing_models(env["MODEL"] for *_, env, _ in zero_phase0.jobs(["r1"], out_root, "q", 8))
    assert zero_phase0.labels()[:5] == r1[:5] and zero_phase0.labels()[-1] == "r2_sft_d0_B_d0"


def test_launcher_submit_checks(tmp_path, monkeypatch, capsys):
    out_root, data_root = fake_tree(tmp_path)
    submitted = []
    import ladder.margin.run_r2_margin_matrix as matrix

    monkeypatch.setattr(matrix, "submit_jobs", lambda *a, **k: submitted.append((a, k)))
    monkeypatch.chdir(tmp_path)
    base = ["--out-root", str(out_root), "--data-root", str(data_root)]
    zero_phase0.main(base)                                      # plan only
    assert submitted == [] and "MISSING" not in capsys.readouterr().err
    zero_phase0.main(base + ["--submit"])
    (graph, env, case, prefix), kwargs = submitted[0]
    assert len(graph) == 6 and prefix == "zr0-" and case == Path("logs/zero_rl_phase0")
    assert env["DATA_ROOT"] == str(data_root) and env["NUM_SAMPLES"] == "64" and env["MAX_PROBLEMS"] == "1024"
    assert env["VLLM_PYTHON"].endswith("envs/vllm/bin/python") and kwargs == {"retry_failed": False}
    # a missing model blocks submission unless skipped; missing data always blocks
    with pytest.raises(SystemExit):
        zero_phase0.main(base + ["--rungs", "r1", "--submit"])
    zero_phase0.main(base + ["--rungs", "r2", "r1", "--submit", "--skip-missing"])
    assert len(submitted[-1][0][0]) == 6
    (data_root / zero_phase0.DATA_FILES[0]).unlink()
    with pytest.raises(SystemExit):
        zero_phase0.main(base + ["--submit", "--skip-missing"])
    assert "MISSING" in capsys.readouterr().err and len(submitted) == 2


def test_stage_script_dry_run(tmp_path):
    out = tmp_path / "out"
    (out / "gsm8k_train_fewshot").mkdir(parents=True)
    (out / "gsm8k_train_fewshot" / "summary.json").write_text("{}")
    env = {**os.environ, "DRY_RUN": "1", "MODEL": "/m", "OUT_DIR": str(out), "DATA_ROOT": "/d", "VLLM_PYTHON": "/py",
           "TASKS": "gsm8k_train gsm8k_train_fewshot countdown_rl_validation"}
    for key in ("NUM_SAMPLES", "MAX_PROBLEMS", "SEED", "FORCE"):
        env.pop(key, None)
    text = subprocess.check_output(["bash", "ladder/rl/zero_phase0_stage.sh"], cwd=REPO, env=env, text=True)
    cmds = [shlex.split(line[2:]) for line in text.splitlines() if line.startswith("+ ")]
    assert len(cmds) == 2 and "gsm8k_train_fewshot/summary.json exists" in text
    gsm, cd = cmds
    for cmd, task in ((gsm, "gsm8k_train"), (cd, "countdown_rl_validation")):
        assert cmd[:2] == ["/py", "ladder/sft/eval/eval_vllm.py"]
        flags = {f: cmd[cmd.index(f) + 1] for f in ("--model", "--tasks", "--num-samples", "--max-problems",
                                                    "--temperature", "--top-p", "--seed", "--output-dir")}
        assert flags == {"--model": "/m", "--tasks": task, "--num-samples": "64", "--max-problems": "1024",
                         "--temperature": "1", "--top-p": "1", "--seed": "1234", "--output-dir": f"{out}/{task}"}
        assert "--token-stats" in cmd and "--no-greedy" in cmd and "--resume" in cmd
    assert "--max-total-tokens" not in gsm and cd[cd.index("--max-total-tokens") + 1] == "512"
    env["FORCE"] = "1"
    text = subprocess.check_output(["bash", "ladder/rl/zero_phase0_stage.sh"], cwd=REPO, env=env, text=True)
    assert sum(line.startswith("+ ") for line in text.splitlines()) == 3
