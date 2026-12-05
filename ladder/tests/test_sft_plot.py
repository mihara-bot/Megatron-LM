"""CPU tests for ladder/sft/eval/plot_passk.py (pass@k / maj@k curves of the offline SFT eval).

    python -m pytest ladder/tests/test_sft_plot.py -p no:cacheprovider -o addopts=""

Needs numpy (the end-to-end test also matplotlib); the Megatron environment has both. The eval results are synthetic,
in the layout ladder/sft/eval.sh writes, with summary.json metrics from eval_vllm.summarize.
"""
import csv
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ladder" / "sft"))
sys.path.insert(0, str(REPO / "ladder" / "sft" / "eval"))

import eval_vllm  # noqa: E402
import plot_passk as pp  # noqa: E402

PRE = "llama3_r1_muon_lr2.8e-3"
PLAIN = f"{PRE}_tpp50_sft_omi2_500k_ep10"
HFN = f"{PRE}_hfn_d0.02_tpp50_sft_omi2_500k_ep10"
SFN = f"{PRE}_sfn_d0.02_tpp50_sft_omi2_500k_ep10"
GRADERS = {"gsm8k": "gsm8k", "countdown": "countdown"}


def completion(task, index, sample, p_correct, rng):
    """One eval_vllm result row: correct with probability p_correct, else a wrong answer from a small pool, or no
    boxed answer at all."""
    correct = rng.random() < p_correct
    unboxed = not correct and rng.random() < 0.2
    if task == "countdown":
        wrong = rng.choice(["1 + 2", "2+1", "3 * 4"])
    else:
        wrong = rng.choice(["7", "7.0", "1,000", "\\$12"])
    return {"task": task, "index": index, "sample": sample, "num_tokens": 10 + sample, "finished": not unboxed,
            "extracted": None if unboxed else ("42" if correct else wrong), "boxed": not unboxed,
            "correct": correct, "text": "...", "gold": "42"}


def write_eval(run_dir, name, tasks, quality, num_samples=8, problems=12, seed=0, max_problems=0,
               temperature=0.6):
    """<run_dir>/<name>/{<task>.jsonl, summary.json}; problem i is solved with probability quality * (i + 1) / P."""
    out = run_dir / name
    out.mkdir(parents=True)
    rng = random.Random(f"{seed}:{run_dir.name}:{name}")
    results, probs = [], {}
    for task in tasks:
        probs[task] = [SimpleNamespace(index=i) for i in range(problems)]
        rows = []
        for i in range(problems):
            p = min(1.0, quality * (i + 1) / problems)
            rows += [completion(task, i, s, p, rng) for s in range(-1, num_samples)]
        with open(out / f"{task}.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        results += rows
    metrics = eval_vllm.summarize(results, probs, num_samples=num_samples, greedy=True)
    summary = {"metrics": metrics, "model": f"/x/{run_dir.name}/hf/{name}", "backend": "vllm", "vllm_version": "0.28.0",
               "num_samples": num_samples, "greedy": True, "max_problems": max_problems, "temperature": temperature,
               "top_p": 0.95, "seed": 1234, "tasks": list(tasks)}
    (out / "summary.json").write_text(json.dumps(summary))
    return metrics


@pytest.fixture
def eval_root(tmp_path):
    root = tmp_path / "sft_evals"
    for run, quality in ((PLAIN, 0.5), (HFN, 0.7), (SFN, 0.6)):
        for it in (1602, 3204):
            write_eval(root / run, f"iter_{it}", ["gsm8k", "countdown"], quality * it / 3204)
    # quick subset (eval.sh MAX_PROBLEMS / NUM_SAMPLES): never used
    write_eval(root / PLAIN, "iter_3204_gsm8k_n4_p6", ["gsm8k"], 0.0, num_samples=4, problems=6, max_problems=6)
    write_eval(root / HFN, "iter_9999_gsm8k_n4_p6", ["gsm8k"], 0.0, num_samples=4, problems=6, max_problems=6)
    # pre-SFT reference
    write_eval(root / PRE, "tpp50_iter17500", ["gsm8k", "countdown"], 0.05)
    return root


# ---- run names ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,family,d,stage,fields", [
    (PLAIN, "plain", None, "sft", {"pretrain": PRE, "start": "tpp50", "sft_data": "omi2_500k_ep10"}),
    (HFN, "hfn", 0.02, "sft", {"pretrain": PRE, "start": "tpp50", "sft_data": "omi2_500k_ep10"}),
    (f"{PRE}_hfn_d0.02", "hfn", 0.02, "pre", {"pretrain": PRE}),
    (PRE, "plain", None, "pre", {"pretrain": PRE}),
    ("llama3_r2_muon_lr2e-3_sfn_rev_d0.05_s30_t1e-2_tpp100_sft_omi2_50k_B_rev_d0.02_adamw", "reverse_sfn", 0.05,
     "sft", {"pretrain": "llama3_r2_muon_lr2e-3", "head_extra": "s30 t1e-2", "start": "tpp100", "sft_data": "omi2_50k",
             "sft_loss": "SFT margin rev $d$=0.02", "sft_opt": "SFT adamw"}),
    ("qwen3_r1_tied_adamw_lr1.4e-3_nfn_d0_main_sft_omi2_500k_ep10_B_d0", "nfn", 0.0, "sft",
     {"pretrain": "qwen3_r1_tied_adamw_lr1.4e-3", "start": "main", "sft_data": "omi2_500k_ep10",
      "sft_loss": "SFT margin $d$=0"}),
    ("Qwen3-0.6B", "other", None, "other", {}),
])
def test_parse_run_name(name, family, d, stage, fields):
    info = pp.parse_run_name(name, ["adamw"])
    assert (info.family, info.d, info.stage, info.fields) == (family, d, stage, fields)


def test_labels_and_styles():
    names = [PLAIN, HFN, SFN, f"{PRE}_hfn_d0.02", "llama3_r2_muon_lr2e-3_hfn_d0.02_tpp50_sft_omi2_500k_ep10"]
    infos = sorted((pp.parse_run_name(n, ["adamw"]) for n in names), key=pp.run_sort_key)
    assert [i.name for i in infos][:3] == [PLAIN, HFN, SFN]          # SFT runs first, then by pretraining run
    labels = pp.run_labels(infos)
    assert labels[PLAIN] == f"Baseline, {PRE}"                       # the pretraining run differs between runs
    assert labels[HFN] == f"HFN ($d$=0.02), {PRE}"
    assert labels[f"{PRE}_hfn_d0.02"] == f"HFN ($d$=0.02), {PRE}, pre-SFT"
    same_rung = [i for i in infos if i.fields["pretrain"] == PRE]
    labels = pp.run_labels(same_rung, {SFN: "my sfn"})
    assert (labels[PLAIN], labels[HFN], labels[SFN]) == ("Baseline", "HFN ($d$=0.02)", "my sfn")
    styles = pp.run_styles(infos, pp.run_labels(infos))
    r2 = "llama3_r2_muon_lr2e-3_hfn_d0.02_tpp50_sft_omi2_500k_ep10"
    assert styles[HFN]["color"] == pp.FAMILY_COLORS["hfn"] and styles[PLAIN]["color"] == pp.FAMILY_COLORS["plain"]
    assert styles[r2]["color"] not in (pp.FAMILY_COLORS["hfn"],)      # look-alike of HFN: lighter tint
    assert styles[f"{PRE}_hfn_d0.02"]["color"] == pp.FAMILY_COLORS["hfn"] and styles[f"{PRE}_hfn_d0.02"]["hollow"]


def test_run_color_cool_forward_warm_reverse():
    def color(name):
        return pp.run_color(pp.parse_run_name(name, ["adamw"]))
    cool = {pp.FAMILY_COLORS[f] for f in ("hfn", "sfn", "nfn")}
    warm = {pp.FAMILY_COLORS[f] for f in ("reverse_hfn", "reverse_sfn", "reverse_nfn")}
    warm |= set(pp.SFT_REVERSE_COLORS.values())
    assert not cool & warm and pp.FAMILY_COLORS["plain"] not in cool | warm
    assert color(PLAIN) == pp.FAMILY_COLORS["plain"]
    assert color(HFN) == pp.FAMILY_COLORS["hfn"] and color(SFN) == pp.FAMILY_COLORS["sfn"]
    assert color(f"{PRE}_hfn_rev_d0.02_tpp50_sft_omi2_500k_ep10") == pp.FAMILY_COLORS["reverse_hfn"]
    # protocol B with a reverse SFT margin is warm, by pretraining head; a forward SFT margin keeps the head color
    assert color(f"{PLAIN}_B_rev_d0.02") == pp.SFT_REVERSE_COLORS["plain"]
    assert color(f"{HFN}_B_rev_d0.02") == pp.SFT_REVERSE_COLORS["hfn"]
    assert color(f"{SFN}_B_d0.02") == pp.FAMILY_COLORS["sfn"]
    assert pp.parse_run_name(f"{HFN}_B_rev_d0.02", ["adamw"]).sft_margin == "reverse"
    assert pp.parse_run_name(f"{HFN}_B_d0.02", ["adamw"]).sft_margin == "forward"
    assert pp.parse_run_name(HFN, ["adamw"]).sft_margin is None
    # look-alikes are keyed by color: a B-rev run does not tint its A partner's color
    infos = [pp.parse_run_name(n, ["adamw"]) for n in (HFN, f"{HFN}_B_rev_d0.02")]
    styles = pp.run_styles(infos, {i.name: i.name for i in infos})
    assert styles[HFN]["color"] == pp.FAMILY_COLORS["hfn"]
    assert styles[f"{HFN}_B_rev_d0.02"]["color"] == pp.SFT_REVERSE_COLORS["hfn"]


def test_legend_grouped_cool_row_then_warm_row():
    pytest.importorskip("matplotlib")
    names = [PLAIN, HFN, f"{PRE}_hfn_rev_d0.02_tpp50_sft_omi2_500k_ep10", SFN,
             f"{PRE}_sfn_rev_d0.02_tpp50_sft_omi2_500k_ep10"]
    infos = [pp.parse_run_name(n, ["adamw"]) for n in names]
    labels = ["Baseline", "HFN", "Reverse HFN", "SFN", "Reverse SFN"]
    _, out, ncol = pp.legend_grouped(labels, labels, [pp.is_reverse(i) for i in infos],
                                     [pp.partner_key(i) for i in infos], max_cols=4)
    # rows [Baseline, HFN, SFN] / [-, Reverse HFN, Reverse SFN], in matplotlib's column-major fill order
    assert ncol == 3 and out == ["Baseline", "", "HFN", "Reverse HFN", "SFN", "Reverse SFN"]
    # protocol B partners line up under their A runs
    names = [PLAIN, f"{PLAIN}_B_rev_d0.02", HFN, f"{HFN}_B_rev_d0.02"]
    infos = [pp.parse_run_name(n, ["adamw"]) for n in names]
    _, out, ncol = pp.legend_grouped(names, names, [pp.is_reverse(i) for i in infos],
                                     [pp.partner_key(i) for i in infos], max_cols=4)
    assert ncol == 2 and out == [PLAIN, f"{PLAIN}_B_rev_d0.02", HFN, f"{HFN}_B_rev_d0.02"]
    # no reverse runs: one sequence
    _, out, ncol = pp.legend_grouped(["a", "b"], ["a", "b"], [False, False], [1, 2], max_cols=4)
    assert ncol == 2 and out == ["a", "b"]


# ---- eval results ---------------------------------------------------------------------------------
def test_load_run_selects_full_evals(eval_root):
    assert pp.discover_runs(str(eval_root)) == sorted([PLAIN, HFN, SFN, PRE])
    assert pp.select_runs(pp.discover_runs(str(eval_root)), ["*_sft_*"]) == sorted([PLAIN, HFN, SFN])
    it, tasks = pp.load_run(str(eval_root / PLAIN))
    assert it == 3204 and sorted(tasks) == ["countdown", "gsm8k"]
    assert tasks["gsm8k"]["dir"].endswith("iter_3204") and tasks["gsm8k"]["num_samples"] == 8
    assert sorted(tasks["gsm8k"]["passk"]) == [1, 2, 4, 8]
    assert pp.load_run(str(eval_root / HFN))[0] == 3204              # the subset of iteration 9999 does not count
    assert pp.load_run(str(eval_root / PLAIN), "1602")[1]["gsm8k"]["dir"].endswith("iter_1602")
    assert pp.load_run(str(eval_root / PLAIN), "4806") is None
    assert pp.load_run(str(eval_root / PRE))[0] == 17500


def test_task_reeval_replaces_task(eval_root):
    write_eval(eval_root / PLAIN, "iter_3204_countdown", ["countdown"], 0.9, seed=1)
    os.utime(eval_root / PLAIN / "iter_3204_countdown" / "summary.json", (2e9, 2e9))
    write_eval(eval_root / PLAIN, "iter_3204_gsm8k_n4", ["gsm8k"], 0.9, num_samples=4)   # fewer samples: ignored
    it, tasks = pp.load_run(str(eval_root / PLAIN))
    assert it == 3204
    assert tasks["countdown"]["dir"].endswith("iter_3204_countdown")
    assert tasks["gsm8k"]["dir"].endswith("iter_3204") and tasks["gsm8k"]["num_samples"] == 8


def test_temperatures_do_not_mix(eval_root):
    write_eval(eval_root / PLAIN, "iter_3204_T1", ["gsm8k", "countdown"], 0.9, temperature=1.0)
    write_eval(eval_root / PLAIN, "iter_4806_T1", ["gsm8k"], 0.9, temperature=1.0)
    os.utime(eval_root / PLAIN / "iter_3204_T1" / "summary.json", (2e9, 2e9))
    it, tasks = pp.load_run(str(eval_root / PLAIN))
    assert it == 3204 and all(r["dir"].endswith("iter_3204") for r in tasks.values())
    it, tasks = pp.load_run(str(eval_root / PLAIN), "3204", 1.0)
    assert it == 3204 and all(r["dir"].endswith("iter_3204_T1") for r in tasks.values())
    assert pp.load_run(str(eval_root / PLAIN), temperature=1.0)[0] == 4806
    assert pp.load_run(str(eval_root / HFN), temperature=1.0) is None


def test_per_problem_passk_matches_summary(eval_root):
    _, tasks = pp.load_run(str(eval_root / HFN))
    for task, rec in tasks.items():
        samples = pp.read_samples(os.path.join(rec["dir"], f"{task}.jsonl"), GRADERS[task])
        ks = sorted(rec["passk"])
        matrix = pp.per_problem_passk(samples, ks)
        assert matrix.shape == (12, len(ks))
        assert np.allclose(matrix.mean(axis=0), [rec["passk"][k] for k in ks])


def test_answer_key():
    row = {"correct": False, "finished": True, "boxed": True}

    def key(grader, extracted, **kw):
        return pp.answer_key(grader, {**row, "extracted": extracted, **kw})

    assert key("gsm8k", "42", correct=True) == pp.CORRECT
    assert key("gsm8k", "\\$1,000") == key("gsm8k", "1000.0")                 # numbers compared by value
    assert key("math", "0.5") == key("math", "1/2")
    assert key("math", "x + 1") == key("math", "x+1")
    assert key("countdown", "1 + 2") != key("countdown", "2 + 1")             # equations are not canonicalized
    assert key("gsm8k", "7", finished=False) is None                          # no vote: truncated or not boxed
    assert key("gsm8k", "7", boxed=False) is None


def test_maj_at_k():
    C = pp.CORRECT
    rng = random.Random(0)
    assert pp.maj_at_k([C, C, "a"], [3], 10, rng) == [1.0]
    assert pp.maj_at_k([C, "a", "a"], [3], 10, rng) == [0.0]
    assert pp.maj_at_k([C, "a", None, None], [4], 10, rng) == [0.5]           # tie; no-answer samples do not vote
    assert pp.maj_at_k([None, None], [2], 10, rng) == [0.0]
    assert pp.maj_at_k([C, "a", "b", "c"], [1], 10, rng) == [0.25]           # maj@1 = pass@1
    keys = [C, "a", "a", C, "b", None, C, "a"]
    assert 0.0 < pp.maj_at_k(keys, [4], 400, random.Random(1))[0] < 1.0
    samples = {i: [(k == C, k) for k in keys] for i in range(5)}
    a = pp.per_problem_maj(samples, [1, 2, 4, 8], 50, 0, "gsm8k")
    b = pp.per_problem_maj(samples, [1, 2, 4, 8], 50, 0, "gsm8k")
    assert np.array_equal(a, b)                                                 # the same subsets for every run
    assert np.allclose(a[:, 0], 3 / 8)


def test_bootstrap_is_paired():
    x = np.random.default_rng(0).random((30, 3))
    assert np.array_equal(pp.bootstrap_draws(x, 200), pp.bootstrap_draws(x.copy(), 200))
    d = pp.bootstrap_draws(x + 0.1, 200) - pp.bootstrap_draws(x, 200)
    assert np.allclose(d, 0.1)                                                  # a constant shift has no spread


# ---- end to end ------------------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_plot_end_to_end(eval_root, tmp_path):
    pytest.importorskip("matplotlib")
    out = pp.main(["--eval-root", str(eval_root), "--tasks", "gsm8k", "countdown", "--average-exclude",
                   "--delta", "--ci", "--ci-iters", "50", "--maj", "--maj-draws", "5", "--dpi", "50",
                   "--out", str(tmp_path / "fig")])
    assert out == str(tmp_path / "fig")
    for ext in ("pdf", "png", "csv"):
        assert (tmp_path / f"fig.{ext}").stat().st_size > 0
    rows = read_csv(tmp_path / "fig.csv")
    assert {r["run"] for r in rows} == {PLAIN, HFN, SFN}                    # default: SFT runs, no pre-SFT
    passk = {(r["run"], r["task"], int(r["k"])): float(r["value"]) for r in rows if r["metric"] == "pass_at_k"}
    _, tasks = pp.load_run(str(eval_root / HFN))
    assert passk[(HFN, "gsm8k", 8)] == pytest.approx(tasks["gsm8k"]["passk"][8])
    avg = (tasks["gsm8k"]["passk"][1] + tasks["countdown"]["passk"][1]) / 2
    assert passk[(HFN, "average", 1)] == pytest.approx(avg)
    delta = [r for r in rows if r["metric"] == "pass_at_k_delta_vs_ref"]
    assert {r["run"] for r in delta} == {HFN, SFN} and {r["ref"] for r in delta} == {PLAIN}
    d = {(r["run"], r["task"], int(r["k"])): float(r["value"]) for r in delta}
    assert d[(HFN, "gsm8k", 1)] == pytest.approx(passk[(HFN, "gsm8k", 1)] - passk[(PLAIN, "gsm8k", 1)])
    assert all(float(r["ci_low"]) <= float(r["value"]) + 1e-9 <= float(r["ci_high"]) + 2e-9 for r in rows
               if r["metric"] == "pass_at_k")
    maj = {(r["run"], r["task"], int(r["k"])): float(r["value"]) for r in rows if r["metric"] == "maj_at_k"}
    assert maj[(HFN, "gsm8k", 1)] == pytest.approx(passk[(HFN, "gsm8k", 1)])   # maj@1 = pass@1
    assert {int(r["k"]) for r in rows} == {1, 2, 4, 8}


def test_plot_iteration_and_pre_sft(eval_root, tmp_path):
    pytest.importorskip("matplotlib")
    pp.main(["--eval-root", str(eval_root), "--runs", "*_sft_*", PRE, "--iter", "1602", "--tasks", "gsm8k",
             "--dpi", "50", "--out", str(tmp_path / "fig")])
    rows = read_csv(tmp_path / "fig.csv")
    its = {r["run"]: r["iteration"] for r in rows}
    assert its == {PLAIN: "1602", HFN: "1602", SFN: "1602", PRE: "17500"}    # --iter leaves pre-SFT at its latest
    assert {r["label"] for r in rows if r["run"] == PRE} == {"Baseline, pre-SFT"}


def test_delta_needs_a_unique_reference(eval_root, tmp_path):
    pytest.importorskip("matplotlib")
    with pytest.raises(SystemExit):
        pp.main(["--eval-root", str(eval_root), "--runs", HFN, SFN, "--delta", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        pp.main(["--eval-root", str(eval_root), "--delta", "--ref", "*_d0.02_*", "--out", str(tmp_path / "x")])
    pp.main(["--eval-root", str(eval_root), "--runs", HFN, SFN, "--delta", "--ref", "*_sfn_*", "--tasks", "gsm8k",
             "--dpi", "50", "--out", str(tmp_path / "y")])
    assert {r["ref"] for r in read_csv(tmp_path / "y.csv") if r["ref"]} == {SFN}
