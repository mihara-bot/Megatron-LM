"""CPU tests for ladder/sft/eval/plot_frontier.py (pass@1 vs solution diversity over sampling temperatures).

    python -m pytest ladder/tests/test_sft_frontier.py -p no:cacheprovider -o addopts=""

Needs numpy (the end-to-end test also matplotlib); the Megatron environment has both. The eval results are synthetic,
in the layout ladder/sft/eval.sh writes.
"""
import csv
import json
import math
import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ladder" / "sft" / "eval"))

import plot_frontier as pf  # noqa: E402

PRE = "llama3_r1_muon_lr2.8e-3"
PLAIN = f"{PRE}_tpp50_sft_omi2_500k_ep10"
PLAIN_B = f"{PLAIN}_B_rev_d0.02"
HFN = f"{PRE}_hfn_d0.02_tpp50_sft_omi2_500k_ep10"


def row(index, sample, correct, text, extracted, task="gsm8k"):
    return {"task": task, "index": index, "sample": sample, "num_tokens": 10, "finished": True,
            "extracted": extracted, "boxed": True, "correct": correct, "text": text, "gold": "7"}


def test_signatures():
    a = row(0, 0, True, "3 + 4 = 7, so the answer is \\boxed{7}.", "7")
    b = row(0, 1, True, "We add: 3 + 4 = 7. Answer \\boxed{7}", "7")              # same numbers, other words
    c = row(0, 2, True, "4 + 3 = 7, so \\boxed{7}", "7")                            # other order
    d = row(0, 3, True, "1,000 - 993 = 7 \\boxed{7}", "7")                          # thousands comma
    assert pf.solution_signature("gsm8k", a) == pf.solution_signature("gsm8k", b) == ("3", "4", "7", "7")
    assert pf.solution_signature("gsm8k", c) != pf.solution_signature("gsm8k", a)
    assert pf.result_signature("gsm8k", c) == pf.result_signature("gsm8k", a) == frozenset([7.0])
    assert pf.solution_signature("gsm8k", d) == ("1000", "993", "7", "7")
    e = row(0, 0, True, "x = 2.50 and y = $3", "5", task="math500")
    assert pf.result_signature("math500", e) == frozenset([2.5, 3.0])
    cd = row(0, 0, True, "...", "(8 + 2) * 3", task="countdown")
    same = row(0, 1, True, "...", "3 * (2 + 8)", task="countdown")       # operand order does not count
    other = row(0, 2, True, "...", "8 * 3 + 2 * 3", task="countdown")    # distributed: another solution
    for task in ("countdown", "countdown_sft", "countdown_multi"):
        assert pf.solution_signature(task, cd) == pf.solution_signature(task, same) == ("P(*3,*S(+2,+8))",)
        assert pf.solution_signature(task, other) != pf.solution_signature(task, cd)
        assert pf.result_signature(task, cd) == frozenset(["P(*3,*S(+2,+8))"])
    assert pf.solution_signature("countdown", row(0, 3, True, "...", "8 +* 2", task="countdown")) == ("8+*2",)


def test_problem_metrics():
    rows = [row(0, 0, True, "3 + 4 = 7 \\boxed{7}", "7"),
            row(0, 1, True, "3 + 4 = 7 so \\boxed{7}", "7"),
            row(0, 2, True, "4 + 3 = 7 \\boxed{7}", "7"),
            row(0, 3, False, "3 * 4 = 12 \\boxed{12}", "12")]
    names = pf.metric_names(4)
    assert names == ["pass@1", "pass@2", "pass@4", "maj@4", "sol", "res", "ans", "wrong", "cover"]
    v = dict(zip(names, pf.problem_metrics("gsm8k", rows, "gsm8k")))
    assert v["pass@1"] == pytest.approx(0.75)
    assert v["pass@4"] == 1.0
    assert v["maj@4"] == 1.0
    assert v["sol"] == 2          # (3,4,7,7) twice, (4,3,7,7) once
    assert v["res"] == 1          # {7} for all three
    assert v["ans"] == 2 and v["wrong"] == 1
    assert math.isnan(v["cover"])                                    # not a countdown task


def test_countdown_coverage():
    gold = json.dumps({"nums": [8, 3, 6, 2], "target": 30}, sort_keys=True)
    total = pf.countdown_solution_count(gold)
    assert total >= 3                                                # (8+2)*(6-3), 3*(8*2-6), 3*(6+8/2), ...
    def cd(i, eq, ok=True):
        r = row(0, i, ok, "...", eq, task="countdown_multi")
        r["gold"] = gold
        return r
    rows = [cd(0, "(8 + 2) * (6 - 3)"), cd(1, "(6 - 3) * (2 + 8)"), cd(2, "3 * (8 * 2 - 6)"), cd(3, "8 * 3", False)]
    v = dict(zip(pf.metric_names(4), pf.problem_metrics("countdown_multi", rows, "countdown")))
    assert v["sol"] == 2 and v["cover"] == pytest.approx(2 / total)


def test_interp_and_gap():
    curve = [(1.0, 0.5), (2.0, 0.4), (3.0, 0.3)]           # (x, y): diversity up, accuracy down
    dy, dx = pf.frontier_gap((2.5, 0.4), curve)
    assert dy == pytest.approx(0.4 - 0.35)
    assert dx == pytest.approx(2.5 - 2.0)
    dy, dx = pf.frontier_gap((3.5, 0.4), curve)              # x outside the curve: no extrapolation
    assert math.isnan(dy) and dx == pytest.approx(1.5)
    assert math.isnan(pf.interp_or_nan(1.0, [1.0], [0.5]))   # one point is no curve
    assert pf.interp_or_nan(2.0, [3.0, 1.0], [0.3, 0.5]) == pytest.approx(0.4)   # unsorted input


def test_pareto_drops_folded_points():
    # T = 0.4, 0.6, 0.8, 1.0, 1.2 of a real run: at T = 1.2 the curve folds back (fewer correct samples).
    curve = [(4.75, .3195), (6.47, .3159), (7.64, .3075), (8.11, .2853), (7.00, .2222)]
    assert pf.pareto(curve) == sorted(curve[:4])
    # Against the envelope, x = 7.2 lies between T = 0.6 and 0.8 (not between the folded T = 1.2 and T = 0.8).
    dy, _ = pf.frontier_gap((7.20, .3165), curve)
    assert dy == pytest.approx(.3165 - (.3159 + (.3075 - .3159) * (7.20 - 6.47) / (7.64 - 6.47)))
    # Equal y below the envelope's lowest point: no comparison.
    assert math.isnan(pf.frontier_gap((7.0, .25), curve)[1])
    assert pf.pareto([(1.0, .5), (1.0, .5)]) == [(1.0, .5)]          # duplicates count once


def test_partner_of():
    names = [PLAIN, PLAIN_B, HFN, f"{HFN}_B_d0.05"]
    assert pf.partner_of(PLAIN_B, names) == PLAIN
    assert pf.partner_of(f"{HFN}_B_d0.05", names) == HFN
    assert pf.partner_of(PLAIN, names) is None
    assert pf.partner_of(f"{PRE}_sfn_d0.02_tpp50_sft_omi2_500k_ep10_B_rev_d0.02", names) is None   # no partner


def test_labels_mark_protocol_b():
    infos = [pf.pp.parse_run_name(n, ["adamw"]) for n in (PLAIN, PLAIN_B, HFN)]
    labels = pf.frontier_labels(infos)
    assert labels[PLAIN] == "Baseline"
    assert labels[PLAIN_B] == "Baseline, SFT margin rev $d$=0.02"
    assert labels[HFN] == "HFN ($d$=0.02)"
    assert pf.frontier_labels(infos, {PLAIN: "A"})[PLAIN] == "A"
    styles = pf.frontier_styles(infos, labels)
    assert styles[PLAIN]["color"] == pf.pp.FAMILY_COLORS["plain"] and styles[PLAIN]["linestyle"] == "-"
    assert styles[PLAIN_B]["color"] == pf.pp.SFT_REVERSE_COLORS["plain"]     # reverse SFT margin: warm
    assert styles[PLAIN_B]["hollow"] and styles[PLAIN_B]["linestyle"] != "-"
    assert styles[HFN]["color"] == pf.pp.FAMILY_COLORS["hfn"]


def write_eval(root, run, name, temperature, quality, spread, tasks=("gsm8k", "math500"), problems=40, n=8,
               seed=0, max_problems=0):
    """<root>/<run>/<name>/{<task>.jsonl, summary.json}. Correct samples pick one of `spread` solution paths."""
    out = root / run / name
    out.mkdir(parents=True)
    rng = random.Random(f"{seed}:{run}:{name}")
    metrics = {}
    for task in tasks:
        rows = []
        correct_total = 0
        for i in range(problems):
            p = quality * (0.3 + 0.7 * (i + 1) / problems)
            for s in range(-1, n):
                ok = rng.random() < p
                if ok:
                    path = rng.randrange(spread)
                    text = f"{path} + {7 - path} = 7, so \\boxed{{7}}"
                    rows.append(row(i, s, True, text, "7", task))
                else:
                    wrong = rng.choice(["5", "6", "9"])
                    rows.append(row(i, s, False, f"2 + {wrong} = x \\boxed{{{wrong}}}", wrong, task))
                correct_total += ok and s >= 0
        with open(out / f"{task}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        metrics[f"{task}/pass@1"] = correct_total / (problems * n)
        metrics[f"{task}/num_problems"] = problems
    with open(out / "summary.json", "w") as f:
        json.dump({"metrics": metrics, "num_samples": n, "max_problems": max_problems, "temperature": temperature,
                   "top_p": 0.95, "seed": 1234, "tasks": list(tasks)}, f)


def make_sweep(root):
    # A: accuracy falls and diversity rises with T; B: same accuracy at T, more solution paths.
    for t, q, s in ((0.6, 0.8, 2), (1.0, 0.6, 4), (1.2, 0.5, 5)):
        suffix = "" if t == 0.6 else ("_T1" if t == 1.0 else f"_gsm8k_math500_T{t:g}")
        write_eval(root, PLAIN, f"iter_100{suffix}", t, q, s)
        write_eval(root, PLAIN_B, f"iter_100{suffix}", t, q, s + 2)
    write_eval(root, PLAIN, "iter_50", 0.6, 0.3, 1)                            # older checkpoint: ignored
    write_eval(root, PLAIN, "iter_100_p10", 0.8, 0.9, 1, max_problems=10)    # subset eval: ignored


def test_temperature_evals(tmp_path):
    make_sweep(tmp_path)
    it, temps = pf.temperature_evals(str(tmp_path / PLAIN), "latest", ["gsm8k", "math500"])
    assert it == 100
    assert sorted(temps) == [0.6, 1.0, 1.2]
    assert temps[1.2]["gsm8k"].endswith("iter_100_gsm8k_math500_T1.2")
    it, temps = pf.temperature_evals(str(tmp_path / PLAIN), "50", ["gsm8k"])
    assert it == 50 and list(temps) == [0.6]


def test_main_end_to_end(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    make_sweep(tmp_path)
    out = pf.main(["--eval-root", str(tmp_path), "--runs", f"{PRE}_*", "--ci-iters", "50",
                   "--out", str(tmp_path / "plots" / "fr")])
    for ext in ("pdf", "png", "csv"):
        assert Path(f"{out}.{ext}").is_file()
    with open(f"{out}.csv") as f:
        points = list(csv.DictReader(f))
    assert len(points) == 2 * 3 * 2                       # runs x temperatures x tasks
    by = {(r["run"], float(r["temperature"]), r["task"]): r for r in points}
    assert float(by[(PLAIN_B, 0.6, "gsm8k")]["sol"]) > float(by[(PLAIN, 0.6, "gsm8k")]["sol"])
    with open(f"{out}_gap.csv") as f:
        gaps = list(csv.DictReader(f))
    assert {g["run"] for g in gaps} == {PLAIN_B} and {g["vs"] for g in gaps} == {PLAIN}
    assert len(gaps) == 3 * 3 * 2                         # B temperatures x x-metrics x tasks
    for g in gaps:                                        # dominated points carry no gap
        assert g["dominated"] in ("True", "False")
        if g["dominated"] == "True":
            assert g["dy"] == "" and g["dx"] == ""
    printed = capsys.readouterr().out
    assert "frontier gaps" in printed
