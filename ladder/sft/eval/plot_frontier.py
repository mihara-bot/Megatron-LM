#!/usr/bin/env python3
"""Quality-diversity frontier of SFT models: pass@1 against solution diversity over sampling temperatures.

GSM8K and MATH have one right final answer, so pass@k cannot see how a model spreads its probability over different
correct solutions, which is what a token margin changes (ladder/toy: a reverse margin flattens the distribution over
the valid continuations; in SFT it only matters when the data has several solutions per problem). Raising the
temperature also adds diversity, so a model is judged by its whole curve: each run is evaluated at several
temperatures (ladder/sft/eval.sh TEMPERATURE=..., e.g. TASKS="gsm8k math500") and every temperature is one point
(x = diversity, y = accuracy). A run whose curve lies above another's gives more accuracy at the same diversity.

    python ladder/sft/eval/plot_frontier.py --runs 'llama3_r1_*_sft_omi2_500k_ep10*' --out logs/plots/r1_frontier
    python ladder/sft/eval/plot_frontier.py --runs '...' --x sol ans --y pass@1 --ref llama3_r1_..._ep10

Inputs: what ladder/sft/eval.sh writes, ``<eval root>/<run>/<name>/{summary.json,<task>.jsonl}``; every full eval of
the chosen checkpoint (--iter, default per run the latest with a full eval in its own directory) at any temperature
is one point. When several evals of a (temperature, task) exist, the one with the most samples, then the latest, wins.

Per problem, from the sampled completions (greedy rows skipped):
  pass@k   unbiased pass@k (k = 1, 2, 4, ..., n), maj@n  the majority vote of all n samples (as plot_passk.py --maj)
  sol      distinct correct solutions: correct samples with different number sequences (every number in the text,
           in order, thousands commas removed). Wording does not count, a different computation or order does.
  res      distinct correct result sets: the set of numbers right after an "=" (the intermediate results), so the
           same computations written in another order count once. Coarser than sol.
  ans      distinct answers (the grader's extracted answers grouped as in plot_passk.py: numbers by value, the
           correct ones as one); samples without a finished boxed answer do not count.
  wrong    distinct wrong answers.
  cover    countdown tasks only: the share of the problem's solutions that the correct samples found, all solutions
           enumerated with any rational steps (ladder/sft/countdown/countdown_solver.py); NaN for other tasks.
For countdown tasks (countdown, countdown_sft, countdown_multi), sol and res are the canonical form of the correct
equation (countdown_solver.canonical: operand order and grouping of + and * do not count). Every metric is the mean
over problems.

Figure: rows = --x metrics, columns = --tasks, y = --y (default pass@1); one line per run through its temperatures
(the lowest temperature is the leftmost point), labeled with T on the first run of each panel. Colors follow
plot_passk.py (run_color): cool for a forward margin, warm for a reverse one, a reverse SFT margin included;
SFT-margin runs (protocol B, ``_B[_rev]_d<D>`` in the name) are dashed with hollow markers as well. The legend puts
the cool runs on its first row and the warm ones on the second, each under its partner.

Frontier gaps (printed and written to ``<out>_gap.csv``): each protocol B run is compared with its protocol A
partner (the same name without the ``_B..`` part), and with --ref every run with that run. A run's frontier is its
Pareto envelope: too high a temperature folds a curve back (fewer correct samples, so fewer distinct correct
solutions and lower accuracy), and such dominated points are left out on both sides (marked ``dominated`` for the
compared run). For every frontier point of the run: dy = its y minus the partner's envelope at the same x (linear
interpolation, no extrapolation: NaN outside its x range), and dx = its x minus the envelope's x at the same y. 95%
bootstrap CIs resample problems with the same indices for every run and temperature (paired); the envelope is
recomputed in every draw.

Output: ``<out>.pdf``, ``<out>.png``, ``<out>.csv`` (every point with CIs) and ``<out>_gap.csv``; default
``<eval root>/plots/frontier_<latest|iter<N>>``. Needs numpy and matplotlib (the Megatron environment).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import plot_passk as pp  # noqa: E402
from math_grader import pass_at_k, pass_k_values  # noqa: E402

COUNTDOWN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "countdown")
if COUNTDOWN_DIR not in sys.path:
    sys.path.insert(0, COUNTDOWN_DIR)
import countdown_solver  # noqa: E402

X_METRICS = {
    "sol": "Distinct correct solutions",
    "res": "Distinct correct result sets",
    "ans": "Distinct answers",
    "wrong": "Distinct wrong answers",
    "cover": "Share of all solutions found",
}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_RESULT = re.compile(r"=\s*\$?\s*(-?\d+(?:\.\d+)?)")
_B_PART = re.compile(r"_B(?:_rev)?_d\d+(?:\.\d+)?")


# --------------------------------------------------------------------------------------------
# Per-problem metrics
# --------------------------------------------------------------------------------------------


def _number_value(text: str) -> float:
    return float(text)


def is_countdown(task: str) -> bool:
    return task == "countdown" or task.startswith("countdown_")


def countdown_class(row: Dict) -> str:
    """Canonical form of the graded equation (the raw text without spaces if it does not parse)."""
    expr = str(row.get("extracted") or "")
    try:
        return countdown_solver.canonical(countdown_solver.parse(expr))
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return "".join(expr.split())


@lru_cache(maxsize=None)
def countdown_solution_count(gold: str) -> int:
    """All solutions (canonical classes, any rational steps) of a countdown problem; gold = countdown_gold JSON."""
    spec = json.loads(gold)
    return len(countdown_solver.solve(spec["nums"], spec["target"], integer=False))


def solution_signature(task: str, row: Dict) -> Tuple:
    """sol: the numbers of the completion in order (countdown: the equation's canonical form)."""
    if is_countdown(task):
        return (countdown_class(row),)
    return tuple(_NUMBER.findall(str(row.get("text") or "").replace(",", "")))


def result_signature(task: str, row: Dict) -> frozenset:
    """res: the set of values right after an "=" (countdown: the equation's canonical form)."""
    if is_countdown(task):
        return frozenset([countdown_class(row)])
    return frozenset(_number_value(v) for v in _RESULT.findall(str(row.get("text") or "").replace(",", "")))


def metric_names(num_samples: int) -> List[str]:
    return [f"pass@{k}" for k in pass_k_values(num_samples)] + [f"maj@{num_samples}"] + list(X_METRICS)


def problem_metrics(task: str, rows: Sequence[Dict], grader: str) -> List[float]:
    """The metric_names(len(rows)) values of one problem's sampled completions."""
    n = len(rows)
    c = sum(bool(r.get("correct")) for r in rows)
    keys = [pp.answer_key(grader, r) for r in rows]
    correct = [r for r in rows if r.get("correct")]
    answers = {k for k in keys if k is not None}
    values = [pass_at_k(n, c, k) for k in pass_k_values(n)] + [pp._vote(keys)]
    sols = {solution_signature(task, r) for r in correct}
    values += [len(sols), len({result_signature(task, r) for r in correct}), len(answers), len(answers - {pp.CORRECT})]
    cover = math.nan
    if is_countdown(task) and rows and rows[0].get("gold"):
        total = countdown_solution_count(str(rows[0]["gold"]))
        cover = len(sols) / total if total else math.nan
    values.append(cover)
    return [float(v) for v in values]


def read_problem_metrics(jsonl: str, task: str) -> Tuple[List[int], List[str], np.ndarray]:
    """(problem indices, metric names, [problems, metrics]) of one eval's <task>.jsonl."""
    grader = pp.TASK_GRADER.get(task, "math")
    rows: Dict[int, List[Tuple[int, Dict]]] = {}
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r["sample"]) < 0:
                continue
            rows.setdefault(int(r["index"]), []).append((int(r["sample"]), r))
    if not rows:
        raise ValueError(f"{jsonl}: no sampled completions")
    sizes = {len(v) for v in rows.values()}
    if len(sizes) != 1:
        raise ValueError(f"{jsonl}: problems have different sample counts {sorted(sizes)}")
    indices = sorted(rows)
    n = sizes.pop()
    matrix = np.array([problem_metrics(task, [r for _, r in sorted(rows[i], key=lambda x: x[0])], grader)
                       for i in indices])
    return indices, metric_names(n), matrix


# --------------------------------------------------------------------------------------------
# Eval discovery
# --------------------------------------------------------------------------------------------


def temperature_evals(run_dir: str, iteration: str, tasks: Sequence[str]) -> Optional[Tuple[int, Dict]]:
    """(iteration, {temperature: {task: eval dir}}) of the full evals of one checkpoint, or None.

    ``latest``: the largest iteration with a full eval in its own directory (no eval.sh suffix), else with any. Per
    (temperature, task) the eval with the most samples, then the latest, wins; it needs <task>.jsonl.
    """
    full = [e for e in pp._eval_entries(run_dir) if e["full"] and e["iteration"] is not None]
    if not full:
        return None
    if iteration == "latest":
        pool = [e for e in full if not e["suffix"]] or full
        it = max(e["iteration"] for e in pool)
    else:
        it = int(iteration)
    best: Dict[Tuple[float, str], Tuple[Tuple[int, float], str]] = {}
    for e in full:
        if e["iteration"] != it:
            continue
        metrics = e["summary"].get("metrics", {})
        samples = int(e["summary"].get("num_samples") or 0)
        for task in tasks:
            if f"{task}/pass@1" not in metrics or not os.path.isfile(os.path.join(e["dir"], f"{task}.jsonl")):
                continue
            key = (e["temperature"], task)
            rank = (samples, e["mtime"])
            if key not in best or rank > best[key][0]:
                best[key] = (rank, e["dir"])
    if not best:
        return None
    out: Dict[float, Dict[str, str]] = {}
    for (temperature, task), (_, directory) in best.items():
        out.setdefault(temperature, {})[task] = directory
    return it, out


def partner_of(name: str, names: Sequence[str]) -> Optional[str]:
    """Protocol A partner of a protocol B run: the same name without its _B[_rev]_d<D> part."""
    base = _B_PART.sub("", name, count=1)
    return base if base != name and base in names else None


# --------------------------------------------------------------------------------------------
# Frontier gaps
# --------------------------------------------------------------------------------------------


def interp_or_nan(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise-linear y(x) through the points sorted by x; NaN outside [min xs, max xs]."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or not np.isfinite(x):
        return math.nan
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    if x < xs[0] or x > xs[-1]:
        return math.nan
    return float(np.interp(x, xs, ys))


def pareto(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """The points no other point dominates (another point with x and y both >=, one of them >), sorted by x: the
    upper-right envelope, along which y falls as x grows. Too high a temperature folds a curve back (fewer correct
    samples, so fewer distinct correct solutions and lower accuracy); those points are dominated and drop out."""
    pts = [(float(x), float(y)) for x, y in points if math.isfinite(x) and math.isfinite(y)]
    keep = [p for p in pts
            if not any(q[0] >= p[0] and q[1] >= p[1] and (q[0] > p[0] or q[1] > p[1]) for q in pts)]
    return sorted(set(keep))


def frontier_gap(point: Tuple[float, float], curve: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """(dy at equal x, dx at equal y) of a point against the Pareto envelope of a curve of (x, y) points."""
    x, y = point
    env = pareto(curve)
    xs = [p[0] for p in env]
    ys = [p[1] for p in env]
    return y - interp_or_nan(x, xs, ys), x - interp_or_nan(y, ys, xs)


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--eval-root", default=os.environ.get("EVAL_ROOT", pp.DEFAULT_EVAL_ROOT),
                   help="eval.sh's EVAL_ROOT (default $EVAL_ROOT, else <Megatron-LM>/logs/sft_evals).")
    p.add_argument("--runs", nargs="+", default=["*_sft_*"], help="run names or shell patterns.")
    p.add_argument("--iter", default="latest", help="SFT checkpoint: latest (per run) or an iteration number.")
    p.add_argument("--tasks", nargs="+", default=["gsm8k", "math500"], help="columns, in order.")
    p.add_argument("--x", nargs="+", default=["sol", "res", "ans"], choices=sorted(X_METRICS),
                   help="diversity metrics, one row each (default sol res ans).")
    p.add_argument("--y", default="pass@1", help="accuracy metric: pass@<k> or maj@<n> (default pass@1).")
    p.add_argument("--temperatures", nargs="+", type=float, default=None,
                   help="only these sampling temperatures (default: every one evaluated).")
    p.add_argument("--ref", default=None,
                   help="also compare every run with this run's curve (a run name or a pattern matching one run).")
    p.add_argument("--ci-iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="seed of the bootstrap.")
    p.add_argument("--label", action="append", default=[], metavar="RUN=TEXT", help="legend label of a run.")
    p.add_argument("--panel-width", type=float, default=2.5, help="inches per panel.")
    p.add_argument("--panel-height", type=float, default=2.2, help="inches per panel row.")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--font-path", default=None, help="a Times New Roman .ttf to register.")
    p.add_argument("--out", default=None, help="output path without extension.")
    args = p.parse_args(argv)
    if args.iter != "latest" and not args.iter.isdigit():
        p.error(f"--iter: 'latest' or an iteration number, not {args.iter!r}")
    if not re.fullmatch(r"(pass|maj)@\d+", args.y):
        p.error(f"--y: pass@<k> or maj@<n>, not {args.y!r}")
    for item in args.label:
        if "=" not in item:
            p.error(f"--label {item!r}: use RUN=TEXT")
    return args


def frontier_labels(infos: Sequence[pp.RunInfo], overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """plot_passk.py labels, plus the SFT margin / SFT optimizer of the runs that have one when other runs have
    none (plot_passk.py adds a name part only when its values differ between the runs that have it)."""
    labels = pp.run_labels(infos)
    for f in ("sft_loss", "sft_opt"):
        values = {i.fields.get(f) for i in infos}
        if None in values and len(values) == 2:
            for info in infos:
                if f in info.fields and info.fields[f] not in labels[info.name]:
                    labels[info.name] += ", " + info.fields[f]
    labels.update(overrides or {})
    return labels


def frontier_styles(infos: Sequence[pp.RunInfo], labels: Dict[str, str]) -> Dict[str, Dict]:
    """plot_passk.run_color (cool = forward margin, warm = reverse, including a reverse SFT margin); protocol B
    (SFT margin) dashed with hollow markers; look-alikes get lighter tints."""
    seen: Dict[Tuple, int] = {}
    styles = {}
    for info in infos:
        protocol_b = "sft_loss" in info.fields
        color = pp.run_color(info)
        key = (color, info.d, protocol_b)
        j = seen.get(key, 0)
        seen[key] = j + 1
        if j:
            color = pp._tint(color, min(0.3 + 0.2 * (j - 1), 0.7))
        styles[info.name] = {"color": color, "linestyle": (0, (3.2, 1.6)) if protocol_b else "-",
                             "marker": "s" if protocol_b else "o", "hollow": protocol_b,
                             "lw": 1.6 if info.family == "plain" else 1.3, "label": labels[info.name]}
    return styles


def main(argv=None) -> str:
    args = parse_args(argv)
    eval_root = os.path.abspath(args.eval_root)
    names = pp.select_runs(pp.discover_runs(eval_root), args.runs)
    if not names:
        sys.exit(f"no eval results for --runs {args.runs} under {eval_root}")
    sft_opts = pp.sft_optimizers()
    infos = {n: pp.parse_run_name(n, sft_opts) for n in names}

    found: Dict[str, Dict[float, Dict[str, str]]] = {}
    iterations: Dict[str, int] = {}
    for name in names:
        loaded = temperature_evals(os.path.join(eval_root, name), args.iter, args.tasks)
        if loaded is None:
            print(f"warning: {name}: no full eval of {args.tasks}" +
                  ("" if args.iter == "latest" else f" at iteration {args.iter}"), file=sys.stderr)
            continue
        iterations[name], temps = loaded
        if args.temperatures is not None:
            temps = {t: v for t, v in temps.items() if any(abs(t - u) < 1e-9 for u in args.temperatures)}
        if temps:
            found[name] = temps
    if not found:
        sys.exit("nothing to plot")
    runs = sorted(found, key=lambda n: pp.run_sort_key(infos[n]))
    overrides = dict(item.split("=", 1) for item in args.label)
    labels = frontier_labels([infos[n] for n in runs], overrides)
    styles = frontier_styles([infos[n] for n in runs], labels)
    ref = None
    if args.ref:
        hits = [n for n in runs if n == args.ref] or [n for n in runs if pp.fnmatch.fnmatchcase(n, args.ref)]
        if len(hits) != 1:
            sys.exit(f"--ref {args.ref!r} must name one plotted run; it matches {hits or 'none'}")
        ref = hits[0]

    print(f"eval root: {eval_root}")
    for name in runs:
        print(f"  {labels[name]:52s} {name} @ {iterations[name]}")
        for t in sorted(found[name]):
            print(f"      T={t:<5g} " + "  ".join(f"{task}:{os.path.basename(found[name][t][task])}"
                                               for task in args.tasks if task in found[name][t]))

    # Per-problem metrics of every (run, temperature, task), then one bootstrap index set per task.
    per: Dict[Tuple[str, float, str], Tuple[List[int], List[str], np.ndarray]] = {}
    top_p = {}
    for name in runs:
        for t, by_task in sorted(found[name].items()):
            for task, directory in by_task.items():
                if task not in args.tasks:
                    continue
                print(f"reading {name} T={t:g} {task}", flush=True)
                per[(name, t, task)] = read_problem_metrics(os.path.join(directory, f"{task}.jsonl"), task)
                with open(os.path.join(directory, "summary.json"), encoding="utf-8") as f:
                    top_p[(name, t, task)] = json.load(f).get("top_p")
    if len(set(top_p.values())) > 1:
        print(f"note: top_p differs between evals: {sorted(set(map(str, top_p.values())))}")

    wanted = [args.y] + list(args.x)
    rng = np.random.default_rng(args.seed)
    common: Dict[str, List[int]] = {}
    boot_idx: Dict[str, np.ndarray] = {}
    for task in args.tasks:
        sets = [set(v[0]) for k, v in per.items() if k[2] == task]
        if not sets:
            continue
        common[task] = sorted(set.intersection(*sets))
        if any(len(s) != len(common[task]) for s in sets):
            print(f"note: {task}: evals cover different problems; using the {len(common[task])} they share")
        boot_idx[task] = rng.integers(0, len(common[task]), size=(args.ci_iters, len(common[task])))

    # (run, T, task) -> metric -> (mean, bootstrap means [iters])
    stats: Dict[Tuple[str, float, str], Dict[str, Tuple[float, np.ndarray]]] = {}
    for key, (indices, mnames, matrix) in per.items():
        task = key[2]
        missing = [m for m in wanted if m not in mnames]
        if missing:
            sys.exit(f"{key}: no metric {missing} (has {mnames})")
        pos = {i: j for j, i in enumerate(indices)}
        rows = matrix[[pos[i] for i in common[task]]]
        stats[key] = {}
        for m in wanted:
            col = rows[:, mnames.index(m)]
            stats[key][m] = (float(col.mean()), col[boot_idx[task]].mean(axis=1))

    def curve(name: str, task: str, xm: str) -> List[Tuple[float, float, float]]:
        """[(temperature, x, y)] sorted by temperature."""
        return [(t, stats[(name, t, task)][xm][0], stats[(name, t, task)][args.y][0])
                for t in sorted(found[name]) if (name, t, task) in stats]

    # ---- frontier gaps
    pairs = [(n, partner_of(n, runs)) for n in runs if partner_of(n, runs)]
    if ref:
        pairs += [(n, ref) for n in runs if n != ref and (n, ref) not in pairs]
    gap_rows = []
    y_scale = 100.0
    if pairs:
        print(f"\nfrontier gaps (dy in pp of {args.y} at equal x; dx at equal {args.y}; 95% paired bootstrap CI):")
    for task in args.tasks:
        for xm in args.x:
            for run, other in pairs:
                other_ts = [t for t in sorted(found[other]) if (other, t, task) in stats]
                if len(other_ts) < 2:
                    continue
                own = pareto([(stats[(run, u, task)][xm][0], stats[(run, u, task)][args.y][0])
                              for u in sorted(found[run]) if (run, u, task) in stats])
                for t in sorted(found[run]):
                    if (run, t, task) not in stats:
                        continue
                    s = stats[(run, t, task)]
                    if (s[xm][0], s[args.y][0]) not in own:   # past the run's own fold: not on its frontier
                        gap_rows.append({"task": task, "x": xm, "y": args.y, "run": run, "vs": other,
                                         "temperature": t, "x_value": s[xm][0], "y_value": s[args.y][0],
                                         "dominated": True})
                        print(f"  {task:8s} {xm:5s} {labels[run][:40]:40s} vs {labels[other][:28]:28s} T={t:<4g} "
                              "dominated by the run's own other temperatures")
                        continue
                    dy, dx = frontier_gap((s[xm][0], s[args.y][0]),
                                          [(stats[(other, u, task)][xm][0], stats[(other, u, task)][args.y][0])
                                           for u in other_ts])
                    bdy, bdx = [], []
                    for b in range(args.ci_iters):
                        ref_pts = [(stats[(other, u, task)][xm][1][b], stats[(other, u, task)][args.y][1][b])
                                   for u in other_ts]
                        gy, gx = frontier_gap((s[xm][1][b], s[args.y][1][b]), ref_pts)
                        bdy.append(gy)
                        bdx.append(gx)
                    bdy, bdx = np.array(bdy), np.array(bdx)

                    def ci(v):
                        ok = v[np.isfinite(v)]
                        if len(ok) < 0.9 * len(v):   # the point leaves the curve's range in >10% of the draws
                            return math.nan, math.nan
                        return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))

                    (dy_lo, dy_hi), (dx_lo, dx_hi) = ci(bdy), ci(bdx)
                    row = {"task": task, "x": xm, "y": args.y, "run": run, "vs": other, "temperature": t,
                           "x_value": s[xm][0], "y_value": s[args.y][0],
                           "dy": dy, "dy_lo": dy_lo, "dy_hi": dy_hi, "dx": dx, "dx_lo": dx_lo, "dx_hi": dx_hi,
                           "dominated": False}
                    gap_rows.append(row)

                    def fmt(v, lo, hi, scale):
                        if not math.isfinite(v):
                            return "   outside range    "
                        band = "" if not math.isfinite(lo) else f" [{lo * scale:+.2f},{hi * scale:+.2f}]"
                        return f"{v * scale:+.2f}{band}"
                    print(f"  {task:8s} {xm:5s} {labels[run][:40]:40s} vs {labels[other][:28]:28s} T={t:<4g} "
                          f"dy {fmt(dy, dy_lo, dy_hi, y_scale):24s} dx {fmt(dx, dx_lo, dx_hi, 1.0)}")

    # ---- figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    font = pp.setup_style(args.font_path)
    print(f"font: {font}")
    nrows, ncols = len(args.x), len(args.tasks)
    fig, axes = plt.subplots(nrows, ncols, figsize=(args.panel_width * ncols, args.panel_height * nrows),
                             squeeze=False)
    rows_csv = []
    for c, task in enumerate(args.tasks):
        for r, xm in enumerate(args.x):
            ax = axes[r][c]
            ax.grid(True, axis="both")
            first = True
            for name in runs:
                pts = curve(name, task, xm)
                if not pts:
                    continue
                st = styles[name]
                xs = [p[1] for p in pts]
                ys = [p[2] * y_scale for p in pts]
                ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], lw=st["lw"], marker=st["marker"],
                        markersize=3.6, markerfacecolor="white" if st["hollow"] else st["color"],
                        markeredgecolor=st["color"], markeredgewidth=0.9, label=st["label"], zorder=3)
                if first:
                    for t, x, y in pts:
                        ax.annotate(f"{t:g}", (x, y * y_scale), textcoords="offset points", xytext=(3, 3),
                                    fontsize=6, color="#6b6a66")
                    first = False
            if r == 0:
                ax.set_title(pp.TASK_TITLES.get(task, task))
            ax.set_xlabel(X_METRICS[xm] + " / problem")
            if c == 0:
                ax.set_ylabel(args.y)
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=None))   # decimals follow the axis range
    for name in runs:
        for task in args.tasks:
            for t in sorted(found[name]):
                key = (name, t, task)
                if key not in stats:
                    continue
                row = {"run": name, "label": labels[name], "iteration": iterations[name], "task": task,
                       "temperature": t, "problems": len(common[task])}
                for m in wanted:
                    mean, draws = stats[key][m]
                    row[m] = mean
                    row[f"{m}_lo"], row[f"{m}_hi"] = (float(np.percentile(draws, 2.5)),
                                                     float(np.percentile(draws, 97.5)))
                rows_csv.append(row)

    handles, legend_labels = [], []
    seen_labels = set()
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen_labels:
                seen_labels.add(lab)
                handles.append(h)
                legend_labels.append(lab)
    legend_runs = [n for n in runs if labels[n] in seen_labels]
    order = [labels[n] for n in legend_runs]
    handles = [handles[legend_labels.index(lab)] for lab in order]
    handles, order, ncol = pp.legend_grouped(handles, order, [pp.is_reverse(infos[n]) for n in legend_runs],
                                             [pp.partner_key(infos[n]) for n in legend_runs], max_cols=4)
    fig.legend(handles, order, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False,
               handlelength=2.6, columnspacing=1.4)
    fig.tight_layout(h_pad=1.0, w_pad=1.2)

    tag = "latest" if args.iter == "latest" else f"iter{args.iter}"
    out = args.out or os.path.join(eval_root, "plots", f"frontier_{tag}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=args.dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    fields = ["run", "label", "iteration", "task", "temperature", "problems"]
    for m in wanted:
        fields += [m, f"{m}_lo", f"{m}_hi"]
    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_csv)
    with open(f"{out}_gap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "x", "y", "run", "vs", "temperature", "x_value", "y_value",
                                          "dominated", "dy", "dy_lo", "dy_hi", "dx", "dx_lo", "dx_hi"])
        w.writeheader()
        w.writerows(gap_rows)
    print(f"wrote {out}.pdf, {out}.png, {out}.csv, {out}_gap.csv")
    return out


if __name__ == "__main__":
    main()
