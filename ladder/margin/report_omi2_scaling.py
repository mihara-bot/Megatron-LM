"""Validate final checkpoints and compare paired margin arms in percentage points."""

import argparse
import json
import os
from pathlib import Path

from ladder.margin.report_qwen3_r2_margin_matrix import METRICS, read_scores, write_table
from ladder.margin.run_omi2_scaling import GBS, PAIRS, SIZES, settings, tag

TASKS = ("gsm8k", "math", "harp_multi")


def contrasts(x):
    gaps = {
        "RF_minus_00": x["RF"] - x["00"],
        "RF_minus_FF": x["RF"] - x["FF"],
        "FR_minus_00": x["FR"] - x["00"],
        "FR_minus_RR": x["FR"] - x["RR"],
        "FR_minus_FF": x["FR"] - x["FF"],
        "FR_minus_RF": x["FR"] - x["RF"],
    }
    for pair in PAIRS:
        pre, fin = pair
        if pre != "0":
            gaps[f"{pair}_minus_0{fin}"] = x[pair] - x["0" + fin]
        if fin != "0":
            gaps[f"{pair}_minus_{pre}0"] = x[pair] - x[pre + "0"]
        if pre != "0" and fin != "0":
            gaps[f"interaction_{pair}"] = (x[pair] - x["0" + fin]) - (x[pre + "0"] - x["00"])
    gaps["interaction"] = gaps["interaction_RF"]  # Original five-arm column.
    return gaps


def collect(root, data, seed, repeat):
    scores, gaps = [], []
    specs = [(50000, 10), (500000, 1)] if repeat else [(n, 1) for n in SIZES]
    for n, epochs in specs:
        stats = json.loads((data / str(seed) / tag(n, epochs) / "stats.json").read_text())
        if (stats["examples"], stats["epochs"], stats["rows_out"], stats["seed"]) != (n, epochs, n * epochs, seed):
            raise ValueError(f"Unexpected stats for {seed} {n} x {epochs}")
        step = n * epochs // GBS
        common = dict(seed=seed, examples=n, epochs=epochs, steps=step, supervised_tokens=stats["supervised_tokens"])
        values = {}
        for pair in PAIRS:
            env = settings(seed, n, epochs, pair)
            rev = "_rev" if env["SFT_MARGIN_REVERSE"] == "1" else ""
            run = f"{env['PRETRAIN_RUN']}_tpp50_sft_{env['SFT_TAG']}_B{rev}_d{env['SFT_MARGIN_D']}"
            for tasks in (TASKS[:2], TASKS[2:]):
                _, rows = read_scores(root, run, f"iter_{step}", tasks, "0.6")
                for task, row in rows.items():
                    if not row["pass@1"] <= row["pass@8"] <= row["pass@64"]:
                        raise ValueError(f"Invalid pass@k in {run} {task}")
                    values[pair, task] = {k: v * 100 for k, v in row.items()}
                    scores.append(dict(**common, pair=pair, task=task, run=run, **values[pair, task]))
        for task in TASKS:
            for metric in METRICS:
                delta = contrasts({p: values[p, task][metric] for p in PAIRS})
                gaps.append(dict(**common, task=task, metric=metric, **delta))
    return scores, gaps


def matched_deltas(scores):
    """Within each arm, subtract 50k × 10 from 500k × 1 at the same update count."""
    by_run = {(r["pair"], r["task"], r["examples"], r["epochs"]): r for r in scores}
    rows = []
    for pair in PAIRS:
        for task in TASKS:
            repeated = by_run[pair, task, 50000, 10]
            fresh = by_run[pair, task, 500000, 1]
            if repeated["steps"] != fresh["steps"] or repeated["seed"] != fresh["seed"]:
                raise ValueError(f"Unmatched runs for {pair} {task}")
            rows.append(dict(seed=fresh["seed"], pair=pair, task=task, steps=fresh["steps"],
                             tokens_50k_x10=repeated["supervised_tokens"], tokens_500k_x1=fresh["supervised_tokens"],
                             **{m: fresh[m] - repeated[m] for m in METRICS}))
    return rows


def plot(scores, out):
    import matplotlib.pyplot as plt

    colors = {"0": "#44647d", "F": "#18815e", "R": "#c7522a"}
    styles = {"0": ("-", "o"), "F": ("--", "s"), "R": (":", "^")}
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), constrained_layout=True)
    for row, metric in enumerate(("pass@1", "pass@8", "pass@64")):
        for ax, task in zip(axes[row], TASKS):
            for pair in PAIRS:
                y = [r[metric] for r in scores if r["task"] == task and r["pair"] == pair]
                line, marker = styles[pair[1]]
                ax.plot(SIZES, y, color=colors[pair[0]], linestyle=line, marker=marker,
                        label=pair, lw=1.8, markersize=5, markerfacecolor="white")
            ax.set(xscale="log", title=task, ylabel=metric + " (%)")
            ax.set_xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle(f"Qwen3 R2 · OMI2 examples · one epoch · seed {scores[0]['seed']} · T=0.6")
    fig.savefig(out / "scaling.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("label", choices=("main", "repeat"))
    args = parser.parse_args()
    root = Path(os.environ["EVAL_ROOT"])
    out = root.parent / "reports" / str(args.seed) / (args.label + "-3x3")
    scores, gaps = collect(root, Path(os.environ["OMI_ROOT"]), args.seed, args.label == "repeat")
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "scores_pct.csv", scores)
    write_table(out / "contrasts_pp.csv", gaps)
    if args.label == "main":
        plot(scores, out)
    else:
        write_table(out / "500k_x1_minus_50k_x10_pp.csv", matched_deltas(scores))


if __name__ == "__main__":
    main()
