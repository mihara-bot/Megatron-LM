"""Validate final checkpoints and compare paired margin arms in percentage points."""

import argparse
import json
import os
from pathlib import Path

from ladder.margin.report_qwen3_r2_margin_matrix import METRICS, read_scores, write_table
from ladder.margin.run_omi2_scaling import GBS, PAIRS, SIZES, settings, tag

TASKS = ("gsm8k", "math", "harp_multi")


def contrasts(x):
    return {
        "RF_minus_00": x["RF"] - x["00"],
        "RF_minus_0F": x["RF"] - x["0F"],
        "RF_minus_FF": x["RF"] - x["FF"],
        "RF_minus_R0": x["RF"] - x["R0"],
        "interaction": (x["RF"] - x["0F"]) - (x["R0"] - x["00"]),
    }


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
            run = f"{env['PRETRAIN_RUN']}_tpp50_sft_{env['SFT_TAG']}_B_d{env['SFT_MARGIN_D']}"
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


def plot(scores, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), constrained_layout=True)
    for row, metric in enumerate(("pass@1", "pass@8", "pass@64")):
        for ax, task in zip(axes[row], TASKS):
            for pair in PAIRS:
                y = [r[metric] for r in scores if r["task"] == task and r["pair"] == pair]
                ax.plot(SIZES, y, marker="o", label=pair, lw=2.8 if pair == "RF" else 1.5)
            ax.set(xscale="log", title=task, ylabel=metric + " (%)")
            ax.set_xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle(f"Qwen3 R2 · OMI2 examples · one epoch · seed {scores[0]['seed']} · T=0.6")
    fig.savefig(out / "scaling.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("label", choices=("main", "repeat"))
    args = parser.parse_args()
    root = Path(os.environ["EVAL_ROOT"])
    out = root.parent / "reports" / str(args.seed) / args.label
    scores, gaps = collect(root, Path(os.environ["OMI_ROOT"]), args.seed, args.label == "repeat")
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "scores_pct.csv", scores)
    write_table(out / "contrasts_pp.csv", gaps)
    if args.label == "main":
        plot(scores, out)


if __name__ == "__main__":
    main()
