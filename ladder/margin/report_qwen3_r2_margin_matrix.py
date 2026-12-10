"""Validate all Qwen3 R2 endpoints, tabulate transfer and plot the full margin matrix."""

import csv
import json
import math
import os
from pathlib import Path
from statistics import mean

from ladder.margin.prepare_transfer_sources import read_jsonl
from ladder.margin.report_transfer_factorial import different_paths, prepare_review, task_results
from ladder.margin.run_qwen3_r2_margin_matrix import ORIGINAL, STAGES, TEMPS, TRANSFER, model_name

METRICS = ("greedy_acc", "pass@1", "pass@8", "pass@64")
SIZES = dict(gsm8k=1319, math=5000, countdown_sft=1024, countdown_multi=1024,
             harp_multi=154, grid_shortest_multi=160)


def read_scores(root, run, checkpoint, tasks, temp):
    folder = root / run / (checkpoint + "_" + "_".join(tasks) + "_T" + temp)
    s = json.loads((folder / "summary.json").read_text())
    if (s["tasks"] != list(tasks) or s["num_samples"] != 64 or s["seed"] != 1234
            or s["max_problems"] != 0 or s["top_p"] != 0.95 or s["temperature"] != float(temp)
            or not s["greedy"] or Path(s["model"]).parts[-3:] != (run, "hf", checkpoint)):
        raise ValueError(f"Wrong sampling or checkpoint in {folder}")
    rows = {}
    for task in tasks:
        if s["metrics"][task + "/num_problems"] != SIZES[task] or not (folder / (task + ".jsonl")).is_file():
            raise ValueError(f"Incomplete {task} in {folder}")
        rows[task] = {m: s["metrics"][task + "/" + m] for m in METRICS}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in rows[task].values()):
            raise ValueError(f"Invalid scores in {folder}")
    return folder, rows


def write_table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(scores, dest, labels=None, title="Qwen3 R2 SFN"):
    import matplotlib.pyplot as plt

    labels = [s[0] for s in STAGES] if labels is None else labels
    panels = list(dict.fromkeys((r["split"], r["task"]) for r in scores))
    values = {(r["split"], r["task"], r["pretrain"], r["sft"]): r for r in scores}
    for metric in METRICS:
        fig, axes = plt.subplots(2, 4, figsize=(20, 10), constrained_layout=True)
        for ax, (split, task) in zip(axes.flat, panels):
            cells = [[100 * values[split, task, p, s][metric] for s in labels] for p in labels]
            im = ax.imshow(cells, cmap="Blues")
            for i, row in enumerate(cells):
                for j, v in enumerate(row):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                            color="white" if im.norm(v) > 0.65 else "black", fontsize=8)
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
                   xlabel="SFT margin", ylabel="Pretraining margin", title=f"{task} ({split})")
        for ax in list(axes.flat)[len(panels):]:
            ax.axis("off")
        fig.suptitle(f"{title} · {metric} (%)")
        fig.savefig(dest / f"matrix_{metric}.pdf")
        plt.close(fig)


def main():
    root = Path(os.environ["EVAL_ROOT"])
    data = Path(os.environ["SFT_DATA_DIR"])
    bundle = Path(os.environ["SOURCE_BUNDLE"])
    out = root.parent / "plots"
    out.mkdir(exist_ok=True)
    step = json.loads((data / "stats.json").read_text())["rows_out"] // int(os.environ["SFT_GBS"])
    docs = {(split, task): read_jsonl(path / (task + ".jsonl"))
            for split, path, tasks in (("test", data / "test", TRANSFER),
                                       ("fresh", bundle / "fresh", ("grid_shortest_multi",)))
            for task in tasks}
    scores, sweep, diversity = [], [], []
    for pre in STAGES:
        groups, review = {}, {}
        for sft in (None, *STAGES):
            checkpoint = "tpp50_iter27500" if sft is None else f"iter_{step}"
            run = model_name(pre, sft)
            label = sft[0] if sft else "pretrained"
            key = dict(pretrain=pre[0], sft=label, run=run)
            for split, tasks in (("original", ORIGINAL), ("test", TRANSFER), ("fresh", ("grid_shortest_multi",))):
                folder, metrics = read_scores(root if split == "original" else root / split, run, checkpoint, tasks, "0.6")
                for task, vals in metrics.items():
                    coverage = None
                    if task in TRANSFER:
                        row, correct, paths = task_results(folder, task, docs[split, task], checkpoint)
                        coverage = row["coverage"]
                        if sft:
                            eligible = {pid for pid, n in correct.items() if n >= 4}
                            if task == "grid_shortest_multi":
                                groups[split, label] = eligible, paths
                            elif pre == STAGES[0]:
                                review[label] = eligible, folder
                    scores.append(dict(**key, split=split, task=task, problems=SIZES[task], **vals, coverage=coverage))
                    if sft and task == "countdown_multi":
                        sweep.append(dict(**key, temperature=0.6, **vals))
            if sft:
                for t in TEMPS:
                    if t != "0.6":
                        _, vals = read_scores(root, run, checkpoint, ("countdown_multi",), t)
                        sweep.append(dict(**key, temperature=float(t), **vals["countdown_multi"]))
        for strength in ("02", "05", "10"):
            arms = ["zero", "f" + strength, "r" + strength]
            for split in ("test", "fresh"):
                common = set.intersection(*(groups[split, a][0] for a in arms))
                for a in arms:
                    paths = groups[split, a][1]
                    diversity.append(dict(pretrain=pre[0], split=split, strength=float("0."+strength),
                                          sft=a, common_boards=len(common),
                                          different_path_probability=mean(different_paths(paths[q])
                                                                          for q in sorted(common)) if common else None))
            if review and set.intersection(*(review[a][0] for a in arms)):
                prepare_review(out / ("harp_review_" + strength), data / "test/harp_multi.jsonl",
                               [review[a][1] for a in arms])
    write_table(out / "scores.csv", scores)
    write_table(out / "countdown_temperatures.csv", sweep)
    write_table(out / "grid_diversity.csv", diversity)
    plot(scores, out)
    print(f"{len(scores)} model/task results verified; plots in {out}")


if __name__ == "__main__":
    main()
