"""Final R2 SFN grid at T=0.6, and paired Countdown frontier comparisons per pretraining checkpoint."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_r2_margin_matrix import CASE_ROOT, REPO, STAGES, pre_name, sft_name


TASKS = ("gsm8k", "math", "countdown_sft", "countdown_multi")
SIZES = (1319, 5000, 1024, 1024)
METRICS = ("greedy_acc", "pass@1", "pass@8", "pass@64")
LABELS = ["None", "Fwd .02", "Fwd .05", "Rev .02", "Rev .05"]
TEMPS = ("0.4", "0.6", "0.8", "1", "1.2", "1.4")


def summary(root, run, checkpoint, tasks, temperature):
    path = root / run / (checkpoint + "_" + "_".join(tasks) + "_T" + temperature)
    result = json.loads((path / "summary.json").read_text())
    if (result["num_samples"] != 64 or result["temperature"] != float(temperature)
            or result["top_p"] != 0.95 or not result["greedy"]):
        raise ValueError(f"Inconsistent sampling in {path}")
    metrics = result["metrics"]
    for task in tasks:
        if metrics[f"{task}/num_problems"] != SIZES[TASKS.index(task)] or not (path / f"{task}.jsonl").is_file():
            raise ValueError(f"Incomplete {task} in {path}")
    return metrics


def main():
    root = Path(os.environ["EVAL_ROOT"])
    out = REPO / CASE_ROOT / "plots"
    out.mkdir(exist_ok=True, parents=True)
    stats = json.loads((Path(os.environ["SFT_DATA_DIR"]) / "stats.json").read_text())
    iteration = stats["rows_out"] // int(os.environ["SFT_GBS"])
    cube = np.zeros((len(TASKS), len(METRICS), 5, 5))
    with (out / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pretrain", "sft", "run", "task", *METRICS])
        for i, pre in enumerate(STAGES):
            for j, sft in enumerate([*STAGES, None]):
                run = sft_name(pre, sft) if sft else pre_name(pre)
                checkpoint = f"iter_{iteration}" if sft else "tpp50_iter27500"
                metrics = summary(root, run, checkpoint, TASKS, "0.6")
                for k, task in enumerate(TASKS):
                    values = [metrics[f"{task}/{m}"] for m in METRICS]
                    writer.writerow([pre[0], sft[0] if sft else "pretrained", run, task, *values])
                    if sft:
                        cube[k, :, i, j] = values
                if sft:
                    for temp in TEMPS:
                        if temp != "0.6":
                            summary(root, run, checkpoint, ["countdown_multi"], temp)
    for m, metric in enumerate(METRICS):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
        for k, ax in enumerate(axes.flat):
            values = 100 * cube[k, m]
            im = ax.imshow(values, cmap="Blues")
            for (i, j), val in np.ndenumerate(values):
                ax.text(j, i, f"{val:.1f}", va="center", ha="center",
                        color="white" if im.norm(val) > 0.65 else "black")
            ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
                   xlabel="SFT margin", ylabel="Pretraining margin", title=TASKS[k])
        fig.suptitle(f"Llama R2 SFN · {metric} (%)" + ("" if m == 0 else " · T=0.6"))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"matrix_{metric}.{ext}", dpi=180)
        plt.close(fig)

    frontier = REPO / "ladder/sft/eval/plot_frontier.py"
    for pre in STAGES:
        names = [sft_name(pre, sft) for sft in STAGES]
        # Separate references give paired reverse-minus-zero and matched-strength reverse-minus-forward CIs.
        for ref, indices in [(0, range(5)), (1, [1, 3]), (2, [2, 4])]:
            cmd = [sys.executable, str(frontier), "--eval-root", str(root), "--iter", str(iteration),
                   "--tasks", "countdown_multi", "--x", "cover", "--runs", *(names[i] for i in indices),
                   "--ref", names[ref], "--out", str(out / f"countdown_{pre[0]}_vs_{STAGES[ref][0]}")]
            for i in indices:
                cmd += ["--label", f"{names[i]}={LABELS[i]}"]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
