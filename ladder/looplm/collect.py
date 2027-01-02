"""Collect one chain's four completed validation logs into paired LoopLM NLL curves."""

import argparse
import csv
import math
import re
from pathlib import Path


def read_sweep(path):
    result = None
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.search(r"validation loss at iteration (\d+) on validation set", line)
            if not match or "looplm_r" not in line:
                continue
            pairs = re.findall(r"looplm_r(\d+) value: (\S+)", line)
            losses = {int(index): float(value) for index, value in pairs}
            if set(losses) != set(range(1, 29)) or len(pairs) != 28:
                raise ValueError(f"Incomplete sweep in {path}")
            if not all(math.isfinite(v) and v >= 0 for v in losses.values()):
                raise ValueError(f"Invalid loss in {path}")
            result = int(match.group(1)), losses
    if result is None:
        raise ValueError(f"No completed LoopLM validation in {path}")
    return result


def collect(paths):
    curves, settings = {}, set()
    for path in paths:
        match = re.fullmatch(r"(qwen3_r[123])_looplm4x7_w([0124])_tpp(20|50|100)_eval-.*\.out", path.name)
        if not match:
            raise ValueError(f"Expected an eval log from ladder/looplm/chain.sh, got {path}")
        config, window, tpp = match.groups()
        iteration, losses = read_sweep(path)
        if int(window) in curves:
            raise ValueError(f"Duplicate w={window}. Select one chain job at a time.")
        curves[int(window)] = losses
        settings.add((config, int(tpp), iteration))
    if len(settings) != 1 or set(curves) != {0, 1, 2, 4}:
        raise ValueError("Need four distinct windows at the same rung, budget and iteration")
    return settings.pop(), curves


def write_csv(path, settings, curves):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["config", "tpp", "iteration", "window", "r", "depth", "nll", "delta_vs_r7", "delta_vs_base"])
        for w, losses in sorted(curves.items()):
            for r, loss in sorted(losses.items()):
                writer.writerow([*settings, w, r, 4*r, loss, round(loss-losses[7], 7),
                                 round(loss-curves[0][r], 7)])


def plot(path, curves):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for (w, losses), color in zip(sorted(curves.items()), ["#464954", "#10797A", "#C05C25", "#5241B3"]):
        for ax, start in zip(axes, [1, 7]):
            loops = range(start, 29)
            offset = losses[7] if start == 7 else 0
            ax.plot(loops, [losses[r]-offset for r in loops], color=color, linewidth=1.7,
                    label=f"Scalar w={w}" if w else "BaseLoop")
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.set_xlabel("Inference loops")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xticks([1, 7, 14, 21, 28])
    axes[0].axvline(7, color="0.4", ls="--", lw=1)
    axes[0].set_ylabel("Validation NLL (nats/token)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xticks([7, 14, 21, 28])
    axes[1].set_ylabel("NLL change from 7 loops")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Also create a PDF using matplotlib")
    args = parser.parse_args()
    settings, curves = collect(args.logs)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "history.csv", settings, curves)
    if args.plot:
        plot(args.out / "history.pdf", curves)
