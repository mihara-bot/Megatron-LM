"""Matched and Mean on identical validation blocks, in the H_res atlas style."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap

NAVY, BLUE, ORANGE = "#162b41", "#24518b", "#bd4b15"
SERIES = {
    "mean_minus_original": "Mean − Original",
    "matched_minus_original": "Matched − Original",
    "matched_minus_mean": "Matched − Mean",
}


def _label(model):
    family, width, seed = model.split("_")
    return ("Llama 3" if family == "llama3" else "Qwen 3", int(width[1:]), int(seed[2:]))


def _heading(fig, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.035, 1 - 0.43 / h, title, fontsize=17, weight="bold", color=NAVY)
    fig.text(0.035, 1 - 0.76 / h, subtitle, fontsize=10.5, color=NAVY)


def profile(model, rows, path):
    family, n, seed = _label(model)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(13.7, 6.5))
    fig.subplots_adjust(left=0.1, right=0.967, top=0.77, bottom=0.13, hspace=0.33)
    _heading(
        fig,
        f"P1    /    {family} R2    /    mHC-{n}    /    seed {seed}    /    TPP 100",
        "One H_res replaced at a time    /    Teal bands mark Shared+Sharp sites    /    Whiskers show paired 95% intervals",
    )
    x = np.array([r["site"] for r in rows])
    for ax in axes:
        for r in rows:
            if r["near"]:
                ax.axvspan(r["site"] - 0.5, r["site"] + 0.5, color="#dcf3ed", lw=0)
        ax.axhline(0, color="#808c9a", lw=1, ls="--")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylabel("ΔNLL", rotation=0, ha="right", va="center", labelpad=10)
        ax.set_xlim(-0.5, len(rows) - 0.5)
    for (key, label), fmt, color, ax in zip(
        SERIES.items(), ["o-", "x--", "o-"], [BLUE, ORANGE, BLUE], [axes[0], axes[0], axes[1]]
    ):
        y = np.array([r[key] for r in rows])
        ax.plot(x, y, fmt, color=color, lw=1.5, ms=4, label=label)
        ax.vlines(
            x, [r[key + "_lo"] for r in rows], [r[key + "_hi"] for r in rows], color=color, lw=1
        )
    for ax in axes:
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=10)
    axes[1].text(
        0,
        1.07,
        "Positive = lower loss with Mean     /     Negative = lower loss with Matched",
        transform=axes[1].transAxes,
        color=NAVY,
        fontsize=10,
    )
    axes[1].set_xticks(x[::2])
    axes[1].set_xlabel("Sublayer s    /    even = attention, odd = MLP")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def overview(rows, path):
    """Use a common signed scale so even small improvements retain their sign."""
    groups = {}
    for row in rows:
        family, n, seed = _label(row["model"])
        groups.setdefault(family, {}).setdefault((-n, seed), []).append(row)
    height = 2.5 + 0.52 * sum(map(len, groups.values())) + 0.82 * (len(groups) - 1)
    fig, axes = plt.subplots(
        len(groups),
        3,
        squeeze=False,
        figsize=(17, height),
        height_ratios=[len(groups[k]) for k in sorted(groups)],
    )
    fig.subplots_adjust(
        top=1 - 1.48 / height,
        bottom=1.02 / height,
        left=0.153,
        right=0.97,
        hspace=0.82 * len(groups) / (height - 2.5 - 0.82 * (len(groups) - 1)),
        wspace=0.05,
    )
    _heading(
        fig,
        "P1    /    Mean and matched H_res by sublayer    /    TPP 100",
        "R2 validation    /    Each cell replaces one sublayer    /    Orange = higher loss for the first method, blue = lower loss",
    )
    limit = max(0.001, max(abs(r[k]) for r in rows for k in SERIES))
    norm = AsinhNorm(linear_width=0.003, vmin=-limit, vmax=limit)
    cmap = LinearSegmentedColormap.from_list("signed", [BLUE, "#f7f9fc", ORANGE], N=257)
    for i, family in enumerate(sorted(groups)):
        models = groups[family]
        for j, (key, title) in enumerate(SERIES.items()):
            ax = axes[i, j]
            data = np.array([[r[key] for r in models[m]] for m in sorted(models)])
            img = ax.pcolormesh(data, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.38)
            ax.invert_yaxis()
            ax.spines[:].set_visible(False)
            ax.set_xticks(np.arange(0, data.shape[1], 4) + 0.5, range(0, data.shape[1], 4))
            ax.tick_params(length=0, pad=6)
            ax.set_yticks([])
            ax.set_title(title, color=NAVY, weight="bold", pad=10)
            if j == 0:
                ax.set_yticks(
                    np.arange(len(models)) + 0.5,
                    [f"mHC-{-n}  seed {s}" for n, s in sorted(models)],
                    fontfamily="monospace",
                )
                ax.annotate(
                    family,
                    (0, 1),
                    xycoords="axes fraction",
                    xytext=(-138, 10),
                    textcoords="offset points",
                    color=NAVY,
                    fontsize=12,
                    weight="bold",
                )
    bar = fig.add_axes([0.335, 0.48 / height, 0.38, 0.14 / height])
    ticks = [
        t
        for t in (-0.3, -0.1, -0.03, -0.01, -0.003, 0, 0.003, 0.01, 0.03, 0.1, 0.3)
        if abs(t) <= limit
    ]
    if len(ticks) == 1:
        ticks = [-limit, 0, limit]
    fig.colorbar(img, cax=bar, orientation="horizontal", ticks=ticks, format="%g")
    bar.tick_params(labelsize=9)
    fig.text(0.035, 0.48 / height, "ΔNLL    /    nats per token    /    asinh scale", color=NAVY)
    fig.text(0.97, 0.48 / height, "Columns = sublayers", ha="right", color=NAVY)
    fig.savefig(path, dpi=180)
    plt.close(fig)
