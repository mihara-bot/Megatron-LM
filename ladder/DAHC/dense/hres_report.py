"""Summarize joint H_res winner counts and draw depth profiles and transport maps."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

AGREEMENT = 0.90
SHARP = 0.90


def effective(h):
    p = h / h.sum(axis=0)
    return np.exp(-(p * np.log(p.clip(min=1e-30))).sum(axis=0)).mean()


def site_metrics(mean, counts, sharp_counts):
    """Decode the histogram of complete source tuples, including non-bijections."""
    h = np.asarray(mean, dtype=float)
    n = len(h)
    counts = np.asarray(counts)
    if (
        n not in (3, 4)
        or h.shape != (n, n)
        or counts.shape != (n**n,)
        or not np.isfinite(h).all()
        or (h < 0).any()
        or not np.allclose(h.sum(0), 1, atol=0.005)
        or counts.sum() <= 0
        or (counts < 0).any()
    ):
        raise ValueError("Invalid H_res data")
    sharp = np.asarray(sharp_counts)
    if sharp.shape != counts.shape or (sharp < 0).any() or (sharp > counts).any():
        raise ValueError("Invalid sharp-token counts")
    j = np.arange(n)
    codes = np.arange(n**n)[:, None] // (n**j) % n
    weights = counts / counts.sum()
    marginal = np.stack([np.bincount(c, weights, minlength=n) for c in codes.T], axis=1)
    mode = marginal.argmax(0)
    valid = (np.sort(codes, axis=1) == j).all(1)
    if sharp[~valid].any():
        raise ValueError("Sharp-token histogram contains a non-bijection")
    index = mode @ (n**j)
    low = max(0.0, 1 - (1 - marginal.max(0)).sum())
    shared = bool(valid[index] and low >= AGREEMENT)
    sharpness = h.max(0).mean()
    perms = np.array(list(itertools.permutations(range(n))))
    assignment = h[perms, j].mean(1)
    best = perms[assignment.argmax()]
    return dict(
        permutation="".join(map(str, mode)) if valid[index] else "-",
        agreement_low=low,
        agreement_exact=weights[index] if valid[index] else None,
        res_perm_valid=weights[valid].sum(),
        token_sharp90=sharp.sum() / counts.sum(),
        token_fixed90=sharp.max() / counts.sum(),
        shared=shared,
        sharpness=sharpness,
        mean_effective=effective(h),
        res_diag_mass=h.trace() / n,
        nearest="".join(map(str, best)),
        q=assignment.max(),
        mode_min=h[mode, j].min() if valid[index] else None,
        near=bool(shared and sharpness >= SHARP),
    )


def read(path):
    data = json.loads(path.read_text())
    m = data["manifest"]
    info = {key: m[key] for key in ("family", "width", "init_seed", "tpp", "iteration")}
    depth = {"llama3": 20, "qwen3": 28}[m["family"]]
    tokens = data["tokens"]
    if (
        any(
            len(data[k]) != 2 * depth
            for k in (
                "counts",
                "sharp_counts",
                "token_all_columns90",
                "mean",
                "res_effective_streams",
                "tie_fraction",
            )
        )
        or tokens != len(m["sample"]["offsets"]) * m["length"]
        or m["iteration"] != 550 * m["tpp"]
    ):
        raise ValueError(f"Incomplete probe: {path}")
    rows = []
    for s, h in enumerate(data["mean"]):
        counts = data["counts"][s]
        if len(h) != m["width"] or sum(counts) != tokens:
            raise ValueError(f"Wrong width or sample count at {path}:{s}")
        rows.append(
            dict(
                **info,
                tokens=tokens,
                site=s,
                layer=s // 2,
                role="mlp" if s % 2 else "attn",
                res_effective_streams=data["res_effective_streams"][s],
                tie_fraction=data["tie_fraction"][s],
                token_all_columns90=data["token_all_columns90"][s],
                **site_metrics(h, counts, data["sharp_counts"][s]),
            )
        )
    return m, rows, np.asarray(data["mean"])


def summarize(rows):
    info = {
        key: rows[0][key] for key in ("family", "width", "init_seed", "tpp", "iteration", "tokens")
    }
    near = [r["near"] for r in rows]
    return dict(
        **info,
        sites=len(rows),
        valid_mode=sum(r["permutation"] != "-" for r in rows),
        shared=sum(r["shared"] for r in rows),
        sharp90=sum(r["sharpness"] >= SHARP for r in rows),
        near80=sum(r["shared"] and r["sharpness"] >= 0.8 for r in rows),
        near90=sum(near),
        near95=sum(r["shared"] and r["sharpness"] >= 0.95 for r in rows),
        all_columns90=sum(r["shared"] and r["mode_min"] >= 0.9 for r in rows),
        near_layers=sum(a and b for a, b in zip(near[::2], near[1::2])),
        median_sharpness=np.median([r["sharpness"] for r in rows]),
        median_q=np.median([r["q"] for r in rows]),
        median_perm_valid=np.median([r["res_perm_valid"] for r in rows]),
        exact_shared90=sum(
            (r["agreement_exact"] or 0) >= AGREEMENT and r["sharpness"] >= SHARP for r in rows
        ),
        token_sharp_sites=sum(r["token_sharp90"] >= 0.90 for r in rows),
        token_fixed_sites=sum(r["token_fixed90"] >= 0.90 for r in rows),
        median_token_sharp=np.median([r["token_sharp90"] for r in rows]),
        median_token_fixed=np.median([r["token_fixed90"] for r in rows]),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(r):
    name = "Llama 3" if r["family"] == "llama3" else "Qwen 3"
    return f"{name} R2   /   mHC-{r['width']}   /   seed {r['init_seed']}   /   TPP {r['tpp']}"


def atlas(plt, rows, matrices, path, pdf):
    """Plot all token-mean transports in forward order on a shared probability scale."""
    nrows = len(rows) // 8
    height = 1.95 * nrows + 1.62
    fig, axes = plt.subplots(nrows, 8, figsize=(14, height))
    fig.subplots_adjust(
        left=0.035,
        right=0.925,
        top=1 - 1.78 / height,
        bottom=0.32 / height,
        hspace=0.46,
        wspace=0.16,
    )
    fig.text(
        0.035,
        1 - 0.42 / height,
        r"$H^{\mathrm{res}}$   /   " + label(rows[0]),
        size=17,
        weight="bold",
    )
    fig.text(
        0.035,
        1 - 0.76 / height,
        f"Step {rows[0]['iteration']:,}     •     {rows[0]['tokens']:,} validation tokens     •     "
        f"{len(rows)} sublayers in forward order     •     rows = source streams, columns = destination streams",
        size=10,
    )
    fig.text(
        0.035,
        1 - 1.02 / height,
        "Each title shows the mode permutation and its agreement lower bound. "
        "Bold = shared by ≥ 90% of tokens. A dash indicates no bijective mode.",
        size=10,
    )
    for ax, r, h in zip(axes.flat, rows, matrices):
        img = ax.imshow(h, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_axis_off()
        agr = f"{r['agreement_low']:.3f}" if r["permutation"] != "-" else "–"
        ax.set_title(
            f"s{r['site']}  L{r['layer']}.{r['role']}\n{r['permutation']}   agr {agr}",
            fontsize=9.2,
            pad=5,
            linespacing=1.2,
            weight="bold" if r["shared"] else "normal",
            color="#131922" if r["shared"] else "#697586",
        )
    cax = fig.add_axes([0.942, 0.21, 0.012, 0.54])
    fig.colorbar(img, cax=cax, ticks=[0, 0.25, 0.50, 0.75, 1])
    cax.tick_params(labelsize=8, length=3)
    cax.set_title("Mean H", fontsize=9, pad=9)
    fig.savefig(path, dpi=200)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def galleries(plt, groups, matrices, out):
    from matplotlib.backends.backend_pdf import PdfPages

    lines = [
        "# Hres 逐子层热力图",
        "",
        "[返回结果报告](README.md) · [下载完整 PDF](Hres_atlas.pdf)",
        "",
        "按训练预算从大到小排列。每个方块是一处子层在验证 token 上的平均 Hres，行是源流，列是目标流。"
        "所有图共用 0–1 色标，紫色接近 0，黄色接近 1。每行从左到右交替显示 attention 和 MLP。",
        "",
        "### 先看懂标题和颜色",
        "",
        "1. **众数为置换**。每个 token 在每列选权重最大的源，再看每列最常选哪个源。若这些来源互不重复，如 `2310`，就构成置换。短横线表示有重复来源。",
        "2. **共享置换**。置换合法且 `agr ≥ 0.90`，即至少 90% 的 token 在所有列上同时匹配这组来源。图中用黑色粗体标出，agr 为比例下界。",
        "3. **共享且锐利**。还要求平均矩阵各列最大权重的均值 ≥ 0.90。越接近 1 的格子越黄。粗体只标记共享，不能单凭粗体判定锐利。",
        "",
    ]
    if (out / "figures/agr_sharpness.png").exists():
        lines.extend(
            [
                "**agr 看谁排第一，锐度看第一名分到多少权重。** 每个 token 都分成 55% 和 45%，与每个 token 都分成 95% 和 5%，第一名完全一样，但平均权重差别很大。",
                "",
                "agr 是所有列同时匹配的保守下界。它低于 90% 时，实际匹配率仍可能超过 90%。[用 100 个 token 手算一次](README.md#agr-和锐度怎么读) · [查看频率和权重对照图](figures/agr_sharpness.png)",
                "",
            ]
        )
    lines.extend(
        ["层号和子层号从 0 开始。[查看公式和三个实际子层的对比](README.md#如何读懂三个判据)。", ""]
    )
    with PdfPages(out / "Hres_atlas.pdf", metadata={"Title": "R2 mHC | Hres by sublayer"}) as pdf:
        budget = None
        for key in sorted(groups, key=lambda k: (-k[-1], *k[:-1])):
            rows = groups[key]
            r = rows[0]
            if r["tpp"] != budget:
                budget = r["tpp"]
                lines.extend([f"## TPP{budget}", ""])
            stem = f"{r['family']}_n{r['width']}_seed{r['init_seed']}_tpp{budget}"
            path = f"figures/{stem}_maps.png"
            atlas(plt, rows, matrices[key], out / path, pdf)
            title = label(r)
            lines.extend([f"### {title}", "", f"[![{title}]({path})]({path})", ""])
    (out / "Hres_atlas.md").write_text("\n".join(lines), encoding="utf-8")


def profiles(plt, rows, path):
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12.8, 10))
    fig.subplots_adjust(top=0.87, left=0.16, right=0.97, bottom=0.09, hspace=0.22)
    fig.text(0.055, 0.94, label(rows[0]), size=16, weight="bold")
    fig.text(
        0.055,
        0.90,
        "Teal bands mark shared, sharp sites. Grey dashed rules mark the 0.90 cutoffs.",
        size=10,
    )
    series = [
        (
            "Effective sources",
            [("res_effective_streams", "per token"), ("mean_effective", "of mean H")],
        ),
        ("Sharpness", [("sharpness", "column maxima"), ("q", "best bijection")]),
        (
            "Token fraction",
            [("agreement_low", "agr, valid modes only"), ("res_perm_valid", "any permutation")],
        ),
        (
            "Sharp tokens",
            [
                ("token_sharp90", "any sharp permutation"),
                ("token_fixed90", "most frequent sharp permutation"),
            ],
        ),
        ("Diagonal mass", [("res_diag_mass", "mean diagonal")]),
    ]
    n = rows[0]["width"]
    for i, (ax, (title, lines)) in enumerate(zip(axes, series)):
        for r in rows:
            if r["near"]:
                ax.axvspan(r["site"] - 0.5, r["site"] + 0.5, color="#dcf3ed", lw=0)
        if i in (1, 2, 3):
            ax.axhline(0.9, color="#808c9a", lw=1, ls="--")
        for j, (key, legend) in enumerate(lines):
            values = [
                r[key] if key != "agreement_low" or r["permutation"] != "-" else np.nan
                for r in rows
            ]
            ax.plot(
                values,
                ["o-", "x--"][j],
                ms=3.4,
                lw=[1.8, 1.25][j],
                color=["#24518b", "#bd4b15"][j],
                label=legend,
            )
        ax.set_ylabel(title, rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim((0.9, n + 0.1) if i == 0 else (-0.04, 1.05))
        ax.set_yticks(range(1, n + 1) if i == 0 else [0, 0.5, 1])
        ax.grid(axis="y", alpha=0.22)
        ax.spines[:].set_visible(False)
        ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1, 1.21), frameon=False, fontsize=9)
    axes[-1].set(
        xticks=range(0, len(rows), 2),
        xlim=(-0.5, len(rows) - 0.5),
        xlabel="Sublayer s   /   even = attention, odd = MLP",
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def overview(plt, groups, path):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    families = sorted({rows[0]["family"] for rows in groups})
    panels = [[r for r in groups if r[0]["family"] == family] for family in families]
    budgets = sorted({rows[0]["tpp"] for rows in groups})
    budget_label = " / ".join(f"TPP {b}" for b in budgets)
    row_height = 0.55 if len(budgets) == 1 else 0.40
    height = row_height * len(groups) + 2.55 + (len(panels) - 1) * 0.92
    fig, axes = plt.subplots(
        len(panels), 1, squeeze=False, figsize=(17, height), height_ratios=list(map(len, panels))
    )
    fig.subplots_adjust(
        top=1 - 1.82 / height,
        left=0.173,
        right=0.74,
        bottom=0.73 / height,
        hspace=0.92 * len(panels) / (row_height * len(groups)),
    )
    fig.text(
        0.035,
        1 - 0.43 / height,
        f"H_res permutations by sublayer    /    {budget_label}",
        size=18,
        weight="bold",
    )
    fig.text(
        0.035,
        1 - 0.76 / height,
        "R2 validation    /    color shows the highest criterion met    /    counts at right include all sites meeting each criterion",
        size=10.5,
    )
    colors = ["#e0e5ed", "#7faadf", "#efa337", "#00746c"]
    names = [
        "No bijective mode",
        "Permutation only (agr < 0.90)",
        "Shared (sharpness < 0.90)",
        "Shared+Sharp (sharpness ≥ 0.90)",
    ]
    fig.legend(
        handles=[Patch(color=c, label=t) for c, t in zip(colors, names)],
        ncol=4,
        loc="center left",
        bbox_to_anchor=(0.028, 1 - 1.10 / height),
        frameon=False,
    )
    for ax, group in zip(axes.flat, panels):
        n = len(group[0])
        name = "Llama 3" if group[0][0]["family"] == "llama3" else "Qwen 3"
        ax.set_title(f"{name}     /     {n//2} layers", loc="left", size=12, weight="bold", pad=10)
        mat = [
            [int(r["permutation"] != "-") + int(r["shared"]) + int(r["near"]) for r in rows]
            for rows in group
        ]
        ax.pcolormesh(
            mat, cmap=ListedColormap(colors), vmin=0, vmax=3, edgecolors="white", linewidth=0.65
        )
        ax.invert_yaxis()
        ax.set_xticks(np.arange(0, n, 2) + 0.5, range(0, n, 2))
        ax.set_yticks(
            np.arange(len(group)) + 0.5,
            [
                f"mHC-{r['width']}  seed {r['init_seed']}  TPP {r['tpp']:>3}"
                for r in (g[0] for g in group)
            ],
            fontfamily="monospace",
            fontsize=10,
        )
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        columns = [
            (1.088, "Permutation", "#285993"),
            (1.206, "Shared", "#995000"),
            (1.334, "Shared+Sharp", "#00746c"),
        ]
        for x, title, color in columns:
            ax.annotate(
                title,
                xy=(x, 1),
                xycoords="axes fraction",
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=color,
            )
        for i, row in enumerate(mat):
            for level, (x, _, color) in enumerate(columns, start=1):
                count = sum(value >= level for value in row)
                ax.text(
                    x,
                    (len(mat) - i - 0.5) / len(mat),
                    f"{count} ({count / n:.2%})" if level == 1 else str(count),
                    transform=ax.transAxes,
                    va="center",
                    ha="center",
                    weight="bold",
                    color=color,
                    fontfamily="monospace",
                )
            if i and group[i][0]["tpp"] <= group[i - 1][0]["tpp"]:
                ax.axhline(i, color="white", lw=3)
    fig.text(
        0.457,
        0.18 / height,
        "Sublayer s   /   even = attention, odd = MLP   /   budgets are separate endpoints",
        ha="center",
        size=10,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def token_comparison(plt, groups, path):
    """Compare dynamic and fixed sharp permutations without pooling different depths."""
    families = sorted({rows[0]["family"] for rows in groups})
    panels = [[r for r in groups if r[0]["family"] == family] for family in families]
    fig, axes = plt.subplots(
        len(panels),
        2,
        squeeze=False,
        figsize=(14, 3.3 + 0.56 * len(groups)),
        height_ratios=list(map(len, panels)),
    )
    fig.subplots_adjust(top=0.72, bottom=0.18, left=0.17, right=0.97, wspace=0.05, hspace=0.65)
    fig.text(
        0.038, 0.925, "Can the permutation change from token to token?", size=18, weight="bold"
    )
    fig.text(
        0.038,
        0.865,
        f"R2   /   TPP {groups[0][0]['tpp']}   /   sharp tokens have a bijective argmax and average winning weight ≥ 0.90",
        size=11,
    )
    for i, group in enumerate(panels):
        family = "Llama 3" if group[0][0]["family"] == "llama3" else "Qwen 3"
        for j, (key, title) in enumerate(
            [
                ("token_sharp90", "Any sharp permutation"),
                ("token_fixed90", "Most frequent sharp permutation"),
            ]
        ):
            ax = axes[i, j]
            data = np.array([[r[key] for r in rows] for rows in group])
            img = ax.pcolormesh(
                data, cmap="viridis", vmin=0, vmax=1, linewidth=0.35, edgecolors="white"
            )
            ax.invert_yaxis()
            ax.spines[:].set_visible(False)
            ax.set_xticks(np.arange(0, data.shape[1], 4) + 0.5, range(0, data.shape[1], 4))
            ax.tick_params(length=0, pad=6)
            ax.set_yticks([])
            if j == 0:
                ax.set_yticks(
                    np.arange(len(group)) + 0.5,
                    [f"mHC-{g[0]['width']}   seed {g[0]['init_seed']}" for g in group],
                )
                ax.text(
                    -0.32,
                    1 + 0.17 * 4 / len(group),
                    family,
                    transform=ax.transAxes,
                    weight="bold",
                    size=12,
                )
            if i == 0:
                ax.set_title(title, size=12, weight="bold", pad=14)
    cax = fig.add_axes([0.37, 0.076, 0.40, 0.022])
    fig.colorbar(img, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.50, 0.75, 1])
    fig.text(0.17, 0.077, "Fraction of all tokens", size=10)
    fig.text(0.97, 0.077, "Columns = sublayers", size=10, ha="right")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    figdir = args.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"text.color": "#162b41", "axes.labelcolor": "#283b4e", "axes.titlecolor": "#162b41"}
    )
    samples, groups, matrices = {}, {}, {}
    for path in sorted(args.raw.glob("*.json")):
        manifest, rows, h = read(path)
        r = rows[0]
        family = r["family"]
        signature = (manifest["length"], manifest["sample"])
        if samples.setdefault(family, signature) != signature:
            raise ValueError(f"Mismatched validation blocks in {path}")
        key = (family, -r["width"], r["init_seed"], r["tpp"])
        if key in groups:
            raise ValueError(f"Duplicate checkpoint: {path}")
        groups[key] = rows
        stem = f"{family}_n{r['width']}_seed{r['init_seed']}_tpp{r['tpp']}"
        matrices[key] = h
        profiles(plt, rows, figdir / f"{stem}_depth.png")
    if not groups:
        p.error("No H_res data")
    galleries(plt, groups, matrices, args.out)
    ordered = [groups[k] for k in sorted(groups)]
    write_csv(args.out / "sites.csv", list(itertools.chain.from_iterable(ordered)))
    write_csv(args.out / "summary.csv", [summarize(rows) for rows in ordered])
    overview(plt, ordered, figdir / "overview.png")
    for tpp in sorted({rows[0]["tpp"] for rows in ordered}):
        cohort = [rows for rows in ordered if rows[0]["tpp"] == tpp]
        overview(plt, cohort, figdir / f"overview_tpp{tpp}.png")
        token_comparison(plt, cohort, figdir / f"tokens_tpp{tpp}.png")


if __name__ == "__main__":
    main()
