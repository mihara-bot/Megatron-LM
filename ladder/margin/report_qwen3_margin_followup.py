"""Tabulate the paired SFN replication and temperature controls from verified endpoints."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from ladder.margin import run_qwen3_r2_margin_matrix as original
from ladder.margin.prepare_transfer_sources import read_jsonl
from ladder.margin.report_qwen3_r2_margin_matrix import METRICS, plot, read_scores, write_table
from ladder.margin.report_transfer_factorial import different_paths, task_results
from ladder.margin.run_qwen3_margin_followup import (
    ARMS,
    DATA,
    NEW_SEEDS,
    OLD_SEED,
    REPO,
    RUN_DIR,
    TPP50,
    WEAK,
    run_name,
)

GRID = "grid_shortest_multi"
PRIMARY_T = "0.6"
LEGACY = REPO / original.RUN_DIR / "evals"
FOLLOWUP = REPO / RUN_DIR / "evals"
# A contrast is a linear combination of (pretrain, SFT) cells, evaluated within one seed.
CONTRASTS = {
    "reverse_sft_only_minus_zero": [(1, "zero", "r02"), (-1, "zero", "zero")],
    "reverse_pre_only_minus_zero": [(1, "r02", "zero"), (-1, "zero", "zero")],
    "double_reverse_minus_sft_only": [(1, "r02", "r02"), (-1, "zero", "r02")],
    "double_reverse_minus_pre_only": [(1, "r02", "r02"), (-1, "r02", "zero")],
    "reverse_stage_interaction": [(1, "r02", "r02"), (-1, "zero", "r02"),
                                  (-1, "r02", "zero"), (1, "zero", "zero")],
    "reverse_sft_minus_forward_sft": [(1, "zero", "r02"), (-1, "zero", "f02")],
}


def common_probabilities(path_sets):
    """Compare correct paths on identical boards with >=4 correct samples in every arm."""
    common = set.intersection(*[{q for q, counts in paths.items() if sum(counts.values()) >= 4}
                                for paths in path_sets])
    return len(common), [mean(different_paths(paths[q]) for q in sorted(common)) if common else None
                         for paths in path_sets]


def grid_sweep(key, name, checkpoint, score_root, docs):
    records = {}
    for temp in original.TEMPS:
        root = score_root if temp == PRIMARY_T else FOLLOWUP
        folder, _ = read_scores(root / "fresh", name, checkpoint, (GRID,), temp)
        row, _, paths = task_results(folder, GRID, docs, checkpoint, temperature=float(temp))
        records[temp] = (dict(**key, temperature=float(temp), boards=len(docs),
                              pass_at_1=row["pass_at_1"], pass_at_64=row["pass_at_64"],
                              solution_coverage=row["coverage"]), paths)
    return records


def compare_temperatures(key, grids, controls, target):
    """Keep the reverse arm at T=0.6 and pick the closest measured pass@1 for each control."""
    target_pass = grids[target][PRIMARY_T][0]["pass_at_1"]
    temps = {target: PRIMARY_T}
    for arm in controls:
        def distance(temp):
            return abs(grids[arm][temp][0]["pass_at_1"] - target_pass), abs(float(temp) - float(PRIMARY_T))
        temps[arm] = min(original.TEMPS, key=distance)
    count, probabilities = common_probabilities([grids[a][t][1] for a, t in temps.items()])
    rows = []
    for (arm, t), prob in zip(temps.items(), probabilities):
        scores = grids[arm][t][0]
        gap = scores["pass_at_1"] - target_pass
        rows.append(dict(**key, reference_sft=target, reference_temperature=float(PRIMARY_T),
                         sft=arm, temperature=float(t),
                         reference_pass_at_1=target_pass, pass_at_1=scores["pass_at_1"],
                         pass_at_1_gap=gap, within_one_percentage_point=abs(gap) <= 0.01 + 1e-12,
                         solution_coverage=scores["solution_coverage"], common_boards=count,
                         different_path_probability=prob))
    return rows


def grid_comparisons(key, grids, comparisons, tables):
    for controls, target in comparisons:
        arms = (*controls, target)
        for t in original.TEMPS:
            count, probs = common_probabilities([grids[a][t][1] for a in arms])
            for arm, prob in zip(arms, probs):
                tables["grid_diversity"].append(dict(**key, comparison=target, sft=arm,
                      temperature=float(t), common_boards=count, different_path_probability=prob))
        tables["grid_accuracy_matched"].extend(compare_temperatures(key, grids, controls, target))


def paired_rows(seed, scores, paths):
    vals = defaultdict(dict)
    for row in scores:
        if row["seed"] != seed or row["sft"] == "pretrained":
            continue
        for metric in (*METRICS, "solution_coverage"):
            if row.get(metric) is not None:
                vals[row["split"], row["task"], metric][row["pretrain"], row["sft"]] = row[metric]
    for name, terms in CONTRASTS.items():
        for (split, task, metric), cells in vals.items():
            delta = sum(w * cells[p, s] for w, p, s in terms)
            yield dict(seed=seed, contrast=name, split=split, task=task, metric=metric,
                       delta=delta, common_boards=None)
        for split in ("test", "fresh"):
            count, probs = common_probabilities([paths[split, p, s] for _, p, s in terms])
            delta = sum(term[0] * prob for term, prob in zip(terms, probs)) if count else None
            yield dict(seed=seed, contrast=name, split=split, task=GRID,
                       metric="different_path_probability", delta=delta, common_boards=count)


def summarize_pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["contrast"], row["split"], row["task"], row["metric"]].append(row["delta"])
    for (name, split, task, metric), deltas in groups.items():
        measured = [v for v in deltas if v is not None]
        yield dict(contrast=name, split=split, task=task, metric=metric, seeds=len(deltas),
                   measured_seeds=len(measured), mean_delta=mean(measured) if measured else None,
                   seed_sd=stdev(measured) if len(measured) > 1 else None)


def mean_cells(scores):
    cells = defaultdict(list)
    for row in scores:
        if row["sft"] != "pretrained":
            cells[row["pretrain"], row["sft"], row["split"], row["task"]].append(row)
    return [dict(pretrain=p, sft=s, split=split, task=task,
                 **{m: mean(r[m] for r in reps) for m in METRICS})
            for (p, s, split, task), reps in cells.items()]


def plot_grid(rows, dest):
    import matplotlib.pyplot as plt

    for seed in sorted({r["seed"] for r in rows}):
        subset = [r for r in rows if r["seed"] == seed and r["sft"] != "pretrained"]
        pres = list(dict.fromkeys(r["pretrain"] for r in subset))
        fig, axes = plt.subplots(2 if len(pres) > 4 else 1, min(len(pres), 4),
                                 figsize=(4 * min(len(pres), 4), 7 if len(pres) > 4 else 4),
                                 squeeze=False, constrained_layout=True)
        for pre, ax in zip(pres, axes.flat):
            lines = defaultdict(list)
            for r in subset:
                if r["pretrain"] == pre:
                    lines[r["sft"]].append(r)
            for arm, curve in lines.items():
                ax.plot([r["pass_at_1"] for r in curve], [r["solution_coverage"] for r in curve],
                        "o-", markersize=3, label=arm)
            ax.set(title=f"Pretraining: {pre}", xlabel="Grid pass@1", ylabel="Correct path coverage")
        for ax in list(axes.flat)[len(pres):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        fig.savefig(dest / f"fresh_grid_temperatures_seed{seed}.pdf")
        plt.close(fig)


def plot_paired(rows, dest):
    import matplotlib.pyplot as plt

    outcomes = [
        ("original", "gsm8k", "pass@1", "GSM8K pass@1"),
        ("original", "math", "pass@1", "MATH pass@1"),
        ("original", "countdown_multi", "pass@1", "Countdown Multi pass@1"),
        ("original", "countdown_multi", "pass@64", "Countdown Multi pass@64"),
        ("test", "harp_multi", "pass@1", "HARP pass@1"),
        ("fresh", GRID, "pass@1", "Fresh Grid pass@1"),
        ("fresh", GRID, "solution_coverage", "Fresh Grid path coverage"),
        ("fresh", GRID, "different_path_probability", "Fresh Grid distinct-path probability"),
    ]
    seeds = sorted({r["seed"] for r in rows})
    contrasts = [("reverse_sft_only_minus_zero", "Reverse SFT compared with zero margin"),
                 ("double_reverse_minus_sft_only", "Double Reverse compared with Reverse SFT only")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True)
    for ax, (contrast, title) in zip(axes, contrasts):
        for index, seed in enumerate(seeds):
            deltas = {(r["split"], r["task"], r["metric"]): r["delta"] for r in rows
                      if r["seed"] == seed and r["contrast"] == contrast}
            points = [(v, i) for i, (split, task, metric, _) in enumerate(outcomes)
                      if (v := deltas[split, task, metric]) is not None]
            offset = 0.12 * (index - (len(seeds) - 1) / 2)
            ax.scatter([100 * v for v, _ in points], [i + offset for _, i in points], label=str(seed))
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set(title=title, xlabel="Paired difference (percentage points)")
    axes[0].set_yticks(range(len(outcomes)), [o[3] for o in outcomes])
    axes[0].invert_yaxis()
    axes[-1].legend(title="Training seed")
    fig.savefig(dest / "paired_effects.pdf")
    plt.close(fig)


def collect(phase, docs, sft_step):
    tables = defaultdict(list)
    rung = "r3" if phase == "r3" else "r2"
    seeds = (OLD_SEED, *NEW_SEEDS) if phase == "r2" else (OLD_SEED,)
    pres = original.STAGES if phase in ("grid", "weak") else ARMS
    fins = original.STAGES if phase == "grid" else ARMS
    comparisons = [(("zero", "f02"), "r02")]
    if phase == "grid":
        comparisons += [(("zero", "f05"), "r05"), (("zero", "f10"), "r10")]
    if phase == "weak":
        fins = (ARMS[0], ARMS[2], *WEAK)
        comparisons = [(("zero", "r02"), arm[0]) for arm in WEAK]
    for seed in seeds:
        paths = {}
        for pre in pres:
            grids = {}
            group = dict(rung=rung, seed=seed, pretrain=pre[0])
            for fin in (None, *fins):
                label = fin[0] if fin else "pretrained"
                key = dict(**group, sft=label)
                name = run_name(rung, seed, pre, fin)
                ckpt = f"iter_{sft_step}" if fin else f"tpp50_iter{TPP50[rung]}"
                root = LEGACY if rung == "r2" and seed == OLD_SEED and fin not in WEAK else FOLLOWUP
                grids[label] = grid_sweep(key, name, ckpt, root, docs["fresh"])
                tables["grid_temperatures"].extend(r for r, _ in grids[label].values())
                if phase == "grid":
                    continue
                for split, tasks in (("original", original.ORIGINAL), ("test", original.TRANSFER),
                                     ("fresh", (GRID,))):
                    folder, vals = read_scores(root if split == "original" else root / split,
                                               name, ckpt, tasks, PRIMARY_T)
                    for task, metrics in vals.items():
                        coverage = None
                        if task == GRID:
                            if split == "fresh":
                                baseline, path = grids[label][PRIMARY_T]
                                coverage = baseline["solution_coverage"]
                            else:
                                baseline, _, path = task_results(folder, task, docs[split], ckpt)
                                coverage = baseline["coverage"]
                            paths[split, pre[0], label] = path
                        elif task == "harp_multi":
                            task_results(folder, task, docs["harp"], ckpt)
                        tables["scores"].append(dict(**key, split=split, task=task,
                                                     **metrics, solution_coverage=coverage))
                if fin:
                    for t in original.TEMPS:
                        tasks = original.ORIGINAL if t == PRIMARY_T else ("countdown_multi",)
                        _, vals = read_scores(root, name, ckpt, tasks, t)
                        tables["countdown_temperatures"].append(dict(**key, temperature=float(t),
                                                                    **vals["countdown_multi"]))
            grid_comparisons(group, grids, comparisons, tables)
        if phase in ("r2", "r3"):
            tables["paired_contrasts"].extend(paired_rows(seed, tables["scores"], paths))
    if phase in ("r2", "r3"):
        tables["paired_summary"].extend(summarize_pairs(tables["paired_contrasts"]))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("grid", "r2", "r3", "weak"))
    phase = parser.parse_args().phase
    bundle = Path(os.environ["SOURCE_BUNDLE"])
    docs = {"test": read_jsonl(DATA / "test/grid_shortest_multi.jsonl"),
            "harp": read_jsonl(DATA / "test/harp_multi.jsonl"),
            "fresh": read_jsonl(bundle / "fresh/grid_shortest_multi.jsonl")}
    step = json.loads((DATA / "stats.json").read_text())["rows_out"] // int(os.environ["SFT_GBS"])
    tables = collect(phase, docs, step)
    dest = REPO / RUN_DIR / "reports" / phase
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_table(dest / (name + ".csv"), rows)
    plot_grid(tables["grid_temperatures"], dest)
    if phase in ("r2", "r3"):
        plot(mean_cells(tables["scores"]), dest, [a[0] for a in ARMS], "Qwen3 " + phase.upper() + " SFN")
        plot_paired(tables["paired_contrasts"], dest)
    print("Verified", phase, {name: len(rows) for name, rows in tables.items()}, dest)


if __name__ == "__main__":
    main()
