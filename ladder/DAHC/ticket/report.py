"""Summarize completed H_res probes and paired rewind experiments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ladder.analysis.lr_fit import parse_log
from ladder.DAHC.ticket import experiment as exp


def frozen(root, stage):
    for file in sorted(root.glob(f"probe/*/{stage}/results.json")):
        model = file.parents[1]
        doc = json.loads(file.read_text())
        for field in ("manifest", "calibration"):
            if doc[field] != exp.digest(model / f"{field}.json"):
                raise ValueError(f"Modified {field}: {model}")
        stats = json.loads((model / "calibration.json").read_text())["stats"]
        if stage == "p1-mean" and doc["p1"] != exp.digest(model / "p1/results.json"):
            raise ValueError(f"Modified P1: {model}")
        plan = exp.cases("p1" if stage == "p1-mean" else stage, stats)
        if stage == "p1-mean":
            del plan["original"]
            if doc["results"].keys() != plan.keys():
                raise ValueError(f"Incomplete Mean results: {file}")
        for name, (arm, sites) in plan.items():
            result = doc["results"][name].copy()
            if result.pop("sites") != sites:
                raise ValueError(f"Unexpected intervention: {file} {name}")
            row = dict(model=model.name, case=name, count=len(sites), **result)
            if stage in ("p1", "p1-mean"):
                if arm is None:
                    continue
                row.update(stats[sites[0]])
            yield row


def training(root, budget):
    """Read only the requested terminal validation, never a nearby step or another budget."""
    tag = "main" if budget == 100 else f"tpp{budget}"
    target = 550 * budget
    losses = {}
    for done in sorted(root.glob(f"train/ht-*-{budget}/done")):
        directory = done.parent
        if done.read_text().split()[1:] != [tag, str(target)]:
            raise ValueError(f"Inconsistent final iteration in {done}")
        spec = json.loads((directory / "ticket.json").read_text())
        model = exp.key(spec["family"], spec["width"], spec["seed"])
        arm = spec["arm"]
        if directory.name != f"ht-{model}-{arm}-{budget}":
            raise ValueError(f"Unexpected ticket: {directory}")
        endpoints = set()
        for log in directory.glob(f"*-{tag}-*.out"):
            info = parse_log(log)
            if info and info["tag"] == tag and target in info["valid"]:
                endpoints.add(info["valid"][target])
        if len(endpoints) != 1 or not np.isfinite(next(iter(endpoints))):
            raise ValueError(f"Missing or conflicting validation at {target}: {directory}")
        losses.setdefault(model, {})[arm] = endpoints.pop()
    for model, values in losses.items():
        for arm, nll in values.items():
            row = dict(model=model, tpp=budget, arm=arm, nll=nll)
            for baseline in ("original", "matched", "static"):
                row[f"vs_{baseline}"] = nll - values[baseline] if baseline in values else None
            yield row


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No completed results for {path.stem}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def plot(stage, model, rows, path):
    import matplotlib.pyplot as plt

    if stage == "p1-mean":
        from ladder.DAHC.ticket.mean_plots import profile

        profile(model, rows, path)
        return
    if stage == "p0":
        groups = list(dict.fromkeys(r["case"].split(".")[0] for r in rows[1:]))
        fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
        for ax, group in zip(axes.flat, groups):
            points = [r for r in rows if r["case"].startswith(group + ".")]
            ax.set_title(
                f"{group if group!='near' else 'Shared+Sharp'}  ({points[0]['count']} sites)"
            )
            ax.axvline(0, color=".7", lw=1)
            if not points[0]["count"]:
                ax.text(0.5, 0.5, "No eligible sites", transform=ax.transAxes, ha="center")
                continue
            for r in points:
                label = r["case"].split(".")[1]
                ax.plot([r["lo"], r["hi"]], [label, label], color="#156782", lw=1.6)
                ax.scatter(r["delta"], label, color="#156782")
            ax.invert_yaxis()
        fig.suptitle(f"{model}    Δ validation NLL vs original (paired 95% CI)")
    else:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained", sharey=True)
        for ax, key, label in zip(
            axes,
            ("site", "agreement_exact", "sharpness", "token_fixed90"),
            ("Sublayer (0-based)", "Exact mode agreement", "Sharpness", "Fixed90"),
        ):
            ax.axhline(0, color=".75", lw=1)
            for role, color in (("attn", "#156782"), ("mlp", "#cc601a")):
                points = [r for r in rows if r["role"] == role and r[key] is not None]
                ax.scatter(
                    [r[key] for r in points],
                    [r["delta"] for r in points],
                    label=role,
                    color=color,
                    s=20,
                    alpha=0.82,
                )
                if key == "site":
                    for r in points:
                        ax.vlines(r[key], r["lo"], r["hi"], color=color, lw=1)
            ax.set_xlabel(label)
        axes[0].legend()
        axes[0].set_ylabel("Δ validation NLL")
        fig.suptitle(f"{model}    One fixed permutation at a time")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["p0", "p1", "p1-mean", "train"])
    p.add_argument("--root", type=Path, default=Path.home() / "runs/hres_ticket_v1")
    p.add_argument("--budget", type=int, choices=(20, 50, 100), default=20)
    args = p.parse_args()
    out = args.root / "reports"
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "train":
        write_csv(out / f"train_tpp{args.budget}.csv", list(training(args.root, args.budget)))
        return
    rows = list(frozen(args.root, args.stage))
    write_csv(out / f"{args.stage}.csv", rows)
    if args.stage == "p1-mean":
        from ladder.DAHC.ticket.mean_plots import overview

        overview(rows, out / "p1-mean_overview.png")
    for model in sorted({r["model"] for r in rows}):
        plot(
            args.stage,
            model,
            [r for r in rows if r["model"] == model],
            out / f"{args.stage}_{model}.png",
        )


if __name__ == "__main__":
    main()
