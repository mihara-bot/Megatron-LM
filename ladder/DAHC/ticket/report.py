"""Summarize completed H_res probes and paired rewind experiments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ladder.analysis.lr_fit import TRAIN, parse_log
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


def completed(root, budget):
    """Verify the budget, endpoint and paired model identity before pooling runs."""
    tag = "main" if budget == 100 else f"tpp{budget}"
    target = 550 * budget
    for done in sorted(root.glob(f"train/ht-*-{budget}/done")):
        directory = done.parent
        if done.read_text().split()[1:] != [tag, str(target)]:
            raise ValueError(f"Inconsistent final iteration in {done}")
        spec = json.loads((directory / "ticket.json").read_text())
        model = exp.key(spec["family"], spec["width"], spec["seed"])
        arm = spec["arm"]
        if directory.name != f"ht-{model}-{arm}-{budget}":
            raise ValueError(f"Unexpected ticket: {directory}")
        yield directory, dict(model=model, tpp=budget, arm=arm), tag, target


def training(root, budget):
    """Read only the requested terminal validation, never a nearby step or another budget."""
    losses = {}
    for directory, key, tag, target in completed(root, budget):
        endpoints = set()
        for log in directory.glob(f"*-{tag}-*.out"):
            info = parse_log(log)
            if info and info["tag"] == tag and target in info["valid"]:
                endpoints.add(info["valid"][target])
        if len(endpoints) != 1 or not np.isfinite(next(iter(endpoints))):
            raise ValueError(f"Missing or conflicting validation at {target}: {directory}")
        losses.setdefault(key["model"], {})[key["arm"]] = endpoints.pop()
    for model, values in losses.items():
        for arm, nll in values.items():
            row = dict(model=model, tpp=budget, arm=arm, nll=nll)
            for baseline in (
                "original",
                "matched",
                "identity",
                "mean",
                "static",
                "learnable_static",
            ):
                row[f"vs_{baseline}"] = nll - values[baseline] if baseline in values else None
            yield row


def curves(root, budget):
    """Merge resumed stable and decay logs, keeping the latest record for each step."""
    for directory, key, tag, target in completed(root, budget):
        steps = {}
        for log in sorted(directory.glob("*.out"), key=lambda p: p.stat().st_mtime_ns):
            info = parse_log(log)
            if not info or info["tag"] not in ("main", tag):
                continue
            phase = info["tag"]
            for step in info["train"].keys() | info["valid"].keys():
                if step > target:
                    continue
                row = steps.setdefault(
                    (step, phase),
                    dict(
                        **key,
                        phase=phase,
                        step=step,
                        lr=None,
                        train_loss=None,
                        valid_loss=None,
                        grad_norm=None,
                        ms_per_iter=None,
                        tokens_per_s=None,
                    ),
                )
                if step in info["valid"]:
                    row["valid_loss"] = info["valid"][step]
                if step in info["train"]:
                    row["lr"], row["train_loss"] = info["train"][step]
            with log.open(errors="ignore") as f:
                for line in f:
                    match = TRAIN.search(line)
                    if not match or int(match[1]) > target:
                        continue
                    row = steps[int(match[1]), phase]
                    for field in line.split("|"):
                        name, _, value = field.strip().partition(":")
                        if name == "grad norm":
                            row["grad_norm"] = float(value)
                        if name == "elapsed time per iteration (ms)":
                            ms = row["ms_per_iter"] = float(value)
                            if ms > 0:
                                row["tokens_per_s"] = info["tok_per_iter"] * 1000 / ms
        yield from (steps[k] for k in sorted(steps))


def diagnostics(root, budget):
    """Flatten rank-zero snapshots. Keep the full mean matrices in the source JSON."""
    for directory, key, tag, target in completed(root, budget):
        for path in sorted(directory.glob("diagnostics/*/*.json")):
            phase = path.parent.name
            doc = json.loads(path.read_text())
            if phase not in ("main", tag) or doc["iteration"] > target:
                continue
            for site, stats in enumerate(doc["sites"]):
                yield dict(
                    **key,
                    phase=phase,
                    step=doc["iteration"],
                    split=path.stem.split("_")[0],
                    site=site,
                    tokens=stats["tokens"],
                    sharpness=stats["sharpness"],
                    token_rms=stats["token_rms"],
                    difference_energy=stats["difference_energy"],
                    alpha_mean=stats.get("alpha_mean"),
                    alpha_std=stats.get("alpha_std"),
                )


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
        write_csv(out / f"curves_tpp{args.budget}.csv", list(curves(args.root, args.budget)))
        samples = list(diagnostics(args.root, args.budget))
        if samples:
            write_csv(out / f"diagnostics_tpp{args.budget}.csv", samples)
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
