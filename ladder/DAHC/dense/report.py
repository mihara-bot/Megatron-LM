"""Aggregate only completed dense probe runs. Standard library only."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

LAYOUTS = ("front", "middle", "back", "spread")


def read(path):
    return json.loads(path.read_text())


def interval(values):
    """Paired sequence bootstrap, same resampling indices for each contrast."""
    if len(values) < 2:
        return None, None
    rng = random.Random(1234)
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(1000))
    return draws[24], draws[974]


def contrast(x, y):
    if len(x) != len(y) or not x:
        raise ValueError("Mismatched block counts")
    diffs = [a - b for a, b in zip(x, y)]
    low, high = interval(diffs)
    return dict(delta=mean(diffs), low=low, high=high)


def ranks(vals):
    # Midrank ties. All metrics here are losses (lower is better).
    return {
        i: 1 + sum(x < v for x in vals.values()) + (sum(x == v for x in vals.values()) - 1) / 2
        for i, v in vals.items()
    }


def compare(pred, truth):
    a, b = ranks(pred), ranks(truth)
    center = (len(a) + 1) / 2
    den = math.sqrt(
        sum((x - center) ** 2 for x in a.values()) * sum((x - center) ** 2 for x in b.values())
    )
    rho = sum((a[i] - center) * (b[i] - center) for i in a) / den if den else None
    return dict(
        spearman=rho,
        probe_best=",".join(k for k in a if a[k] == min(a.values())),
        trained_best=",".join(k for k in b if b[k] == min(b.values())),
    )


def collect_veit(folder, base, tables):
    directory = folder / "veit"
    if not (directory / "results.json").exists():
        return
    spec = read(directory / "manifest.json")
    result = read(directory / "results.json")
    identity = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    if spec["forward_manifest"] != identity or result["blocks"] != spec["blocks"]:
        raise ValueError(f"Unpaired Veit results in {directory}")
    meta = dict(base, blocks=result["blocks"], draws=spec["draws"], path_seed=spec["seed"])
    paired = result["forward"]
    for group in ("all", "first", "rest"):
        stats = result[group]
        if stats is None:
            continue
        tables["veit"].append(
            dict(
                **meta,
                positions=group,
                **{k: v for k, v in stats.items() if k not in ("length", "share", "norm")},
                projected_length=stats["length"],
                first_energy_fraction=result["first_energy_fraction"],
                max_nll_difference=result["max_abs_baseline_difference"],
                path_mean_length=(
                    result["paths"]["mean_length"] if group == "all" and result["paths"] else None
                ),
                **{
                    f"rho_{m}": paired.get(m, {}).get("spearman") if group == "all" else None
                    for m in ("pca", "read")
                },
            )
        )
        for s, share in enumerate(stats["share"]):
            tables["veit_sites"].append(
                dict(
                    **meta,
                    positions=group,
                    site=s,
                    layer=s // 2,
                    branch="mlp" if s % 2 else "attn",
                    share=share,
                    norm=stats["norm"][s],
                )
            )
    for i, share in enumerate(result["layer_share"]):
        delta = {m: v["layer_delta"][i] for m, v in paired.items()}
        tables["veit_layers"].append(
            dict(
                **meta,
                layer=i,
                share=share,
                pca_delta=delta.get("pca"),
                read_delta=delta.get("read"),
            )
        )
    paths = result["paths"]
    if paths:
        for k, mass in enumerate(paths["mass"]):
            tables["veit_paths"].append(
                dict(
                    **meta,
                    k=k,
                    mass=mass,
                    mean_norm=paths["mean_norm"][k],
                    max_draw_fraction=paths["max_draw_fraction"][k],
                )
            )


def collect(root, summary=None):
    truth = defaultdict(dict)
    if summary:
        with summary.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["model"].startswith("DA-"):
                    key = (r["family"].lower(), int(r["tpp"]), int(r["init_seed"]))
                    k = r["model"][3:].lower()
                    if k in truth[key]:
                        raise ValueError(f"Duplicate endpoint {key} {k}")
                    truth[key][k] = float(r["val_loss"])
    tables = defaultdict(list)
    groups = {}
    for path in sorted(root.glob("*/*/results.json")):
        folder = path.parent
        meta = read(folder / "manifest.json")
        key = meta["family"], meta["tpp"], meta["init_seed"]
        ids = meta["blocks"]
        if groups.setdefault(meta["family"], ids) != ids:
            raise ValueError(
                f"Unpaired data for {meta['family']}. Report separate experiments separately."
            )
        base = {
            k: meta[k] for k in ("family", "tpp", "init_seed", "width", "depth", "length", "seed")
        }
        base["blocks"] = len(meta["blocks"]["heldout"]["offsets"])
        collect_veit(folder, base, tables)
        results = read(path)
        if set(results) != set(meta["plan"]):
            raise ValueError(f"Incomplete results {folder}")
        scores = {k: read(folder / (k + ".json"))["nll"] for k in results}
        for k, loss in scores.items():
            if len(loss) != base["blocks"] or not math.isclose(
                mean(loss), results[k]["loss"], abs_tol=1e-10
            ):
                raise ValueError(f"Invalid scores {folder} {k}")
            tables["effects"].append(
                dict(**base, case=k, loss=mean(loss), **contrast(loss, scores["baseline"]))
            )
        for site in read(folder / "calibration.json")["stats"]:
            tables["sites"].append(
                {
                    **base,
                    **{k: json.dumps(v) if isinstance(v, list) else v for k, v in site.items()},
                }
            )
        for method in ("pca", "read"):
            if f"layout.flat.{method}" not in scores:
                continue
            layouts = {k: scores[f"layout.{k}.{method}"] for k in LAYOUTS}
            flat = scores[f"layout.flat.{method}"]
            # The trained DA baselines have average width 3.25, never compare them to 2.25.
            actual = truth.get(key) if meta["width"] == 4 else None
            if summary and meta["width"] == 4 and (not actual or set(actual) != set(LAYOUTS)):
                raise ValueError(f"Missing trained DA results for {key}")
            for name, vals in layouts.items():
                tables["layouts"].append(
                    dict(
                        **base,
                        method=method,
                        layout=name,
                        gain_vs_flat=mean(flat) - mean(vals),
                        frozen_loss=mean(vals),
                        trained_loss=actual[name] if actual else None,
                    )
                )
            for i, j in itertools.combinations(LAYOUTS, 2):
                d = contrast(layouts[i], layouts[j])
                ref = actual[i] - actual[j] if actual else None
                tables["pairs"].append(
                    dict(
                        **base,
                        method=method,
                        left=i,
                        right=j,
                        **d,
                        trained_delta=ref,
                        same_sign=(ref * d["delta"] > 0) if ref and d["delta"] else None,
                    )
                )
            guided = f"layout.guided.{method}"
            if guided in scores:
                sel = read(folder / "selection.json")
                wide = sel["wide"][method]
                for name, vals in layouts.items():
                    tables["guided"].append(
                        dict(
                            **base,
                            method=method,
                            wide=json.dumps(wide),
                            penalty=meta["penalty"],
                            ref=name,
                            **contrast(scores[guided], vals),
                        )
                    )
            if actual:
                tables["ranking"].append(
                    dict(
                        **base,
                        method=method,
                        **compare({k: mean(x) for k, x in layouts.items()}, actual),
                    )
                )
    if not tables:
        raise ValueError(f"No finished runs under {root}")
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--summary", type=Path, help="cross_arch_20261224/data/summary.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tables = collect(args.root, args.summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
