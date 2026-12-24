"""Grouped validation of RegMix v2.1 predictors and generation of a follow-up sweep."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import regmix
from regmix_v21 import BUDGET, CONFIG, DESIGN, IDS, REF, SPEC, TOPICS, experiments

M = np.array([[i in group for i in IDS] for group in TOPICS.values()], dtype=float)
BASE = np.array([REF[i]["weight"] for i in IDS])
STOCK = np.array([SPEC["clusters"][i]["tokens"] / BUDGET for i in IDS])
OLD = np.array([SPEC["clusters"][i]["v1_tokens"] / BUDGET for i in IDS])
TARGETS = ("all", "m1", "group", "choice9")


def historical(metric):
    """A fixed independent feature from the original 65M sweep (no per-cluster M1 labels)."""
    weights = {}
    for name in ("regmix", "regmix2"):
        for line in (CONFIG / f"sweeps/{name}.jsonl").read_text().splitlines():
            item = json.loads(line)
            w = np.array([item["groups"][g] for g in TOPICS])
            weights["mix_" + item["name"]] = w / w.sum()
    path = CONFIG.parent / "report/2026-12-14/data/sweeps.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["run"] in weights and r[metric]]
    return regmix.best_ridge(
        np.array([weights[r["run"]] for r in rows]), np.array([float(r[metric]) for r in rows])
    )


def features(weights, repeats, prior):
    topic = weights @ M.T
    # Departures from the original split within each topic; singleton residuals are zero.
    delta = weights - (topic / (M @ BASE)) @ (M * BASE)
    full = np.column_stack([topic, repeats, delta[:, M.sum(1) @ M > 1]])
    out = {"topics": topic, "replay": np.column_stack([topic, repeats]), "clusters": full}
    if prior is not None:
        out["history"] = np.column_stack([full, prior(topic)])
    return out


def folds(rows):
    keys = [re.sub(r"^(pair\d+_\d+)_[ab]$", r"\1", r["recipe"]) for r in rows]
    unique = sorted(set(keys))
    if len(unique) < 5:
        raise ValueError("need at least five independent recipe groups")
    rng = np.random.default_rng(20261223)
    rng.shuffle(unique)
    return np.array([unique.index(k) % 5 for k in keys])


def fit(rows, candidates, metric):
    rows = [r for r in rows if r.get(metric) is not None]
    y = np.array([r[metric] for r in rows])
    if not np.isfinite(y).all():
        raise ValueError("nonfinite metrics")
    fold = folds(rows)
    prior = None if metric == "m1" else historical(metric)
    W = np.array([[r["actual"][i] for i in IDS] for r in rows])
    X = features(W, [r["repeat"] for r in rows], prior)
    trials = []
    for kind, x in X.items():
        for penalty in (1, 10, 100):
            pred = np.zeros_like(y, dtype=float)
            for f in range(5):
                test = fold == f
                model = regmix.Ridge(x[~test], y[~test], False, penalty)
                pred[test] = model(x[test])
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
            trials.append(
                dict(model=kind, penalty=penalty, rmse=rmse, rho=regmix.spearman(y, pred))
            )
    best = min(trials, key=lambda t: t["rmse"])
    model = regmix.Ridge(X[best["model"]], y, False, best["penalty"])
    C = features(candidates, np.maximum(0, candidates - STOCK).sum(1), prior)
    return model(C[best["model"]]), dict(selected=best, trials=trials, n=len(y))


def candidates(n, seed, *, local=False):
    """Project random topic and within-topic changes into the inventory box."""
    rng = np.random.default_rng(seed)
    topic_sd, cluster_sd = (0.09, 0.08) if local else (0.26, 0.23)
    raw = BASE * np.exp(
        rng.normal(0, topic_sd, (n, len(M))) @ M + rng.normal(0, cluster_sd, (n, len(IDS)))
    )
    caps = [1.5, 2.0] if local else [1.0, 1.25, 1.5, 2.0]
    upper = STOCK * rng.choice(caps, size=(n, 1))
    lo, hi = np.zeros((n, 1)), (upper / raw).max(1, keepdims=True)
    for _ in range(48):
        mid = (lo + hi) / 2
        below = np.clip(mid * raw, OLD, upper).sum(1, keepdims=True) < 1
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    x = np.clip(hi * raw, OLD, upper)
    ok = (np.maximum(x - STOCK, 0).sum(1) <= np.maximum(BASE - STOCK, 0).sum()) & (
        np.abs(x - BASE).sum(1) <= 0.4
    )
    return x[ok]


def integer_quota(x):
    a = np.rint(x * BUDGET).astype(np.int64)
    diff = BUDGET - int(a.sum())
    slack = 2 * STOCK - x if diff > 0 else x - OLD
    a[slack.argmax()] += diff
    return dict(zip(IDS, map(int, a)))


def stage_c_pool(rows, n):
    """Require the complete proxy sweep. Draw equal numbers inside and outside 8% TV."""
    expected = list(experiments(DESIGN, ["A", "B"], "proxy"))
    by_name = {r["name"]: r for r in rows}
    if set(by_name) != {r["name"] for r in expected}:
        raise ValueError("Stage C needs the full A/B proxy sweep")
    for run in expected:
        row = by_name[run["name"]]
        if any(row.get(k) != v for k, v in run.items()):
            raise ValueError(f"unexpected A/B design: {run['name']}")
        if not row.get("bench_items") or any(row.get(k) is None for k in TARGETS):
            raise ValueError(f"incomplete A/B metrics: {run['name']}")
    pools = []
    for local in (True, False):
        draws = candidates(n, 20261224 if local else 20261223, local=local)
        near = np.abs(draws - BASE).sum(1) / 2 <= 0.08
        band = draws[near == local]
        if len(band) < n // 2:
            raise ValueError("not enough feasible draws in Stage C distance band")
        pools.append(band[: n // 2])
    return np.vstack(pools)


def propose(rows, n, count, *, stage_c=False):
    if len({r["name"] for r in rows}) != len(rows) or len({r["bench_items"] for r in rows}) > 1:
        raise ValueError("duplicate runs or mismatched benchmark sets")
    if count < 1 or (stage_c and (count != 32 or n % 2)):
        raise ValueError("need positive count, Stage C uses 32 picks and an even pool size")
    C = np.vstack([BASE, stage_c_pool(rows, n) if stage_c else candidates(n, 20261223)])
    scores, cv = {}, {}
    for metric in TARGETS:
        if metric == "choice9" and not any(r.get(metric) is not None for r in rows):
            continue
        pred, cv[metric] = fit(rows, C, metric)
        scores[metric] = pred - pred[0]
    # Rotate objectives and reject near-duplicates of already trained or selected recipes.
    distance = np.full(len(C), np.inf)
    for r in rows:
        w = np.array([r["quotas"][i] / BUDGET for i in IDS])
        distance = np.minimum(distance, abs(C - w).sum(1) / 2)
    picks = []
    # The A/B out-of-fold rank correlation for Choice9 was only 0.04. Still report it.
    objectives = ("all", "group", "all", "m1") if stage_c else tuple(scores)
    tv = np.abs(C - BASE).sum(1) / 2
    repeat = np.maximum(C - STOCK, 0).sum(1)
    for j in range(count):
        metric = objectives[j % len(objectives)]
        eligible = distance >= 0.025
        eligible[0] = False
        name = f"search{j:02}_{metric}"
        if stage_c:
            local = j < count // 2
            eligible &= (tv <= 0.08) == local
            eligible &= scores["all"] <= cv["all"]["selected"]["rmse"]
            band = "near" if local else "wide"
            if 12 <= j < 16:
                eligible &= repeat <= 0.10
                band = "near_low"
            name = f"c{j:02}_{band}_{metric}"
        if not eligible.any():
            raise ValueError(f"not enough diverse candidates for {name}")
        idx = np.argmin(np.where(eligible, scores[metric], np.inf))
        distance = np.minimum(distance, abs(C - C[idx]).sum(1) / 2)
        picks.append(
            dict(
                recipe=name,
                quotas=integer_quota(C[idx]),
                tv_m1=float(tv[idx]),
                repeat=float(repeat[idx]),
                predicted_delta={k: float(v[idx]) for k, v in scores.items()},
            )
        )
    return dict(cv=cv, searched=len(C) - 1, candidates=picks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--stage-c", action="store_true", help="use the v2.1 A/B follow-up design")
    args = parser.parse_args()
    result = propose(json.loads(args.results.read_text()), 20000, args.count, stage_c=args.stage_c)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.out / "search.csv").open("w") as f:
        writer = csv.DictWriter(f, ["stage", "recipe", "seed"] + IDS, lineterminator="\n")
        writer.writeheader()
        for r in result["candidates"]:
            writer.writerow({"stage": "C", "recipe": r["recipe"], "seed": 1234, **r["quotas"]})
    for metric, info in result["cv"].items():
        print(metric, info["selected"])
