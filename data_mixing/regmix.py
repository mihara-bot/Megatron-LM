"""RegMix over the 8 topic groups: sample mixtures, then predict the validation loss from the mixture.

    python data_mixing/regmix.py sample --n 64 --lr 3e-3 --out data_mixing/configs/sweeps/regmix.jsonl
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/regmix.jsonl
    python data_mixing/objective.py --pool "$POOL" logs/mix_rm*.out --json regmix.json
    python data_mixing/regmix.py fit --list data_mixing/configs/sweeps/regmix.jsonl --results regmix.json --out best.jsonl

sample  mixtures ~ Dirichlet around the midpoint of m1 and equal group weights: the objective counts the groups equally, so
        the optimum is expected between the two, and the small groups get covered. Same seed for every run.
        --start K continues a sweep: the mixtures K, K+1, ... of the same random sequence (the first K are drawn and
        dropped), named from <prefix>K on, so "--n 64" and then "--start 64 --n 128" give 192 distinct mixtures.
fit     ridge regression of the objective (--target: the group-macro loss by default, or cluster, bpb, all, bench,
        choice: objective.py) on the group weights, linear or with squares and products, whichever has the lower
        leave-one-out error. Reports the leave-one-out error and rank correlation (is the ranking of unseen mixtures
        predicted?), the predicted value of m1, and the best predicted mixtures within the range of weights the runs
        covered; then, for every other target with enough runs, its own model's prediction for m1 and those mixtures
        (does the choice hold there?). --list is repeatable (sweeps of several lists); runs without the target (bench
        and choice of runs from before them) are left out of that target's fit. --out writes the best mixtures as a
        run list. The optimum is a prediction: train it, and m1 with it, before believing it. fit needs numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))


def m1_groups() -> Dict[str, float]:
    """The m1 weight of every group (sum over its clusters)."""
    with open(os.path.join(HERE, "configs/climbmix_v1_m1_reference.json"), encoding="utf-8") as f:
        ref = json.load(f)["clusters"]
    with open(os.path.join(HERE, "configs/climbmix_groups_v1.json"), encoding="utf-8") as f:
        return {g["slug"]: sum(ref[str(c)]["weight"] for c in g["clusters"]) for g in json.load(f)["groups"]}


def dirichlet(alpha: Dict[str, float], rng: random.Random) -> Dict[str, float]:
    x = {k: rng.gammavariate(a, 1.0) for k, a in alpha.items()}
    total = sum(x.values())
    return {k: v / total for k, v in x.items()}


def cmd_sample(args: argparse.Namespace) -> None:
    rng, m1 = random.Random(args.seed), m1_groups()
    alpha = {g: args.concentration * (w + 1 / len(m1)) / 2 for g, w in m1.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(args.start + args.n):
            w = {g: round(v, 4) for g, v in dirichlet(alpha, rng).items()}
            if i >= args.start:
                f.write(json.dumps({"name": f"{args.prefix}{i:03d}", "groups": w, "lr": args.lr, "seed": 1234}) + "\n")
    print(f"{args.n} mixtures ({args.prefix}{args.start:03d} .. {args.prefix}{args.start + args.n - 1:03d}) -> {args.out}")


def features(W, quadratic: bool):
    import numpy as np

    cols = [W]
    if quadratic:
        n = W.shape[1]
        cols.append(np.stack([W[:, i] * W[:, j] for i in range(n) for j in range(i, n)], 1))
    return np.concatenate(cols, 1)


class Ridge:
    """Ridge on standardized features; loo() is the exact leave-one-out prediction error."""

    def __init__(self, W, y, quadratic: bool, lam: float):
        import numpy as np

        X = features(W, quadratic)
        self.quadratic, self.mu, self.sd, self.ym = quadratic, X.mean(0), X.std(0) + 1e-12, y.mean()
        Z = (X - self.mu) / self.sd
        G = np.linalg.inv(Z.T @ Z + lam * np.eye(Z.shape[1]))
        self.beta = G @ Z.T @ (y - self.ym)
        h = np.einsum("ij,jk,ik->i", Z, G, Z) + 1 / len(y)         # + the intercept
        self.loo = y - (y - (Z @ self.beta + self.ym)) / (1 - h)   # predictions of the left-out points

    def __call__(self, W):
        return (features(W, self.quadratic) - self.mu) / self.sd @ self.beta + self.ym


def spearman(a, b) -> float:
    import numpy as np

    rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


TARGETS = ("group", "cluster", "bpb", "all", "bench", "choice")


def best_ridge(W, y) -> Ridge:
    """The ridge model (linear or quadratic, one of five penalties) with the lowest leave-one-out error."""
    fits = [Ridge(W, y, q, lam) for q in (False, True) for lam in (0.01, 0.1, 1, 10, 100)]
    return min(fits, key=lambda m: float(((m.loo - y) ** 2).mean()))


def target_data(mixes: Dict[str, Any], results: List[Dict[str, Any]], groups: List[str], target: str):
    """(group weights normalized per run, values) of the listed runs that have a finite value of the target."""
    import numpy as np

    rows = [r for r in results if r["run"] in mixes and isinstance(r.get(target), (int, float))
            and math.isfinite(r[target])]
    W = np.array([[mixes[r["run"]]["groups"][g] for g in groups] for r in rows], dtype=float).reshape(-1, len(groups))
    if len(rows):
        W = W / W.sum(1, keepdims=True)
    return W, np.array([r[target] for r in rows], dtype=float)


def read_lists(paths: List[str]) -> Dict[str, Dict[str, Any]]:
    """{run name: run} of the runs with explicit group weights ("m1" runs have none to regress on)."""
    mixes: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, filter(str.strip, f)):
                name = "mix_" + r["name"]
                if name in mixes:
                    raise SystemExit(f"{name} is in more than one list")
                if isinstance(r["groups"], dict):
                    mixes[name] = r
    return mixes


def cmd_fit(args: argparse.Namespace) -> None:
    import numpy as np

    mixes = read_lists(args.list)
    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)
    groups, need = sorted(m1_groups()), 3 * len(m1_groups())
    W, y = target_data(mixes, results, groups, args.target)
    if len(y) < need:
        raise SystemExit(f"only {len(y)} of {len(mixes)} runs have {args.target}; need at least {need}")
    best = best_ridge(W, y)
    rmse, rho = float(((best.loo - y) ** 2).mean() ** 0.5), spearman(best.loo, y)
    print(f"{len(y)} runs, {args.target} {y.min():.4f} .. {y.max():.4f} (sd {y.std():.4f})")
    print(f"leave-one-out: rmse {rmse:.4f}, rank correlation {rho:.2f} ({'quadratic' if best.quadratic else 'linear'})")

    rng = np.random.default_rng(0)
    cand = np.concatenate([rng.dirichlet(np.ones(len(groups)), 200_000), rng.dirichlet(20 * W.mean(0) + 0.01, 200_000)])
    inside = ((cand >= W.min(0)) & (cand <= W.max(0))).all(1)   # no extrapolation beyond the weights the runs covered
    cand = cand[inside]
    pred = best(cand)
    m1 = m1_groups()
    m1v = np.array([[m1[g] for g in groups]]) / sum(m1.values())
    base = float(best(m1v)[0])
    print(f"predicted m1 {base:.4f}; best predicted {pred.min():.4f} (gain {base - pred.min():.4f}, about {(base - pred.min()) / max(rmse, 1e-9):.1f} x the leave-one-out rmse)")
    picked: List[int] = []
    for i in np.argsort(pred):        # distinct mixtures: at least 0.1 apart in total variation
        if all(np.abs(cand[i] - cand[j]).sum() / 2 > 0.1 for j in picked):
            picked.append(int(i))
        if len(picked) == args.top:
            break
    print(f"{'':14}" + "".join(f"{g[:10]:>11}" for g in groups))
    for name, w in [("m1", [m1[g] for g in groups])] + [(f"best {k + 1}", cand[i]) for k, i in enumerate(picked)]:
        print(f"{name:14}" + "".join(f"{100 * x:10.1f}%" for x in w))

    shown = np.concatenate([m1v, cand[picked]])
    lines = []
    for t in TARGETS:
        Wt, yt = target_data(mixes, results, groups, t)
        if t == args.target or len(yt) < need:
            continue
        mt = best_ridge(Wt, yt)
        p = mt(shown)
        lines.append(f"  {t:8} {len(yt):4d} runs, loo rmse {float(((mt.loo - yt) ** 2).mean() ** 0.5):.4f}:  m1 {p[0]:.4f}"
                     + "".join(f"  best {k} {v:.4f}" for k, v in enumerate(p[1:], 1)))
    if lines:
        print("the same mixtures under the other targets (each its own model; lower is better):")
        print("\n".join(lines))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for k, i in enumerate(picked):
                f.write(json.dumps({"name": f"best{k + 1}", "groups": {g: round(float(v), 4) for g, v in zip(groups, cand[i])},
                                    "lr": next(iter(mixes.values()))["lr"], "seed": 1234}) + "\n")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--lr", required=True)
    s.add_argument("--concentration", type=float, default=10.0, help="lower = more extreme mixtures")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--prefix", default="rm", help="run names: <prefix>000, ... (unique across sweeps)")
    s.add_argument("--start", type=int, default=0, help="index of the first mixture written (continues a sweep)")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_sample)
    s = sub.add_parser("fit")
    s.add_argument("--list", required=True, action="append", help="a run list that was trained (repeatable)")
    s.add_argument("--results", required=True, help="objective.py --json output")
    s.add_argument("--target", default="group", choices=TARGETS)
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--out", default="")
    s.set_defaults(func=cmd_fit)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
