"""RegMix over the 8 topic groups: sample mixtures, then predict the validation loss from the mixture.

    python data_mixing/regmix.py sample --n 64 --lr 3e-3 --out data_mixing/configs/sweeps/regmix.jsonl
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/regmix.jsonl
    python data_mixing/objective.py --pool "$POOL" logs/mix_rm*.out --json regmix.json
    python data_mixing/regmix.py fit --list data_mixing/configs/sweeps/regmix.jsonl --results regmix.json --out best.jsonl

sample  mixtures ~ Dirichlet around the midpoint of m1 and equal group weights: the objective counts the groups equally, so
        the optimum is expected between the two, and the small groups get covered. Same seed for every run.
fit     ridge regression of the objective (default: the group-macro loss) on the group weights, linear or with squares and
        products, whichever has the lower leave-one-out error. Reports the leave-one-out error and rank correlation
        (is the ranking of unseen mixtures predicted?), the predicted loss of m1, and the best predicted mixtures within
        the range of weights the runs covered. --out writes them as a run list. The optimum is a prediction: train it,
        and m1 with it, before believing it. fit needs numpy.
"""

from __future__ import annotations

import argparse
import json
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
        for i in range(args.n):
            w = {g: round(v, 4) for g, v in dirichlet(alpha, rng).items()}
            f.write(json.dumps({"name": f"{args.prefix}{i:03d}", "groups": w, "lr": args.lr, "seed": 1234}) + "\n")
    print(f"{args.n} mixtures -> {args.out}")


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


def cmd_fit(args: argparse.Namespace) -> None:
    import numpy as np

    with open(args.list, encoding="utf-8") as f:
        mixes = {"mix_" + r["name"]: r for r in map(json.loads, filter(str.strip, f))}
    with open(args.results, encoding="utf-8") as f:
        rows = [r for r in json.load(f) if r["run"] in mixes]
    groups = sorted(m1_groups())
    if len(rows) < 3 * len(groups):
        raise SystemExit(f"only {len(rows)} of {len(mixes)} runs have results; need at least {3 * len(groups)}")
    W = np.array([[mixes[r["run"]]["groups"][g] for g in groups] for r in rows])
    W = W / W.sum(1, keepdims=True)
    y = np.array([r[args.target] for r in rows])
    fits = [Ridge(W, y, q, lam) for q in (False, True) for lam in (0.01, 0.1, 1, 10, 100)]
    best = min(fits, key=lambda m: float(((m.loo - y) ** 2).mean()))
    rmse, rho = float(((best.loo - y) ** 2).mean() ** 0.5), spearman(best.loo, y)
    print(f"{len(rows)} runs, {args.target} {y.min():.4f} .. {y.max():.4f} (sd {y.std():.4f})")
    print(f"leave-one-out: rmse {rmse:.4f}, rank correlation {rho:.2f} ({'quadratic' if best.quadratic else 'linear'})")

    rng = np.random.default_rng(0)
    cand = np.concatenate([rng.dirichlet(np.ones(len(groups)), 200_000), rng.dirichlet(20 * W.mean(0) + 0.01, 200_000)])
    inside = ((cand >= W.min(0)) & (cand <= W.max(0))).all(1)   # no extrapolation beyond the weights the runs covered
    cand = cand[inside]
    pred = best(cand)
    m1 = m1_groups()
    base = float(best(np.array([[m1[g] for g in groups]]) / sum(m1.values()))[0])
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
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_sample)
    s = sub.add_parser("fit")
    s.add_argument("--list", required=True, help="the run list that was trained")
    s.add_argument("--results", required=True, help="objective.py --json output")
    s.add_argument("--target", default="group", choices=["group", "cluster", "bpb", "all"])
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--out", default="")
    s.set_defaults(func=cmd_fit)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
