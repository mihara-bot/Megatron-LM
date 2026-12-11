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
        run list. The optimum is a prediction: train it, and m1 with it, before believing it.
front   the trade-off between two targets (--x group --y bench by default): each target's fit (as fit picks it), the
        mixtures within the range the runs covered, and of these the ones no other mixture beats on both (the Pareto
        front), shown at evenly spaced points from the x-best to the y-best end with their predictions for m1 and for
        the --also targets. "compromise" = the best y among the mixtures predicted no worse than m1 on x: what y can
        gain at no x cost. --out writes it as a run list (one run per --seeds, named <prefix>compromise_s<seed>).
pick    --n trained mixtures spread over the targets' ranks (both ends of every target first, then each time the run
        farthest from those already picked), for training at a larger scale: transfer then measures how well the
        ranks carry over. --pool and --tokens leave out mixtures that would read a cluster of that pool more than
        --max-passes times at that size. Writes a run list (<prefix><name>, --lr, --seed).
transfer  per target, the rank correlation (Spearman, with a bootstrap 95% interval over the mixtures) between the
        values of the same mixtures at two scales (--small-list / --small results, --large-list / --large results):
        runs are matched by their weights ("m1" too), seeds averaged.
blend   the mixture (1 - t) a + t b of two mixtures ("m1", a JSON object, a run list's first line or LIST:name) as a
        run list.
fit, front, pick and transfer need numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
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


def m1_vector(groups: List[str]):
    """m1's group weights in the order of groups, normalized, as a 1 x len(groups) array"""
    import numpy as np

    m1 = m1_groups()
    return np.array([[m1[g] for g in groups]]) / sum(m1.values())


def tv(a, b) -> float:
    """total variation distance between two mixtures"""
    return float(sum(abs(x - y) for x, y in zip(a, b)) / 2)


def candidates(W, n: int = 200_000):
    """Mixtures to search: uniform on the simplex and around the runs' mean, within the range of weights the runs
    covered (no extrapolation)."""
    import numpy as np

    rng = np.random.default_rng(0)
    cand = np.concatenate([rng.dirichlet(np.ones(W.shape[1]), n), rng.dirichlet(20 * W.mean(0) + 0.01, n)])
    return cand[((cand >= W.min(0)) & (cand <= W.max(0))).all(1)]


def pareto(x, y):
    """Indices of the points that no other point beats on both x and y (lower is better), by increasing x."""
    import numpy as np

    keep, best = [], math.inf
    for i in np.lexsort((y, x)):
        if y[i] < best:
            keep.append(int(i))
            best = y[i]
    return np.array(keep, dtype=int)


def read_results(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_runs(path: str, rows: List[Dict[str, Any]], append: bool = False) -> None:
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} runs -> {path}")


def seed_runs(prefix: str, label: str, groups: Dict[str, float], lr: str, seeds: str) -> List[Dict[str, Any]]:
    return [{"name": f"{prefix}{label}_s{s}", "groups": groups, "lr": lr, "seed": int(s)} for s in seeds.split(",")]


TARGETS = ("group", "cluster", "bpb", "all", "bench", "choice", "choice9")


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

    cand = candidates(W)
    pred = best(cand)
    m1 = m1_groups()
    m1v = m1_vector(groups)
    base = float(best(m1v)[0])
    print(f"predicted m1 {base:.4f}; best predicted {pred.min():.4f} (gain {base - pred.min():.4f}, about {(base - pred.min()) / max(rmse, 1e-9):.1f} x the leave-one-out rmse)")
    picked: List[int] = []
    for i in np.argsort(pred):        # distinct mixtures: at least 0.1 apart in total variation
        if all(np.abs(cand[i] - cand[j]).sum() / 2 > 0.1 for j in picked):
            picked.append(int(i))
        if len(picked) == args.top:
            break
    print(f"{'':14}" + "".join(f"{g[:10]:>11}" for g in groups) + "  TV to m1")
    for name, w in [("m1", m1v[0])] + [(f"best {k + 1}", cand[i]) for k, i in enumerate(picked)]:
        print(f"{name:14}" + "".join(f"{100 * x:10.1f}%" for x in w) + f"  {tv(w, m1v[0]):8.2f}")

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


def fitted(mixes, results, groups: List[str], target: str, required: bool = True):
    """(model, leave-one-out rmse, W, y) of a target, or None when too few runs have it (required: an error)"""
    W, y = target_data(mixes, results, groups, target)
    if len(y) < 3 * len(groups):
        if required:
            raise SystemExit(f"only {len(y)} runs have {target}; need at least {3 * len(groups)}")
        return None
    m = best_ridge(W, y)
    return m, float(((m.loo - y) ** 2).mean() ** 0.5), W, y


def cmd_front(args: argparse.Namespace) -> None:
    import numpy as np

    mixes, results, groups = read_lists(args.list), read_results(args.results), sorted(m1_groups())
    fx, fy = fitted(mixes, results, groups, args.x), fitted(mixes, results, groups, args.y)
    also = {t: f for t in args.also.split(",") if t and t not in (args.x, args.y)
            for f in [fitted(mixes, results, groups, t, required=False)] if f is not None}
    for t, f in [(args.x, fx), (args.y, fy), *also.items()]:
        print(f"{t:8} {len(f[3]):4d} runs, loo rmse {f[1]:.4f} ({'quadratic' if f[0].quadratic else 'linear'})")
    # the weights both targets' runs covered
    lo, hi = np.maximum(fx[2].min(0), fy[2].min(0)), np.minimum(fx[2].max(0), fy[2].max(0))
    cand = candidates(np.concatenate([fx[2], fy[2]]))
    cand = cand[((cand >= lo) & (cand <= hi)).all(1)]
    px, py = fx[0](cand), fy[0](cand)
    m1v = m1_vector(groups)
    x0, y0 = float(fx[0](m1v)[0]), float(fy[0](m1v)[0])
    front = pareto(px, py)
    ok = np.flatnonzero(px <= x0)
    if not len(ok):
        raise SystemExit(f"no mixture is predicted at or below m1 on {args.x}")
    comp = int(ok[np.argmin(py[ok])])
    # evenly spaced along the front in x, ends included
    shown = sorted({int(front[np.argmin(np.abs(px[front] - v))]) for v in np.linspace(px[front[0]], px[front[-1]], args.points)},
                   key=lambda i: px[i])
    rows = [("m1", m1v[0])] + [(f"front {k + 1}", cand[i]) for k, i in enumerate(shown)] + [("compromise", cand[comp])]
    pred = {t: f[0](np.array([w for _, w in rows])) for t, f in [(args.x, fx), (args.y, fy), *also.items()]}
    print(f"m1 predicted: {args.x} {x0:.4f}, {args.y} {y0:.4f}. {len(front)} of {len(cand)} mixtures on the front; "
          f"compromise = the best {args.y} at no {args.x} cost")
    print(f"{'':12}" + "".join(f"{'d' + t:>10}" for t in pred) + "".join(f"{g[:9]:>10}" for g in groups) + "  TV to m1")
    for k, (name, w) in enumerate(rows):
        print(f"{name:12}" + "".join(f"{v[k] - v[0]:+10.4f}" for v in pred.values())
              + "".join(f"{100 * x:9.1f}%" for x in w) + f"  {tv(w, m1v[0]):8.2f}")
    print(f"(d = predicted minus m1's prediction; the leave-one-out rmse above is the error of one prediction)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"x": args.x, "y": args.y, "groups": groups,
                       "rmse": {t: g[1] for t, g in [(args.x, fx), (args.y, fy), *also.items()]},
                       "front": [{"weights": dict(zip(groups, map(float, cand[i]))), args.x: float(px[i]), args.y: float(py[i])}
                                 for i in front],
                       "rows": [{"name": n, "weights": dict(zip(groups, map(float, w))),
                                 **{t: float(v[k]) for t, v in pred.items()}} for k, (n, w) in enumerate(rows)]}, f, indent=1)
    if args.out:
        w = {g: round(float(v), 4) for g, v in zip(groups, cand[comp])}
        write_runs(args.out, seed_runs(args.prefix, "compromise", w, args.lr, args.seeds), args.append)


def max_passes(domains: Dict[str, Any], groups: Dict[str, float], tokens: float) -> float:
    """the most times the mixture reads a cluster of the pool in a run of that many tokens"""
    sys.path.insert(0, HERE)
    import pool_weights

    w = pool_weights.cluster_weights(domains, groups)
    return max(w[c] * tokens / d["tokens"] for c, d in domains["clusters"].items())


def cmd_pick(args: argparse.Namespace) -> None:
    import numpy as np

    mixes, results = read_lists(args.list), read_results(args.results)
    targets = args.targets.split(",")
    by_run = {r["run"]: r for r in results}
    rows = [(name, m, [by_run[name].get(t) for t in targets]) for name, m in sorted(mixes.items()) if name in by_run]
    rows = [r for r in rows if all(isinstance(v, (int, float)) and math.isfinite(v) for v in r[2])]
    passes = {}
    if args.pool:
        with open(os.path.join(args.pool, "domains.json"), encoding="utf-8") as f:
            domains = json.load(f)
        passes = {name: max_passes(domains, m["groups"], args.tokens) for name, m, _ in rows}
        left = [r for r in rows if passes[r[0]] > args.max_passes]
        rows = [r for r in rows if passes[r[0]] <= args.max_passes]
        print(f"{len(left)} mixtures left out: they would read a cluster more than {args.max_passes:g} times")
    if len(rows) < args.n:
        raise SystemExit(f"only {len(rows)} mixtures to pick from")
    V = np.array([v for _, _, v in rows], dtype=float)
    U = np.argsort(np.argsort(V, 0), 0) / (len(rows) - 1)   # ranks in [0, 1] per target
    picked: List[int] = []
    for j in range(len(targets)):                             # both ends of every target
        for i in (int(np.argmin(V[:, j])), int(np.argmax(V[:, j]))):
            if i not in picked and len(picked) < args.n:
                picked.append(i)
    while len(picked) < args.n:                               # then the farthest from the picked ones
        d = np.min(((U[:, None, :] - U[None, picked, :]) ** 2).sum(-1), 1)
        d[picked] = -1
        picked.append(int(np.argmax(d)))
    print(f"{'run':16}" + "".join(f"{t:>10}{'rank':>6}" for t in targets) + ("  passes" if passes else ""))
    for i in sorted(picked, key=lambda i: V[i, 0]):
        name = rows[i][0]
        print(f"{name:16}" + "".join(f"{V[i, j]:10.4f}{int(round(U[i, j] * (len(rows) - 1))):6d}" for j in range(len(targets)))
              + (f"  {passes[name]:6.2f}" if passes else ""))
    print("rank correlation of the picked runs between targets: "
          + ", ".join(f"{targets[a]}-{targets[b]} {spearman(V[picked, a], V[picked, b]):+.2f}"
                      for a in range(len(targets)) for b in range(a + 1, len(targets))))
    out = [{"name": args.prefix + rows[i][1]["name"], "groups": rows[i][1]["groups"], "lr": args.lr, "seed": args.seed}
           for i in sorted(picked, key=lambda i: rows[i][0])]
    write_runs(args.out, out)


def mixture_key(groups: Any) -> Any:
    if isinstance(groups, str):
        return groups
    total = sum(groups.values())
    return tuple(sorted((g, round(w / total, 4)) for g, w in groups.items() if w > 0))


def by_mixture(paths: List[str], results: List[Dict[str, Any]], targets: List[str]) -> Dict[Any, Dict[str, Any]]:
    """{mixture: {"runs": [...], target: mean over its runs}} of the runs of these lists that have results"""
    key = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, filter(str.strip, f)):
                key["mix_" + r["name"]] = mixture_key(r["groups"])
    out: Dict[Any, Dict[str, Any]] = {}
    for r in results:
        if r["run"] in key:
            out.setdefault(key[r["run"]], {"runs": []})["runs"].append(r)
    for m in out.values():
        for t in targets:
            v = [r[t] for r in m["runs"] if isinstance(r.get(t), (int, float)) and math.isfinite(r[t])]
            m[t] = sum(v) / len(v) if v else None
        m["label"] = re.sub(r"_s\d+$", "", m["runs"][0]["run"][len("mix_"):])
    return out


def cmd_transfer(args: argparse.Namespace) -> None:
    import numpy as np

    targets = args.targets.split(",")
    small = by_mixture(args.small_list, read_results(args.small), targets)
    large = by_mixture(args.large_list, read_results(args.large), targets)
    common = [k for k in large if k in small]
    print(f"{len(common)} mixtures at both scales ({len(small)} small, {len(large)} large)")
    rng = np.random.default_rng(0)
    summary = {}
    print(f"{'target':8} {'n':>3} {'spearman':>9} {'95% interval':>16} {'pearson':>8} {'slope':>7}  best small -> rank large")
    for t in targets:
        ks = [k for k in common if small[k][t] is not None and large[k][t] is not None]
        if len(ks) < 4:
            print(f"{t:8} {len(ks):3d}  (too few)")
            continue
        a, b = np.array([small[k][t] for k in ks]), np.array([large[k][t] for k in ks])
        boot = []
        for _ in range(args.boot):
            i = rng.integers(0, len(ks), len(ks))
            if len(set(i.tolist())) > 2:
                boot.append(spearman(a[i], b[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rho, r = spearman(a, b), float(np.corrcoef(a, b)[0, 1])
        slope = float(np.polyfit(a, b, 1)[0])
        lower_better = t not in ("acc9", "acc")
        best = int(np.argmin(a) if lower_better else np.argmax(a))
        rank_large = int(np.argsort(np.argsort(b if lower_better else -b))[best]) + 1
        print(f"{t:8} {len(ks):3d} {rho:+9.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>16} {r:+8.2f} {slope:7.2f}  "
              f"{small[ks[best]]['label']} -> {rank_large} of {len(ks)}")
        summary[t] = {"n": len(ks), "spearman": rho, "interval": [float(lo), float(hi)], "pearson": r, "slope": slope}
    print(f"\n{'mixture':24} {'seeds':>5}" + "".join(f"{t + ' s':>10}{t + ' l':>10}" for t in targets))
    for k in sorted(common, key=lambda k: small[k][targets[0]] if small[k][targets[0]] is not None else math.inf):
        f = lambda v: f"{v:10.4f}" if v is not None else f"{'-':>10}"  # noqa: E731
        print(f"{large[k]['label'][:24]:24} {len(small[k]['runs']):2d}/{len(large[k]['runs']):<2d}"
              + "".join(f(small[k][t]) + f(large[k][t]) for t in targets))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "mixtures": [{"label": large[k]["label"], "small": {t: small[k][t] for t in targets},
                                                         "large": {t: large[k][t] for t in targets}} for k in common]},
                      f, indent=1)


def read_mixture(value: str) -> Any:
    """'m1', a JSON object, or a run list (its first line, or LIST:name)"""
    if value == "m1" or value.lstrip().startswith("{"):
        return value if value == "m1" else json.loads(value)
    path, _, name = value.partition(":")
    with open(path, encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    run = next((r for r in runs if r["name"] == name), None) if name else runs[0]
    if run is None:
        raise SystemExit(f"{path} has no run {name}")
    return run["groups"]


def cmd_blend(args: argparse.Namespace) -> None:
    groups = sorted(m1_groups())
    a, b = (read_mixture(v) for v in (args.a, args.b))
    a, b = (m1_groups() if m == "m1" else m for m in (a, b))
    sa, sb = sum(a.values()), sum(b.values())
    w = {g: round((1 - args.t) * a.get(g, 0) / sa + args.t * b.get(g, 0) / sb, 4) for g in groups}
    print("  ".join(f"{g} {100 * v:.1f}%" for g, v in w.items()))
    write_runs(args.out, seed_runs(args.prefix, args.name, w, args.lr, args.seeds), args.append)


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

    def run_list_args(s):
        s.add_argument("--lr", default="3.4e-3", help="of the runs written")
        s.add_argument("--seeds", default="1234,1235,1236", help="one run per seed")
        s.add_argument("--prefix", default="r1_", help="run names: <prefix><label>_s<seed>")
        s.add_argument("--append", action="store_true", help="add to --out instead of replacing it")

    s = sub.add_parser("front")
    s.add_argument("--list", required=True, action="append")
    s.add_argument("--results", required=True)
    s.add_argument("--x", default="group", choices=TARGETS)
    s.add_argument("--y", default="bench", choices=TARGETS)
    s.add_argument("--also", default="all,cluster,choice9", help="targets whose predictions are shown too")
    s.add_argument("--points", type=int, default=7, help="front points shown")
    s.add_argument("--json", default="")
    s.add_argument("--out", default="", help="the compromise as a run list")
    run_list_args(s)
    s.set_defaults(func=cmd_front)
    s = sub.add_parser("pick")
    s.add_argument("--list", required=True, action="append")
    s.add_argument("--results", required=True)
    s.add_argument("--targets", default="group,bench")
    s.add_argument("--n", type=int, default=16)
    s.add_argument("--pool", default="", help="the pool the picked runs will train on (domains.json)")
    s.add_argument("--tokens", type=float, default=7.34e9, help="tokens of a run at the larger scale")
    s.add_argument("--max-passes", type=float, default=1.0)
    s.add_argument("--lr", default="3.4e-3")
    s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--prefix", default="r1t_")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_pick)
    s = sub.add_parser("transfer")
    s.add_argument("--small-list", required=True, action="append")
    s.add_argument("--small", required=True, help="objective.py --json of the small runs")
    s.add_argument("--large-list", required=True, action="append")
    s.add_argument("--large", required=True)
    s.add_argument("--targets", default="group,cluster,all,bench,choice9,acc9")
    s.add_argument("--boot", type=int, default=2000)
    s.add_argument("--json", default="")
    s.set_defaults(func=cmd_transfer)
    s = sub.add_parser("blend")
    s.add_argument("--a", default="m1")
    s.add_argument("--b", required=True)
    s.add_argument("--t", type=float, default=0.5, help="weight of b")
    s.add_argument("--name", default="mid")
    s.add_argument("--out", required=True)
    run_list_args(s)
    s.set_defaults(func=cmd_blend)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
