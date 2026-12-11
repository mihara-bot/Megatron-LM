"""Mixtures trained with several seeds against a baseline: mean differences with standard errors.

    python data_mixing/mix_compare.py RESULTS.json --base r1_m1 [--targets group,all,bench,choice9,acc9] [--paired]
        [--arms r1_m1,r1_bench,...] [--json out.json]

RESULTS.json is objective.py --json. A run mix_<arm>_s<seed> belongs to arm <arm>; runs without a seed suffix are
an arm of one run. Per arm and target: the mean over its seeds and its difference from the base arm's mean, with
  - Welch: se = sqrt(sd_a^2 / n_a + sd_b^2 / n_b), for arms trained independently of the base
  - --paired: the mean and se of the per-seed differences, over the seeds both arms have, for arms that share part
    of their training with the base seed by seed (mix_sweep.sh "fork": a fork shares its parent's first phase)
and t = difference / se. acc9 / acc: higher is better; every other target: lower. With one run in an arm (or one
common seed) there is no se. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any, Dict, List, Optional

SEED = re.compile(r"^(.*)_s(\d+)$")


def arms(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{arm: {seed: row}}"""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in results:
        name = r["run"][len("mix_"):] if r["run"].startswith("mix_") else r["run"]
        m = SEED.match(name)
        arm, seed = (m.group(1), m.group(2)) if m else (name, "")
        out.setdefault(arm, {})[seed] = r
    return out


def value(row: Dict[str, Any], target: str) -> Optional[float]:
    v = row.get(target)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def stats(xs: List[float]):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else None
    return n, m, sd


def compare(a: Dict[str, Dict[str, Any]], b: Dict[str, Dict[str, Any]], target: str, paired: bool) -> Dict[str, Any]:
    """{"n", "mean", "diff", "se", "t"} of arm a against base b (None where undefined)"""
    xa = {s: value(r, target) for s, r in a.items()}
    xb = {s: value(r, target) for s, r in b.items()}
    xa, xb = {s: v for s, v in xa.items() if v is not None}, {s: v for s, v in xb.items() if v is not None}
    if not xa or not xb:
        return {"n": len(xa), "mean": None, "diff": None, "se": None, "t": None}
    n, mean, _ = stats(list(xa.values()))
    if paired:
        common = sorted(set(xa) & set(xb))
        if not common:
            return {"n": n, "mean": mean, "diff": None, "se": None, "t": None}
        k, diff, sd = stats([xa[s] - xb[s] for s in common])
        se = sd / math.sqrt(k) if sd is not None else None
    else:
        na, ma, sa = stats(list(xa.values()))
        nb, mb, sb = stats(list(xb.values()))
        diff = ma - mb
        se = math.sqrt(sa ** 2 / na + sb ** 2 / nb) if sa is not None and sb is not None else None
    return {"n": n, "mean": mean, "diff": diff, "se": se, "t": diff / se if se else None}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results")
    p.add_argument("--base", required=True, help="the baseline arm, e.g. r1_m1")
    p.add_argument("--targets", default="group,cluster,all,bench,choice9,acc9")
    p.add_argument("--arms", default="", help="comma-separated arms to show (default: every arm)")
    p.add_argument("--paired", action="store_true", help="pair the runs with the base's run of the same seed")
    p.add_argument("--json", default="")
    args = p.parse_args(argv)
    with open(args.results, encoding="utf-8") as f:
        by_arm = arms(json.load(f))
    if args.base not in by_arm:
        raise SystemExit(f"no arm {args.base}; the arms: {' '.join(sorted(by_arm))}")
    shown = args.arms.split(",") if args.arms else sorted(by_arm, key=lambda a: (a != args.base, a))
    targets = args.targets.split(",")
    table = {a: {t: compare(by_arm[a], by_arm[args.base], t, args.paired) for t in targets} for a in shown if a in by_arm}
    print(f"{'arm':28} {'n':>2}" + "".join(f"{t:>26}" for t in targets))
    for a, row in table.items():
        cells = []
        for t in targets:
            c = row[t]
            if c["mean"] is None:
                cells.append(f"{'-':>26}")
            elif a == args.base or c["diff"] is None:
                cells.append(f"{c['mean']:>26.4f}")
            else:
                se = f" ± {c['se']:.4f}" if c["se"] is not None else ""
                tt = f" ({c['t']:+.1f})" if c["t"] is not None else ""
                cells.append(f"{c['diff']:+.4f}{se}{tt}".rjust(26))
        print(f"{a[:28]:28} {max(c['n'] for c in row.values()):2d}" + "".join(cells))
    print(f"(base row: means; other rows: difference from {args.base} ± se (t), {'paired by seed' if args.paired else 'Welch'}; "
          "acc9/acc higher is better, the rest lower)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"base": args.base, "paired": args.paired, "arms": table}, f, indent=1)


if __name__ == "__main__":
    main()
