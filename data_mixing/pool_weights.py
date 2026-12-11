"""Group weights -> TRAIN_DATA for ladder/train.sh, over a tokenized ClimbMix pool on disk.

    export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool DIR --groups m1)"
    export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool DIR --train-tokens 2e9 --groups \
        '{"education": 0.2, "science_nature": 0.3, "computing": 0.5}')"          # or a .json file with the same content

DIR is a local pool (pool_fetch.py, or pool_tokenize.py on disk). A group's weight is split over its clusters in
proportion to their m1 weights, so --groups m1 gives exactly the m1 mixture. Weights are normalized; groups left out
get none. TRAIN_DATA goes to stdout, a table per cluster to stderr. With --train-tokens the table shows how often each
cluster is read, and a cluster read more than --max-epochs times is an error (fetch more tokens, or lower its weight).

Two phases (data_mixing/phase_dataset.py): --decay-groups G2 --decay-tokens T2 --switch-iteration S --phase-plan PLAN
trains the last T2 of the --train-tokens on G2 (from iteration S on) and the rest on --groups. TRAIN_DATA is then the
token-weighted union of the two mixtures (Megatron builds every shard either phase reads, large enough for both) and
PLAN gets each phase's weight per shard. A phase run must read every cluster less than once (--max-epochs at most
0.99): a fork from another run's checkpoint has to see the same sample order per shard as its parent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool_tokenize as pt  # noqa: E402


def cluster_weights(domains: Dict[str, Any], groups: Optional[Dict[str, float]]) -> Dict[str, float]:
    """{cluster: weight}, summing to 1. groups None = the m1 mixture."""
    if len(domains["clusters"]) != domains["total_clusters"]:
        raise ValueError(f"the pool holds {len(domains['clusters'])} of {domains['total_clusters']} clusters")
    m1: Dict[str, Dict[str, float]] = {}
    for c, d in domains["clusters"].items():
        m1.setdefault(d["group"], {})[c] = d["m1_weight"]
    if groups is None:
        groups = {g: sum(w.values()) for g, w in m1.items()}
    if set(groups) - set(m1):
        raise ValueError(f"unknown groups {sorted(set(groups) - set(m1))}; the pool has {sorted(m1)}")
    total = sum(groups.values())
    if min(groups.values(), default=-1) < 0 or total <= 0:
        raise ValueError("group weights must be non-negative with a positive sum")
    return {c: groups.get(g, 0.0) / total * w / sum(ws.values()) for g, ws in m1.items() for c, w in ws.items()}


def read_groups(value: str) -> Optional[Dict[str, float]]:
    """'m1' (None), a .json file or a JSON object"""
    if value == "m1":
        return None
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def shard_weights(domains: Dict[str, Any], root: str, weights: Dict[str, float]) -> Dict[str, float]:
    """{shard prefix: weight}, the TRAIN_DATA of these cluster weights as a mapping"""
    words = pt.train_data(domains, root, weights).split()
    return {p: float(w) for w, p in zip(words[::2], words[1::2])}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", required=True, help="local pool directory with domains.json")
    p.add_argument("--groups", required=True, help="'m1', a JSON object {group: weight}, or a .json file")
    p.add_argument("--train-tokens", type=float, default=0.0, help="tokens the run trains on, to check repeats")
    p.add_argument("--max-epochs", type=float, default=4.0)
    p.add_argument("--decay-groups", default="", help="the mixture of the second phase (same forms as --groups)")
    p.add_argument("--decay-tokens", type=float, default=0.0, help="tokens of the second phase (part of --train-tokens)")
    p.add_argument("--switch-iteration", type=int, default=0, help="the first iteration of the second phase")
    p.add_argument("--phase-plan", default="", help="write the plan of the two phases here")
    args = p.parse_args(argv)
    phased = bool(args.decay_groups)
    if phased and not (args.phase_plan and args.switch_iteration > 0 and 0 < args.decay_tokens < args.train_tokens):
        raise SystemExit("--decay-groups needs --phase-plan, --switch-iteration and 0 < --decay-tokens < --train-tokens")
    if phased:
        args.max_epochs = min(args.max_epochs, 0.99)

    root = os.path.abspath(args.pool)
    with open(os.path.join(root, "domains.json"), encoding="utf-8") as f:
        domains = json.load(f)
    try:
        weights = cluster_weights(domains, read_groups(args.groups))
        decay = cluster_weights(domains, read_groups(args.decay_groups)) if phased else weights
    except ValueError as e:
        raise SystemExit(f"--groups / --decay-groups: {e}")
    f2 = args.decay_tokens / args.train_tokens if phased else 0.0
    union = {c: (1 - f2) * weights[c] + f2 * decay[c] for c in weights}

    over = []
    for c in sorted(union, key=int):
        d, w = domains["clusters"][c], union[c]
        passes = w * args.train_tokens / d["tokens"]
        line = f"{int(c):3d} {d['group']:15} {100 * weights[c]:7.3f}%"
        if phased:
            line += f" -> {100 * decay[c]:7.3f}%"
        print(line + (f" {passes:7.2f} passes" if args.train_tokens else ""), file=sys.stderr)
        if passes > args.max_epochs:
            over.append(f"cluster {c} ({d['group']}) {passes:.2f}x")
    if over:
        raise SystemExit(f"read more than --max-epochs {args.max_epochs:g} times: {', '.join(over)}")
    if phased:
        plan = {"version": 1, "switch_iteration": args.switch_iteration,
                "phases": [shard_weights(domains, root, weights), shard_weights(domains, root, decay)]}
        tmp = args.phase_plan + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=1)
        os.replace(tmp, args.phase_plan)
    print(pt.train_data(domains, root, union))


if __name__ == "__main__":
    main()
