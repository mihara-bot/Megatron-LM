"""Group weights -> TRAIN_DATA for ladder/train.sh, over a tokenized ClimbMix pool on disk.

    export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool DIR --groups m1)"
    export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool DIR --train-tokens 2e9 --groups \
        '{"education": 0.2, "science_nature": 0.3, "computing": 0.5}')"          # or a .json file with the same content

DIR is a local pool (pool_fetch.py, or pool_tokenize.py on disk). A group's weight is split over its clusters in
proportion to their m1 weights, so --groups m1 gives exactly the m1 mixture. Weights are normalized; groups left out
get none. TRAIN_DATA goes to stdout, a table per cluster to stderr. With --train-tokens the table shows how often each
cluster is read, and a cluster read more than --max-epochs times is an error (fetch more tokens, or lower its weight).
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


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", required=True, help="local pool directory with domains.json")
    p.add_argument("--groups", required=True, help="'m1', a JSON object {group: weight}, or a .json file")
    p.add_argument("--train-tokens", type=float, default=0.0, help="tokens the run trains on, to check repeats")
    p.add_argument("--max-epochs", type=float, default=4.0)
    args = p.parse_args(argv)

    root = os.path.abspath(args.pool)
    with open(os.path.join(root, "domains.json"), encoding="utf-8") as f:
        domains = json.load(f)
    if args.groups == "m1":
        groups = None
    elif os.path.isfile(args.groups):
        with open(args.groups, encoding="utf-8") as f:
            groups = json.load(f)
    else:
        groups = json.loads(args.groups)
    try:
        weights = cluster_weights(domains, groups)
    except ValueError as e:
        raise SystemExit(f"--groups: {e}")

    over = []
    for c in sorted(weights, key=int):
        d, w = domains["clusters"][c], weights[c]
        passes = w * args.train_tokens / d["tokens"]
        print(f"{int(c):3d} {d['group']:15} {100 * w:7.3f}%" + (f" {passes:7.2f} passes" if args.train_tokens else ""), file=sys.stderr)
        if passes > args.max_epochs:
            over.append(f"cluster {c} ({d['group']}) {passes:.1f}x")
    if over:
        raise SystemExit(f"read more than --max-epochs {args.max_epochs:g} times: {', '.join(over)}")
    print(pt.train_data(domains, root, weights))


if __name__ == "__main__":
    main()
