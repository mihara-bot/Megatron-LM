"""The validation objective of data-mixing runs, from their training logs.

    python data_mixing/objective.py --pool DIR LOG [LOG ...] [--iteration N] [--json out.json]

DIR is the local pool the runs trained on (its VALID_SETS gives every run one loss per topic group). Per run, at
the last evaluation that has all validation sets (or at --iteration):
  group    mean of the 8 group losses: every group counts the same. The primary objective.
  cluster  the same losses weighted by the number of clusters in each group: every cluster counts the same.
           A robustness check: a conclusion should hold under both.
  bpb      mean over the groups of bits per UTF-8 byte, comparable between tokenizers
  all      the loss on val/all (the v1 validation set), for comparison with R1/R2
  bench    benchmark bits per byte (data_mixing/bench_bpb.py): mean over the lm-eval tasks of the gold answers' bpb,
           from <run dir>/bench.json (the run directory is in the log's "== run" line); empty for runs without it
Lower is better everywhere. Logs of one run (a resumed job) are merged. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

LOSS = re.compile(r"validation-(\S+) loss at iteration\s+(\d+)\b(?! on test set).*?lm loss value: ([0-9.Ee+-]+)")
RUN = re.compile(r"^== run (\S+), mode \w+ \((\w+)\)")


def read_pool(root: str) -> Dict[str, Any]:
    """{group: (clusters in it, tokens per UTF-8 byte of its validation set)} from a local pool."""
    with open(os.path.join(root, "domains.json"), encoding="utf-8") as f:
        dom = json.load(f)
    clusters: Dict[str, int] = {}
    for d in dom["clusters"].values():
        clusters[d["group"]] = clusters.get(d["group"], 0) + 1
    out = {}
    for name, v in dom["val"].items():
        if name != "all":
            with open(os.path.join(root, v["prefix"] + ".json"), encoding="utf-8") as f:
                s = json.load(f)
            out[name] = (clusters[name], s["tokens"] / s["bytes"])
    return out


def parse_log(path: str) -> Tuple[Optional[Tuple[str, str]], Dict[int, Dict[str, float]], str]:
    """((run name, tag), {iteration: {validation set: loss}}, run directory)"""
    run, losses, run_dir = None, {}, ""
    with open(path, errors="ignore") as f:
        for line in f:
            m = RUN.match(line)
            if m and run is None:
                run, run_dir = (os.path.basename(m.group(1)), m.group(2)), m.group(1)
            m = LOSS.search(line)
            if m:
                losses.setdefault(int(m.group(2)), {})[m.group(1)] = float(m.group(3))
    return run, losses, run_dir


def read_bench(run_dir: str) -> Dict[str, Any]:
    """{"bench": mean task bpb or None, "bench_tasks": {task: bpb}, "bench_items": sha256 of the items scored}"""
    path = os.path.join(run_dir, "bench.json")
    if not run_dir or not os.path.isfile(path):
        return {"bench": None, "bench_tasks": {}, "bench_items": None}
    with open(path, encoding="utf-8") as f:
        b = json.load(f)
    return {"bench": b["bench"], "bench_tasks": {t: d["bpb"] for t, d in b["tasks"].items()},
            "bench_items": b.get("items_sha256")}


def objective(losses: Dict[str, float], groups: Dict[str, Tuple[int, float]]) -> Dict[str, float]:
    n = sum(k for k, _ in groups.values())
    return {"group": sum(losses[g] for g in groups) / len(groups),
            "cluster": sum(losses[g] * k / n for g, (k, _) in groups.items()),
            "bpb": sum(losses[g] * r / math.log(2) for g, (_, r) in groups.items()) / len(groups),
            "all": losses.get("all", math.nan)}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", required=True)
    p.add_argument("logs", nargs="+")
    p.add_argument("--iteration", type=int, default=None)
    p.add_argument("--json", default="", help="also write the table, with every group loss, as JSON")
    args = p.parse_args(argv)

    groups = read_pool(args.pool)
    runs: Dict[Tuple[str, str], Dict[int, Dict[str, float]]] = {}
    dirs: Dict[Tuple[str, str], str] = {}
    for path in args.logs:
        run, losses, run_dir = parse_log(path)
        if run is None:
            print(f"skip {path}: no train.sh header", file=sys.stderr)
            continue
        dirs[run] = run_dir
        for it, d in losses.items():
            runs.setdefault(run, {}).setdefault(it, {}).update(d)
    rows = []
    for (run, tag), by_iter in sorted(runs.items()):
        done = [it for it, d in by_iter.items() if set(groups) <= set(d) and args.iteration in (None, it)]
        if not done:
            print(f"skip {run} ({tag}): no evaluation with all of {sorted(groups)}", file=sys.stderr)
            continue
        it = max(done)
        rows.append({"run": run, "tag": tag, "iteration": it, **objective(by_iter[it], groups), "groups": by_iter[it],
                     **read_bench(dirs[(run, tag)])})
    rows.sort(key=lambda r: r["group"])
    shas = {r["bench_items"] for r in rows if r["bench"] is not None}
    if len(shas) > 1:
        print(f"warning: the bench scores come from {len(shas)} different item files; they are not comparable",
              file=sys.stderr)
    print(f"{'run':44} {'tag':6} {'iter':>7} {'group':>8} {'cluster':>8} {'bpb':>8} {'all':>8} {'bench':>8}")
    for r in rows:
        bench = f"{r['bench']:8.4f}" if r["bench"] is not None else f"{'-':>8}"
        print(f"{r['run'][:44]:44} {r['tag']:6} {r['iteration']:7d} {r['group']:8.4f} {r['cluster']:8.4f} {r['bpb']:8.4f} "
              f"{r['all']:8.4f} {bench}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
