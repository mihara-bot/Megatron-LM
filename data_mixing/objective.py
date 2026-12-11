"""The validation objective of data-mixing runs, from their training logs.

    python data_mixing/objective.py --pool DIR LOG [LOG ...] [--iteration N] [--json out.json] [--bench NAME]

DIR is the local pool the runs trained on (its VALID_SETS gives every run one loss per topic group). Per run, at
the last evaluation that has all validation sets (or at --iteration):
  group    mean of the 8 group losses: every group counts the same. The primary objective.
  cluster  the same losses weighted by the number of clusters in each group: every cluster counts the same.
           A robustness check: a conclusion should hold under both.
  bpb      mean over the groups of bits per UTF-8 byte, comparable between tokenizers
  all      the loss on val/all (the v1 validation set), for comparison with R1/R2
  bench    benchmark bits per byte (data_mixing/bench_bpb.py): mean over the lm-eval tasks of the gold answers' bpb,
           without the label tasks (boolq, commonsense_qa: one-token labels, whose bpb is mostly the label prior)
  choice   mean over the lm-eval tasks of -log(the gold answer's share of the choices), a choice weighing
           exp(log-likelihood per byte)
  choice9  the same without the label tasks (the 9 tasks of "bench" for the small task set): the label tasks'
           choice is mostly the letter prior (commonsense_qa) and noise
  acc9     mean accuracy (lm-eval's acc) over the same tasks; higher is better, unlike every other column
  acc      bench.json's mean accuracy over every task with choices, label tasks included
bench, choice, choice9, acc9 and acc come from <run dir>/bench.json (the run directory is in the log's "== run"
line), or another file there (--bench, e.g. bench_all.json from data_mixing/bench_rescore.sh BENCH_NAME=...); empty
for runs without one, or with one from before bench.json version 2 (data_mixing/bench_rescore.sh scores those again).
Lower is better except acc9 / acc. Logs of one run (a resumed job) are merged. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from bench_bpb import VERSION as BENCH_VERSION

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


def mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def read_bench(run_dir: str, name: str = "bench.json") -> Dict[str, Any]:
    """{"bench", "choice", "choice9", "acc9", "acc": the summary scores or None, "bench_tasks": {task: bpb},
    "choice_tasks": {task: choice_nll}, "acc_tasks": {task: acc}, "bench_items": sha256 of the items scored,
    "bench_version": of the file, None without one}"""
    path = os.path.join(run_dir, name)
    out = {"bench": None, "choice": None, "choice9": None, "acc9": None, "acc": None, "bench_tasks": {},
           "choice_tasks": {}, "acc_tasks": {}, "bench_items": None, "bench_version": None}
    if not run_dir or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        b = json.load(f)
    out["bench_version"] = b.get("version", 1)
    if out["bench_version"] != BENCH_VERSION:   # another definition of "bench": not comparable
        return out
    tasks = b["tasks"]
    core = [t for t, d in tasks.items() if "choice_nll" in d and not d.get("label", False)]
    accs = [tasks[t].get("acc") for t in core]
    return {**out, "bench": b["bench"], "choice": b["choice"], "bench_items": b["items_sha256"],
            "choice9": mean([tasks[t]["choice_nll"] for t in core]),
            "acc9": mean(accs) if None not in accs else None,
            "acc": b.get("acc"),
            "bench_tasks": {t: d["bpb"] for t, d in tasks.items()},
            "choice_tasks": {t: d["choice_nll"] for t, d in tasks.items() if "choice_nll" in d},
            "acc_tasks": {t: d["acc"] for t, d in tasks.items() if "acc" in d}}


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
    p.add_argument("--bench", default="bench.json", help="the benchmark scores' file in every run directory")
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
                     **read_bench(dirs[(run, tag)], args.bench)})
    rows.sort(key=lambda r: r["group"])
    shas = {r["bench_items"] for r in rows if r["bench"] is not None}
    if len(shas) > 1:
        print(f"warning: the bench scores come from {len(shas)} different item files; they are not comparable",
              file=sys.stderr)
    old = [r["run"] for r in rows if r["bench_version"] not in (None, BENCH_VERSION)]
    if old:
        print(f"warning: {len(old)} runs have a bench.json of another version (not shown; data_mixing/bench_rescore.sh "
              f"scores them again): {' '.join(old[:5])}{' ...' if len(old) > 5 else ''}", file=sys.stderr)
    print(f"{'run':44} {'tag':6} {'iter':>7} {'group':>8} {'cluster':>8} {'bpb':>8} {'all':>8} {'bench':>8} {'choice':>8} "
          f"{'choice9':>8} {'acc9':>8}")
    for r in rows:
        extra = " ".join(f"{r[k]:8.4f}" if r[k] is not None else f"{'-':>8}" for k in ("bench", "choice", "choice9", "acc9"))
        print(f"{r['run'][:44]:44} {r['tag']:6} {r['iteration']:7d} {r['group']:8.4f} {r['cluster']:8.4f} {r['bpb']:8.4f} "
              f"{r['all']:8.4f} {extra}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
