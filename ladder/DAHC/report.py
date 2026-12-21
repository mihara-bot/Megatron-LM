#!/usr/bin/env python3
"""Compare Pre-Norm, mHC and DA-mHC runs of the ladder from their training logs (stdlib only).

    python ladder/DAHC/report.py [--logs 'logs/*_r2-muon-lr2e-3*.out' ...] [--lr 2e-3]
                                 [--configs llama3_r2,qwen3_r2] [--out-dir logs/dahc] [--speed]

Every log ladder/train.sh writes starts with
    == llama3_r2 + muon_da_middle: N_eff ..., LR 2e-3
The optimizer field carries the residual tag (ladder/configs/hc.sh; none for Pre-Norm), so the arm comes
from the header, not the file name. Logs of one run (resumed jobs, chain steps) are merged; the stable run
("main") and each decay branch ("tppXX") are kept apart.

Tables, per config:
  * endpoints: validation loss at the end of every branch (TPP20 / TPP50) and of the stable run (TPP100),
    and its difference to Pre-Norm and to mHC-4. All arms read the same batches, so the pairs share data.
  * curve: mean paired difference to Pre-Norm over the stable phase, at the validation iterations both
    runs have, split at the first quarter (early) and the rest.
  * speed (--speed): median ms/iter over training lines (skipping the first 30 of each job and lines
    right after a validation or save), its ratio to Pre-Norm, and the largest "max allocated" memory.
Writes <out-dir>/endpoints.csv and <out-dir>/curves.csv.

    python ladder/DAHC/report.py --bench logs/pretrain_evals/summary.jsonl [--lr 2e-3] [--configs ...]

--bench instead reads the benchmark summary that ladder/eval/lm_eval.sh appends to (HF exports evaluated on vLLM;
mHC / DA-mHC export with their model code, ladder/EVAL.md): per config and checkpoint tag, the lm-eval average and
each task's score (acc_norm, else acc) of every arm and their difference to Pre-Norm (positive = better). Only rows of
the chosen task set without LIMIT count; a checkpoint evaluated twice keeps its latest row. Writes
<out-dir>/bench.csv. With --task-set extra6, report individual scores in bench_extra6.csv instead.
"""
import json
import argparse
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

HEADER = re.compile(r"^== (\S+) \+ (\S+): N_eff (\d+), (\d+) tokens/iter, warmup \d+, LR (\S+)")
PLAN = re.compile(r"^\s+TPP(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+B\s+([\d.]+)")
RUN = re.compile(r"^== run (\S+), mode (\w+) \((\w+)\), target iteration (\d+)")
VALID = re.compile(r"validation(?:-(\S+))? loss at iteration\s+(\d+).*?lm loss value: ([0-9.Ee+-]+)")
MAIN_VALID_SETS = (None, "all", "0")
ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+)")
MEM = re.compile(r"max allocated: ([0-9.]+)")
SAVE_OR_EVAL = re.compile(r"validation|save_checkpoint|saving checkpoint|successfully saved")

DA_TAGS = ("da_front", "da_middle", "da_back", "da_spread",
           "da_spread0", "da_spread4", "da_spread8", "da_spread12")
RESID_TAGS = ("mhc2", "mhc3", "mhc4", "mhc5", "mhc6", "mhc8", *DA_TAGS)
ORDER = ["prenorm", "mhc4", "mhc3", *DA_TAGS]


def split_opt(opt):
    """'muon_da_middle' -> ('muon', 'da_middle'); 'muon' -> ('muon', 'prenorm')."""
    for tag in RESID_TAGS:
        if opt.endswith("_" + tag):
            return opt[: -len(tag) - 1], tag
    return opt, "prenorm"


def parse_log(path):
    info = {"plan": {}, "valid": {}, "ms": [], "mem": 0.0}
    skip = 30           # first training lines of a job include compilation and warmup
    after_event = False
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "config" not in info:
                m = HEADER.match(line)
                if m:
                    info["config"] = m.group(1)
                    info["opt"], info["resid"] = split_opt(m.group(2))
                    info["lr"] = float(m.group(5))
                continue
            m = PLAN.match(line)
            if m and "tag" not in info:
                info["plan"][int(m.group(1))] = {"start": int(m.group(2)), "end": int(m.group(3))}
                continue
            m = RUN.match(line)
            if m and "tag" not in info:
                info["tag"] = m.group(3)
                continue
            m = VALID.search(line)
            if m:
                if m.group(1) in MAIN_VALID_SETS:
                    info["valid"][int(m.group(2))] = float(m.group(3))
                after_event = True
                continue
            m = ITER.search(line)
            if m:
                if skip > 0:
                    skip -= 1
                elif after_event:
                    after_event = False
                else:
                    info["ms"].append(float(m.group(2)))
                continue
            if SAVE_OR_EVAL.search(line):
                after_event = True
            m = MEM.search(line)
            if m:
                info["mem"] = max(info["mem"], float(m.group(1)))
    if "config" not in info or "tag" not in info:
        return None
    return info


def collect(patterns):
    runs = {}
    files = sorted({f for p in patterns for f in glob.glob(p)})
    for f in files:
        info = parse_log(f)
        if info is None:
            continue
        key = (info["config"], info["opt"], info["lr"], info["resid"], info["tag"])
        if key in runs:
            runs[key]["valid"].update(info["valid"])
            runs[key]["ms"] += info["ms"]
            runs[key]["mem"] = max(runs[key]["mem"], info["mem"])
            runs[key]["files"].append(os.path.basename(f))
        else:
            info["files"] = [os.path.basename(f)]
            runs[key] = info
    return runs


def fmt(x, nd=4, sign=False):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


BENCH_RUN = re.compile(r"^(?P<config>.+?)_(?P<opt>[a-z]+)_lr(?P<lr>[0-9.]+e-?\d+|[0-9.]+)"
                       r"(?:_(?P<resid>mhc\d|da_[a-z]+\d*))?$")


def bench_rows(path, configs, opt, lr, task_set):
    """Latest summary row per (config, arm, tag)."""
    rows = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("limit") is not None:
                continue
            if task_set and row.get("task_set") != task_set:
                continue
            m = BENCH_RUN.match(row.get("run") or "")
            if not m or m["config"] not in configs or m["opt"] != opt or abs(float(m["lr"]) - lr) > 1e-12:
                continue
            rows[(m["config"], m["resid"] or "prenorm", row.get("tag"))] = row
    return rows


def bench_report(args):
    configs = args.configs.split(",")
    extra6 = args.task_set == "extra6"
    rows = bench_rows(args.bench, configs, args.opt, args.lr, args.task_set)
    if not rows:
        sys.exit(f"no rows of {configs} + {args.opt} at LR {args.lr} in {args.bench}")
    os.makedirs(args.out_dir, exist_ok=True)
    out = []
    for config in configs:
        sel = {(r, t): row for (c, r, t), row in rows.items() if c == config}
        if not sel:
            continue
        resids = sorted({r for r, _ in sel}, key=lambda r: (ORDER.index(r) if r in ORDER else len(ORDER), r))
        tags = sorted({t for _, t in sel}, key=lambda t: (t == "main", int(t[3:]) if t.startswith("tpp") else 0))
        columns = {task: f"score/{task}" for task in next(iter(sel.values()))["tasks"]}
        if extra6:
            del columns["record"]
            columns.update(record_em="record/em", record_f1="record/f1")
        print(f"\n## {config} + {args.opt}, LR {args.lr:g}: lm-eval ({args.task_set})")
        if not extra6:
            print("\nAverage score over the tasks (Δ = arm − Pre-Norm, positive = better):\n")
            print("| arm | " + " | ".join(f"{t} | Δ PN" for t in tags) + " |")
            print("|" + "---|" * (1 + 2 * len(tags)))
            for resid in resids:
                cells = []
                for t in tags:
                    v = (sel.get((resid, t)) or {}).get("avg_score")
                    pn = (sel.get(("prenorm", t)) or {}).get("avg_score")
                    cells += [fmt(v), fmt(v - pn if v is not None and pn is not None else None, sign=True)]
                print(f"| {resid} | " + " | ".join(cells) + " |")
        for t in tags:
            print(f"\nPer task at {t}:\n")
            print("| arm | " + " | ".join(columns) + " |")
            print("|" + "---|" * (1 + len(columns)))
            for resid in resids:
                row = sel.get((resid, t))
                if row is None:
                    continue
                values = {name: row.get(key) for name, key in columns.items()}
                print(f"| {resid} | " + " | ".join(fmt(v, 3) for v in values.values()) + " |")
                result = {"config": config, "arm": resid, "tag": t, "iteration": row.get("iteration")}
                if not extra6:
                    result["avg_score"] = row.get("avg_score")
                out.append({**result, **values})
    if out:
        fields = list(dict.fromkeys(k for r in out for k in r))
        path = os.path.join(args.out_dir, "bench_extra6.csv" if extra6 else "bench.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(out)
        print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", default=["logs/*.out", "logs/logs/*.out"])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--opt", default="muon")
    ap.add_argument("--configs", default="llama3_r2,qwen3_r2")
    ap.add_argument("--out-dir", default="logs/dahc")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--bench", default=None, help="benchmark summary.jsonl (see above) instead of training logs")
    ap.add_argument("--task-set", default="small", help="--bench: the task set to compare ('' = any)")
    args = ap.parse_args()
    if args.bench:
        bench_report(args)
        return

    runs = collect(args.logs)
    configs = args.configs.split(",")
    sel = {k: v for k, v in runs.items()
           if k[0] in configs and k[1] == args.opt and abs(k[2] - args.lr) < 1e-12}
    if not sel:
        sys.exit(f"no runs of {configs} + {args.opt} at LR {args.lr} in {args.logs}")
    os.makedirs(args.out_dir, exist_ok=True)
    end_rows, curve_rows = [], []

    for config in configs:
        arms = defaultdict(dict)    # resid -> tag -> info
        for (c, _, _, resid, tag), info in sel.items():
            if c == config:
                arms[resid][tag] = info
        if not arms:
            continue
        resids = [r for r in ORDER if r in arms] + sorted(r for r in arms if r not in ORDER)
        plan = next(iter(next(iter(arms.values())).values()))["plan"]
        tpps = sorted(plan)
        print(f"\n## {config} + {args.opt}, LR {args.lr:g}")

        def endpoint(resid, tpp):
            tag = "main" if tpp == max(tpps) else f"tpp{tpp}"
            info = arms.get(resid, {}).get(tag)
            return None if info is None else info["valid"].get(plan[tpp]["end"])

        head = "| arm | " + " | ".join(f"TPP{t} | Δ PN | Δ mHC-4" for t in tpps) + " |"
        print("\nValidation loss at the branch ends (Δ = arm − reference, negative = better):\n")
        print(head)
        print("|" + "---|" * (1 + 3 * len(tpps)))
        for resid in resids:
            cells = []
            for t in tpps:
                v, pn, m4 = endpoint(resid, t), endpoint("prenorm", t), endpoint("mhc4", t)
                d_pn = v - pn if v is not None and pn is not None else None
                d_m4 = v - m4 if v is not None and m4 is not None else None
                cells += [fmt(v), fmt(d_pn, sign=True), fmt(d_m4, sign=True)]
                end_rows.append({"config": config, "arm": resid, "tpp": t, "end": plan[t]["end"], "loss": v,
                                 "d_prenorm": d_pn, "d_mhc4": d_m4})
            print(f"| {resid} | " + " | ".join(cells) + " |")

        base = arms.get("prenorm", {}).get("main")
        if base:
            stable_end = plan[max(tpps)]["start"]
            print("\nStable run, paired difference to Pre-Norm (mean over shared validation iterations):\n")
            print("| arm | shared evals | last iter | early mean Δ | late mean Δ | Δ at last |")
            print("|---|---|---|---|---|---|")
            for resid in resids:
                info = arms[resid].get("main")
                if resid == "prenorm" or info is None:
                    continue
                its = sorted(i for i in info["valid"] if i in base["valid"] and i <= stable_end)
                if not its:
                    continue
                diffs = [(i, info["valid"][i] - base["valid"][i]) for i in its]
                cut = its[-1] / 4
                early = [d for i, d in diffs if i <= cut]
                late = [d for i, d in diffs if i > cut]
                for i, d in diffs:
                    curve_rows.append({"config": config, "arm": resid, "iteration": i,
                                       "loss": info["valid"][i], "prenorm": base["valid"][i], "d_prenorm": d})
                print(f"| {resid} | {len(its)} | {its[-1]} | {fmt(statistics.mean(early) if early else None, sign=True)}"
                      f" | {fmt(statistics.mean(late) if late else None, sign=True)} | {fmt(diffs[-1][1], sign=True)} |")

        if args.speed:
            print("\nSpeed and memory (all jobs of the arm, training lines only):\n")
            print("| arm | lines | median ms/iter | vs PN | max allocated GB |")
            print("|---|---|---|---|---|")
            med = {}
            for resid in resids:
                ms = [x for info in arms[resid].values() for x in info["ms"]]
                mem = max(info["mem"] for info in arms[resid].values())
                med[resid] = statistics.median(ms) if ms else None
                ratio = med[resid] / med["prenorm"] if med.get("prenorm") and med[resid] else None
                print(f"| {resid} | {len(ms)} | {fmt(med[resid], 1)} | {fmt(ratio, 3)} | {mem / 1024:.1f} |")

    for name, rows in (("endpoints.csv", end_rows), ("curves.csv", curve_rows)):
        if rows:
            with open(os.path.join(args.out_dir, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"\nwrote {args.out_dir}/endpoints.csv, curves.csv")


if __name__ == "__main__":
    main()
