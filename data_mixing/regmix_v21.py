"""Plan, stage, check and collect the ClimbMix v2.1 RegMix experiments. No job submission."""

import argparse
import csv
import fcntl
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import objective
import storage
from pool_sample import write_json
from regmix_v21_index import sample_index, schedule
from regmix_v21_pool import (
    BUDGET,
    CONFIG,
    IDS,
    LENGTH,
    PROXY,
    REF,
    SPEC,
    TOPICS,
    digest,
    read_pool,
    stage,
)

DESIGN = CONFIG / "sweeps/regmix_v21.csv"
SCALES = {
    "proxy": (PROXY, 4000, "6e-3"),
    "r1": (7000 * 256 * LENGTH, 7000, "3.4e-3"),
    "r2": (11000 * 256 * LENGTH, 11000, "2.1e-3"),
}


def replay(quotas):
    return sum(max(q - SPEC["clusters"][i]["tokens"], 0) for i, q in quotas.items())


def experiments(path, stages, scale):
    seen = set()
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["stage"] not in stages:
                continue
            recipe, seed = row["recipe"], int(row["seed"])
            if not re.fullmatch("[a-z0-9_]+", recipe) or not 0 < seed < 2**31:
                raise ValueError(f"invalid recipe or seed: {recipe}/{seed}")
            name = f"v21_{scale}_{recipe}_s{seed}"
            q = {i: int(row[i]) for i in IDS}
            if name in seen or sum(q.values()) != BUDGET:
                raise ValueError(f"duplicate or wrong budget: {name}")
            seen.add(name)
            for i, n in q.items():
                c = SPEC["clusters"][i]
                if n < c["v1_tokens"] or (recipe != "m1" and n > 2 * c["tokens"]):
                    raise ValueError(f"{recipe}: invalid quota for c{i}")
                if recipe == "m1" and abs(n - BUDGET * REF[i]["weight"]) > 1:
                    raise ValueError("invalid M1 reference")
            baseline = sum(
                max(0, BUDGET * REF[i]["weight"] - SPEC["clusters"][i]["tokens"]) for i in IDS
            )
            if replay(q) > baseline + len(IDS):
                raise ValueError(f"{recipe}: exceeds M1 replay budget")
            yield dict(
                name=name,
                stage=row["stage"],
                recipe=recipe,
                seed=seed,
                lr=SCALES[scale][2],
                groups={g: sum(q[i] for i in ids) / BUDGET for g, ids in TOPICS.items()},
                quotas=q,
            )
    if not seen:
        raise ValueError("no experiments selected")


def plan_identity(run, pool, meta):
    return digest(dict(version=1, run=run, pool=str(pool), data=digest(meta)))


def prepare(pool, runs, tokens, output):
    meta, lengths = read_pool(pool, tokens)
    lines = []
    for run in runs:
        dest = pool / "plans" / run["name"]
        dest.mkdir(parents=True, exist_ok=True)
        identity = plan_identity(run, pool, meta)
        marker = dest / "plan.json"
        with (dest / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if marker.exists():
                check(pool, run["name"], identity, tokens, run["seed"])
            else:
                docs, stats = schedule(
                    lengths, meta["clusters"], run["quotas"], tokens, run["seed"]
                )
                sample_index(lengths, docs, tokens, LENGTH)
                with storage.open_out(str(dest / "documents.npy")) as f:
                    np.save(f, docs, allow_pickle=False)
                report = dict(
                    identity=identity,
                    run=run,
                    tokens=tokens,
                    seq_length=LENGTH,
                    seed=run["seed"],
                    prefix=str(pool / "train"),
                    clusters=stats,
                    sha256=hashlib.sha256(docs).hexdigest(),
                )
                write_json(marker, report)
        lines.append(json.dumps({**run, "v21_id": identity}) + "\n")
        print(f"ready: {run['name']}", flush=True)
    content = "".join(lines).encode()
    if output.exists() and output.read_bytes() != content:
        raise ValueError(f"list changed: choose another path, not {output}")
    storage.write_bytes(str(output.resolve()), content)


def check(pool, name, identity, tokens, seed):
    meta, lengths = read_pool(pool, tokens)
    dest = pool / "plans" / name
    info = json.loads((dest / "plan.json").read_text())
    if (
        info["identity"] != identity
        or info["seed"] != seed
        or info["tokens"] != tokens
        or plan_identity(info["run"], pool, meta) != identity
        or info["run"]["name"] != name
        or info["prefix"] != str(pool / "train")
    ):
        raise ValueError(f"mismatched pool, plan or run: {name}")
    docs = np.load(dest / "documents.npy", allow_pickle=False, mmap_mode="r")
    if hashlib.sha256(docs).hexdigest() != info["sha256"]:
        raise ValueError(f"damaged document index: {name}")
    sample_index(lengths, docs, tokens, LENGTH)
    return info


def collect(pool, runs, scale, logs, root, ab_logs=None):
    tokens, end, _ = SCALES[scale]
    meta, _ = read_pool(pool, tokens)
    metrics = []
    for run in runs:
        name = run["name"]
        directory = root / "runs" / ("mix_" + name)
        if not (directory / "DONE").is_file():
            print("pending:", name)
            continue
        identity = plan_identity(run, pool, meta)
        info = check(pool, name, identity, tokens, run["seed"])
        log_dir = ab_logs if ab_logs and run["stage"] in ("A", "B") else logs
        logrun, losses, actual_dir = objective.parse_log(str(log_dir / f"mix_{name}.out"))
        if (
            not logrun
            or Path(actual_dir).resolve() != directory.resolve()
            or (directory / "v21_id").read_text().strip() != identity
        ):
            raise ValueError(f"unmatched training log or checkpoint: {name}")
        val = losses[end]
        groups = {g: val[g] for g in TOPICS}
        by_cluster = {i: val[f"c{int(i):02}"] for i in IDS}
        bench = objective.read_bench(str(directory))
        data = info["clusters"]
        metrics.append(
            dict(
                **run,
                all=val["all"],
                group=sum(groups.values()) / len(groups),
                m1=sum(REF[i]["weight"] * by_cluster[i] for i in IDS),
                choice9=bench["choice9"],
                bench_items=bench["bench_items"],
                validation=val,
                actual={i: data[i]["tokens"] / tokens for i in IDS},
                repeat=sum(d["repeat_tokens"] for d in data.values()) / tokens,
            )
        )
    if not metrics:
        raise ValueError("no completed runs")
    if len({m["bench_items"] for m in metrics}) > 1:
        raise ValueError("inconsistent benchmark items")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["design", "stage", "prepare", "prefix", "verify", "collect"])
    p.add_argument("--pool", type=Path)
    p.add_argument("--scale", choices=SCALES, default="proxy")
    p.add_argument("--design", type=Path, default=DESIGN)
    p.add_argument("--stage", default="A", help="comma-separated stage labels")
    p.add_argument("--source")
    p.add_argument("--reference", type=Path)
    p.add_argument("--v1", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", type=Path)
    p.add_argument("--logs", type=Path, default=Path("logs"))
    p.add_argument("--ab-logs", type=Path, help="A/B logs if C runs in another checkout")
    p.add_argument("--root", type=Path)
    p.add_argument("--name")
    p.add_argument("--seed", type=int)
    p.add_argument("--identity")
    p.add_argument("--tokens", type=int)
    args = p.parse_args()
    pool = args.pool.resolve() if args.pool else None
    tokens = SCALES[args.scale][0]
    if args.action != "design" and not pool:
        p.error("--pool required")
    if args.action == "prefix":
        print(check(pool, args.name, args.identity, args.tokens, args.seed)["prefix"])
        return
    if args.action == "stage":
        if not (args.source and args.reference and args.v1 and args.workers > 0):
            p.error("stage needs --source, --reference, --v1 and positive --workers")
        stage(args.source, pool, args.reference.resolve(), args.v1.resolve(), args.workers, tokens)
        return
    runs = list(experiments(args.design, args.stage.split(","), args.scale))
    if args.action == "design":
        for r in runs:
            print(f"{r['name']}  repeat={replay(r['quotas'])/1e9:.3f}B")
        print(f"{len(runs)} runs x {tokens:,} training tokens")
    elif args.action == "prepare":
        if not args.output:
            p.error("prepare needs --output")
        prepare(pool, runs, tokens, args.output)
    elif args.action == "verify":
        if not args.output:
            p.error("verify needs --output pointing at the prepared JSONL")
        meta, _ = read_pool(pool, tokens)
        rows = [json.loads(line) for line in args.output.read_text().splitlines()]
        if rows != [{**r, "v21_id": plan_identity(r, pool, meta)} for r in runs]:
            raise ValueError("stale run list")
        for r in rows:
            check(pool, r["name"], r["v21_id"], tokens, r["seed"])
        print(f"verified {len(rows)} plans")
    else:
        if not args.root or not args.output:
            p.error("collect needs --root and --output")
        metrics = collect(pool, runs, args.scale, args.logs, args.root, args.ab_logs)
        write_json(args.output.resolve(), metrics)


if __name__ == "__main__":
    main()
