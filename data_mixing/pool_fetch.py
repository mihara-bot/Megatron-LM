"""Copy part of a tokenized pool from the object store to disk, ready for ladder/train.sh.

    python data_mixing/pool_fetch.py --pool s3://bucket/.../climbmix_pool --out /fast/.../climbmix_pool_2b \
        --tokens-per-cluster 2e9 [--sources 14,15] [--min-free-gb 100] [--dry-run]

Every cluster becomes one prefix, OUT/clusters/cluster_XX, with the first documents of its stream until
--tokens-per-cluster is reached (that document included; 0 = the whole cluster). Smaller pools are therefore
prefixes of larger ones. The validation sets are copied whole. Writes domains.json, valid_sets.tsv and, when all
clusters were fetched, train_data_m1.txt. Re-running skips the finished clusters. --dry-run prints sizes only.

val_fast/ holds the first --fast-val-tokens of every validation set (valid_sets_fast.tsv). Megatron's full validation
runs one sample at a time, so the whole sets (~110M tokens) take ~30 min on one GPU, longer than training a small proxy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool_tokenize as pt  # noqa: E402
import storage  # noqa: E402

PART = 64 << 20


def take(pool: str, shards: List[Dict[str, Any]], cap: float) -> Tuple[List[Tuple[str, int]], Any]:
    """([(shard prefix, tokens to copy)], document lengths) of a cluster's first documents, up to cap tokens."""
    import numpy as np

    parts, lengths, left = [], [], cap or float("inf")
    for s in shards:
        if left <= 0:
            break
        with storage.open_in(storage.join(pool, s["prefix"]) + ".idx") as f:
            n = np.frombuffer(f.read_at(4 * s["docs"], 34), dtype=np.int32)
        if s["tokens"] > left:
            n = n[: int(np.searchsorted(np.cumsum(n, dtype=np.int64), left)) + 1]
        parts.append((storage.join(pool, s["prefix"]), int(n.sum())))
        lengths.append(n)
        left -= parts[-1][1]
    return parts, np.concatenate(lengths)


def copy_bin(parts: List[Tuple[str, int]], itemsize: int, dst: str, workers: int) -> None:
    """Concatenate the first bytes of every part into dst, with parallel range reads."""
    with storage.open_out(dst) as out:
        fd, jobs, base = out.fileno(), [], 0
        for prefix, tokens in parts:
            n = tokens * itemsize
            jobs += [(prefix + ".bin", o, min(PART, n - o), base + o) for o in range(0, n, PART)]
            base += n

        def one(job) -> None:
            path, off, n, at = job
            with storage.open_in(path) as f:
                data = f.read_at(n, off)
            if len(data) != n:
                raise RuntimeError(f"{path}: short read at {off}")
            view = memoryview(data)
            while view:
                w = os.pwrite(fd, view, at)
                view, at = view[w:], at + w

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, jobs))


def write_fast_val(out: str, domains: Dict[str, Any], cap: float, workers: int) -> None:
    """The first cap tokens of every (local) validation set, as val_fast/<name> and valid_sets_fast.tsv."""
    dtype, rows = domains["tokenizer"]["dtype"], []
    for name, v in domains["val"].items():
        prefix, full = os.path.join(out, "val_fast", name), pt.stats_of(os.path.join(out, v["prefix"]))
        parts, lengths = take(out, [v], cap)
        tokens = int(lengths.sum())
        # the text bytes of the kept documents are not stored: scaled, for bits per byte
        stats = {"docs": len(lengths), "tokens": tokens, "bytes": round(full["bytes"] * tokens / full["tokens"]), "dtype": dtype}
        if pt.stats_of(prefix) != stats:
            copy_bin(parts, pt.DTYPES[dtype][1], prefix + ".bin", workers)
            with storage.open_out(prefix + ".idx") as f:
                for part in pt.idx_parts(lengths, dtype):
                    f.write(part)
            storage.write_bytes(prefix + ".json", json.dumps(stats).encode())
        rows.append(f"{name} {prefix}\n")
    storage.write_bytes(os.path.join(out, "valid_sets_fast.tsv"), "".join(rows).encode())


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", required=True, help="OUT of pool_tokenize.py (s3:// or local)")
    p.add_argument("--out", required=True, help="local directory")
    p.add_argument("--tokens-per-cluster", type=float, required=True, help="0 = everything")
    p.add_argument("--sources", default="", help="comma-separated cluster ids (default: all)")
    p.add_argument("--fast-val-tokens", type=float, default=2e6, help="per validation set, see above")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--min-free-gb", type=float, default=100.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if storage.is_s3(args.out):
        raise SystemExit("--out must be a local directory")

    domains = json.loads(storage.read_bytes(storage.join(args.pool, "domains.json")))
    dtype = domains["tokenizer"]["dtype"]
    itemsize = pt.DTYPES[dtype][1]
    ids = [x.strip() for x in args.sources.split(",") if x.strip()] or list(domains["clusters"])
    missing = [c for c in ids if c not in domains["clusters"]]
    if missing:
        raise SystemExit(f"not in the pool (yet): clusters {missing}")
    plan = {c: take(args.pool, domains["clusters"][c]["shards"], args.tokens_per_cluster) for c in ids}
    new: Dict[str, Any] = {**domains, "clusters": {}}
    todo, need = [], 0
    for c, (parts, lengths) in plan.items():
        rel, tokens = f"clusters/cluster_{int(c):02d}", sum(t for _, t in parts)
        stats = {"docs": len(lengths), "tokens": tokens, "dtype": dtype}
        new["clusters"][c] = {**domains["clusters"][c], "docs": len(lengths), "tokens": tokens,
                              "shards": [{"prefix": rel, "docs": len(lengths), "tokens": tokens}]}
        have = pt.stats_of(os.path.join(args.out, rel))
        if have is not None and have != stats:
            raise SystemExit(f"{args.out}/{rel} holds another selection ({have['tokens']} tokens); use another --out")
        if have is None:
            todo.append((rel, parts, lengths, stats))
            need += tokens * itemsize + pt.idx_size(len(lengths))
    free = storage.free_bytes(args.out)
    print(f"[fetch] {len(ids)} clusters, {sum(d['tokens'] for d in new['clusters'].values()) / 1e9:.2f}B tokens; "
          f"{len(todo)} to copy, {need / 1e9:.1f} GB, {free / 1e9:.0f} GB free", flush=True)
    if args.dry_run:
        return
    if free - need < args.min_free_gb * 1e9:
        raise SystemExit(f"that would leave less than --min-free-gb {args.min_free_gb:g}")
    for rel in ["manifest_pool.json"] + [v["prefix"] + e for v in domains["val"].values() for e in (".bin", ".idx", ".json")]:
        if storage.size(os.path.join(args.out, rel)) != storage.size(storage.join(args.pool, rel)):
            storage.write_bytes(os.path.join(args.out, rel), storage.read_bytes(storage.join(args.pool, rel)))
    for rel, parts, lengths, stats in todo:
        prefix = os.path.join(args.out, rel)
        copy_bin(parts, itemsize, prefix + ".bin", args.workers)
        with storage.open_out(prefix + ".idx") as f:
            for part in pt.idx_parts(lengths, dtype):
                f.write(part)
        storage.write_bytes(prefix + ".json", json.dumps(stats).encode())
        print(f"[fetch] {rel}: {stats['tokens'] / 1e9:.3f}B tokens", flush=True)
    write_fast_val(os.path.abspath(args.out), new, args.fast_val_tokens, args.workers)
    pt.finish(args.out, new)


if __name__ == "__main__":
    main()
