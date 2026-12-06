"""Stage a shared, seeded ClimbMix sample across all training shards, keeping complete documents."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import pool_tokenize as pt
import storage


def document_ranges(offsets, target, rng, window=4_000_000):
    """Draw a circular token interval per stratum, keeping documents whose first token falls inside."""
    total = int(offsets[-1])
    if target == total:
        return [(0, len(offsets) - 1)]
    strata = (target + window - 1) // window
    selected = []
    for i in range(strata):
        lo, hi = total * i // strata, total * (i + 1) // strata
        count = target * (i + 1) // strata - target * i // strata
        start = rng.randrange(lo, hi)
        stop = start + count
        intervals = [(start, min(stop, hi))]
        if stop > hi:
            intervals.insert(0, (lo, lo + stop - hi))
        for a, b in intervals:
            first, last = map(int, np.searchsorted(offsets, [a, b]))
            if first < last:
                if selected and selected[-1][1] == first:
                    selected[-1] = (selected[-1][0], last)
                else:
                    selected.append((first, last))
    return selected


def plan_cluster(source, cluster, cap, seed, dtype):
    spans, lengths, selection = [], [], {}
    code, width = pt.DTYPES[dtype]
    total = cluster["tokens"]
    cap = min(cap, total)
    seen = 0
    for shard in cluster["shards"]:
        prefix = storage.join(source, shard["prefix"])
        docs, tokens = shard["docs"], shard["tokens"]
        assert storage.size(prefix + ".bin") == tokens * width
        with storage.open_in(prefix + ".idx") as f:
            header = struct.unpack("<9sQBQQ", f.read_at(34, 0))
            if header != (b"MMIDIDX\x00\x00", 1, code, docs, docs + 1):
                raise ValueError("unexpected index header: " + prefix)
            n = np.frombuffer(f.read_at(4 * docs, 34), dtype="<i4")
        offsets = np.empty(docs + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(n, dtype=np.int64, out=offsets[1:])
        if len(n) != docs or offsets[-1] != tokens or np.any(n <= 0):
            raise ValueError("invalid document lengths: " + prefix)
        target = cap * (seen + tokens) // total - cap * seen // total
        seen += tokens
        ranges = document_ranges(offsets, target, random.Random(f"{seed}/{shard['prefix']}"))
        selection[shard["prefix"]] = ranges
        for a, b in ranges:
            lengths.append(n[a:b].copy())
            spans.append((prefix, int(offsets[a]) * width, int(offsets[b] - offsets[a]) * width))
    assert seen == total
    return np.concatenate(lengths), spans, selection


def copy_spans(spans, dst, workers):
    chunk = 16 << 20
    with storage.open_out(str(dst)) as out:
        fd, where, jobs = out.fileno(), 0, []
        for prefix, offset, length in spans:
            for i in range(0, length, chunk):
                jobs.append((prefix, offset + i, min(chunk, length - i), where + i))
            where += length

        def copy(job):
            prefix, start, size, pos = job
            with storage.open_in(prefix + ".bin") as src:
                buf = memoryview(src.read_at(size, start))
            if len(buf) != size:
                raise IOError("short read from " + prefix)
            while buf:
                written = os.pwrite(fd, buf, pos)
                if written <= 0:
                    raise IOError("short write to " + str(dst))
                pos += written
                buf = buf[written:]

        with ThreadPoolExecutor(workers) as executor:
            for _ in executor.map(copy, jobs):
                pass
        if os.fstat(fd).st_size != where:
            raise IOError("wrong output length: " + str(dst))


def write_json(path, value):
    storage.write_bytes(str(path), (json.dumps(value, indent=1) + "\n").encode())


def stage(args):
    source, dest, reference = args.source, args.dest, args.reference
    domains = json.loads(storage.read_bytes(storage.join(source, "domains.json")))
    old = json.loads((reference / "domains.json").read_text())
    keys = ("plan_fingerprint", "tokenizer", "val")
    if any(domains[k] != old[k] for k in keys):
        raise ValueError("validation reference and source manifest disagree")
    spec = dict(source=source, domains_sha256=hashlib.sha256(json.dumps(domains, sort_keys=True).encode()).hexdigest(),
                seed=args.seed, cap=args.tokens, method="token-strata-circular-v1", window_tokens=4_000_000)
    marker = dest / "sampling.json"
    if marker.exists():
        if json.loads(marker.read_text()) != spec:
            raise ValueError("destination holds a different sample")
    elif any(p.name != ".lock" for p in dest.iterdir()):
        raise ValueError("destination is already in use")
    else:
        write_json(marker, spec)
    clusters, selections = {}, {}
    dtype = domains["tokenizer"]["dtype"]
    for cid in sorted(domains["clusters"], key=int):
        c = domains["clusters"][cid]
        lengths, spans, ranges = plan_cluster(source, c, args.tokens, args.seed, dtype)
        rel = f"clusters/cluster_{int(cid):02d}"
        prefix = str(dest / rel)
        stats = dict(docs=len(lengths), tokens=int(lengths.sum()), dtype=dtype,
                     ranges_sha256=hashlib.sha256(json.dumps(ranges, sort_keys=True).encode()).hexdigest())
        have = pt.stats_of(prefix)
        if have is not None and have != stats:
            raise ValueError("different ranges already staged for " + rel)
        if have is None:
            expected = sum(n for _, _, n in spans)
            assert expected == stats["tokens"] * pt.DTYPES[dtype][1]
            if storage.free_bytes(str(dest)) < expected + pt.idx_size(len(lengths)) + 100 * 10**9:
                raise OSError("insufficient free space for " + rel)
            copy_spans(spans, prefix + ".bin", args.workers)
            with storage.open_out(prefix + ".idx") as f:
                for part in pt.idx_parts(lengths, dtype):
                    f.write(part)
            write_json(prefix + ".json", stats)
        assert pt.stats_of(prefix) == stats
        selections[cid] = ranges
        clusters[cid] = {**c, "docs":len(lengths), "tokens":stats["tokens"],
                         "shards":[dict(prefix=rel, docs=len(lengths), tokens=stats["tokens"])]}
        print(f"{rel}: {stats['tokens']:,} tokens, {len(ranges)} shards", flush=True)
    write_json(dest / "sample_ranges.json", selections)
    # Hard link the exact evaluation files used by the previous R1 experiment on the shared filesystem.
    fast_lines = []
    for name, val in domains["val"].items():
        for prefix in [val["prefix"], f"val_fast/{name}"]:
            if pt.stats_of(str(reference / prefix)) is None:
                raise ValueError("incomplete reference: " + prefix)
            for ext in (".idx", ".bin", ".json"):
                src, dst = reference / (prefix + ext), dest / (prefix + ext)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    if not os.path.samefile(src, dst):
                        raise ValueError("conflicting validation file: " + str(dst))
                else:
                    os.link(src, dst)
        fast_lines.append(f"{name} {dest}/val_fast/{name}\n")
    storage.write_bytes(str(dest / "manifest_pool.json"), storage.read_bytes(storage.join(source, "manifest_pool.json")))
    storage.write_bytes(str(dest / "valid_sets_fast.tsv"), "".join(fast_lines).encode())
    pt.finish(str(dest), {**domains, "clusters": clusters})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="local pool with the same validation sets")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=4_000_000_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.tokens <= 0 or args.workers <= 0:
        parser.error("tokens and workers must be positive")
    args.dest = args.dest.resolve()
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage(args)
