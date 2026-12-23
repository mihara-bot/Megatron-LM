"""Stage one shared Llama3 proxy pool, sampling old and unseen rows independently."""

import fcntl
import hashlib
import json
import random
import struct
from pathlib import Path

import numpy as np
import pool_tokenize as pt
import storage
from pool_sample import copy_spans, document_ranges, write_json

CONFIG = Path(__file__).resolve().parent / "configs"
SPEC = json.loads((CONFIG / "regmix_v21.json").read_text())
REF = json.loads((CONFIG / "climbmix_v1_m1_reference.json").read_text())["clusters"]
IDS = sorted(REF, key=int)
TOPICS = {
    g["slug"]: [str(i) for i in g["clusters"]]
    for g in json.loads((CONFIG / "climbmix_groups_v1.json").read_text())["groups"]
}
BUDGET = 200_000_000_000
PROXY = 4000 * 64 * 4096
LENGTH = 4096


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sample_cluster(source, cluster, old_docs, old_tokens, ratio, seed):
    """Keep rows in source order. Split the shard crossing the v1 boundary before sampling."""
    spans, lens, ranges = [], [], []
    seen = previous = kept_old = 0
    for shard in cluster["shards"]:
        prefix = storage.join(source, shard["prefix"])
        n = shard["docs"]
        if storage.size(prefix + ".bin") != 4 * shard["tokens"]:
            raise ValueError(f"incomplete shard {prefix}")
        with storage.open_in(prefix + ".idx") as f:
            header = struct.unpack("<9sQBQQ", f.read_at(34, 0))
            if header != (b"MMIDIDX\x00\x00", 1, 4, n, n + 1):
                raise ValueError(f"invalid index {prefix}")
            sizes = np.frombuffer(f.read_at(n * 4, 34), dtype="<i4")
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(sizes, dtype=np.int64, out=offsets[1:])
        if offsets[-1] != shard["tokens"] or np.any(sizes <= 0):
            raise ValueError(f"invalid lengths {prefix}")
        cut = min(n, max(old_docs - seen, 0))
        previous += int(offsets[cut])
        for lo, hi in ((0, cut), (cut, n)):
            if lo == hi:
                continue
            local = offsets[lo : hi + 1] - offsets[lo]
            target = round(int(local[-1]) * ratio)
            rng = random.Random(f"{seed}/{shard['prefix']}/{lo}")
            for start, end in document_ranges(local, target, rng):
                a, b = lo + start, lo + end
                ranges.append([shard["prefix"], a, b])
                lens.append(sizes[a:b].copy())
                spans.append((prefix, 4 * int(offsets[a]), 4 * int(offsets[b] - offsets[a])))
                if hi == cut:
                    kept_old += b - a
        seen += n
    if seen != cluster["docs"] or previous != old_tokens:
        raise ValueError(f"source or v1 boundary mismatch: {seen} docs, {previous} old tokens")
    lengths = np.concatenate(lens)
    if not 0 < kept_old < len(lengths):
        raise ValueError("empty old or unseen stratum")
    return lengths, kept_old, spans, ranges


def validation(reference, v1):
    """Original val_all, historical 2M topic subsets and twenty v1 cluster sets."""
    sets = {"all": v1 / "val_all/val"}
    sets.update({g: reference / "val_fast" / g for g in TOPICS})
    for i in IDS:
        sets[f"c{int(i):02}"] = v1 / "val" / f"cluster_{int(i):02}" / "val"
    for name, prefix in sets.items():
        if not all(Path(str(prefix) + ext).is_file() for ext in (".bin", ".idx")):
            raise ValueError(f"incomplete validation set {name} at {prefix}")
    return "".join(f"{name} {path}\n" for name, path in sets.items())


def stage(source, pool, reference, v1, workers, tokens=PROXY):
    pool.mkdir(parents=True, exist_ok=True)
    with (pool / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        domains = json.loads(storage.read_bytes(storage.join(source, "domains.json")))
        tok = domains["tokenizer"]
        if (
            domains["plan_fingerprint"] != SPEC["pool_plan_fingerprint"]
            or tok["dtype"] != "int32"
            or tok["vocab_size"] != 128256
            or tok["eos"][1] != 128001
            or set(domains["clusters"]) != set(IDS)
        ):
            raise ValueError("expected the frozen 20-cluster Llama3 pool")
        local = json.loads((reference / "domains.json").read_text())
        if any(local[k] != domains[k] for k in ("tokenizer", "plan_fingerprint", "val")):
            raise ValueError("validation reference is from another pool")
        sets = validation(reference, v1)
        for ext in (".bin", ".idx"):
            original = (v1 / ("val_all/val" + ext)).read_bytes()
            if original != storage.read_bytes(
                storage.join(source, domains["val"]["all"]["prefix"] + ext)
            ):
                raise ValueError("v1 val_all differs from the pool")
        spec = dict(
            version=1,
            source=source,
            domains=digest(domains),
            spec=digest(SPEC),
            reference=digest(REF),
            budget=tokens,
            validation=digest(sets),
        )
        marker = pool / "sampling.json"
        if marker.exists():
            if json.loads(marker.read_text()) != spec:
                raise ValueError("existing pool has a different configuration")
        elif any(p.name != ".lock" for p in pool.iterdir()):
            raise ValueError("refusing to overwrite an unrelated directory")
        else:
            write_json(marker, spec)
        if (pool / "pool.json").exists():
            return read_pool(pool, tokens)
        spans, lengths, records = [], [], {}
        for i in IDS:
            c, expected = domains["clusters"][i], SPEC["clusters"][i]
            if any(c[k] != expected[k] for k in ("tokens", "docs")):
                raise ValueError(f"inventory mismatch c{i}")
            sizes, old, parts, ranges = sample_cluster(
                source,
                c,
                REF[i]["train_docs_50B"],
                expected["v1_tokens"],
                tokens / BUDGET,
                SPEC["sample_seed"],
            )
            records[i] = dict(
                docs=len(sizes),
                old_docs=old,
                source_tokens=expected["tokens"],
                old_tokens=int(sizes[:old].sum()),
                tokens=int(sizes.sum()),
                ranges=ranges,
            )
            lengths.append(sizes)
            spans.extend(parts)
            print(f"c{i}: {sizes.sum():,} tokens ({sizes[:old].sum():,} old)", flush=True)
        sizes = np.concatenate(lengths)
        if (
            storage.free_bytes(str(pool))
            < 4 * sizes.sum() + pt.idx_size(len(sizes)) + 100_000_000_000
        ):
            raise OSError("staging would leave less than 100 GB free")
        copy_spans(spans, pool / "train.bin", workers)
        with storage.open_out(str(pool / "train.idx")) as f:
            for part in pt.idx_parts(sizes, "int32"):
                f.write(part)
        write_json(
            pool / "manifest_pool.json",
            {"tokenizer": tok, "plan_fingerprint": domains["plan_fingerprint"]},
        )
        storage.write_bytes(str(pool / "valid_sets.tsv"), sets.encode())
        write_json(pool / "pool.json", dict(identity=spec, clusters=records))
        return read_pool(pool, tokens)


def read_pool(pool, tokens):
    meta = json.loads((pool / "pool.json").read_text())
    ident = meta["identity"]
    counts = meta["clusters"]
    if (
        ident["budget"] != tokens
        or ident["spec"] != digest(SPEC)
        or ident["reference"] != digest(REF)
        or ident["validation"] != digest((pool / "valid_sets.tsv").read_text())
        or set(counts) != set(IDS)
        or ident["version"] != 1
    ):
        raise ValueError("incompatible v2.1 pool, validation sets or training budget")
    n = sum(c["docs"] for c in counts.values())
    if (pool / "train.bin").stat().st_size != 4 * sum(c["tokens"] for c in counts.values()) or (
        pool / "train.idx"
    ).stat().st_size != pt.idx_size(n):
        raise ValueError("incomplete v2.1 pool")
    lengths = np.memmap(pool / "train.idx", dtype="<i4", offset=34, mode="r", shape=(n,))
    return meta, lengths
