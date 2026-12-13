"""Tokenize a ClimbMix pool into Megatron prefixes, one per cluster; source and output on disk or on s3://.

    python data_mixing/pool_tokenize.py --text-root TEXT --out OUT --tokenizer TOK [--workers N] [--sources 14,15]
        [--shard-gb 80] [--compare-val-all V1_PREFIX] [--dry-run]

TEXT is the local directory written by mix_text.py for a pool spec (plan.json, val/, _DONE). The training
documents are read from the source files themselves, by the row ranges in plan.json. Worker processes encode
runs of documents with ladder/data/tokenize_dataset.py's own encoder; this process writes the results in stream
order straight into the final prefix. No pieces, no merge, no second copy of the data.

Output (OUT):
  val/all/val  val/<group>/val     first; --compare-val-all requires val/all to be byte-identical to another prefix
  clusters/cluster_XX-NN           consecutive shards of at most --shard-gb (0 = one shard), smallest cluster first
  manifest_pool.json               the tokenizer, for ladder/data/check_tokenizer.py
  domains.json                     every finished cluster: group, m1 weight, documents, tokens, shards; validation sets
A prefix is .bin + .idx, then .json. The .json is written last and marks the prefix complete, so re-running the
same command continues with the first unfinished one. Each prefix must hold exactly the planned documents and
UTF-8 bytes. On a local OUT, a prefix that would leave less than --min-free-gb is not started.
Needs the Megatron environment.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import struct
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any, Dict, Iterator, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "ladder", "data")]
import storage  # noqa: E402
from ladder.polaris_archive import map_path  # noqa: E402

CHUNK_ROWS = 10_000  # documents per worker task; ClimbMix row groups hold 1000
DTYPES = {"int32": (4, 4), "uint16": (8, 2)}  # Megatron DType code, bytes per token

# ----------------------------------------------------------------------------- workers


def _init(tokenizer: str) -> None:
    import tokenize_dataset

    tokenize_dataset._init_worker(argparse.Namespace(tokenizer=tokenizer, add_special_tokens=False))


def _describe(job: Tuple[str, str, int, int]) -> Dict[str, Any]:
    """The tokenizer, after checking on real documents that the fast encoder gives the ids of tokenizer(texts)."""
    import parquet_io as pio
    import tokenize_dataset as td
    from megatron.core.datasets.indexed_dataset import DType

    path, col, lo, _ = job
    td._self_check(iter([pio.read_texts(path, col, lo, lo + 1000)]))
    tok = td._TOK
    return {"name_or_path": tok.name_or_path, "vocab_size": len(tok), "eos": [tok.eos_token, tok.eos_token_id],
            "dtype": DType.optimal_dtype(len(tok)).__name__}


def _encode(job: Tuple[str, str, int, int], dtype: str):
    """Rows [lo, hi) of a parquet file -> (token bytes, tokens per document, UTF-8 bytes of the text)."""
    import numpy as np
    import parquet_io as pio
    import tokenize_dataset as td

    eos, parts, lengths, nbytes = td._TOK.eos_token_id, [], [], 0
    path, col, lo, hi = job
    for table in pio.iter_row_slices(path, lo, hi, [col]):
        texts = [t for t in table.column(0).to_pylist() if t]
        if texts:
            docs = td._ENCODE(texts)
            for ids in docs:
                ids.append(eos)
            n = [len(ids) for ids in docs]
            parts.append(np.fromiter(itertools.chain.from_iterable(docs), dtype=dtype, count=sum(n)).tobytes())
            lengths += n
            nbytes += sum(len(t.encode("utf-8")) for t in texts)
    return b"".join(parts), np.array(lengths, dtype=np.int32), nbytes


# ----------------------------------------------------------------------------- prefixes


def idx_parts(lengths, dtype: str) -> Iterator[bytes]:
    """A Megatron .idx with one sequence per document (what IndexedDatasetBuilder.finalize writes)."""
    import numpy as np

    code, itemsize = DTYPES[dtype]
    n = len(lengths)
    yield b"MMIDIDX\x00\x00" + struct.pack("<QBQQ", 1, code, n, n + 1)
    yield lengths.astype(np.int32).tobytes()
    ends = np.cumsum(lengths, dtype=np.int64) * itemsize
    yield (ends - lengths.astype(np.int64) * itemsize).tobytes()
    yield np.arange(n + 1, dtype=np.int64).tobytes()


def idx_size(docs: int) -> int:
    return 34 + 20 * docs + 8


def stats_of(prefix: str) -> Optional[Dict[str, Any]]:
    """The .json of a complete prefix, None when it is not complete."""
    if storage.size(prefix + ".json") is None:
        return None
    s = json.loads(storage.read_bytes(prefix + ".json"))
    ok = (storage.size(prefix + ".bin") == s["tokens"] * DTYPES[s["dtype"]][1]
          and storage.size(prefix + ".idx") == idx_size(s["docs"]))
    return s if ok else None


def jobs_of(ops: List[Dict[str, Any]], col: str) -> List[Tuple[str, str, int, int]]:
    """Row ranges in stream order, cut at multiples of CHUNK_ROWS so that no row group is read twice."""
    out = []
    for o in ops:
        edges = [o["lo"], *range((o["lo"] // CHUNK_ROWS + 1) * CHUNK_ROWS, o["hi"], CHUNK_ROWS), o["hi"]]
        out += [(o["src"], col, a, b) for a, b in zip(edges, edges[1:])]
    return out


def write_prefix(ex, prefix: str, ops: List[Dict[str, Any]], col: str, dtype: str, workers: int) -> Dict[str, Any]:
    import numpy as np

    t0, jobs, pending, lengths, nbytes, tokens = time.monotonic(), iter(jobs_of(ops, col)), deque(), [], 0, 0
    with storage.open_out(prefix + ".bin") as f:
        while True:
            for job in itertools.islice(jobs, 3 * workers - len(pending)):
                pending.append(ex.submit(_encode, job, dtype))
            if not pending:
                break
            data, n, b = pending.popleft().result()  # in order
            f.write(data)
            lengths.append(n)
            nbytes, tokens = nbytes + b, tokens + int(n.sum())
    lens = np.concatenate(lengths)
    want = (sum(o["docs"] for o in ops), sum(o["bytes"] for o in ops))
    if (len(lens), nbytes) != want:
        raise SystemExit(f"{prefix}: tokenized {len(lens)} documents / {nbytes} bytes, planned {want[0]} / {want[1]}")
    with storage.open_out(prefix + ".idx") as f:
        for part in idx_parts(lens, dtype):
            f.write(part)
    s = {"docs": len(lens), "tokens": tokens, "bytes": nbytes, "dtype": dtype}
    storage.write_bytes(prefix + ".json", json.dumps(s).encode())
    el = time.monotonic() - t0
    print(f"[pool] {prefix}: {s['docs']:,} docs, {tokens / 1e9:.3f}B tokens, {el:.0f}s, {tokens / 1e6 / el:.1f}M tok/s",
          flush=True)
    return s


# ----------------------------------------------------------------------------- pool layout


def load_plan(text_root: str) -> Dict[str, Any]:
    path = os.path.join(text_root, "plan.json")
    if not os.path.isfile(path) or not os.path.isfile(os.path.join(text_root, "_DONE")):
        raise SystemExit(f"{text_root} is not a finished text root: run mix_text.py plan, build and verify first")
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    if plan.get("mode") != "pool":
        raise SystemExit(f"{path} is not a pool plan; a mix is tokenized with tokenize_polaris.sh")
    return plan


def shards(ops: List[Dict[str, Any]], bytes_per_token: float, shard_gb: float) -> List[List[Dict[str, Any]]]:
    """Consecutive source files grouped into shards of at most shard_gb, at an estimated 4 bytes per token."""
    out: List[List[Dict[str, Any]]] = [[]]
    size = 0.0
    for o in ops:
        n = o["bytes"] / bytes_per_token * 4
        if shard_gb and out[-1] and size + n > shard_gb * 1e9:
            out.append([])
            size = 0.0
        out[-1].append(o)
        size += n
    return out


def train_prefixes(plan: Dict[str, Any], shard_gb: float) -> Dict[str, List[Tuple[str, List[Dict[str, Any]]]]]:
    """{source id: [(relative prefix, operations)]}, smallest source first."""
    by: Dict[str, List[Dict[str, Any]]] = {}
    for o in plan["ops"]:
        by.setdefault(str(o["source"]), []).append(o)
    return {sid: [(f"clusters/{plan['sources'][sid]['dir']}-{i:02d}", ops) for i, ops in
                  enumerate(shards(by[sid], plan["sources"][sid]["bytes_per_token"], shard_gb))]
            for sid in sorted(by, key=lambda s: plan["sources"][s]["train_bytes"])}


def val_prefixes(plan: Dict[str, Any], text_root: str) -> Dict[str, Tuple[str, List[Dict[str, Any]]]]:
    return {v.get("slug", "all"): (v["path"][: -len(".parquet")],
                                   [{"src": os.path.join(text_root, v["path"]), "lo": 0, "hi": v["docs"],
                                     "docs": v["docs"], "bytes": v["bytes"]}])
            for v in [plan["val"]["all"]] + plan["val"]["groups"]}


def train_data(domains: Dict[str, Any], root: str, weights: Dict[str, float]) -> str:
    """TRAIN_DATA for ladder/train.sh ("w1 prefix1 w2 prefix2 ..."): a cluster's weight is split over its shards by
    tokens, so the cluster is read uniformly."""
    out = []
    for c, w in weights.items():
        if w > 0:
            d = domains["clusters"][c]
            out += [f"{w * s['tokens'] / d['tokens']:.10g} {map_path(storage.join(root, s['prefix']))}"
                    for s in d["shards"]]
    return " ".join(out)


def finish(root: str, domains: Dict[str, Any]) -> None:
    """Write domains.json, and for a local root the settings ladder/train.sh needs."""
    storage.write_bytes(storage.join(root, "domains.json"), json.dumps(domains, indent=1, ensure_ascii=False).encode())
    n = sum(d["tokens"] for d in domains["clusters"].values())
    print(f"[pool] {root}: {len(domains['clusters'])} clusters, {n / 1e9:.3f}B training tokens; wrote domains.json")
    if storage.is_s3(root):
        print("[pool] to train on it, copy what the run needs to disk: data_mixing/pool_fetch.py")
        return
    sets = "".join(f"{k} {os.path.join(root, v['prefix'])}\n" for k, v in domains["val"].items())
    storage.write_bytes(os.path.join(root, "valid_sets.tsv"), sets.encode())
    if len(domains["clusters"]) == domains["total_clusters"]:
        m1 = train_data(domains, root, {c: d["m1_weight"] for c, d in domains["clusters"].items()})
        storage.write_bytes(os.path.join(root, "train_data_m1.txt"), (m1 + "\n").encode())
        print(f"[pool] training with the m1 mixture:\n  export TRAIN_DATA=\"$(cat {root}/train_data_m1.txt)\"\n"
              f"  export VAL_GROUPS=1 VALID_SETS={root}/valid_sets.tsv")


# ----------------------------------------------------------------------------- main


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-root", required=True)
    p.add_argument("--out", required=True, help="local directory or s3://bucket/prefix")
    p.add_argument("--tokenizer", required=True, help="the base model's HF tokenizer directory")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--sources", default="", help="comma-separated cluster ids (default: all)")
    p.add_argument("--shard-gb", type=float, default=None, help="default: 80 on s3://, 0 (no shards) on disk")
    p.add_argument("--compare-val-all", default="", help="local prefix val/all must be byte-identical to")
    p.add_argument("--min-free-gb", type=float, default=100.0, help="local OUT: free space to leave (shared filesystem)")
    p.add_argument("--dry-run", action="store_true", help="print the prefixes and sizes, write nothing")
    args = p.parse_args(argv)

    remote = storage.is_s3(args.out)
    shard_gb = args.shard_gb if args.shard_gb is not None else (80.0 if remote else 0.0)
    if remote and not 0 < shard_gb * 1.05e9 <= storage.MAX_OBJECT_BYTES:
        raise SystemExit(f"--shard-gb {shard_gb:g}: objects must stay below {storage.MAX_OBJECT_BYTES / 1e9:.0f} GB")
    plan = load_plan(args.text_root)
    col = plan["text_column"]
    train = train_prefixes(plan, shard_gb)
    only = {x.strip() for x in args.sources.split(",") if x.strip()} or set(train)
    if only - set(train):
        raise SystemExit(f"--sources: unknown clusters {sorted(only - set(train))}")
    val = val_prefixes(plan, args.text_root)
    todo = [(storage.join(args.out, rel), ops, 4.5) for rel, ops in val.values()]
    todo += [(storage.join(args.out, rel), ops, plan["sources"][sid]["bytes_per_token"])
             for sid in train if sid in only for rel, ops in train[sid]]
    need = {prefix: sum(o["bytes"] for o in ops) / bpt * 4 * 1.05 for prefix, ops, bpt in todo}
    free = storage.free_bytes(args.out)
    print(f"[pool] {len(todo)} prefixes, ~{sum(need.values()) / 1e9:.0f} GB, {args.workers} workers -> {args.out}"
          + ("" if free is None else f" ({free / 1e9:.0f} GB free)"), flush=True)
    if args.dry_run:
        for prefix, ops, _ in todo:
            print(f"  {prefix}  {sum(o['docs'] for o in ops):>12,} docs  ~{need[prefix] / 1e9:7.1f} GB")
        return

    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(args.tokenizer,)) as ex:
        info = ex.submit(_describe, jobs_of(plan["ops"][:1], col)[0]).result()
        old = storage.join(args.out, "manifest_pool.json")
        head = {"tokenizer": info, "plan_fingerprint": plan["fingerprint"], "shard_gb": shard_gb}
        if storage.size(old) is not None and json.loads(storage.read_bytes(old)) != head:
            raise SystemExit(f"{old} is from another plan, tokenizer or --shard-gb; use another --out")
        storage.write_bytes(old, json.dumps(head, ensure_ascii=False).encode())
        for prefix, ops, _ in todo:
            if stats_of(prefix) is None:
                free = storage.free_bytes(args.out)
                if free is not None and free - need[prefix] < args.min_free_gb * 1e9:
                    raise SystemExit(f"{prefix} needs ~{need[prefix] / 1e9:.1f} GB, {free / 1e9:.0f} GB are free and "
                                     f"--min-free-gb {args.min_free_gb:g} must stay; stopped (finished prefixes are kept)")
                write_prefix(ex, prefix, ops, col, info["dtype"], args.workers)
            if args.compare_val_all and prefix == todo[0][0]:
                for ext in (".bin", ".idx"):
                    if storage.read_bytes(prefix + ext) != storage.read_bytes(args.compare_val_all + ext):
                        raise SystemExit(f"{prefix}{ext} differs from {args.compare_val_all}{ext}")
                print(f"[pool] val/all is byte-identical to {args.compare_val_all}", flush=True)

    domains: Dict[str, Any] = {"tokenizer": info, "plan_fingerprint": plan["fingerprint"],
                               "total_clusters": len(train), "clusters": {}, "val": {}}
    for sid in sorted(train, key=int):
        st = [(rel, stats_of(storage.join(args.out, rel))) for rel, _ in train[sid]]
        if all(s for _, s in st):
            ps = plan["sources"][sid]
            domains["clusters"][sid] = {
                "name": ps["name"], "group": ps["group"], "m1_weight": ps["reference_weight"],
                "docs": sum(s["docs"] for _, s in st), "tokens": sum(s["tokens"] for _, s in st),
                "shards": [{"prefix": rel, "docs": s["docs"], "tokens": s["tokens"]} for rel, s in st]}
    for name, (rel, _) in val.items():
        s = stats_of(storage.join(args.out, rel))
        domains["val"][name] = {"prefix": rel, "docs": s["docs"], "tokens": s["tokens"]}
    finish(args.out, domains)


if __name__ == "__main__":
    main()
