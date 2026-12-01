"""Tokenize a pool text dataset (mix_text.py, mode pool) into one Megatron prefix per source, one source at a time.

    python data_mixing/pool_tokenize.py --text-root TEXT --out OUT --tokenizer TOK [--workers N] [--sources 14,15]
    python data_mixing/pool_tokenize.py --text-root TEXT --out OUT --tokenizer TOK --dry-run   # order and disk only

The validation sets (TEXT/val/**, one piece each) are tokenized first. Then every source, largest first:
  1. ladder/data/tokenize_dataset.py on TEXT/train/cluster_XX/*.parquet  ->  OUT/train/cluster_XX/<pieces>
  2. the pieces must hold exactly the planned documents and UTF-8 bytes
  3. ladder/data/merge_indexed.py  ->  OUT/clusters/cluster_XX.{bin,idx,json}, documents in stream order
  4. the merged prefix must hold them all: .json documents/bytes/tokens, .idx header (one sequence per
     document) and .bin size (tokens x dtype size)
  5. the pieces are deleted (--keep-pieces keeps them)
Disk: at any time the finished prefixes plus at most twice the source in progress (pieces + merged), never
twice the pool; largest first puts that transient at the start, when the output is emptiest. Before each
source the free space must cover its pieces and merged prefix plus --min-free-gb, else the run stops.
Resuming: re-run the same command. A source whose merged prefix passes the checks is skipped; an
interrupted tokenize resumes from its finished pieces (tokenize_dataset.py skips them).
Afterwards run report_tokenized.py (it recognizes the pool) for the full check and the training environment.

Stdlib only; the ladder/data scripts run in subprocesses with this Python (the Megatron environment).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDX_HEADER = b"MMIDIDX\x00\x00"
# megatron.core.datasets.indexed_dataset.DType codes -> bytes per token
ITEMSIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}
WORST_ITEMSIZE = 4  # int32: every vocabulary above 65500 tokens (Llama-3, Qwen3, DeepSeek)


def load_plan(text_root: str, require_done: bool = True) -> Dict[str, Any]:
    path = os.path.join(text_root, "plan.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found: build the pool text with mix_text.py first")
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    if plan.get("mode") != "pool":
        raise SystemExit(f"{path} is not a pool plan (mode {plan.get('mode', 'mix')!r}); use tokenize_polaris.sh for a mix")
    if require_done and not os.path.isfile(os.path.join(text_root, "_DONE")):
        raise SystemExit(f"{text_root}/_DONE missing: run `mix_text.py verify` on the text first")
    return plan


def idx_header(path: str) -> Dict[str, int]:
    """dtype code, bytes per token, sequence and document counts of a Megatron .idx (version 1).
    document_count is len(document_indices) = documents + 1."""
    with open(path, "rb") as f:
        if f.read(len(IDX_HEADER)) != IDX_HEADER:
            raise ValueError(f"{path}: not a Megatron index file")
        version = struct.unpack("<Q", f.read(8))[0]
        if version != 1:
            raise ValueError(f"{path}: index version {version}, expected 1")
        code = struct.unpack("<B", f.read(1))[0]
        seqs = struct.unpack("<Q", f.read(8))[0]
        docs = struct.unpack("<Q", f.read(8))[0]
    if code not in ITEMSIZE:
        raise ValueError(f"{path}: unknown dtype code {code}")
    return {"dtype_code": code, "itemsize": ITEMSIZE[code], "sequence_count": seqs, "document_count": docs}


def check_prefix(prefix: str, docs: int, nbytes: int, tokens: Optional[int] = None) -> List[str]:
    """Problems of a merged prefix holding `docs` documents of `nbytes` UTF-8 bytes (and `tokens` tokens)."""
    stats_path = prefix + ".json"
    for ext in (".json", ".idx", ".bin"):
        if not os.path.isfile(prefix + ext):
            return [f"{prefix}{ext} missing"]
    with open(stats_path) as f:
        s = json.load(f)
    problems = []
    if s.get("docs") != docs or s.get("bytes") != nbytes:
        problems.append(f"{stats_path}: {s.get('docs')} docs / {s.get('bytes')} bytes, planned {docs} / {nbytes}")
    if tokens is not None and s.get("tokens") != tokens:
        problems.append(f"{stats_path}: {s.get('tokens')} tokens, the pieces hold {tokens}")
    try:
        h = idx_header(prefix + ".idx")
    except (ValueError, struct.error) as e:
        return problems + [str(e)]
    if h["sequence_count"] != docs or h["document_count"] != docs + 1:
        problems.append(f"{prefix}.idx: {h['sequence_count']} sequences / {h['document_count'] - 1} documents, "
                        f"expected {docs}")
    size = os.path.getsize(prefix + ".bin")
    if s.get("tokens") is not None and size != s["tokens"] * h["itemsize"]:
        problems.append(f"{prefix}.bin: {size} bytes, expected {s['tokens']} tokens x {h['itemsize']}")
    return problems


def piece_stats(pieces_dir: str) -> Dict[str, int]:
    """Summed .json stats of the complete pieces (.idx present) under a directory, and their disk use."""
    out = {"pieces": 0, "docs": 0, "bytes": 0, "tokens": 0, "disk": 0, "incomplete": 0}
    if not os.path.isdir(pieces_dir):
        return out
    for root, _, names in os.walk(pieces_dir):
        for n in names:
            p = os.path.join(root, n)
            out["disk"] += os.path.getsize(p)
            if n.endswith(".idx"):
                stats = p[: -len(".idx")] + ".json"
                if not os.path.isfile(stats):
                    out["incomplete"] += 1
                    continue
                with open(stats) as f:
                    s = json.load(f)
                out["pieces"] += 1
                for k in ("docs", "bytes", "tokens"):
                    out[k] += s[k]
    return out


def free_bytes(path: str) -> int:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def run(cmd: List[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def tokenize_cmd(args: argparse.Namespace, glob: str) -> List[str]:
    return [args.python, os.path.join(REPO, "ladder/data/tokenize_dataset.py"), "--input-root", args.text_root,
            "--input-glob", glob, "--output-root", args.out, "--tokenizer", args.tokenizer,
            "--workers", str(args.workers)]


def order(plan: Dict[str, Any], only: Optional[List[int]]) -> List[str]:
    sids = [sid for sid in plan["sources"] if only is None or int(sid) in only]
    if only is not None and len(sids) != len(set(only)):
        raise SystemExit(f"--sources {sorted(only)}: unknown source ids (plan has {sorted(map(int, plan['sources']))})")
    return sorted(sids, key=lambda sid: (-plan["sources"][sid]["train_bytes"], int(sid)))


def need_bytes(s: Dict[str, Any], pieces_disk: int) -> int:
    """Disk a source still needs: its pieces and its merged prefix, at worst 4 bytes per estimated token
    (+5%), minus the pieces already written."""
    est = s["train_bytes"] / s["bytes_per_token"] * WORST_ITEMSIZE * 1.05
    return int(max(0.0, 2 * est - pieces_disk))


def process_source(args: argparse.Namespace, sid: str, s: Dict[str, Any]) -> Dict[str, Any]:
    name = s["dir"]
    prefix = os.path.join(args.out, "clusters", name)
    pieces_dir = os.path.join(args.out, "train", name)
    docs, nbytes = s["train_docs"], s["train_bytes"]
    t0 = time.monotonic()

    if os.path.isfile(prefix + ".json"):
        problems = check_prefix(prefix, docs, nbytes)
        if problems:
            raise SystemExit(f"source {sid}: the merged prefix exists but fails its checks ({problems[0]}); delete "
                             f"{prefix}.{{bin,idx,json}} and re-run")
        if os.path.isdir(pieces_dir) and not args.keep_pieces:
            shutil.rmtree(pieces_dir)  # an earlier run stopped between the check and the delete
        with open(prefix + ".json") as f:
            return {"sid": sid, "status": "done before", **json.load(f)}

    have = piece_stats(pieces_dir)
    need, free = need_bytes(s, have["disk"]), free_bytes(args.out)
    if not args.skip_disk_check and free - need < args.min_free_gb * 1e9:
        raise SystemExit(f"source {sid} ({name}) needs ~{need / 1e9:.0f} GB, {free / 1e9:.0f} GB free and "
                         f"--min-free-gb {args.min_free_gb} must stay free; stopping (finished sources are kept)")
    print(f"[pool_tokenize] source {sid} ({name}): {docs:,} docs, {nbytes / 1e9:.1f} GB text, needs ~{need / 1e9:.0f} GB "
          f"of {free / 1e9:.0f} GB free", flush=True)

    run(tokenize_cmd(args, f"train/{name}/*.parquet"))
    have = piece_stats(pieces_dir)
    if have["incomplete"] or have["docs"] != docs or have["bytes"] != nbytes:
        raise SystemExit(f"source {sid}: the pieces hold {have['docs']} docs / {have['bytes']} bytes "
                         f"({have['incomplete']} incomplete), planned {docs} / {nbytes}")
    run([args.python, os.path.join(REPO, "ladder/data/merge_indexed.py"), "--input-root", pieces_dir,
         "--output-prefix", prefix])
    problems = check_prefix(prefix, docs, nbytes, have["tokens"])
    if problems:
        raise SystemExit(f"source {sid}: merged prefix check failed: " + "; ".join(problems))
    if not args.keep_pieces:
        shutil.rmtree(pieces_dir)
    print(f"[pool_tokenize] source {sid} ({name}) ok: {have['tokens'] / 1e9:.3f}B tokens, {have['pieces']} pieces "
          f"merged{'' if args.keep_pieces else ' and deleted'}, {time.monotonic() - t0:.0f}s", flush=True)
    return {"sid": sid, "status": "tokenized", "docs": docs, "bytes": nbytes, "tokens": have["tokens"]}


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-root", required=True, help="the pool text dataset (holds plan.json, train/, val/)")
    p.add_argument("--out", required=True, help="output root (manifests, val/, clusters/)")
    p.add_argument("--tokenizer", required=True, help="the base model's HF tokenizer directory")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--sources", default="", help="comma-separated source ids to do (default: all)")
    p.add_argument("--keep-pieces", action="store_true", help="keep the pieces after a source is merged")
    p.add_argument("--min-free-gb", type=float, default=100.0,
                   help="free space that must remain after a source (default 100; the filesystem is shared)")
    p.add_argument("--skip-disk-check", action="store_true")
    p.add_argument("--no-require-done", action="store_true", help="tokenize a text root without _DONE (tests)")
    p.add_argument("--python", default=sys.executable, help="interpreter for the ladder/data scripts")
    p.add_argument("--dry-run", action="store_true", help="print the order and the disk estimate, run nothing")
    args = p.parse_args(argv)

    plan = load_plan(args.text_root, require_done=not args.no_require_done)
    only = [int(x) for x in args.sources.split(",") if x.strip()] if args.sources else None
    sids = order(plan, only)
    total = sum(plan["sources"][sid]["train_bytes"] / plan["sources"][sid]["bytes_per_token"] for sid in sids)
    print(f"[pool_tokenize] {len(sids)} sources, ~{total / 1e9:.1f}B tokens (reference tokenizer), ~{total * WORST_ITEMSIZE / 1e12:.2f} TB "
          f"at 4 bytes/token; {free_bytes(args.out) / 1e12:.2f} TB free at {args.out}", flush=True)
    if args.dry_run:
        for sid in sids:
            s = plan["sources"][sid]
            print(f"  {int(sid):3d} {s['dir']}  {s['train_bytes'] / s['bytes_per_token'] / 1e9:7.2f}B tokens  "
                  f"peak +{need_bytes(s, 0) / 1e9:.0f} GB while merging")
        return

    run(tokenize_cmd(args, "val/**/*.parquet"))
    results = [process_source(args, sid, plan["sources"][sid]) for sid in sids]
    tokens = sum(r["tokens"] for r in results)
    print(f"[pool_tokenize] all {len(results)} sources ok: {tokens / 1e9:.3f}B tokens in {args.out}/clusters; "
          f"next: data_mixing/report_tokenized.py --text-root {args.text_root} --tok-root {args.out}", flush=True)


if __name__ == "__main__":
    main()
