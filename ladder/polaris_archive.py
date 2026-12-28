"""Restore indexed Polaris trees. The CLI remaps the C/D/E inputs that need POSIX paths."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path("/fast/users/zhuangxinlin")
ARCHIVE = "users/zhuangxinlin/archive/20261213-CDE"
INDEX_SHA256 = "ad3f4a324b3f70e6a490747e98e187ddfa82d24d1b4044b13701b33a7d7b3056"
RUNS = {
    "llama3_r1_muon_lr2.8e-3",
    "llama3_r1_tpp20_muon_head_split_lr3.4e-3",
    "llama3_r1_tpp20_muon_lr3.4e-3",
    "llama3_r1_tpp50_muon_head_split_lr2.9e-3",
    "llama3_r1_tpp50_muon_lr2.9e-3",
    "qwen3_r2_muon_lr2e-3_sfn_d0.02_seed2345",
    "qwen3_r2_muon_lr2e-3_sfn_d0.02_seed3456",
    "qwen3_r2_muon_lr2e-3_sfn_d0_seed2345",
    "qwen3_r2_muon_lr2e-3_sfn_d0_seed3456",
    "qwen3_r2_muon_lr2e-3_sfn_rev_d0.02_seed2345",
    "qwen3_r2_muon_lr2e-3_sfn_rev_d0.02_seed3456",
}
CACHE = Path("archive_cache/20261213-CDE")
RAW = Path("data/climbmix_v1/m1")
PUBLIC_RAW = "s3://bucket1/public/datasets/climbmix_v1/m1"
LLAMA_M1 = Path("megatron_data/llama3/climbmix_v1_m1")
QWEN_M1 = Path("megatron_data/qwen3/climbmix_v1_m1")
PUBLIC_DATASETS = Path("/fast/public/datasets")
PUBLIC_M1 = PUBLIC_DATASETS / LLAMA_M1
QWEN_TOKENIZER = Path("tokenizers/qwen3")
PUBLIC_QWEN_TOKENIZER = Path("/fast/public") / QWEN_TOKENIZER
LEGACY_M1 = HOME / LLAMA_M1
ROOTS = {Path("ckpts/runs") / name for name in RUNS} | {
    Path("megatron_data/llama3/climbmix_pool_r1_strat4b_s20261206/clusters"),
    RAW,
}


def _get(key, dest, *flags, archive):
    subprocess.run(["polaris-data", "get", f"{archive}/{key}", str(dest), *flags],
                   check=True, stdout=subprocess.DEVNULL)


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _restore(root, tmp):
    restore_tree(root, tmp, HOME / CACHE / root, ARCHIVE, INDEX_SHA256)


def restore_tree(root, tmp, target, archive, index_sha256, *, subtree=None):
    """Verify a single indexed tree before publishing it in its archive-specific cache."""
    index = tmp / "index.json"
    _get("index.json", index, archive=archive)
    if _digest(index) != index_sha256:
        raise ValueError(f"Polaris archive index checksum mismatch: {archive}")
    doc = json.loads(index.read_bytes())
    if subtree is not None and (subtree.is_absolute() or ".." in subtree.parts):
        raise ValueError(f"Invalid archive subtree: {subtree}")
    prefix = (root if subtree is None else root / subtree).as_posix() + "/"
    rows = {r["path"][len(prefix):]: r for r in doc["files"] if r["path"].startswith(prefix)}
    size = sum(r["bytes"] for r in rows.values())
    if not rows or str(root) not in doc["roots"]:
        raise ValueError(f"Missing archive entry for {root}")
    if shutil.disk_usage(tmp).free < size:
        raise OSError(f"Insufficient free space for {root} ({size} bytes)")
    print(f"Restoring s3://bucket1/{archive}/{prefix} ({size / 2**30:.1f} GiB)", file=sys.stderr)
    staged = tmp / "data"
    staged.mkdir()
    _get(prefix, staged, "--recursive", archive=archive)
    if {str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()} != set(rows):
        raise ValueError(f"Incomplete or unexpected file set for {root}")
    for name, row in rows.items():
        path = staged / name
        if path.stat().st_size != row["bytes"] or _digest(path) != row["sha256"]:
            raise ValueError(f"Bad archive content for {row['path']}")
        path.chmod(row["mode"] & 0o777)
        os.utime(path, ns=(row["mtime_ns"], row["mtime_ns"]))
    for directory in doc["directories"]:
        if directory["path"].startswith(prefix):
            (staged / directory["path"][len(prefix):]).mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target):
        raise FileExistsError(target)
    staged.rename(target)


def map_path(path):
    """Translate legacy inputs without consulting the deleted source directories."""
    old_raw = f"s3://bucket1/{ARCHIVE}/{RAW}"
    if str(path) == old_raw or str(path).startswith(old_raw + "/"):
        return PUBLIC_RAW + str(path)[len(old_raw):]
    p = Path(path)
    if HOME not in p.parents or ".." in p.parts:
        return str(path)
    rel = p.relative_to(HOME)
    if RAW == rel or RAW in rel.parents:
        return PUBLIC_RAW + str(rel)[len(str(RAW)):]
    if any(root == rel or root in rel.parents for root in (LLAMA_M1, QWEN_M1)):
        return str(PUBLIC_DATASETS / rel)
    if rel == QWEN_TOKENIZER or QWEN_TOKENIZER in rel.parents:
        return str(PUBLIC_QWEN_TOKENIZER / rel.relative_to(QWEN_TOKENIZER))
    if ROOTS.intersection((rel, *rel.parents)):
        return str(HOME / CACHE / rel)
    return str(path)


def ensure_local(*paths):
    """Match whole path components, including dataset prefixes and HF globs below a run."""
    if os.environ.get("DRY_RUN") == "1":
        return
    for path in paths:
        if not path:
            continue
        p = Path(map_path(path))
        cache = HOME / CACHE
        if cache not in p.parents or ".." in p.parts:
            continue
        rel = p.relative_to(cache)
        for root in ROOTS.intersection((rel, *rel.parents)):
            dest = cache / root
            if dest.is_dir():
                continue
            if dest.parent.resolve() != dest.parent:
                raise ValueError(f"Unexpected archive destination: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            # All nodes share /fast. Publish a verified tree once, before any rank opens it.
            with (dest.parent / f".{dest.name}.restore.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if dest.is_dir():
                    continue
                if os.path.lexists(dest):
                    raise FileExistsError(dest)
                with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".restore-") as tmp:
                    _restore(root, Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", action="store_true", help="print paths without downloading")
    parser.add_argument("--prepare", action="store_true", help="stage inputs and print paths")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    if not args.map:
        ensure_local(*args.paths)
    if args.map or args.prepare:
        print(" ".join(map(map_path, args.paths)))
