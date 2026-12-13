"""Restore C/D/E inputs that require POSIX paths. Run from the Megatron checkout."""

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
ROOTS = {Path("ckpts/runs") / name for name in RUNS} | {
    Path("megatron_data/llama3/climbmix_pool_r1_strat4b_s20261206/clusters"),
    Path("data/climbmix_v1/m1"),
}


def _get(key, dest, *flags):
    subprocess.run(["polaris-data", "get", f"{ARCHIVE}/{key}", str(dest), *flags],
                   check=True, stdout=subprocess.DEVNULL)


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _restore(root, tmp):
    index = tmp / "index.json"
    _get("index.json", index)
    if _digest(index) != INDEX_SHA256:
        raise ValueError("Polaris CDE archive index checksum mismatch")
    doc = json.loads(index.read_bytes())
    prefix = root.as_posix() + "/"
    rows = {r["path"][len(prefix):]: r for r in doc["files"] if r["path"].startswith(prefix)}
    size = sum(r["bytes"] for r in rows.values())
    if not rows or str(root) not in doc["roots"]:
        raise ValueError(f"Missing archive entry for {root}")
    if shutil.disk_usage(tmp).free < size:
        raise OSError(f"Insufficient free space for {root} ({size} bytes)")
    print(f"Restoring s3://bucket1/{ARCHIVE}/{prefix} ({size / 2**30:.1f} GiB)", file=sys.stderr)
    staged = tmp / "data"
    staged.mkdir()
    _get(prefix, staged, "--recursive")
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
    target = HOME / root
    if os.path.lexists(target):
        raise FileExistsError(target)
    staged.rename(target)


def ensure_local(*paths):
    """Match whole path components, including dataset prefixes and HF globs below a run."""
    if os.environ.get("DRY_RUN") == "1":
        return
    for path in paths:
        if not path:
            continue
        p = Path(path)
        if HOME not in p.parents or ".." in p.parts:
            continue
        rel = p.relative_to(HOME)
        for root in ROOTS.intersection((rel, *rel.parents)):
            dest = HOME / root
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
    ensure_local(*sys.argv[1:])
