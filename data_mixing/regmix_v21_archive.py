"""Publish completed v2.1 artifacts with read-back verification before releasing local space."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import storage

CHUNK = 8 << 20


def personal_root():
    env = os.environ
    return storage.join(
        "s3://" + env["POLARIS_S3_BUCKET"],
        env["POLARIS_S3_USER_PREFIX"].strip("/"),
        "experiments",
        "regmix_v21",
    )


def checksum(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


def upload(path, dest):
    with path.open("rb") as f:
        expected = checksum(f)
        size = f.tell()
        if storage.size(dest) != size or not matches(dest, expected):
            f.seek(0)
            with storage.open_out(dest) as out:
                shutil.copyfileobj(f, out, CHUNK)
            if storage.size(dest) != size or not matches(dest, expected):
                raise IOError(f"failed read-back verification: {dest}")
    return {"bytes": size, "sha256": expected}


def matches(path, expected):
    with storage.open_in(path) as f:
        return checksum(f) == expected


def publish(files, prefix):
    # Use a new generation if an earlier export was interrupted and its logs changed.
    stats = {key: [p.stat().st_size, p.stat().st_mtime_ns] for key, p in files.items()}
    generation = hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()[:16]
    dest = storage.join(prefix, generation)
    manifest = {key: upload(path, storage.join(dest, key)) for key, path in sorted(files.items())}
    for key, path in files.items():
        if [path.stat().st_size, path.stat().st_mtime_ns] != stats[key]:
            raise IOError(f"artifact changed during upload: {path}")
    receipt = dict(prefix=dest, files=manifest)
    marker = storage.join(dest, "_VERIFIED.json")
    content = json.dumps(receipt, sort_keys=True).encode()
    storage.write_bytes(marker, content)
    if storage.read_bytes(marker) != content:
        raise IOError(f"could not verify {marker}")
    return receipt


def archive(run, plan, log, root):
    identity = (run / "v21_id").read_text().strip()
    info = json.loads((plan / "plan.json").read_text())
    if (
        not identity
        or identity != info["identity"]
        or run.name != "mix_" + info["run"]["name"]
        or not run.name.startswith("mix_v21_")
    ):
        raise ValueError("run and plan differ")
    files = {
        "plan.json": plan / "plan.json",
        "documents.npy": plan / "documents.npy",
        "train.log": log,
    }
    for directory in ("hf", "tb"):
        tree = run / directory
        if tree.is_symlink():
            raise ValueError(f"unexpected link: {tree}")
        for p in tree.rglob("*"):
            if p.is_symlink():
                raise ValueError(f"unexpected link: {p}")
            if p.is_file():
                files[p.relative_to(run).as_posix()] = p
    if not any(k.startswith("hf/") and k.endswith(".safetensors") for k in files):
        raise ValueError("missing model export")
    for p in [run / "bench.json", run / "v21_id", *run.glob("cmd_*.sh")]:
        if p.is_file():
            files[p.name] = p
    receipt = publish(files, storage.join(root, run.name, identity))
    storage.write_bytes(str(run / "oss.json"), json.dumps(receipt, indent=1).encode())
    print(f"verified {len(files)} files at {receipt['prefix']}", flush=True)


def release(run):
    # Never discard a live checkpoint or any inputs. Only run-local exports and derived caches.
    if not (run / "DONE").is_file() or not run.name.startswith("mix_v21_"):
        raise ValueError("not a completed v2.1 run")
    receipt = json.loads((run / "oss.json").read_text())
    if json.loads(storage.read_bytes(storage.join(receipt["prefix"], "_VERIFIED.json"))) != receipt:
        raise ValueError("missing verified archive")
    for name in ("hf", "tb"):
        tree = run / name
        if tree.is_symlink():
            raise ValueError(f"unexpected link: {tree}")
        for path in tree.rglob("*"):
            if path.is_file():
                with path.open("rb") as f:
                    if checksum(f) != receipt["files"][path.relative_to(run).as_posix()]["sha256"]:
                        raise IOError(f"changed after archiving: {path}")
    for name in ("hf", "tb", "data_cache"):
        if (run / name).is_dir():
            shutil.rmtree(run / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["publish", "release", "probe"])
    p.add_argument("--run", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--log", type=Path)
    args = p.parse_args()
    if args.action == "probe":
        print(
            publish(
                {"regmix_v21.json": Path(__file__).parent / "configs/regmix_v21.json"},
                storage.join(personal_root(), "preflight"),
            )["prefix"]
        )
    elif args.action == "publish":
        archive(args.run, args.plan, args.log, personal_root())
    else:
        release(args.run)
