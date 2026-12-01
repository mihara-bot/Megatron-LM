"""Check a Hugging Face dataset download against the repository listing: size and hash of every file.

    python data_mixing/check_download.py --local-dir /fast/users/zhuangxinlin/data/ClimbMix \
        --repo gvlassis/ClimbMix --revision 15905979e830dc1a9dc91ce2587a9c2b8fa62424 \
        [--endpoint https://hf-mirror.com] [--workers 24] [--no-hash]

hfd.sh (aria2c) does not verify what it downloads. This lists the repository at the revision (HF tree API,
paged), keeps the listing in LOCAL/.hfd/listing_<revision>.json (later runs need no network), and checks,
under the top-level directories matching --dir-regex:
  - every listed file exists locally with its size and hash (LFS files: sha256 of the content; other files:
    the git blob sha1);
  - nothing else is there, in particular no *.aria2 control files (an interrupted download).
Writes LOCAL/.hfd/check_ok.json on success; exit status 1 on any problem. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple


def _get(url: str, retries: int = 4) -> Tuple[Any, str]:
    """JSON body and the Link header of a GET, with retries."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read()), r.headers.get("Link") or ""
        except Exception as e:  # network hiccups on the mirror
            if attempt == retries - 1:
                raise RuntimeError(f"GET {url} failed: {e!r}") from e
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def _next_link(link: str) -> Optional[str]:
    for part in link.split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def list_tree(endpoint: str, repo: str, revision: str, path: str = "") -> List[Dict[str, Any]]:
    quoted = urllib.parse.quote(path, safe="/=")
    url = f"{endpoint.rstrip('/')}/api/datasets/{repo}/tree/{revision}" + (f"/{quoted}" if path else "")
    out: List[Dict[str, Any]] = []
    while url:
        page, link = _get(url)
        out.extend(page)
        url = _next_link(link)
    return out


def remote_listing(endpoint: str, repo: str, revision: str, dir_regex: str) -> Dict[str, Dict[str, Any]]:
    """{path: {size, sha256 | git_sha1}} of the files in the top-level directories matching dir_regex."""
    files: Dict[str, Dict[str, Any]] = {}
    dirs = [e["path"] for e in list_tree(endpoint, repo, revision) if e["type"] == "directory"
            and re.match(dir_regex, e["path"])]
    if not dirs:
        raise SystemExit(f"no directories matching {dir_regex!r} in {repo}@{revision}")
    for d in sorted(dirs):
        for e in list_tree(endpoint, repo, revision, d):
            if e["type"] != "file":
                continue  # one level deep (ClimbMix: cluster_id=<k>/*.parquet)
            lfs = e.get("lfs")
            files[e["path"]] = ({"size": int(e["size"]), "sha256": lfs["oid"]} if lfs
                                else {"size": int(e["size"]), "git_sha1": e["oid"]})
    return files


def file_hash(path: str, kind: str, chunk: int = 8 << 20) -> str:
    """sha256 of the content, or the git blob sha1 (sha1 of 'blob <size>\\0' + content)."""
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check(local_dir: str, listing: Dict[str, Dict[str, Any]], dir_regex: str, workers: int,
          hash_files: bool = True) -> List[str]:
    problems = []
    tops = sorted({p.split("/")[0] for p in listing})
    local = set()
    for top in os.listdir(local_dir):
        if re.match(dir_regex, top) and os.path.isdir(os.path.join(local_dir, top)):
            for root, _, names in os.walk(os.path.join(local_dir, top)):
                for n in names:
                    local.add(os.path.relpath(os.path.join(root, n), local_dir).replace(os.sep, "/"))
    for top in tops:
        if not os.path.isdir(os.path.join(local_dir, top)):
            problems.append(f"missing directory: {top}")
    for p in sorted(local - set(listing)):
        why = "interrupted download (aria2c control file)" if p.endswith(".aria2") else "not in the repository listing"
        problems.append(f"{why}: {p}")
    todo = []
    for p, e in sorted(listing.items()):
        full = os.path.join(local_dir, p)
        if not os.path.isfile(full):
            problems.append(f"missing: {p}")
        elif os.path.getsize(full) != e["size"]:
            problems.append(f"size {os.path.getsize(full)} != {e['size']}: {p}")
        elif hash_files:
            todo.append(p)
    if todo:
        total = sum(listing[p]["size"] for p in todo)
        t0 = last = time.monotonic()
        done = 0
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = {}
            for p in todo:
                kind = "sha256" if "sha256" in listing[p] else "git_sha1"
                futures[ex.submit(file_hash, os.path.join(local_dir, p), kind)] = (p, kind)
            for fut in as_completed(futures):
                p, kind = futures[fut]
                if fut.result() != listing[p][kind]:
                    problems.append(f"{kind} mismatch: {p}")
                done += listing[p]["size"]
                if time.monotonic() - last > 30:
                    last = time.monotonic()
                    print(f"[check_download] hashed {done / 1e9:.0f} / {total / 1e9:.0f} GB, "
                          f"{done / max(last - t0, 1e-9) / 1e6:.0f} MB/s", flush=True)
    return problems


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--local-dir", required=True)
    p.add_argument("--repo", required=True, help="dataset repo id, e.g. gvlassis/ClimbMix")
    p.add_argument("--revision", required=True, help="a commit sha (a branch name works but is not reproducible)")
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    p.add_argument("--dir-regex", default=r"^cluster_id=\d+$", help="top-level directories to check")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-hash", action="store_true", help="check names and sizes only")
    args = p.parse_args(argv)

    meta = os.path.join(args.local_dir, ".hfd")
    cache = os.path.join(meta, f"listing_{args.revision}.json")
    if os.path.isfile(cache):
        with open(cache) as f:
            listing = json.load(f)
        print(f"[check_download] listing from {cache}", flush=True)
    else:
        listing = remote_listing(args.endpoint, args.repo, args.revision, args.dir_regex)
        os.makedirs(meta, exist_ok=True)
        with open(cache + ".tmp", "w") as f:
            json.dump(listing, f, indent=0, sort_keys=True)
        os.replace(cache + ".tmp", cache)
        print(f"[check_download] listed {len(listing)} files from {args.endpoint} ({args.repo}@{args.revision}), "
              f"saved to {cache}", flush=True)
    total = sum(e["size"] for e in listing.values())
    t0 = time.monotonic()
    problems = check(args.local_dir, listing, args.dir_regex, args.workers, not args.no_hash)
    print(f"[check_download] {len(listing)} files, {total / 1e9:.1f} GB, {'sizes only' if args.no_hash else 'hashed'} "
          f"in {time.monotonic() - t0:.0f}s: {len(problems)} problems", flush=True)
    for x in problems[:30]:
        print(f"[check_download] {x}")
    if problems:
        sys.exit(1)
    if not args.no_hash:
        with open(os.path.join(meta, "check_ok.json"), "w") as f:
            json.dump({"repo": args.repo, "revision": args.revision, "files": len(listing), "bytes": total,
                       "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=1)
    print("[check_download] ok")


if __name__ == "__main__":
    main()
