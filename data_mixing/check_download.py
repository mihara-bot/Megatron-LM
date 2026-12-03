"""Check a Hugging Face dataset download against the repository listing, on disk or on s3://; --download fills gaps.

    python data_mixing/check_download.py --dir /fast/users/zhuangxinlin/data/ClimbMix \
        --repo gvlassis/ClimbMix --revision 15905979e830dc1a9dc91ce2587a9c2b8fa62424 \
        [--endpoint https://hf-mirror.com] [--workers 24] [--no-hash] [--download]

hfd.sh (aria2c) does not verify what it downloads, and it cannot write to the object store. This lists the
repository at the revision (HF tree API, paged), keeps the listing in DIR/.hfd/listing_<revision>.json (later runs
need no network), and checks, under the top-level directories matching --dir-regex:
  - every listed file exists with its size and hash (LFS files: sha256 of the content; other files: git blob sha1);
  - nothing else is there, in particular no *.aria2 control files (an interrupted download).
--download first streams the missing or wrong-size files from the endpoint straight into DIR, without a temporary
copy, and checks each hash on the way (a bad transfer is retried). Re-running continues an interrupted download.
Writes DIR/.hfd/check_ok.json on success; exit status 1 on any problem. pyarrow is needed for s3:// only.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storage  # noqa: E402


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


def new_hash(e: Dict[str, Any]):
    """The hash the listing gives for a file: sha256 of the content, or the git blob sha1."""
    return hashlib.sha256() if "sha256" in e else hashlib.sha1(f"blob {e['size']}\0".encode())


def want(e: Dict[str, Any]) -> str:
    return e.get("sha256") or e["git_sha1"]


def file_hash(path: str, e: Dict[str, Any], chunk: int = 8 << 20) -> str:
    h = new_hash(e)
    with (storage.open_in(path) if storage.is_s3(path) else open(path, "rb")) as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def parallel(fn: Callable[[str], Any], paths: List[str], sizes: Dict[str, int], workers: int, what: str) -> Dict[str, Any]:
    """{path: fn(path)} with a progress line every 30 s (hashing and I/O release the GIL)."""
    total, t0 = sum(sizes[p] for p in paths), time.monotonic()
    out, done, last = {}, 0, t0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(fn, p): p for p in paths}
        for fut in as_completed(futures):
            p = futures[fut]
            out[p] = fut.result()
            done += sizes[p]
            if time.monotonic() - last > 30:
                last = time.monotonic()
                rate = done / (last - t0)
                print(f"[check_download] {what} {done / 1e9:.0f} / {total / 1e9:.0f} GB, {rate / 1e6:.0f} MB/s, "
                      f"ETA {(total - done) / max(rate, 1) / 60:.0f} min", flush=True)
    return out


def download(root: str, listing: Dict[str, Dict[str, Any]], url: Callable[[str], str], workers: int) -> None:
    """Stream the missing or wrong-size files into root, checking the hash of every transfer."""
    have = storage.list_files(root)
    todo = [p for p, e in sorted(listing.items()) if have.get(p) != e["size"]]
    print(f"[check_download] {len(todo)} of {len(listing)} files to download", flush=True)

    def one(p: str, retries: int = 6) -> None:
        for attempt in range(retries):
            h = new_hash(listing[p])
            try:
                with urllib.request.urlopen(url(p), timeout=120) as r, storage.open_out(storage.join(root, p)) as f:
                    while True:
                        b = r.read(8 << 20)
                        if not b:
                            break
                        h.update(b)
                        f.write(b)
                if h.hexdigest() == want(listing[p]):
                    return
                err = "hash mismatch"
            except Exception as e:  # network hiccups on the mirror
                err = repr(e)
            print(f"[check_download] {p}: {err[:200]} (attempt {attempt + 1})", flush=True)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"{p}: {retries} failed attempts; run the same command again")

    parallel(one, todo, {p: e["size"] for p, e in listing.items()}, workers, "downloaded")


def check(root: str, listing: Dict[str, Dict[str, Any]], dir_regex: str, workers: int, hash_files: bool = True) -> List[str]:
    local = {p: n for p, n in storage.list_files(root).items() if "/" in p and re.match(dir_regex, p.split("/")[0])}
    problems = []
    for p in sorted(set(local) - set(listing)):
        why = "interrupted download (aria2c control file)" if p.endswith(".aria2") else "not in the repository listing"
        problems.append(f"{why}: {p}")
    todo = []
    for p, e in sorted(listing.items()):
        if p not in local:
            problems.append(f"missing: {p}")
        elif local[p] != e["size"]:
            problems.append(f"size {local[p]} != {e['size']}: {p}")
        else:
            todo.append(p)
    if hash_files:
        got = parallel(lambda p: file_hash(storage.join(root, p), listing[p]), todo, local, workers, "hashed")
        problems += [f"hash mismatch: {p}" for p in todo if got[p] != want(listing[p])]
    return problems


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="local directory or s3://bucket/prefix")
    p.add_argument("--repo", required=True, help="dataset repo id, e.g. gvlassis/ClimbMix")
    p.add_argument("--revision", required=True, help="a commit sha (a branch name works but is not reproducible)")
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    p.add_argument("--dir-regex", default=r"^cluster_id=\d+$", help="top-level directories to check")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-hash", action="store_true", help="check names and sizes only")
    p.add_argument("--download", action="store_true", help="first download what is missing, straight into --dir")
    p.add_argument("--download-jobs", type=int, default=16)
    args = p.parse_args(argv)

    cache = storage.join(args.dir, ".hfd", f"listing_{args.revision}.json")
    if storage.size(cache) is not None:
        listing = json.loads(storage.read_bytes(cache))
        print(f"[check_download] listing from {cache}", flush=True)
    else:
        listing = remote_listing(args.endpoint, args.repo, args.revision, args.dir_regex)
        storage.write_bytes(cache, json.dumps(listing, indent=0, sort_keys=True).encode())
        print(f"[check_download] listed {len(listing)} files from {args.endpoint} ({args.repo}@{args.revision}), "
              f"saved to {cache}", flush=True)
    if args.download:
        base = f"{args.endpoint.rstrip('/')}/datasets/{args.repo}/resolve/{args.revision}/"
        download(args.dir, listing, lambda p: base + urllib.parse.quote(p, safe="/="), args.download_jobs)
    total = sum(e["size"] for e in listing.values())
    t0 = time.monotonic()
    problems = check(args.dir, listing, args.dir_regex, args.workers, not args.no_hash)
    print(f"[check_download] {len(listing)} files, {total / 1e9:.1f} GB, {'sizes only' if args.no_hash else 'hashed'} "
          f"in {time.monotonic() - t0:.0f}s: {len(problems)} problems", flush=True)
    for x in problems[:30]:
        print(f"[check_download] {x}")
    if problems:
        sys.exit(1)
    if not args.no_hash:
        ok = {"repo": args.repo, "revision": args.revision, "files": len(listing), "bytes": total,
              "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        storage.write_bytes(storage.join(args.dir, ".hfd", "check_ok.json"), json.dumps(ok, indent=1).encode())
    print("[check_download] ok")


if __name__ == "__main__":
    main()
