"""One kind of path for the pool tools: a local path, or s3://bucket/key on the Polaris object store.

s3:// paths go through pyarrow's S3FileSystem (nothing to install) with the settings of the personal
configuration: `source ~/.config/polaris/s3.env` first (docs/polaris/POLARIS_DATA_QUICK_REFERENCE.md).
An s3:// object that a killed process was writing may be left truncated, so callers never take the
existence of a data file as "complete": they check its size, or a small .json written last.
pyarrow writes 10 MB parts and S3 allows 10,000 of them: keep objects below MAX_OBJECT_BYTES.
"""

from __future__ import annotations

import functools
import os
import shutil
from contextlib import contextmanager
from typing import Dict, Optional
from urllib.parse import urlparse

MAX_OBJECT_BYTES = 100 * 10**9


def is_s3(path: str) -> bool:
    return str(path).startswith("s3://")


def join(root: str, *parts: str) -> str:
    return "/".join([root.rstrip("/"), *parts]) if is_s3(root) else os.path.join(root, *parts)


@functools.lru_cache(maxsize=None)
def _s3():
    import pyarrow as pa
    from pyarrow import fs

    env = os.environ
    missing = [k for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ENDPOINT_URL_S3") if not env.get(k)]
    if missing:
        raise SystemExit(f"s3:// paths need {missing[0]}: source ~/.config/polaris/s3.env first")
    url = urlparse(env["AWS_ENDPOINT_URL_S3"])
    pa.set_io_thread_count(max(64, pa.io_thread_count()))
    return fs.S3FileSystem(access_key=env["AWS_ACCESS_KEY_ID"], secret_key=env["AWS_SECRET_ACCESS_KEY"],
                           region=env.get("AWS_DEFAULT_REGION", "us-east-1"), endpoint_override=url.netloc,
                           scheme=url.scheme, retry_strategy=fs.AwsStandardS3RetryStrategy(max_attempts=10))


def size(path: str) -> Optional[int]:
    """Bytes of a file, None when it does not exist."""
    if not is_s3(path):
        return os.path.getsize(path) if os.path.isfile(path) else None
    info = _s3().get_file_info(path[5:])
    return info.size if info.is_file else None


def list_files(root: str) -> Dict[str, int]:
    """{path relative to root: bytes} of every file below root (empty when root does not exist)."""
    if is_s3(root):
        from pyarrow import fs

        base = root[5:].rstrip("/")
        infos = _s3().get_file_info(fs.FileSelector(base, recursive=True, allow_not_found=True))
        return {i.path[len(base) + 1:]: i.size for i in infos if i.is_file}
    return {os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/"): os.path.getsize(os.path.join(d, n))
            for d, _, names in os.walk(root) for n in names}


def parquet_file(path: str):
    """Keep the configured Polaris endpoint for both metadata and row-group reads."""
    import pyarrow.parquet as pq

    return pq.ParquetFile(path[5:], filesystem=_s3()) if is_s3(path) else pq.ParquetFile(path)


def open_in(path: str):
    """Random-access binary file: read(n), read_at(n, offset), size()."""
    import pyarrow as pa

    return _s3().open_input_file(path[5:]) if is_s3(path) else pa.OSFile(path, "rb")


@contextmanager
def open_out(path: str):
    """Binary file to write. Local files appear under their name only when complete (.tmp + rename)."""
    if is_s3(path):
        with _s3().open_output_stream(path[5:]) as f:
            yield f
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        yield f
    os.replace(path + ".tmp", path)


def read_bytes(path: str) -> bytes:
    with (open_in(path) if is_s3(path) else open(path, "rb")) as f:
        return f.read()


def write_bytes(path: str, data: bytes) -> None:
    with open_out(path) as f:
        f.write(data)


def free_bytes(path: str) -> Optional[int]:
    """Free space on a local path's filesystem; None for s3:// (the gateway reports no quota)."""
    if is_s3(path):
        return None
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free
