"""CPU tests for the Polaris-side tools: verify_files.py, report_tokenized.py, pool_tokenize.py helpers and
check_download.py (stdlib only).

    python -m pytest data_mixing/tests/test_polaris_tools.py -p no:cacheprovider -o addopts=""
    python3 data_mixing/tests/test_polaris_tools.py          # without pytest
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import check_download  # noqa: E402
import pool_tokenize  # noqa: E402
import report_tokenized  # noqa: E402
import verify_files  # noqa: E402


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_text_dataset(root: Path) -> None:
    files = {"train/cluster_01/e0_a.parquet": b"aaa", "train/cluster_02/e0_b.parquet": b"bbbb",
             "val/all/val.parquet": b"v", "val/g1/val.parquet": b"g"}
    for rel, data in files.items():
        _write(root / rel, data)
    _write(root / "plan.json", b"{}")
    names = sorted(files) + ["plan.json"]
    (root / "files.sha256").write_text("".join(f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n"
                                               for n in names))
    (root / "_DONE").write_text(json.dumps({"files": len(names)}))


def test_verify_files():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_text_dataset(root)
        assert verify_files.verify(str(root), 2) == []
        _write(root / "train/cluster_01/e0_a.parquet", b"aaX")
        _write(root / "train/cluster_01/stray.parquet", b"s")
        os.remove(root / "val/g1/val.parquet")
        os.remove(root / "_DONE")
        problems = "\n".join(verify_files.verify(str(root), 2))
        for needle in ("sha256 mismatch: train/cluster_01/e0_a.parquet", "not listed: train/cluster_01/stray.parquet",
                       "missing: val/g1/val.parquet", "_DONE missing"):
            assert needle in problems, needle


def make_tokenized(text: Path, tok: Path, *, docs_off: int = 0, tokens_b: int = 300):
    plan = {
        "fingerprint": "f" * 16,
        "ops": [
            {"source": 1, "dst": "train/cluster_01/e0_a.parquet", "docs": 10, "bytes": 1000},
            {"source": 1, "dst": "train/cluster_01/e1_a.parquet", "docs": 10, "bytes": 1000},
            {"source": 2, "dst": "train/cluster_02/e0_b.parquet", "docs": 5, "bytes": 1200},
        ],
        "sources": {
            "1": {"dir": "cluster_01", "group": "g1", "weight": 0.6, "bytes_per_token": 4.0, "passes": 2},
            "2": {"dir": "cluster_02", "group": "g1", "weight": 0.4, "bytes_per_token": 4.0, "passes": 1},
        },
        "val": {"all": {"path": "val/all/val.parquet", "docs": 3, "bytes": 90},
                "groups": [{"slug": "g1", "path": "val/g1/val.parquet", "docs": 4, "bytes": 120}]},
        "requirements": {"r": 500},
    }
    text.mkdir(parents=True, exist_ok=True)
    (text / "plan.json").write_text(json.dumps(plan))
    entries = [
        # e0_a in two pieces (row-group chunks), the rest in one
        {"input": str(text / "train/cluster_01/e0_a.parquet"), "prefix": str(tok / "train/cluster_01/e0_a-rg00000-00001"),
         "docs": 6, "tokens": 150, "bytes": 600},
        {"input": str(text / "train/cluster_01/e0_a.parquet"), "prefix": str(tok / "train/cluster_01/e0_a-rg00002-00003"),
         "docs": 4, "tokens": 100, "bytes": 400},
        {"input": str(text / "train/cluster_01/e1_a.parquet"), "prefix": str(tok / "train/cluster_01/e1_a"),
         "docs": 10 + docs_off, "tokens": 250, "bytes": 1000},
        {"input": str(text / "train/cluster_02/e0_b.parquet"), "prefix": str(tok / "train/cluster_02/e0_b"),
         "docs": 5, "tokens": tokens_b, "bytes": 1200},
        {"input": str(text / "val/all/val.parquet"), "prefix": str(tok / "val/all/val"), "docs": 3, "tokens": 25, "bytes": 90},
        {"input": str(text / "val/g1/val.parquet"), "prefix": str(tok / "val/g1/val"), "docs": 4, "tokens": 30, "bytes": 120},
    ]
    tok.mkdir(parents=True, exist_ok=True)
    manifest = {"tokenizer": {"name_or_path": "tok", "vocab_size": 128256, "eos": ["</s>", 2]}, "files": entries}
    (tok / "manifest_0123abcd.json").write_text(json.dumps(manifest))
    train_tokens = 150 + 100 + 250 + tokens_b
    (tok / "train_merged.json").write_text(json.dumps({"docs": 25 + docs_off, "tokens": train_tokens}))
    for prefix in (tok / "val/all/val",):
        _write(Path(str(prefix) + ".bin"), b"BIN")
        _write(Path(str(prefix) + ".idx"), b"IDX")


def test_report_ok():
    with tempfile.TemporaryDirectory() as d:
        text, tok, ref = Path(d) / "text", Path(d) / "tok", Path(d) / "ref" / "val"
        make_tokenized(text, tok)
        _write(Path(str(ref) + ".bin"), b"BIN")
        _write(Path(str(ref) + ".idx"), b"IDX")
        rep = report_tokenized.report(str(text), str(tok), "llama3", str(ref))
        assert rep["ok"], rep["problems"]
        assert rep["train"]["tokens"] == 800 and rep["sources"]["1"]["tokens"] == 500
        assert abs(rep["sources"]["1"]["share"] - 0.625) < 1e-12
        assert rep["val"]["g1"]["tokens"] == 30 and rep["val_all_identical_to_reference"] is True
        assert rep["env"]["VALID_NAMES"] == "all g1"
        assert rep["env"]["VALID_DATA"] == f"{tok}/val/all/val {tok}/val/g1/val"
        assert rep["requirements"]["r"]["ok"]


def test_report_problems():
    with tempfile.TemporaryDirectory() as d:
        text, tok, ref = Path(d) / "text", Path(d) / "tok", Path(d) / "ref" / "val"
        make_tokenized(text, tok, docs_off=1, tokens_b=-560)
        _write(Path(str(ref) + ".bin"), b"BIN")
        _write(Path(str(ref) + ".idx"), b"XXX")
        rep = report_tokenized.report(str(text), str(tok), "llama3", str(ref))
        problems = "\n".join(rep["problems"])
        assert not rep["ok"]
        assert "train/cluster_01/e1_a.parquet: tokenized 11 docs" in problems
        assert "val/all differs" in problems
        assert "requirement r" in problems
        os.remove(tok / "train_merged.json")
        rep = report_tokenized.report(str(text), str(tok), "llama3")
        assert any("train_merged.json missing" in p for p in rep["problems"])


def write_prefix(prefix: Path, docs: int, tokens: int, nbytes: int, code: int = 4, bin_tokens: int = None,
                 idx_docs: int = None) -> None:
    """A fake merged prefix: .json stats, a version-1 .idx header (documents + 1 document indices) and a .bin."""
    idx_docs = docs if idx_docs is None else idx_docs
    header = b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + struct.pack("<B", code) + struct.pack("<Q", idx_docs) \
        + struct.pack("<Q", idx_docs + 1)
    _write(Path(str(prefix) + ".idx"), header + b"\0" * 16)
    _write(Path(str(prefix) + ".bin"), b"\0" * (pool_tokenize.ITEMSIZE[code] * (tokens if bin_tokens is None else bin_tokens)))
    _write(Path(str(prefix) + ".json"), json.dumps({"docs": docs, "tokens": tokens, "bytes": nbytes}).encode())


def test_pool_tokenize_checks():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "clusters" / "cluster_01"
        write_prefix(p, docs=10, tokens=300, nbytes=1000)
        assert pool_tokenize.idx_header(str(p) + ".idx") == {"dtype_code": 4, "itemsize": 4, "sequence_count": 10,
                                                             "document_count": 11}
        assert pool_tokenize.check_prefix(str(p), 10, 1000) == []
        assert pool_tokenize.check_prefix(str(p), 10, 1000, tokens=300) == []
        assert "planned 11" in pool_tokenize.check_prefix(str(p), 11, 1000)[0]
        assert "the pieces hold 301" in pool_tokenize.check_prefix(str(p), 10, 1000, tokens=301)[0]
        write_prefix(p, docs=10, tokens=300, nbytes=1000, bin_tokens=299)           # truncated .bin
        assert any(".bin" in x for x in pool_tokenize.check_prefix(str(p), 10, 1000))
        write_prefix(p, docs=10, tokens=300, nbytes=1000, idx_docs=9)               # .idx from another merge
        assert any(".idx" in x for x in pool_tokenize.check_prefix(str(p), 10, 1000))
        write_prefix(p, docs=10, tokens=300, nbytes=1000, code=8)                   # uint16: 2 bytes per token
        assert pool_tokenize.check_prefix(str(p), 10, 1000) == []
        os.remove(str(p) + ".bin")
        assert pool_tokenize.check_prefix(str(p), 10, 1000) == [f"{p}.bin missing"]

        # pieces: complete ones are summed, a piece without .json is incomplete
        pieces = Path(d) / "train" / "cluster_01"
        write_prefix(pieces / "e0_a", docs=6, tokens=100, nbytes=600)
        write_prefix(pieces / "e0_b-rg00000-00003", docs=4, tokens=80, nbytes=400)
        s = pool_tokenize.piece_stats(str(pieces))
        assert (s["pieces"], s["docs"], s["bytes"], s["tokens"], s["incomplete"]) == (2, 10, 1000, 180, 0)
        os.remove(pieces / "e0_a.json")
        assert pool_tokenize.piece_stats(str(pieces))["incomplete"] == 1
        assert pool_tokenize.piece_stats(str(Path(d) / "nothing"))["pieces"] == 0


def test_pool_tokenize_order_and_disk():
    plan = {"sources": {"1": {"train_bytes": 100, "bytes_per_token": 4.0}, "2": {"train_bytes": 900, "bytes_per_token": 4.0},
                        "3": {"train_bytes": 500, "bytes_per_token": 5.0}}}
    assert pool_tokenize.order(plan, None) == ["2", "3", "1"]  # largest first
    assert pool_tokenize.order(plan, [1, 3]) == ["3", "1"]
    try:
        pool_tokenize.order(plan, [4])
        raise AssertionError("unknown source accepted")
    except SystemExit:
        pass
    s = plan["sources"]["2"]
    assert pool_tokenize.need_bytes(s, 0) == int(2 * 225 * 4 * 1.05)
    assert pool_tokenize.need_bytes(s, 10 ** 9) == 0


def test_pool_tokenize_refuses_a_mix_plan():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "plan.json").write_text(json.dumps({"mode": "mix"}))
        try:
            pool_tokenize.load_plan(d)
            raise AssertionError("mix plan accepted")
        except SystemExit as e:
            assert "not a pool plan" in str(e)
        (Path(d) / "plan.json").write_text(json.dumps({"mode": "pool"}))
        try:
            pool_tokenize.load_plan(d)
            raise AssertionError("pool text without _DONE accepted")
        except SystemExit as e:
            assert "_DONE" in str(e)
        assert pool_tokenize.load_plan(d, require_done=False)["mode"] == "pool"


def make_pool_tokenized(text: Path, tok: Path, *, merged_off: int = 0):
    plan = {
        "fingerprint": "p" * 16, "mode": "pool",
        "ops": [
            {"source": 1, "dst": "train/cluster_01/e0_a.parquet", "docs": 10, "bytes": 1000},
            {"source": 2, "dst": "train/cluster_02/e0_b.parquet", "docs": 5, "bytes": 1200},
        ],
        "sources": {
            "1": {"dir": "cluster_01", "group": "g1", "weight": None, "reference_weight": 0.25, "bytes_per_token": 4.0,
                  "passes": 1},
            "2": {"dir": "cluster_02", "group": "g1", "weight": None, "reference_weight": 0.75, "bytes_per_token": 4.0,
                  "passes": 1},
        },
        "val": {"all": {"path": "val/all/val.parquet", "docs": 3, "bytes": 90},
                "groups": [{"slug": "g1", "path": "val/g1/val.parquet", "docs": 4, "bytes": 120}]},
        "requirements": {},
    }
    text.mkdir(parents=True, exist_ok=True)
    (text / "plan.json").write_text(json.dumps(plan))
    entries = [
        {"input": str(text / "train/cluster_01/e0_a.parquet"), "prefix": str(tok / "train/cluster_01/e0_a"),
         "docs": 10, "tokens": 250, "bytes": 1000},
        {"input": str(text / "train/cluster_02/e0_b.parquet"), "prefix": str(tok / "train/cluster_02/e0_b"),
         "docs": 5, "tokens": 300, "bytes": 1200},
        {"input": str(text / "val/all/val.parquet"), "prefix": str(tok / "val/all/val"), "docs": 3, "tokens": 25, "bytes": 90},
        {"input": str(text / "val/g1/val.parquet"), "prefix": str(tok / "val/g1/val"), "docs": 4, "tokens": 30, "bytes": 120},
    ]
    tok.mkdir(parents=True, exist_ok=True)
    manifest = {"tokenizer": {"name_or_path": "tok", "vocab_size": 128256, "eos": ["</s>", 2]}, "files": entries}
    (tok / "manifest_0123abcd.json").write_text(json.dumps(manifest))
    write_prefix(tok / "clusters" / "cluster_01", docs=10, tokens=250 + merged_off, nbytes=1000)
    write_prefix(tok / "clusters" / "cluster_02", docs=5, tokens=300, nbytes=1200)


def test_report_pool():
    with tempfile.TemporaryDirectory() as d:
        text, tok = Path(d) / "text", Path(d) / "tok"
        make_pool_tokenized(text, tok)
        rep = report_tokenized.report(str(text), str(tok), "llama3")
        assert rep["ok"], rep["problems"]
        assert rep["mode"] == "pool" and rep["train"]["tokens"] == 550 and set(rep["train"]["merged"]) == {"1", "2"}
        assert rep["sources"]["2"]["prefix"] == f"{tok}/clusters/cluster_02"
        assert rep["env"]["TRAIN_DATA_M1"] == f"0.25 {tok}/clusters/cluster_01 0.75 {tok}/clusters/cluster_02"
        assert "TRAIN_DATA" not in rep["env"]
        report_tokenized.print_report(rep)
        # a merged prefix that disagrees with its pieces, then a missing one
        make_pool_tokenized(text, tok, merged_off=1)
        rep = report_tokenized.report(str(text), str(tok), "llama3")
        assert not rep["ok"] and any("clusters/cluster_01 has" in p for p in rep["problems"])
        os.remove(tok / "clusters" / "cluster_02.json")
        rep = report_tokenized.report(str(text), str(tok), "llama3")
        assert any("clusters/cluster_02.json missing" in p for p in rep["problems"])


def test_check_download():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        a, b, readme = b"parquet-a", b"parquet-b" * 3, b"# readme"
        _write(root / "cluster_id=1" / "train-0.parquet", a)
        _write(root / "cluster_id=2" / "train-0.parquet", b)
        _write(root / "README.md", readme)  # outside the checked directories
        listing = {"cluster_id=1/train-0.parquet": {"size": len(a), "sha256": hashlib.sha256(a).hexdigest()},
                   "cluster_id=2/train-0.parquet": {"size": len(b),
                                                    "git_sha1": hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()}}
        regex = r"^cluster_id=\d+$"
        assert check_download.check(str(root), listing, regex, 2) == []
        _write(root / "cluster_id=1" / "train-1.parquet.aria2", b"x")
        _write(root / "cluster_id=2" / "train-0.parquet", b"parquet-B" * 3)        # same size, other content
        listing["cluster_id=3/train-0.parquet"] = {"size": 1, "sha256": "0" * 64}
        problems = "\n".join(check_download.check(str(root), listing, regex, 2))
        for needle in ("interrupted download (aria2c control file): cluster_id=1/train-1.parquet.aria2",
                       "git_sha1 mismatch: cluster_id=2/train-0.parquet", "missing directory: cluster_id=3",
                       "missing: cluster_id=3/train-0.parquet"):
            assert needle in problems, needle
        assert "mismatch" not in "\n".join(check_download.check(str(root), listing, regex, 2, hash_files=False))
    assert check_download._next_link('<https://x/api?cursor=a>; rel="next"') == "https://x/api?cursor=a"
    assert check_download._next_link("") is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
