"""v1_val_groups.py on synthetic Megatron prefixes: 5 clusters in 2 groups, val_all a shuffle of all of them.

Needs numpy and torch (megatron.core.datasets.indexed_dataset imports it); test_polaris.sbatch runs it.

    python -m pytest data_mixing/tests/test_v1_val_groups.py -p no:cacheprovider -o addopts=""
    python data_mixing/tests/test_v1_val_groups.py          # without pytest
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

try:
    import numpy as np
    import torch  # noqa: F401  (needed by megatron.core.datasets.indexed_dataset)
except ImportError:  # pragma: no cover
    np = None
    try:
        import pytest

        pytest.skip("numpy/torch not installed", allow_module_level=True)
    except ImportError:
        pass

if np is not None:
    import v1_val_groups as vg  # noqa: E402
    from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder  # noqa: E402

GROUPS = [{"slug": "alpha", "name": "Alpha", "clusters": [4, 1]},
          {"slug": "beta", "name": "Beta", "clusters": [2, 3, 5]}]
DOCS = {1: 7, 2: 5, 3: 9, 4: 3, 5: 6}


# ---- helpers ------------------------------------------------------------------------------------
def make_docs(seed=0):
    rng = np.random.default_rng(seed)
    docs = {c: [rng.integers(0, 128256, size=int(rng.integers(1, 40))) for _ in range(n)] for c, n in DOCS.items()}
    docs[3][0] = docs[1][2].copy()   # the same document in two clusters (and groups): counted, not merged
    return docs


def shuffled(docs, seed=1):
    flat = [d for c in sorted(docs) for d in docs[c]]
    return [flat[i] for i in np.random.default_rng(seed).permutation(len(flat))]


def write_prefix(prefix: Path, docs):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    b = IndexedDatasetBuilder(f"{prefix}.bin", dtype=np.int32)
    for d in docs:
        b.add_document(d, [len(d)])
    b.finalize(f"{prefix}.idx")
    tokens = int(sum(len(d) for d in docs))
    Path(f"{prefix}.json").write_text(json.dumps({"docs": len(docs), "tokens": tokens, "bytes": 4 * tokens}))


def read_docs(prefix):
    ds = IndexedDataset(str(prefix))
    b = ds.index.document_indices
    return [tuple(np.concatenate([ds[i] for i in range(b[d], b[d + 1])]).tolist()) for d in range(len(b) - 1)]


def setup(tmp: Path, docs, val_all):
    root = tmp / "v1"
    for c, ds in docs.items():
        write_prefix(root / "val" / f"cluster_{c:02d}" / "val", ds)
    write_prefix(root / "val_all" / "val", val_all)
    ref = {"val_all": {"docs": sum(DOCS.values())}, "clusters": {str(c): {"val_docs": n} for c, n in DOCS.items()}}
    (tmp / "ref.json").write_text(json.dumps(ref))
    (tmp / "groups.json").write_text(json.dumps({"groups": GROUPS}))
    return root


def run(tmp: Path, root: Path):
    return vg.main(["--v1-root", str(root), "--reference", str(tmp / "ref.json"),
                    "--groups", str(tmp / "groups.json")])


def refused(tmp: Path, root: Path) -> str:
    """stderr + exit message of a run that must stop before writing anything."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            run(tmp, root)
        except SystemExit as e:
            assert not (root / "val_groups").exists(), "a refused run wrote outputs"
            return err.getvalue() + str(e.code)
    raise AssertionError("expected the run to be refused")


def as_counter(docs):
    return Counter(tuple(d.tolist()) for d in docs)


# ---- tests --------------------------------------------------------------------------------------
def test_groups_split_val_all_exactly():
    docs = make_docs()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        root = setup(tmp, docs, shuffled(docs))
        with contextlib.redirect_stdout(io.StringIO()):
            res = run(tmp, root)
        out = root / "val_groups"
        assert res["out"] == str(out)
        total = Counter()
        for g in GROUPS:
            got = Counter(read_docs(out / g["slug"] / "val"))
            want = sum((as_counter(docs[c]) for c in g["clusters"]), Counter())
            assert got == want, g["slug"]
            total += got
            stats = json.loads((out / g["slug"] / "val.json").read_text())
            tokens = sum(len(x) for c in g["clusters"] for x in docs[c])
            assert stats["clusters"] == sorted(g["clusters"])
            assert (stats["docs"], stats["tokens"], stats["bytes"]) == (sum(DOCS[c] for c in g["clusters"]), tokens,
                                                                        4 * tokens)
        assert total == Counter(read_docs(root / "val_all" / "val"))
        lines = [line.split("\t") for line in (out / "valid_sets.tsv").read_text().splitlines()]
        assert lines == [["all", str(root / "val_all" / "val")],
                         ["all_alpha", str(out / "alpha" / "val")], ["all_beta", str(out / "beta" / "val")]]
        assert not list(out.rglob("*.tmp"))

        with contextlib.redirect_stdout(io.StringIO()):   # running again rewrites the same files
            again = run(tmp, root)
        assert [g["tokens"] for g in again["groups"]] == [g["tokens"] for g in res["groups"]]


def test_refuses_val_all_that_is_not_the_clusters():
    docs = make_docs()
    with tempfile.TemporaryDirectory() as d:   # one document short
        tmp = Path(d).resolve()
        msg = refused(tmp, setup(tmp, docs, shuffled(docs)[:-1]))
        assert "val_all: 29 documents, reference 30" in msg and "1 of the clusters are not in val_all" in msg
    with tempfile.TemporaryDirectory() as d:   # same count, one token changed
        tmp = Path(d).resolve()
        bad = shuffled(docs)
        bad[5] = bad[5].copy()
        bad[5][0] += 1
        msg = refused(tmp, setup(tmp, docs, bad))
        assert "1 of val_all are in no cluster, 1 of the clusters are not in val_all" in msg


def test_refuses_wrong_reference_counts_and_groups():
    docs = make_docs()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        root = setup(tmp, docs, shuffled(docs))
        ref = json.loads((tmp / "ref.json").read_text())
        ref["clusters"]["2"]["val_docs"] = 6
        (tmp / "ref.json").write_text(json.dumps(ref))
        assert "cluster 2: 5 documents" in refused(tmp, root)

        (tmp / "groups.json").write_text(json.dumps({"groups": GROUPS[:1]}))
        assert "must cover clusters [1, 2, 3, 4, 5] exactly once" in refused(tmp, root)


if __name__ == "__main__":
    if np is None:
        print("skip  test_v1_val_groups (numpy/torch not installed)")
    else:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"ok  {name}")
