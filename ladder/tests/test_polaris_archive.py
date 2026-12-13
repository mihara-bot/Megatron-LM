"""Offline coverage for the Polaris CDE readers."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from ladder import polaris_archive as archive

RUN = Path("ckpts/runs/llama3_r1_muon_lr2.8e-3")
POOL = Path("megatron_data/llama3/climbmix_pool_r1_strat4b_s20261206/clusters")


@pytest.mark.parametrize("bad", ["index", "checksum", "missing", "extra", None])
def test_restore_is_verified_before_publication(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(archive, "HOME", tmp_path)
    monkeypatch.delenv("DRY_RUN", raising=False)
    metadata = dict(path=str(RUN / "ckpt/model"), bytes=3, mode=0o600, mtime_ns=1000000000,
                    sha256=hashlib.sha256(b"abc").hexdigest())
    payload = json.dumps(dict(roots=[str(RUN)], files=[metadata], directories=[])).encode()
    monkeypatch.setattr(archive, "INDEX_SHA256", hashlib.sha256(payload).hexdigest())
    calls = []

    def get(key, dest, *flags):
        calls.append(key)
        if key == "index.json":
            dest.write_bytes(b"{}" if bad == "index" else payload)
            return
        assert key == str(RUN) + "/" and flags == ("--recursive",)
        assert not (tmp_path / RUN).exists()
        (dest / "ckpt").mkdir()
        if bad != "missing":
            (dest / "ckpt/model").write_bytes(b"bad" if bad == "checksum" else b"abc")
        if bad == "extra":
            (dest / "extra").touch()

    monkeypatch.setattr(archive, "_get", get)
    model = tmp_path / RUN / "ckpt/model"
    if bad:
        with pytest.raises(ValueError):
            archive.ensure_local(model)
        assert not (tmp_path / RUN).exists()
        assert not list(model.parents[2].glob(".restore-*"))
    else:
        archive.ensure_local(model)
        assert model.read_bytes() == b"abc"
        model.write_bytes(b"newer")
        archive.ensure_local(tmp_path / RUN, model)
        assert model.read_bytes() == b"newer" and len(calls) == 2


def test_match_only_exact_archived_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "HOME", tmp_path)
    restored = []
    monkeypatch.setattr(archive, "_restore", lambda root, tmp: restored.append(root))
    monkeypatch.setenv("DRY_RUN", "1")
    archive.ensure_local(tmp_path / RUN)
    monkeypatch.delenv("DRY_RUN")
    archive.ensure_local(str(tmp_path / RUN) + "_hfn_d0.02", tmp_path / POOL.parent / "val",
                         tmp_path / "override" / RUN, tmp_path / RUN / "../another", "")
    assert not restored
    archive.ensure_local(tmp_path / RUN / "hf/*_iter*", tmp_path / POOL / "cluster_01")
    assert restored == [RUN, POOL]


@pytest.mark.parametrize("module,flag", [("data_mixing.pilot_plan", "--raw-root"),
                                         ("data_mixing.anneal_plan", "--raw-root"),
                                         ("ladder.data.tokenize_dataset", "--input-root")])
def test_m1_reader_args(module, flag):
    cmd = ["bash", "ladder/data/m1.sh", "echo", module, "--other"]
    env = dict(os.environ, AWS_ENDPOINT_URL_S3="test")
    env.pop("PILOT_RAW_ROOT", None)
    for raw in [f"s3://bucket1/{archive.ARCHIVE}/data/climbmix_v1/m1", "/local/raw"]:
        if raw.startswith("/"):
            env["PILOT_RAW_ROOT"] = raw
        assert subprocess.check_output(cmd, env=env, text=True).split() == [
            "-m", module, flag, raw, "--other"]


def test_m1_labels_with_legacy_and_s3_manifests(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import fs, parquet

    from data_mixing import storage
    from data_mixing.pilot_plan import document_labels

    monkeypatch.setattr(storage, "_s3", lambda: fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem()))
    rel = "train/part-1/test.parquet"
    path = tmp_path / "bucket/data" / rel
    path.parent.mkdir(parents=True)
    parquet.write_table(pa.table({"cluster_id": [1, 11, 2], "text": ["a", "b", "c"]}), path, row_group_size=1)
    for source in ["/fast/old", "s3://bucket/data"]:
        manifest = dict(input_root=source, files=[dict(input=source + "/" + rel, prefix="piece",
                                                      row_groups=[1, 2], docs=2)])
        labels, clusters = document_labels(manifest, "s3://bucket/data", "train", 11, None)
        assert labels.tolist() == [True, False] and clusters.tolist() == [11, 2]
