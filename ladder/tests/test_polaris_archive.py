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

    def get(key, dest, *flags, archive):
        assert archive == "users/zhuangxinlin/archive/20261213-CDE"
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
    model = tmp_path / archive.CACHE / RUN / "ckpt/model"
    if bad:
        with pytest.raises(ValueError):
            archive.ensure_local(model)
        assert not (tmp_path / RUN).exists()
        assert not model.parents[1].exists()
        assert not list(model.parents[2].glob(".restore-*"))
    else:
        archive.ensure_local(tmp_path / RUN / "ckpt/model")
        assert not (tmp_path / RUN).exists()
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
    for raw in ["s3://bucket1/public/datasets/climbmix_v1/m1", "/local/raw"]:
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


def test_archived_paths_are_redirected_without_io(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "HOME", tmp_path)
    for root in archive.ROOTS:
        path = tmp_path / root / "sample"
        expected = ("s3://bucket1/public/datasets/climbmix_v1/m1/sample" if root == archive.RAW
                    else str(tmp_path / archive.CACHE / root / "sample"))
        assert archive.map_path(path) == archive.map_path(expected) == expected
        assert archive.map_path(str(tmp_path / root) + "_other") == str(tmp_path / root) + "_other"
    assert not list(tmp_path.iterdir())


def test_phase_weights_follow_cached_prefix():
    from data_mixing.phase_dataset import phase_weights

    old = str(archive.HOME / POOL / "cluster_01")
    plan = {"version": 1, "phases": [{old: 1}, {old: 0.25}]}
    assert [w.tolist() for w in phase_weights(plan, [archive.map_path(old)])] == [[1], [0.25]]


def test_train_dry_run_uses_cache_for_run_and_legacy_blend():
    old_run = str(archive.HOME / RUN)
    old_pool = str(archive.HOME / POOL)
    env = dict(os.environ, DRY_RUN="1", OUT_ROOT=str(archive.HOME / "ckpts"), CONFIG="llama3_r1",
               RUN=RUN.name, OPT="muon", LR="2.8e-3", VALID_DATA="val", TOKENIZER="tok",
               TRAIN_DATA=f"0.2 {old_pool}/cluster_01 0.8 {old_pool}/cluster_02")
    command = subprocess.check_output(["bash", "ladder/train.sh"], env=env, text=True)
    for path in (old_run, old_pool + "/cluster_01", old_pool + "/cluster_02"):
        assert path not in command and archive.map_path(path) in command


def test_public_qwen_tokenizer_alias():
    old = archive.HOME / "tokenizers/qwen3"
    for suffix in ("", "/tokenizer.json"):
        assert archive.map_path(str(old) + suffix) == "/fast/public/tokenizers/qwen3" + suffix
    assert archive.map_path(str(old) + "-custom") == str(old) + "-custom"


def test_m1_public_paths_only_for_matching_corpus():
    public = "s3://bucket1/public/datasets/climbmix_v1/m1"
    old = f"s3://bucket1/{archive.ARCHIVE}/{archive.RAW}"
    for src in [old, str(archive.HOME / archive.RAW), public]:
        assert archive.map_path(src + "/train/a.parquet") == public + "/train/a.parquet"
        assert archive.map_path(src + "r") == src + "r"
    for prefix in ["train_merged", "val_all/val", "val_groups/valid_sets.tsv"]:
        assert archive.map_path(archive.LEGACY_M1 / prefix) == str(archive.PUBLIC_M1 / prefix)
        assert archive.map_path(archive.HOME / archive.QWEN_M1 / prefix) == str(
            archive.PUBLIC_DATASETS / archive.QWEN_M1 / prefix)
    for prefix in ["qwen3/climbmix_v1_m1r", "llama3/climbmix_v1_m1r", "llama3/climbmix_pool_3e9"]:
        root = archive.HOME / "megatron_data" / prefix
        assert archive.map_path(root) == str(root)


@pytest.mark.parametrize("family", ["llama3", "qwen3"])
def test_training_and_frozen_validation_list_use_public_m1(tmp_path, family):
    legacy = archive.HOME / "megatron_data" / family / "climbmix_v1_m1"
    public = Path("/fast/public/datasets/megatron_data") / family / "climbmix_v1_m1"
    sets = tmp_path / "valid_sets.tsv"
    sets.write_text(f"all {legacy}/val_all/val\ncustom /custom/val\n")
    env = dict(os.environ, DRY_RUN="1", OUT_ROOT=str(tmp_path), CONFIG=f"{family}_r1", LR="2.8e-3",
               TOKENIZER="tok", TRAIN_DATA=str(legacy / "train_merged"), VALID_SETS=str(sets))
    env.pop("VALID_DATA", None)
    env.pop("VALID_NAMES", None)
    cmd = subprocess.check_output(["bash", "ladder/train.sh"], env=env, text=True)
    assert str(legacy) not in cmd and "/custom/val" in cmd
    assert str(public / "train_merged") in cmd
    assert str(public / "val_all/val") in cmd


def test_frozen_m1_cache_allows_only_path_change():
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from data_mixing.pilot_dataset import matches_cache

    def dataset(root, seed):
        path = str(root / "train_merged")
        description = json.dumps(dict(dataset_path=path, random_seed=seed), indent=4)
        return SimpleNamespace(dataset_path=path, unique_description=description,
                               unique_description_hash=hashlib.md5(description.encode()).hexdigest())

    expected = dataset(archive.LEGACY_M1, 1234).unique_description_hash
    assert matches_cache(dataset(archive.PUBLIC_M1, 1234), expected)
    assert not matches_cache(dataset(archive.PUBLIC_M1, 2345), expected)
    assert not matches_cache(dataset(Path("/other"), 1234), expected)
