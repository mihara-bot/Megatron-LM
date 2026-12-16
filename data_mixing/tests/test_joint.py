"""CPU replay, controls and reporting for the R2 joint mixture."""

import csv
import json

import numpy as np
import pytest
import torch

from data_mixing import joint_plan, r2_anneal
from data_mixing.pilot_dataset import PilotDataset

TARGETS = ("c11-code", "c01-qa", "c05-business")


@pytest.fixture
def joint(tmp_path):
    spec = dict(
        start=3,
        steps=4,
        length=4,
        gbs=8,
        train_iters=14,
        seed=1234,
        cache_hash="test",
        target="joint",
        factor=2,
        window=2,
    )
    duration = tmp_path / "duration"
    duration.mkdir()
    natural = np.arange(24, 56)
    np.save(duration / "A.npy", natural)
    base = dict(spec, id="parent", start=1, steps=2, tail=4, suffix="natural")
    (duration / "plan.json").write_text(json.dumps(base))
    sources = {}
    for i, target in enumerate(TARGETS):
        path = tmp_path / target
        path.mkdir()
        sources[target] = path
        meta = dict(
            spec,
            version=2,
            kind="anneal",
            id=target,
            target=target,
            tail=0,
            root=str(tmp_path),
            duration_plan=str(duration),
            duration_plan_id="parent",
            extra_target_blocks=4,
            repeat_tokens=16,
            validation_sets="duration" if i == 0 else "plan",
        )
        (path / "plan.json").write_text(json.dumps(meta))
        np.save(path / "A.npy", natural)
        # Code would overwrite QA. QA and business both request the same background slot.
        order = natural.copy()
        order[(1 if i == 0 else 3) :: 8] = -1 - np.arange(4)
        np.save(path / "C.npy", order)
        np.save(path / "pointers.npy", np.r_[0, np.cumsum(np.arange(32) % 8 == i)])
        np.save(path / "spans.npy", np.array([[0, 4]] * 4))
        np.save(path / "extra_rep.npy", np.arange(17, dtype=np.int32) % 16 + 100 * i)
        (path / "exposure.tsv").write_text("A_tokens\tC-rep_tokens\n" + "4\t8\n" * 4)
    return tmp_path / "joint", duration, tmp_path, spec, sources


class Base:
    index_split = "train"
    unique_description_hash = "test"

    def __getitem__(self, index):
        return dict(tokens=torch.full((4,), index), loss_mask=torch.ones(4))


def test_joint_replay_and_reuse(joint):
    out, _, _, spec, sources = joint
    preview = joint_plan.prepare(*joint, check_only=True)
    assert not out.exists()
    plan = joint_plan.prepare(*joint)
    assert preview == {k: v for k, v in plan.items() if k != "id"}
    assert plan == joint_plan.prepare(*joint)
    assert plan["treatment_target_tokens"] == {"A": 48, "C": 96}
    assert sum(d["relocated"] for d in plan["domains"].values()) == 8
    natural, weighted, original, half = [PilotDataset(Base(), out, arm) for arm in joint_plan.ARMS]
    assert len(natural) == 56
    assert np.array_equal(original.order < 0, half.order < 0)
    assert np.array_equal(original.order.reshape(4, 8)[:, :3], natural.order.reshape(4, 8)[:, :3])
    mass = 0
    for index in range(24, 56):
        weights = weighted[index]["pilot_weights"]
        assert torch.allclose(weights, torch.full((4,), 2.0 if index % 8 < 3 else 0.4))
        mass += weights.sum().item()
    assert mass == pytest.approx(32 * spec["length"])

    # Each domain keeps the same replay step, negative IDs and lookahead as in isolation.
    for i, directory in enumerate(sources.values()):
        stream = np.load(directory / "extra_rep.npy")
        for dataset, shift in ((original, 0), (half, 2)):
            blocks = -dataset.order - 1
            slots = np.flatnonzero((blocks >= 4 * i) & (blocks < 4 * i + 4))
            assert (slots // 8).tolist() == [0, 1, 2, 3]
            for step, slot in enumerate(slots):
                offset = 4 * ((step + shift) % 4)
                sample = dataset[24 + slot]
                assert sample["tokens"].tolist() == stream[offset : offset + 4].tolist()
                assert sample["labels"].tolist() == stream[offset + 1 : offset + 5].tolist()
    np.save(out / "C_half.npy", original.order)
    with pytest.raises(ValueError, match="inputs changed"):
        joint_plan.prepare(*joint)


def test_joint_rejects_incompatible_order(joint):
    source = joint[-1]["c01-qa"]
    np.save(source / "A.npy", np.arange(24, 56)[::-1])
    with pytest.raises(ValueError, match="incompatible single-domain"):
        joint_plan.prepare(*joint)
    assert not joint[0].exists()


def test_joint_protects_labels_and_step_capacity():
    rows = np.array([0])
    first = (rows, np.array([[0, 2]]))
    second = (rows, np.array([[2, 4]]))
    pointers, spans = joint_plan.merge_spans([second, first], 2)
    assert pointers.tolist() == [0, 2, 2] and spans.tolist() == [[0, 2], [2, 4]]
    with pytest.raises(ValueError, match="overlapping"):
        joint_plan.merge_spans([first, first], 2)
    with pytest.raises(ValueError, match="insufficient background"):
        joint_plan.allocate_slots(
            {"a": rows, "b": rows}, np.array([False, True, False, False]), 2, 1234
        )


def test_joint_graph(tmp_path, monkeypatch):
    submitted = []

    def capture(cmd, *, env, text):
        submitted.append((cmd, env))
        return str(len(submitted))

    monkeypatch.setattr(r2_anneal.subprocess, "check_output", capture)
    r2_anneal.launch(tmp_path / "joint", tmp_path, tmp_path / "fork", {}, {}, "joint")
    assert len(submitted) == 6
    assert [e["PILOT_ARM"] for _, e in submitted[:4]] == ["A", "B", "C-rep", "C-rep-half"]
    for cmd, env in submitted[:4]:
        assert "--nodes=2" in cmd and "--gpus-per-node=4" in cmd
        assert not any(s.startswith("--dependency") for s in cmd)
        assert env["PILOT_START"] == "22000" and env["PILOT_END"] == "27500"
    for cmd, _ in submitted[4:]:
        assert "--dependency=afterok:1:2:3:4" in cmd
    assert "--report" in submitted[4][0][-1]
    assert "--gpus-per-node=1" in submitted[5][0]
    assert submitted[5][0][-1].endswith("joint A2 B C-rep C-rep-half")


def test_joint_targets_and_report(joint):
    out, duration, root, _, _ = joint
    frozen = joint_plan.prepare(*joint, check_only=True)
    base = root / "base"
    base.mkdir()
    common = ["all", *(f"all_g{i}" for i in range(8))]
    groups = root / "val_groups"
    groups.mkdir()
    valid = "".join(f"{k} {groups}/{k}\n" for k in common)
    (groups / "valid_sets.tsv").write_text(valid)
    (base / "valid_sets.tsv").write_text(valid)
    paths = [groups / k for k in common]
    paths += [root / f"val/cluster_{i:02}/val" for i in range(1, 21)]
    paths += [
        p / key
        for p in (duration, root / "c01-qa", root / "c05-business")
        for key in ("target", "target_large")
    ]
    for path in paths:
        path.parent.mkdir(exist_ok=True, parents=True)
        for suffix in (".bin", ".idx"):
            path.with_suffix(suffix).touch()
    valid = r2_anneal.valid_sets(frozen, out, root, base)
    sets = dict(line.split() for line in valid.splitlines())
    assert len(sets) == 32
    assert sets["target_large_c11"] == str(duration / "target_large")
    assert sets["target_c01"] == str(root / "c01-qa/target")
    assert "cluster_05" not in sets and "cluster_06" in sets
    prefix = root / "results"
    prefix.mkdir()
    (prefix / "valid_sets.tsv").write_text(valid)
    arms = r2_anneal.EXPERIMENTS["joint"]["runs"]
    refs = {
        d: {a: dict(target_large=-0.02, all=0.001) for a in arms if a != "A2"}
        for d in frozen["domains"]
    }
    (prefix / "cohort.json").write_text(
        json.dumps(dict(duration_prefix=str(base), single_effects=refs))
    )

    def log(run, names, shift):
        run.mkdir()
        (run / "pilot.log").write_text(
            "".join(
                f"validation-{k} loss at iteration 27500 | lm loss value: {2 + shift}\n"
                for k in names
            )
        )

    log(root / "base_A", common, 0)
    for i, arm in enumerate(arms):
        log(root / ("results_" + arm), sets, -0.01 * i)
    r2_anneal.report(prefix, "joint")
    with (prefix / "anneal.tsv").open() as f:
        rows = {
            r["validation_set"]: r
            for r in csv.DictReader(f, delimiter="\t")
            if r["arm"] == "C-rep-half"
        }
    for key in ("other17_mean", "target_large_mean", "group_mean"):
        assert rows[key]["minus_A2"] == "-0.030000"
        assert rows[key]["minus_B"] == "-0.020000"
        assert rows[key]["minus_C-rep"] == "-0.010000"
    with (prefix / "joint.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 12
    assert rows[-2]["joint_minus_reference"] == "-0.010000"
    assert rows[-1]["validation_set"] == "all" and rows[-1]["joint_minus_reference"] == "-0.033000"
