"""CPU end-to-end fixture for the merged stream, shifted labels and resumed R1 branches."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from data_mixing import pilot_submit
from data_mixing.pilot_dataset import FullValidationDataset, PilotDataset, pilot_forward
from data_mixing.pilot_plan import TARGETS, prepare, spread
from data_mixing.pool_tokenize import idx_parts


def write_prefix(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(str(path) + ".bin").write_bytes(np.concatenate(docs).astype(np.int32).tobytes())
    Path(str(path) + ".idx").write_bytes(b"".join(idx_parts(np.array([len(x) for x in docs]), "int32")))


@pytest.fixture
def pilot(tmp_path):
    root, raw, cache, out = [tmp_path / name for name in ("tok", "text", "cache", "plan")]
    cache.mkdir()
    out.mkdir()
    records = []
    rng = np.random.default_rng(44)
    docs = [np.full(rng.integers(3, 12), i + 1) for i in range(400)]
    is_target = np.arange(len(docs)) % 7 == 0
    def parquet(rel, texts, cids, tokens):
        path = raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"text": texts, "cluster_id": cids}), path, row_group_size=23)
        records.append(dict(input=str(Path("/source") / rel), prefix=str(root / rel), docs=len(tokens),
                            tokens=sum(map(len, tokens)), row_groups=None))
    # Mixed-cluster pieces in reverse manifest order, null rows skipped as in tokenization.
    for part, ix in enumerate(np.array_split(np.arange(len(docs)), 2)):
        texts = [("def f(x): return x" if is_target[i] else "prose") for i in ix]
        cids = [11 if (is_target[i] or i % 3 == 0) else 1 for i in ix]
        parquet(f"train/p{part}.parquet", [None] + texts, [11] + cids, [docs[i] for i in ix])
    write_prefix(root / "train_merged", docs)
    vdocs = [np.arange(10), np.arange(20, 30), np.arange(30, 40)]
    write_prefix(root / "val/cluster_11/val", vdocs)
    parquet("val/cluster_11/val.parquet", ["def f(x):", "body", "def g(y):"], [11] * 3, vdocs)
    manifest = root / "manifest_data.json"
    manifest.write_text(json.dumps(dict(input_root="/source", files=records[::-1], tokenizer={})))
    args = SimpleNamespace(root=root, raw_root=raw, cache=cache, manifest=manifest, target="c11-code",
                           seed=1234, start=4, steps=12, window=4, tail=3, gbs=4, length=8,
                           train_iters=60, factor=2.0, cache_hash=None)
    perm = rng.permutation(len(docs))
    ordered = [docs[i] for i in perm]
    stream = np.concatenate(ordered)
    ends = np.cumsum(list(map(len, ordered)))
    absolute = np.arange(0, len(stream), args.length)
    doc_ix = np.searchsorted(ends, absolute, side="right")
    offsets = absolute - np.insert(ends, 0, 0)[doc_ix]
    sample = np.column_stack((doc_ix, offsets)).astype("int32")
    shuffle = rng.permutation(len(sample) - 1)
    name = "testhash-GPTDataset-train-"
    for key, arr in zip(("document_index", "sample_index", "shuffle_index"), (perm, sample, shuffle)):
        np.save(cache / (name + key + ".npy"), arr)
    (cache / (name + "description.txt")).write_text(json.dumps(dict(
        dataset_path=str(root / "train_merged"), num_samples=args.gbs * args.train_iters,
        sequence_length=args.length, random_seed=args.seed)))
    prepare(args, out)
    class Base:
        unique_description_hash = "testhash"
        index_split = "train"

        def __getitem__(self, position):
            lo = int(shuffle[position]) * args.length
            text = torch.tensor(stream[lo:lo + args.length + 1])
            return dict(tokens=text[:-1], labels=text[1:], loss_mask=torch.ones(args.length),
                        position_ids=torch.arange(args.length))
    return args, out, Base(), is_target


def test_frozen_branches_and_label_counts(pilot):
    args, out, base, hit = pilot
    a, e, b, c = [PilotDataset(base, out, arm) for arm in "AEBC"]
    r = json.loads((out / "plan.json").read_text())
    assert np.array_equal(np.fromfile(out / "target.bin", np.int32), np.r_[0:10, 30:40])
    start = args.gbs * args.start
    stop = start + args.steps * args.gbs
    seen = set()
    for i in range(stop):
        seen.update(base[i]["tokens"].tolist())
        seen.update(base[i]["labels"].tolist())
    fresh = set(np.load(out / "extra_docs.npy") + 1)
    assert not (seen & fresh)
    assert len(fresh) == r["extra_fresh_docs"]
    audit = np.genfromtxt(out / "exposure.tsv", delimiter="\t", names=True, dtype=None, encoding="utf8")
    for arm, ds in zip("AEBC", (a, e, b, c)):
        actual = []
        for i in range(start, len(ds)):
            sample = ds[i]
            target = torch.tensor(hit[sample["labels"].numpy() - 1])
            actual.append(target.sum().item())
            if arm in "AB" and i < stop:
                assert torch.equal(sample["labels"], base[i]["labels"])
            if i >= stop:
                assert not target.any()
                assert torch.equal(sample["tokens"], a[i]["tokens"])
            if arm == "B":
                want = (torch.where(target, args.factor, r["background_weight"]) if i < stop else
                        torch.ones(args.length))
                torch.testing.assert_close(sample["pilot_weights"], want)
            if arm == "C" and c.order[i - start] < 0:
                assert target.all() and set(sample["labels"].tolist()) <= fresh
        np.testing.assert_array_equal(np.reshape(actual, (-1, args.gbs)).sum(1), audit[arm + "_tokens"])
    assert abs(audit["C_tokens"].sum() - args.factor * audit["A_tokens"].sum()) <= args.length / 2
    assert abs(sum(b[i]["pilot_weights"].double().sum().item() for i in range(start, stop))
               - (stop - start) * args.length) < 0.001
    w = args.gbs * args.window
    for lo in range(0, stop - start, w):
        np.testing.assert_array_equal(np.sort(e.order[lo:lo + w]), a.order[lo:lo + w])
    group = np.genfromtxt(out / "group_exposure.tsv", delimiter="\t", names=True, dtype=None, encoding="utf8")
    for it in audit["iteration"]:
        row = group[group["iteration"] == it]
        for arm in "AEC":
            assert row[arm + "_tokens"].sum() == args.gbs * args.length
    for name in set(group["group"]):
        group_rows = group[group["group"] == name][:args.steps]
        np.testing.assert_array_equal(group_rows["A_tokens"].reshape(-1, args.window).sum(1),
                                      group_rows["E_tokens"].reshape(-1, args.window).sum(1))
    with pytest.raises(IndexError):
        a[start - 1]
    # Absolute sampler cursor also works on a newly opened wrapper after preemption.
    reopened = PilotDataset(base, out, "E")
    assert torch.equal(reopened[start + 5]["tokens"], e[start + 5]["tokens"])


def test_spreading_and_capacity():
    counts = np.array([0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4])
    order = spread(counts, 4)
    assert list(counts[order].reshape(4, 4).sum(1)) == [8] * 4
    np.testing.assert_array_equal(order[counts[order] == 0], np.flatnonzero(counts == 0))
    np.testing.assert_array_equal(order[counts[order] > 0], np.flatnonzero(counts > 0))
    # A single movable block cannot occupy two optimizer steps.
    sparse = np.array([3] + [0] * 31)
    assert np.count_nonzero(sparse[spread(sparse, 4)].reshape(-1, 4).sum(1)) == 1


def test_weighted_gradient_and_exact_validation():
    x = torch.tensor([[1., 3., 10.]], requires_grad=True)
    batch = dict(x=x, loss_mask=torch.tensor([[1., 1., 0.]]), pilot_weights=torch.tensor([[0.7, 2., 2.]]))
    def forward(it, model):
        item = next(it)
        mask = item["loss_mask"]
        return item["x"], lambda y: (y * mask).sum() / mask.sum()
    result, loss = pilot_forward(iter([batch]), None, forward)
    loss(result).backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.35, 1., 0.]]))
    # Validation batches carry only the ordinary binary mask.
    result, loss = pilot_forward(iter([{"x": x, "loss_mask": batch["loss_mask"]}]), None, forward)
    assert loss(result).item() == 2.
    class TinyValid(list):
        index_split = "valid"
    padded = FullValidationDataset(TinyValid([batch] * 3), 8)
    assert len(padded) == 8 and sum(padded[i]["loss_mask"].sum() for i in range(8)) == 6


def test_qa_label_regex():
    import pyarrow.compute as pc
    pattern = TARGETS["c01-qa"][1]
    assert pc.match_substring_regex(pa.array(["Problem 1\nSolution: worked", "Question: only"]), pattern).to_pylist() == [True, False]


@pytest.mark.parametrize("config,lr,train_iters,start,nodes", [
    ("llama3_r1", "2.8e-3", 35000, 5600, 1),
    ("llama3_r2", "2e-3", 55000, 8800, 2),
])
def test_two_submissions_share_baseline_and_resume_args(tmp_path, monkeypatch, config, lr, train_iters, start, nodes):
    import subprocess

    monkeypatch.chdir(tmp_path)
    plan = tmp_path / "plan"
    plan.mkdir()
    root = tmp_path / "tok"
    (root / "val_groups").mkdir(parents=True)
    (root / "val_groups/valid_sets.tsv").write_text("all /heldout/all\n")
    out = tmp_path / "runs-root"
    parent = out / "runs" / f"{config}_muon_lr{lr}" / "ckpt/main"
    (parent / f"iter_{start:07d}").mkdir(parents=True)
    meta = dict(id="abc", target="fixture", root=str(root), start=start, steps=960, tail=160,
                seed=1234, gbs=256, length=4096, train_iters=train_iters)
    (plan / "plan.json").write_text(json.dumps(meta))
    queued, submitted = {}, []
    def scheduler(cmd, env=None, text=None):
        if cmd[0] == "squeue":
            return "".join(f"{name} {job}\n" for name, job in queued.items())
        assert cmd[0] == "sbatch"
        job = str(len(queued) + 10)
        queued[env["RUN"]] = job
        submitted.append((cmd, env))
        return job + "\n"
    monkeypatch.setattr(subprocess, "check_output", scheduler)
    argv = ["--plan", str(plan), "--out-root", str(out)]
    if config == "llama3_r2":
        monkeypatch.setattr(sys, "argv", ["submit", "ae", *argv])
        with pytest.raises(SystemExit):
            pilot_submit.main()
        argv.extend(["--config", config])
    for phase in ["ae", "abc", "all"]:
        monkeypatch.setattr(sys, "argv", ["submit", phase, *argv])
        pilot_submit.main()
    assert [env["PILOT_ARM"] for _, env in submitted] == list("AEBC")
    for cmd, env in submitted[2:]:
        assert "--dependency=afterok:10:11" in cmd
        assert env["PILOT_PARENT"] == str(parent)
        assert env["CONFIG"] == config and env["LR"] == lr and f"--nodes={nodes}" in cmd
        assert json.loads((Path(env["VALID_SETS"]).parent / "cohort.json").read_text())["config"] == config
    monkeypatch.setattr(sys, "argv", ["submit", "ae", *argv, "--smoke-steps", "2", "--afterok", "9"])
    pilot_submit.main()
    assert len(submitted) == 6 and submitted[-1][1]["PILOT_END"] == str(start + 2)
    assert submitted[-1][1]["RUN"] != submitted[1][1]["RUN"]
    assert "--dependency=afterok:9" in submitted[-1][0]


def test_ladder_fork_resume_and_eval(tmp_path):
    import os
    import shlex
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, CONFIG="llama3_r1", OPT="muon", LR="2.8e-3", MODE="pilot", RUN="fixture",
               PILOT_PARENT="/stable/ckpt/main", PILOT_START="5600", PILOT_END="6720", PILOT_EVAL="160",
               PILOT_PLAN="/plan", PILOT_ARM="B", DRY_RUN="1", TRAIN_DATA="/data/train",
               VALID_DATA="/data/val", TOKENIZER="/tok", OUT_ROOT=str(tmp_path))
    env.pop("VALID_SETS", None)
    def flags(**kwargs):
        output = subprocess.check_output(["bash", "ladder/train.sh"], cwd=repo, env=dict(env, **kwargs), text=True)
        return shlex.split(output.splitlines()[-1])
    cmd = flags()
    assert cmd[:2] == ["-m", "data_mixing.pretrain_pilot"]
    for flag, value in {"--load": env["PILOT_PARENT"], "--ckpt-step": "5600", "--train-iters": "35000",
                        "--lr-decay-iters": "35000", "--exit-interval": "6720", "--eval-interval": "160"}.items():
        assert cmd[cmd.index(flag) + 1] == value
    ckpt = tmp_path / "runs/fixture/ckpt/pilot"
    ckpt.mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("5642")
    cmd = flags()
    assert cmd[cmd.index("--load") + 1] == str(ckpt) and "--ckpt-step" not in cmd
    assert "--skip-train" in flags(EVAL_ONLY="1")
    cmd = flags(CONFIG="llama3_r2", RUN="r2fixture", PILOT_START="8800", PILOT_END="9920",
                PILOT_TREATMENT_END="9760", LR="2e-3")
    for flag, value in {"--ckpt-step": "8800", "--train-iters": "55000", "--lr-decay-iters": "55000",
                        "--exit-interval": "9920", "--save-retain-interval": "9760"}.items():
        assert cmd[cmd.index(flag) + 1] == value


@pytest.mark.parametrize("slurm", [False, True])
def test_arm_recovers_missing_treatment_evaluation(tmp_path, slurm):
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    (tmp_path / "data_mixing").symlink_to(repo / "data_mixing", target_is_directory=True)
    (tmp_path / "ladder").mkdir()
    (tmp_path / "ladder/train.sh").write_text("""set -eu
ckpt=$OUT_ROOT/runs/$RUN/ckpt/pilot
if [ "${EVAL_ONLY:-0}" = 1 ]; then
    [ "$EXTRA_ARGS" = "--ckpt-step 6560 --exit-on-missing-checkpoint" ]
    it=6560
else
    mkdir -p "$ckpt"
    echo 6720 > "$ckpt/latest_checkpointed_iteration.txt"
    it=6720
fi
for tag in all target; do echo "validation-$tag loss at iteration $it | lm loss value: 2.1"; done
""")
    sets = tmp_path / "sets.tsv"
    sets.write_text("all /val/all\ntarget /val/target\n")
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
               OUT_ROOT=str(tmp_path), RUN="fixture", PILOT_END="6720", PILOT_TREATMENT_END="6560",
               VALID_SETS=str(sets))
    cmd = ["bash", str(repo / "data_mixing/pilot_arm.sh")]
    if slurm:
        (tmp_path / "ladder/launch").mkdir()
        (tmp_path / "ladder/launch/job_env.sh").write_text('run_on_nodes() { bash "$ENTRY"; }\n')
        cmd.append("--slurm")
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    run = tmp_path / "runs/fixture"
    assert (run / "DONE").exists()
    log = (run / "pilot.log").read_text()
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    assert (run / "pilot.log").read_text() == log
