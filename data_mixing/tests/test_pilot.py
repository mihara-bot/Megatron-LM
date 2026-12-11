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

from data_mixing import pilot_submit, r2_anneal, r2_tpp50
from data_mixing.pilot_dataset import FullValidationDataset, PilotDataset, pilot_forward
from data_mixing.pilot_plan import TARGETS, duration_pool, prepare, read_index, spread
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


def test_duration_branches_follow_actual_label_tokens(pilot, tmp_path):
    import csv

    args, original, base, target = pilot
    args.short_steps, args.holdout_docs, args.holdout_tokens = 4, 2, 10
    out = tmp_path / "duration"
    out.mkdir()
    prepare(args, out)
    meta = json.loads((out / "plan.json").read_text())
    start = args.start * args.gbs
    end = start + args.steps * args.gbs
    fork = end - args.short_steps * args.gbs
    data = {arm: PilotDataset(base, out, arm) for arm in ("A", "C-short", "C-long")}
    with (out / "exposure.tsv").open() as f:
        audit = list(csv.DictReader(f, delimiter="\t"))
    for arm, ds in data.items():
        masses = []
        for pos in range(start, len(ds)):
            sample = ds[pos]
            if arm == "A" or pos >= end or (arm == "C-short" and pos < fork):
                expected = base[pos]
            elif arm == "C-short":
                expected = data["C-long"][pos]
            else:
                expected = sample
            for key in ("tokens", "labels", "loss_mask", "position_ids"):
                assert torch.equal(expected[key], sample[key])
            masses.append(target[sample["labels"].numpy() - 1].sum())
        totals = np.array(masses).reshape(-1, args.gbs).sum(axis=1)
        assert totals.tolist() == [int(row[arm + "_tokens"]) for row in audit]
        assert totals[:args.steps].sum() == meta["treatment_target_tokens"][arm]
        assert totals[args.steps:].sum() == meta["shared_suffix_target_tokens"] > 0
    natural_docs = set()
    for pos in range(len(data["A"])):
        natural_docs.update(base[pos]["tokens"].tolist())
        natural_docs.update(base[pos]["labels"].tolist())
    held = set(np.load(out / "target_large_docs.npy") + 1)
    extra = set(np.load(out / "extra_docs.npy") + 1)
    assert len(held) >= 2 and not (held & extra or (held | extra) & natural_docs)
    assert set(np.fromfile(out / "target_large.bin", np.int32)) == held
    assert (out / "target.bin").read_bytes() == (original / "target.bin").read_bytes()
    assert meta["large_validation_tokens"] >= 10
    for arm in ("D", "E"):
        with pytest.raises(ValueError, match="incompatible"):
            PilotDataset(base, out, arm)
    args.holdout_tokens = 10**7
    failed = tmp_path / "insufficient"
    failed.mkdir()
    with pytest.raises(ValueError, match="insufficient unique unseen"):
        prepare(args, failed)
    assert not (failed / "plan.json").exists()


def test_d_moves_weights_with_the_label_tokens_in_frozen_e_order(pilot):
    args, out, base, target = pilot
    b, d, e = (PilotDataset(base, out, arm) for arm in "BDE")
    treatment_end = (args.start + args.steps) * args.gbs
    different_from_unmoved_weights = False
    for pos in range(d.start, len(d)):
        sample = d[pos]
        for key, value in e[pos].items():
            assert torch.equal(sample[key], value)
        weights = sample["pilot_weights"]
        if pos < treatment_end:
            mask = torch.tensor(target[sample["labels"].numpy() - 1])
            expected = torch.where(mask, args.factor, d.plan["background_weight"])
            torch.testing.assert_close(weights, expected)
            source = int(e.order[pos - e.start])
            assert torch.equal(weights, b[source]["pilot_weights"])
            different_from_unmoved_weights |= not torch.equal(weights, b[pos]["pilot_weights"])
        else:
            assert torch.all(weights == 1)
    assert different_from_unmoved_weights


def test_duration_holdout_excludes_content_duplicates(tmp_path):
    docs = [[1, 2, 3], [1, 2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
    for name, seqs in (("train", docs), ("old", [[4, 5]])):
        write_prefix(tmp_path / name, [np.array(x) for x in seqs])
    args = SimpleNamespace(seed=7, holdout_docs=1, holdout_tokens=2, short_steps=2)
    extra, meta = duration_pool(read_index(tmp_path / "train"), np.arange(1, 6),
                                read_index(tmp_path / "old"), [0], args, tmp_path)
    held = np.load(tmp_path / "target_large_docs.npy")
    assert set(extra) | set(held) == {3, 4, 5}
    assert set(extra).isdisjoint(held) and meta["available_extra_tokens"] == 4


def test_duration_pool_reads_past_int32_token_offset(tmp_path):
    start = 2**31 + 1
    # A zero-stride view exercises the real index types without allocating a large file.
    tokens = np.broadcast_to(np.int32(17), (start + 1,))
    index = (np.array([1], dtype=np.int32), np.array([start * tokens.itemsize], dtype=np.int64), tokens)
    args = SimpleNamespace(seed=7, holdout_docs=1, holdout_tokens=1, short_steps=2)
    extra, _ = duration_pool(index, np.array([0]), index, [], args, tmp_path)
    assert not len(extra)
    np.testing.assert_array_equal(read_index(tmp_path / "target_large")[2], [17])


def test_standard_duration_graph_and_fork(tmp_path, monkeypatch):
    import subprocess

    submitted = []
    def sbatch(cmd, *, env, text):
        submitted.append((cmd, env))
        return str(9000 + len(submitted))
    monkeypatch.setattr(subprocess, "check_output", sbatch)
    prefix = tmp_path / "runs/tpp50"
    prefix.mkdir(parents=True)
    parent = tmp_path / "parent"
    r2_tpp50.launch(tmp_path / "plan", prefix, parent, {}, {})
    assert len(submitted) == 6
    for i, (cmd, env) in enumerate(submitted):
        assert "--qos=polaris_std_zhuangxinlin" in cmd
        if i:
            assert "--dependency=afterok:" + str(9000 + i) in cmd
        if i < 4:
            assert "--nodes=2" in cmd and "--gpus-per-node=4" in cmd
            assert env["PILOT_TPP"] == "50"
        else:
            assert "--nodes=1" in cmd and "--gpus-per-node=1" in cmd
    warm, a, short, long = [env for _, env in submitted[:4]]
    assert warm["PILOT_START"] == long["PILOT_START"] == "8800"
    assert warm["PILOT_END"] == short["PILOT_START"] == a["PILOT_START"] == "21040"
    assert short["PILOT_PARENT"] == a["PILOT_PARENT"] == str(prefix.parent / (warm["RUN"] + "/ckpt/pilot"))
    assert long["PILOT_PARENT"] == str(parent)
    for env in (a, short, long):
        assert env["PILOT_TREATMENT_END"] == "22000" and env["PILOT_END"] == "27500"


def test_duration_code_scores_require_complete_endpoints(tmp_path):
    import csv

    prefix = tmp_path / "duration"
    root = prefix / "benchmark_code"
    tasks = ["humaneval", "mbpp"]
    for it in (22000, 27500):
        for i, arm in enumerate(("A", "C-short", "C-long")):
            directory = root / f"duration_{arm}" / f"pilot_iter{it}"
            directory.mkdir(parents=True)
            raw = {"n-shot": {"humaneval": 0, "mbpp": 3}, "config": {"limit": None},
                   "n-samples": {task: {"effective": 10, "original": 10} for task in tasks},
                   "results": {"humaneval": {"sample_len": 10, "pass@1,create_test": i / 10},
                               "mbpp": {"sample_len": 10, "pass_at_1,none": i / 10}}}
            path = directory / "results.json"
            path.write_text(json.dumps(raw))
    r2_tpp50.collect(prefix, "code", tasks)
    with (root / "scores.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 12 and float(rows[-1]["delta_vs_A"]) == 0.2
    raw["n-samples"]["mbpp"]["effective"] = 2
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="incomplete"):
        r2_tpp50.collect(prefix, "code", tasks)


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
            return "".join(f"{name}|{job}|PENDING|{deps}\n" for name, (job, deps) in queued.items())
        assert cmd[0] == "sbatch"
        job = str(len(queued) + 10)
        name = env["RUN"] if "RUN" in env else cmd[cmd.index("--job-name") + 1]
        deps = next((s.split("=", 1)[1] for s in cmd if s.startswith("--dependency=")), "")
        queued[name] = (job, deps)
        submitted.append((cmd, env))
        return job + "\n"
    monkeypatch.setattr(subprocess, "check_output", scheduler)
    argv = ["--plan", str(plan), "--out-root", str(out)]
    if config == "llama3_r2":
        monkeypatch.setattr(sys, "argv", ["submit", "ae", *argv])
        with pytest.raises(SystemExit):
            pilot_submit.main()
        argv.extend(["--config", config, "--gpus", "4"])
    for phase in ["ae", "abc", "all"]:
        monkeypatch.setattr(sys, "argv", ["submit", phase, *argv])
        pilot_submit.main()
    assert [env["PILOT_ARM"] for _, env in submitted] == list("AEBCD")
    for cmd, env in submitted[2:]:
        assert "--dependency=afterok:10:11" in cmd
        assert env["PILOT_PARENT"] == str(parent)
        assert env["CONFIG"] == config and env["LR"] == lr and f"--nodes={nodes}" in cmd
        assert json.loads((Path(env["VALID_SETS"]).parent / "cohort.json").read_text())["config"] == config
    monkeypatch.setattr(sys, "argv", ["submit", "ae", *argv, "--smoke-steps", "2", "--afterok", "9"])
    pilot_submit.main()
    assert len(submitted) == 7 and submitted[-1][1]["PILOT_END"] == str(start + 2)
    assert submitted[-1][1]["RUN"] != submitted[1][1]["RUN"]
    assert "--dependency=afterok:9" in submitted[-1][0]

    # Backfill into the named historical cohort, even without the old run directories.
    cohort = Path(submitted[0][1]["VALID_SETS"]).parent.rename(out / "runs" / "historical")
    if config == "llama3_r1":
        record = json.loads((cohort / "cohort.json").read_text())
        for field in ("config", "nodes", "gpus_per_node"):
            record.pop(field)
        (cohort / "cohort.json").write_text(json.dumps(record))
        sets = cohort / "valid_sets.tsv"
        sets.write_text(sets.read_text().replace(" ", "\t"))
    queued.clear()
    submitted.clear()
    monkeypatch.setattr(sys, "argv", ["submit", "d", "--cohort", str(cohort)])
    pilot_submit.main()
    pilot_submit.main()
    assert len(submitted) == 2
    (train, env), (evaluation, _) = submitted
    assert env["RUN"] == "historical_D" and env["PILOT_ARM"] == "D"
    assert env["PILOT_PARENT"] == str(parent) and env["PILOT_PLAN"] == str(plan)
    assert env["PILOT_EVAL"] == "160" and env["PILOT_TREATMENT_END"] == str(start + 960)
    assert env["PILOT_END"] == str(start + 1120) and env["VALID_SETS"] == str(cohort / "valid_sets.tsv")
    assert f"--nodes={nodes}" in train and f"--gpus-per-node={8 if nodes == 1 else 4}" in train
    assert all("--qos=polaris_std_zhuangxinlin" in cmd for cmd in (train, evaluation))
    assert "--dependency=afterok:10" in evaluation and evaluation[-1].endswith("D --backfill")


@pytest.mark.parametrize("config,endpoints", [("llama3_r1", (6560, 6720)), ("llama3_r2", (9760, 9920))])
def test_d_evaluates_both_historical_endpoints_and_reports_interaction(tmp_path, config, endpoints):
    import csv
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    (tmp_path / "data_mixing").symlink_to(repo / "data_mixing")
    scripts = tmp_path / "ladder/eval"
    scripts.mkdir(parents=True)
    (scripts / "export.sh").write_text('test "$RUN" = "cohort_D"\n')
    (scripts / "lm_eval.sh").write_text(
        'test -z "${LIMIT:-}" && test "${TOKENS}" = auto || exit 1\n'
        'echo "${MODEL##*/} ${EVAL_ROOT##*/} ${TASKS:-$TASK_SET} ${NUM_FEWSHOT:-default}" >> calls\n')
    work = tmp_path / "runs/cohort"
    work.mkdir(parents=True)
    (work / "cohort.json").write_text(json.dumps(dict(config=config, target="c11-code", lr="2e-3",
                                                      treatment_end=endpoints[0], end=endpoints[1])))
    controls = "iteration\tarm\ttarget_loss\tall_loss\n"
    for it in endpoints:
        for arm, val in zip("AEB", [2.0, 1.9, 1.8]):
            controls += f"{it}\t{arm}\t{val}\t3.0\n"
    (work / "loss_deltas.tsv").write_text(controls)
    d = work.with_name("cohort_D")
    d.mkdir()
    (d / "DONE").touch()
    (d / "pilot.log").write_text("".join(f"validation-{group} loss at iteration {it} | lm loss value: {val}\n"
                                         for it in endpoints for group, val in (("all", 3.0), ("target", 1.6))))
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
               VENV="", DRY_RUN="0", TOKENS="default", LIMIT="1", NUM_FEWSHOT="10")
    subprocess.run(["bash", "data_mixing/pilot_eval.sh", str(work), "D", "--backfill"],
                   cwd=tmp_path, env=env, check=True)
    expected = []
    for it in endpoints:
        expected.append(f"pilot_iter{it} benchmark mmlu_high_school_computer_science 0")
        if config == "llama3_r2":
            expected.append(f"pilot_iter{it} benchmark_small small default")
    assert (tmp_path / "calls").read_text().splitlines() == expected
    assert (work / "eval_D.DONE").is_file() and (work / "loss_deltas.tsv").read_text() == controls
    with (work / "D_comparisons.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [(int(row["iteration"]), row["validation_set"]) for row in rows] == [
        (it, group) for it in endpoints for group in ("target", "all")]
    for row in rows[::2]:
        assert [float(row[k]) for k in ("D_minus_B", "D_minus_E", "interaction")] == [-0.2, -0.3, -0.1]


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
    for start, end in (("8800", "21040"), ("21040", "27500")):
        cmd = flags(CONFIG="llama3_r2", RUN="duration", LR="2e-3", PILOT_TPP="50", PILOT_START=start,
                    PILOT_END=end, PILOT_TREATMENT_END=str(min(int(end), 22000)), PILOT_EVAL="500")
        assert "--override-opt-param-scheduler" in cmd
        for flag, value in {"--ckpt-step": start, "--exit-interval": end, "--lr-decay-iters": "27500",
                            "--lr-wsd-decay-iters": "5500", "--train-iters": "55000",
                            "--save-retain-interval": "22000", "--lr-wsd-decay-style": "minus_sqrt"}.items():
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


def test_burst_concentrates_and_keeps_relative_orders():
    from data_mixing.anneal_plan import burst

    counts = np.array([0, 3, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0])
    order = burst(counts, 4)
    assert sorted(order) == list(range(16))
    assert list(counts[order].reshape(4, 4).sum(1)) == [0, 6, 0, 0]
    np.testing.assert_array_equal(order[counts[order] > 0], np.flatnonzero(counts))
    np.testing.assert_array_equal(order[counts[order] == 0], np.flatnonzero(counts == 0))
    # More target blocks than one step holds: consecutive middle steps.
    dense = np.array([1] * 6 + [0] * 10)
    assert list(dense[burst(dense, 4)].reshape(4, 4).sum(1)) == [0, 4, 2, 0]
    assert np.array_equal(burst(np.zeros(8, dtype=int), 4), np.arange(8))


def test_target_pieces_read_the_trained_label_tokens():
    from data_mixing.pilot_plan import Replay

    lengths = np.array([5, 3, 9, 4, 6])
    targets = np.array([True, False, True, True, False])
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    tokens = np.arange(lengths.sum()) + 100  # unique values: an off-by-one shows
    perm = np.array([2, 0, 4, 3, 1])
    stream = np.concatenate([tokens[starts[d]:starts[d] + lengths[d]] for d in perm])
    length = 4
    ends = np.cumsum(lengths[perm])
    absolute = np.arange(0, len(stream), length)
    doc_ix = np.searchsorted(ends, absolute, side="right")
    sample = np.column_stack((doc_ix, absolute - np.insert(ends, 0, 0)[doc_ix])).astype("int32")
    shuffle = np.arange(len(sample) - 1)[::-1].copy()
    replay = Replay((perm, sample, shuffle), lengths, targets)
    owner = np.repeat(np.arange(len(lengths)), lengths)
    for position in range(len(shuffle)):
        lo = int(shuffle[position]) * length
        labels = stream[lo + 1:lo + length + 1]
        want = labels[targets[owner[labels - 100]]].tolist()
        got = [t for d, o, n in replay.target_pieces(position) for t in tokens[starts[d] + o:starts[d] + o + n]]
        assert got == want
        assert len(got) == replay.counts(np.array([position]))[0]


@pytest.fixture(params=[0, 3], ids=["natural", "order3"])
def anneal(pilot, tmp_path, request):
    from data_mixing import anneal_plan

    args, _, base, target = pilot
    dur_args = SimpleNamespace(**{**vars(args), "tail": 4, "short_steps": 4, "holdout_docs": 2, "holdout_tokens": 10})
    duration = tmp_path / "duration"
    duration.mkdir()
    prepare(dur_args, duration)
    anneal_args = SimpleNamespace(**{k: v for k, v in vars(args).items() if k != "tail"})
    anneal_args.duration_plan, anneal_args.start, anneal_args.steps, anneal_args.window = duration, 16, 4, 2
    anneal_args.order_seed = request.param
    out = tmp_path / "anneal"
    out.mkdir()
    anneal_plan.prepare(anneal_args, out)
    return anneal_args, duration, out, base, target


def test_anneal_arms_follow_the_frozen_plan(anneal):
    from data_mixing.pilot_dataset import weighted_arm

    args, duration, out, base, target = anneal
    plan = json.loads((out / "plan.json").read_text())
    start, end = args.start * args.gbs, (args.start + args.steps) * args.gbs
    data = {arm: PilotDataset(base, out, arm) for arm in ("A", "B", "Burst", "C-fresh", "C-rep")}
    assert [arm for arm in data if weighted_arm(out, arm)] == ["B"]
    with pytest.raises(ValueError, match="incompatible"):
        PilotDataset(base, out, "E")
    audit = np.genfromtxt(out / "exposure.tsv", delimiter="\t", names=True, dtype=None, encoding="utf8")
    seen = set()
    for pos in range(end):
        seen.update(base[pos]["tokens"].tolist())
        seen.update(base[pos]["labels"].tolist())
    fresh = set(np.load(out / "extra_docs.npy") + 1)
    held = set(np.fromfile(duration / "target_large.bin", np.int32))
    assert fresh and not (fresh & (seen | held))
    # A trains on the phase's natural blocks, in their natural order unless the plan has an order seed.
    order = np.asarray(data["A"].order)
    np.testing.assert_array_equal(np.sort(order), np.arange(start, end))
    assert plan.get("order_seed", 0) == args.order_seed
    assert np.array_equal(order, np.arange(start, end)) == (not args.order_seed)
    trained = []
    for source in order:
        labels = base[int(source)]["labels"].numpy()
        trained.extend(labels[target[labels - 1]].tolist())
    assert plan["repeat_tokens"] == len(trained) == plan["treatment_target_tokens"]["A"]
    masses, repeated = {}, {}
    for arm, ds in data.items():
        assert len(ds) == end
        rows = []
        for pos in range(start, end):
            sample = ds[pos]
            mask = target[sample["labels"].numpy() - 1]
            rows.append(mask.sum())
            if arm in ("A", "B"):
                assert torch.equal(sample["labels"], base[int(order[pos - start])]["labels"])
            if arm == "B":
                want = torch.where(torch.tensor(mask), args.factor, plan["background_weight"])
                torch.testing.assert_close(sample["pilot_weights"], want.float())
            source = int(ds.order[pos - start])
            if source < 0:
                assert mask.all()
                if arm == "C-fresh":
                    assert set(sample["labels"].tolist()) <= fresh
                else:
                    repeated[-1 - source] = sample["labels"].tolist()
        masses[arm] = np.reshape(rows, (-1, args.gbs)).sum(1)
        # genfromtxt drops the hyphen from column names.
        np.testing.assert_array_equal(masses[arm], audit[arm.replace("-", "") + "_tokens"])
    assert abs(sum(data["B"][i]["pilot_weights"].double().sum().item() for i in range(start, end))
               - (end - start) * args.length) < 0.001
    np.testing.assert_array_equal(data["C-fresh"].order, data["C-rep"].order)
    kept = np.asarray(data["C-fresh"].order) >= 0
    np.testing.assert_array_equal(np.asarray(data["C-fresh"].order)[kept], order[kept])
    assert plan["validation_sets"] == "duration" and not (out / "target_large.bin").exists()
    tokens = (end - start) * args.length
    assert {k: sum(v.values()) for k, v in plan["group_tokens"].items()} == {"A": tokens, "C": tokens}
    # C-rep's extra labels are A's own target labels of this phase, in A's order.
    extra = plan["extra_target_blocks"]
    stream = (trained * plan["repeat_cycles"])[1:extra * args.length + 1]
    assert sorted(repeated) == list(range(extra))
    assert sum((repeated[j] for j in range(extra)), []) == stream
    assert abs(masses["C-fresh"].sum() - args.factor * masses["A"].sum()) <= args.length / 2
    window = args.window * args.gbs
    for lo in range(0, end - start, window):
        a, b = data["A"].order[lo:lo + window], data["Burst"].order[lo:lo + window]
        np.testing.assert_array_equal(np.sort(b), np.sort(a))
        steps = masses["Burst"][lo // args.gbs:(lo + window) // args.gbs]
        hits = np.flatnonzero(steps)
        assert steps.sum() == masses["A"][lo // args.gbs:(lo + window) // args.gbs].sum()
        assert not len(hits) or hits[-1] - hits[0] + 1 == len(hits)


def test_anneal_requires_the_duration_suffix(anneal, tmp_path):
    from data_mixing import anneal_plan

    args = anneal[0]
    args.start += 1
    with pytest.raises(ValueError, match="natural suffix"):
        anneal_plan.prepare(args, tmp_path)


def test_anneal_graph_runs_arms_in_parallel(tmp_path, monkeypatch):
    import subprocess

    submitted = []
    def sbatch(cmd, *, env, text):
        submitted.append((cmd, env))
        return str(9000 + len(submitted))
    monkeypatch.setattr(subprocess, "check_output", sbatch)
    prefix = tmp_path / "runs/anneal"
    prefix.mkdir(parents=True)
    fork = tmp_path / "runs/tpp50_A/ckpt/pilot"
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {}, {})
    assert len(submitted) == 6
    arms = [env["PILOT_ARM"] for _, env in submitted[:5]]
    assert arms == ["A", "B", "Burst", "C-fresh", "C-rep"]
    for cmd, env in submitted[:5]:
        assert not any(s.startswith("--dependency") for s in cmd)
        assert "--nodes=2" in cmd and "--gpus-per-node=4" in cmd and "--qos=polaris_std_zhuangxinlin" in cmd
        assert env["PILOT_PARENT"] == str(fork) and env["PILOT_TPP"] == "50" and env["PILOT_EVAL"] == "500"
        assert (env["PILOT_START"], env["PILOT_TREATMENT_END"], env["PILOT_END"]) == ("22000", "27500", "27500")
    assert submitted[0][1]["RUN"] == "anneal_A2"
    report = submitted[-1][0]
    assert "--dependency=afterok:9001:9002:9003:9004:9005" in report and report[-1].endswith("--report " + str(prefix))
    submitted.clear()
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {"ANNEAL_QOS": "polaris_idle"}, {})
    assert all("--qos=polaris_idle" in cmd for cmd, _ in submitted[:5])
    assert "--qos=polaris_std_zhuangxinlin" in submitted[-1][0]


def test_anneal_report_pairs_both_baselines(tmp_path):
    import csv

    RUNS = r2_anneal.EXPERIMENTS["c11"]["runs"]
    runs = tmp_path / "runs"
    names = ["all", "target", "target_large"] + [f"all_g{i}" for i in range(8)]
    def log(run, shift):
        (runs / run).mkdir(parents=True)
        (runs / run / "pilot.log").write_text("".join(
            f"validation-{name} loss at iteration {it} | lm loss value: {2.0 + shift + (name == 'target_large') * shift}\n"
            for it in (22000, 22500, 27500) for name in names))
    log("tpp50_A", 0.0)
    for i, label in enumerate(RUNS):
        log("anneal_" + label, 0.01 * i)
    prefix = runs / "anneal"
    for directory in (runs / "tpp50", prefix):
        directory.mkdir()
        (directory / "valid_sets.tsv").write_text("".join(f"{name}\t/val/{name}\n" for name in names))
    (prefix / "cohort.json").write_text(json.dumps(dict(duration_prefix=str(runs / "tpp50"))))
    r2_anneal.report(prefix)
    with (prefix / "anneal.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert {int(r["iteration"]) for r in rows} == {22500, 27500}
    final = {r["arm"]: r for r in rows if r["iteration"] == "27500" and r["validation_set"] == "target_large"}
    assert list(final) == ["A", *RUNS]
    assert float(final["B"]["minus_A"]) == pytest.approx(0.02) and float(final["B"]["minus_A2"]) == pytest.approx(0.02)
    assert float(final["A"]["minus_A2"]) == 0 and float(final["C-rep"]["minus_A"]) == pytest.approx(0.08)
    group = [r for r in rows if r["validation_set"] == "group_mean" and r["arm"] == "Burst"]
    assert float(group[-1]["minus_A"]) == pytest.approx(0.02)
    assert (prefix / "report.DONE").is_file()


def test_anneal_builds_its_own_target_validation(anneal, monkeypatch, tmp_path):
    from data_mixing import anneal_plan

    args, duration, _, base, target = anneal
    # The duration plan's documents under another target name: this plan must hold out its own sets.
    monkeypatch.setitem(TARGETS, "c11-def", (11, r"def "))
    own = SimpleNamespace(**{**vars(args), "target": "c11-def", "holdout_docs": 2, "holdout_tokens": 10})
    out = tmp_path / "own"
    out.mkdir()
    anneal_plan.prepare(own, out)
    plan = json.loads((out / "plan.json").read_text())
    assert plan["validation_sets"] == "plan" and plan["large_validation_docs"] >= 2
    assert plan["validation_docs"] == 2 and plan["validation_tokens"] == 20
    assert (out / "target.bin").read_bytes() == (duration / "target.bin").read_bytes()
    start, end = args.start * args.gbs, (args.start + args.steps) * args.gbs
    seen = set()
    for pos in range(end):
        seen.update(base[pos]["tokens"].tolist())
        seen.update(base[pos]["labels"].tolist())
    held = set(np.fromfile(out / "target_large.bin", np.int32))
    fresh = set(np.load(out / "extra_docs.npy") + 1)
    assert held == set(np.load(out / "target_large_docs.npy") + 1)
    assert held and fresh and not (held & fresh or (held | fresh) & seen)
    assert all(target[t - 1] for t in held | fresh)
    # Fixture documents are cluster 11 (computing) when targeted or every third, else cluster 1 (education).
    for arm, order in (("A", "A"), ("C-fresh", "C")):
        ds = PilotDataset(base, out, arm)
        computing = 0
        for pos in range(start, end):
            doc = ds[pos]["labels"].numpy() - 1
            computing += int((target[doc] | (doc % 3 == 0)).sum())
        tokens = plan["group_tokens"][order]
        assert tokens["computing"] == computing and sum(tokens.values()) == (end - start) * args.length
    assert plan["group_tokens"]["C"]["computing"] > plan["group_tokens"]["A"]["computing"]


def test_anneal_valid_sets_follow_the_plan_validation(tmp_path):
    root, previous, plan = tmp_path / "root", tmp_path / "tpp50", tmp_path / "plan"
    (root / "val_groups").mkdir(parents=True)
    (root / "val_groups/valid_sets.tsv").write_text("all\t/r/val_all/val\nall_g\t/r/g/val\n")
    previous.mkdir()
    (previous / "valid_sets.tsv").write_text("copied\n")
    assert r2_anneal.valid_sets({"target": "c11-code"}, plan, root, previous) == "copied\n"
    lines = r2_anneal.valid_sets({"target": "c06-research", "validation_sets": "plan"}, plan, root, previous)
    names = [line.split()[0] for line in lines.splitlines()]
    assert names[:4] == ["all", "all_g", "target", "target_large"]
    assert names[4:] == [f"cluster_{c:02}" for c in range(1, 21) if c != 6]
    assert lines.splitlines()[3].split()[1] == f"{plan}/target_large"
    assert lines.splitlines()[4].split()[1] == f"{root}/val/cluster_01/val"
    # A target selected by a rule is only part of its cluster, which keeps its own set.
    lines = r2_anneal.valid_sets({"target": "c01-qa", "validation_sets": "plan"}, plan, root, previous)
    assert len(lines.splitlines()) == 24


def test_anneal_c06_graph_scores_benchmarks_after_all_arms(tmp_path, monkeypatch):
    import subprocess

    submitted = []
    def sbatch(cmd, *, env, text):
        submitted.append((cmd, env))
        return str(9000 + len(submitted))
    monkeypatch.setattr(subprocess, "check_output", sbatch)
    prefix = tmp_path / "runs/c06"
    prefix.mkdir(parents=True)
    fork = tmp_path / "runs/tpp50_A/ckpt/pilot"
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {"ANNEAL_QOS": "polaris_idle"}, {}, "c06")
    assert len(submitted) == 6
    assert [env["RUN"] for _, env in submitted[:4]] == ["c06_A2", "c06_B", "c06_C-fresh", "c06_C-rep"]
    assert [env["PILOT_ARM"] for _, env in submitted[:4]] == ["A", "B", "C-fresh", "C-rep"]
    assert all("--qos=polaris_idle" in cmd and "--nodes=2" in cmd for cmd, _ in submitted[:4])
    (report, _), (evaluation, _) = submitted[4:]
    for cmd in (report, evaluation):
        assert "--dependency=afterok:9001:9002:9003:9004" in cmd and "--qos=polaris_std_zhuangxinlin" in cmd
    assert report[-1].endswith(f"--experiment c06 --report {prefix}")
    assert "--gpus-per-node=1" in evaluation
    assert evaluation[-1].endswith(f"data_mixing/r2_anneal_eval.sh {prefix} c06 A2 B C-fresh C-rep")
    submitted.clear()
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {}, {}, "c11x3")
    assert [env["PILOT_ARM"] for _, env in submitted[:-1]] == ["C-fresh"]
    assert submitted[-1][0][-1].endswith(f"--experiment c11x3 --report {prefix}")


def test_anneal_second_order_runs_serially(tmp_path, monkeypatch):
    import subprocess

    assert r2_anneal.spec("c06s2")["order_seed"] == 2 and "order_seed" not in r2_anneal.spec("c06")
    assert r2_anneal.spec("c06s2") == {**r2_anneal.spec("c06"), "order_seed": 2}
    submitted = []
    def sbatch(cmd, *, env, text):
        submitted.append((cmd, env))
        return str(9000 + len(submitted))
    monkeypatch.setattr(subprocess, "check_output", sbatch)
    prefix = tmp_path / "runs/c06s2"
    prefix.mkdir(parents=True)
    fork = tmp_path / "runs/tpp50_A/ckpt/pilot"
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {"ANNEAL_SERIAL": "1", "ANNEAL_AFTER": "8000"}, {}, "c06s2")
    assert [env["RUN"] for _, env in submitted[:3]] == ["c06s2_A2", "c06s2_B", "c06s2_C-rep"]
    assert [env["PILOT_ARM"] for _, env in submitted[:3]] == ["A", "B", "C-rep"]
    deps = [[s for s in cmd if s.startswith("--dependency")] for cmd, _ in submitted]
    assert deps[:3] == [["--dependency=afterok:8000"], ["--dependency=afterok:9001"], ["--dependency=afterok:9002"]]
    assert all("--qos=polaris_std_zhuangxinlin" in cmd and "--nodes=2" in cmd for cmd, _ in submitted[:3])
    assert deps[3:] == [["--dependency=afterok:9001:9002:9003"]] * 2
    assert submitted[-1][0][-1].endswith(f"data_mixing/r2_anneal_eval.sh {prefix} c06s2 A2 B C-rep")
    submitted.clear()
    # Without ANNEAL_SERIAL every arm waits only for ANNEAL_AFTER.
    r2_anneal.launch(tmp_path / "plan", prefix, fork, {"ANNEAL_AFTER": "8000"}, {}, "c11s2")
    assert [[s for s in cmd if s.startswith("--dependency")] for cmd, _ in submitted[:3]] == \
        [["--dependency=afterok:8000"]] * 3
    assert len(submitted) == 4 and submitted[-1][0][-1].endswith(f"--experiment c11s2 --report {prefix}")


def test_anneal_report_pairs_only_shared_sets(tmp_path):
    import csv

    runs = tmp_path / "runs"
    groups = [f"all_g{i}" for i in range(8)]
    def log(run, shift, names):
        (runs / run).mkdir(parents=True)
        (runs / run / "pilot.log").write_text("".join(
            f"validation-{name} loss at iteration {it} | lm loss value: {2.0 + shift}\n"
            for it in (22500, 27500) for name in names))
    def cohort(prefix, sets):
        prefix.mkdir(parents=True)
        (prefix / "valid_sets.tsv").write_text("".join(f"{name} {path}\n" for name, path in sets))
        (prefix / "cohort.json").write_text(json.dumps(dict(duration_prefix=str(runs / "tpp50"))))
    shared = [(name, "/val/" + name) for name in ["all", *groups]]
    cohort(runs / "tpp50", shared + [("target", "/plans/c11/target")])
    log("tpp50_A", 0.0, ["all", *groups, "target"])
    for i, label in enumerate(r2_anneal.EXPERIMENTS["c06"]["runs"]):
        log("c06_" + label, 0.01 * i, ["all", *groups, "target", "cluster_07"])
    cohort(runs / "c06", shared + [("target", "/plans/c06/target"), ("cluster_07", "/val/c07")])
    r2_anneal.report(runs / "c06", "c06")
    with (runs / "c06/anneal.tsv").open() as f:
        rows = {(r["iteration"], r["arm"], r["validation_set"]): r for r in csv.DictReader(f, delimiter="\t")}
    # The duration A's target is code, not c06: it is neither listed nor subtracted.
    assert ("27500", "A", "target") not in rows and ("27500", "A", "all") in rows
    assert rows[("27500", "B", "target")]["minus_A"] == "" and float(rows[("27500", "B", "target")]["minus_A2"]) == pytest.approx(0.01)
    assert float(rows[("27500", "C-rep", "group_mean")]["minus_A"]) == pytest.approx(0.03)
    assert rows[("27500", "C-rep", "cluster_07")]["minus_A"] == ""
    # c11x3 has no A2; a run without one of its sets at the end fails.
    log("x3_C-fresh", -0.03, ["all", *groups, "target"])
    cohort(runs / "x3", shared + [("target", "/plans/c11/target")])
    r2_anneal.report(runs / "x3", "c11x3")
    with (runs / "x3/anneal.tsv").open() as f:
        final = {r["validation_set"]: r for r in csv.DictReader(f, delimiter="\t")
                 if r["iteration"] == "27500" and r["arm"] == "C-fresh"}
    assert float(final["target"]["minus_A"]) == pytest.approx(-0.03) and final["target"]["minus_A2"] == ""
    (runs / "x3/valid_sets.tsv").write_text("cluster_09 /val/c09\n")
    with pytest.raises(ValueError, match="lacks cluster_09"):
        r2_anneal.report(runs / "x3", "c11x3")


def test_anneal_benchmarks_pair_with_the_first_run(tmp_path):
    import csv

    prefix = tmp_path / "c06"
    labels = list(r2_anneal.EXPERIMENTS["c06"]["runs"])
    tasks = ["arc_easy", "boolq"]
    (prefix / "bench").mkdir(parents=True)
    for i, label in enumerate(labels):
        directory = prefix / "benchmark_small" / f"c06_{label}" / "pilot_iter27500"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text(json.dumps({
            "n-shot": {t: 0 for t in tasks}, "config": {"limit": None},
            "n-samples": {t: {"effective": 10, "original": 10} for t in tasks},
            "results": {t: {"acc,none": 0.5 + i / 100} for t in tasks}}))
        bench = {"version": r2_anneal.BENCH_VERSION, "items_sha256": "x", "tasks": {
            "arc_easy": {"bpb": 1.0 + i / 10, "choice_nll": 0.5 - i / 100, "acc": 0.6, "label": False},
            "lambada_openai": {"bpb": 2.0, "label": False},
            "boolq": {"bpb": 0.1, "choice_nll": 0.6, "acc": 0.5, "label": True}}}
        (prefix / "bench" / f"{label}.json").write_text(json.dumps(bench))
    r2_anneal.collect(prefix, "c06", tasks)
    with (prefix / "benchmark_small/scores.tsv").open() as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    assert {r["arm"] for r in scores} == set(labels) and float(scores[-1]["delta_vs_A2"]) == pytest.approx(0.03)
    with (prefix / "bench.tsv").open() as f:
        bench = {(r["arm"], r["metric"]): r for r in csv.DictReader(f, delimiter="\t")}
    # bench<k> leaves out the label task boolq; choice<k> also lambada, which has no choices.
    assert float(bench[("B", "bench2")]["minus_A2"]) == pytest.approx(0.05)
    assert float(bench[("C-rep", "choice1")]["minus_A2"]) == pytest.approx(-0.03)
    assert ("A2", "boolq:choice_nll") in bench and ("A2", "lambada_openai:acc") not in bench
    (prefix / "bench" / "C-rep.json").write_text(json.dumps({"version": 0, "items_sha256": "x", "tasks": {}}))
    with pytest.raises(ValueError, match="another version"):
        r2_anneal.collect(prefix, "c06", tasks)
