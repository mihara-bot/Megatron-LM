"""CPU checks for spacing on a frozen replay and transfer across paired seeds."""

import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from data_mixing import phase_transfer as transfer
from data_mixing import r2_anneal, repeat_spacing
from data_mixing.pilot_dataset import PilotDataset
from ladder import polaris_archive


def test_shifted_datasets_preserve_positions_context_and_resume(tmp_path):
    # Two 2-step windows with 3 and 2 replacement blocks. The first block is input-shifted.
    plan = dict(version=2, kind="anneal", factor=2, start=7, steps=4, gbs=2, window=2, length=2,
                extra_target_blocks=5, repeat_tokens=10, cache_hash="example",
                arms={"C-rep": {"order": "C", "extra": "extra_rep"}})
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    order = [-1, 15, -2, -3, 18, -4, 20, -5]
    np.save(tmp_path / "A.npy", np.arange(14, 22))
    np.save(tmp_path / "C.npy", order)
    np.save(tmp_path / "extra_rep.npy", np.arange(11) % 10)
    (tmp_path / "exposure.tsv").write_text(
        "A_tokens\tC-rep_tokens\n2\t4\n0\t4\n2\t4\n6\t8\n"
    )
    base = SimpleNamespace(unique_description_hash="example", index_split="train")
    expected = {
        "C-rep": order,
        "C-rep-window": [-2, 15, -3, -1, 18, -5, 20, -4],
        "C-rep-half": [-3, 15, -4, -5, 18, -1, 20, -2],
    }
    stats = repeat_spacing.audit(tmp_path, plan)
    for name, blocks in expected.items():
        dataset = PilotDataset(base, tmp_path, name)
        assert dataset.order.tolist() == blocks
        reopened = PilotDataset(base, tmp_path, name)
        labels = []
        gaps = []
        original = [0, 0, 2, 2, 3, 3, 3, 3, 3, 3]
        for i, block in enumerate(blocks):
            if block >= 0:
                continue
            sample = reopened[14 + i]
            start = (-1 - block) * 2
            assert sample["tokens"].tolist() == [start, start + 1]
            assert sample["labels"].tolist() == [start + 1, (start + 2) % 10]
            labels.extend(sample["labels"].tolist())
            gaps.extend(abs(i // 2 - original[j]) for j in sample["labels"].tolist())
        assert sorted(labels) == list(range(10))
        assert stats[name]["same_step"] == gaps.count(0)
        assert stats[name]["median_steps"] == sorted(gaps)[4]
        assert stats[name]["max_steps"] == max(gaps)
    assert np.load(tmp_path / "C.npy").tolist() == order
    np.save(tmp_path / "C.npy", [-1, 15, -1, -3, 18, -4, 20, -5])
    with pytest.raises(ValueError, match="exposures disagree"):
        repeat_spacing.audit(tmp_path, plan)


def test_sweep_keeps_full_windows_at_both_ends_and_counts_first_exposures(tmp_path):
    # One copy per step. The buffer's one-token shift skips A's first label,
    # so the two labels of each extra block come from exactly one original step.
    steps = 5500
    plan = dict(version=2, kind="anneal", factor=2, start=22000, steps=steps, gbs=3, window=20, length=2,
                extra_target_blocks=steps, repeat_tokens=2 * steps + 1, cache_hash="example",
                arms={"C-rep": {"order": "C", "extra": "extra_rep"}})
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    order = np.arange(66000, 66000 + steps * 3)
    np.save(tmp_path / "A.npy", order)
    order[::3] = -1 - np.arange(steps)
    np.save(tmp_path / "C.npy", order)
    np.save(tmp_path / "extra_rep.npy", np.arange(steps * 2 + 1))
    (tmp_path / "exposure.tsv").write_text("A_tokens\tC-rep_tokens\n3\t5\n" + "2\t4\n" * (steps - 1))
    base = SimpleNamespace(unique_description_hash="example", index_split="train")
    stats = repeat_spacing.audit(tmp_path, plan, sweep=True)
    for gap, middle, width, seen in [(100, 2600, 100, 1201), (500, 2000, 500, 2001), (1000, 2000, 1500, 2001)]:
        arm = f"C-rep-gap{gap}"
        dataset = PilotDataset(base, tmp_path, arm)
        blocks = dataset.order[::3]
        assert blocks[0] == -1 - gap and blocks[-1] == -steps + gap
        assert blocks[middle] == -1 - middle - width // 2
        assert blocks[middle + width] == -1 - middle - width - gap
        assert np.array_equal(np.sort(blocks), np.arange(-steps, 0))
        assert np.array_equal(dataset.order[order >= 0], order[order >= 0])
        reopened = PilotDataset(base, tmp_path, arm)
        assert reopened[66000 + 3 * middle]["labels"].tolist() == [2 * middle + width + 1, 2 * middle + width + 2]
        profile = stats[arm]
        assert profile["same_step"] == 0 and profile["median_steps"] == gap
        assert profile["seen_labels"]["22500"] == seen
        assert profile["seen_labels"]["27500"] == plan["repeat_tokens"]
        assert profile["mean_steps"] == pytest.approx((gap * (steps - width) + width**2 / 2) / steps)
    assert stats["C-rep-gap500"]["p05_steps"] == 250
    assert stats["C-rep-gap500"]["p95_steps"] == 500
    assert stats["C-rep-half"]["seen_labels"]["24750"] == plan["repeat_tokens"]
    assert np.array_equal(np.load(tmp_path / "C.npy"), order)
    with pytest.raises(ValueError, match="at most one copy"):
        repeat_spacing.gap_stats(order, plan, [1] * steps, detailed=True)


def _dose_fixture(root, factor):
    # Twelve steps with two natural labels per step plus the skipped input token at step zero.
    path = root / (repeat_spacing.DOSE_PLAN if factor == 2 else f"dose{factor}")
    path.mkdir()
    slots = [int(factor - 1) if factor != 1.5 else i % 2 for i in range(12)]
    plan = dict(version=2, kind="anneal", factor=factor, target="c06-research", start=4, steps=12,
                gbs=4, length=2, extra_target_blocks=sum(slots), repeat_tokens=25, cache_hash="example",
                arms={"C-rep": {"order": "C", "extra": "extra_rep"}})
    (path / "plan.json").write_text(json.dumps(plan))
    order = np.arange(16, 64)
    np.save(path / "A.npy", order)
    mask = (np.arange(4) < np.array(slots)[:, None]).ravel()
    order[mask] = -1 - np.arange(sum(slots))
    np.save(path / "C.npy", order)
    np.save(path / "extra_rep.npy", np.arange(2 * sum(slots) + 1) % 25)
    with (path / "exposure.tsv").open("w") as f:
        print("A_tokens\tC-rep_tokens", file=f)
        for i, n in enumerate(slots):
            labels = 3 if i == 0 else 2
            print(labels, labels + 2 * n, sep="\t", file=f)
    return path, plan


def test_late_replay_preserves_individual_first_steps_and_mean(tmp_path):
    path, plan = _dose_fixture(tmp_path, 2)
    half, late = repeat_spacing.HALF, repeat_spacing.LATE
    stats = repeat_spacing.audit(path, plan, arms=(half, late))
    assert stats[half]["mean_steps"] == stats[late]["mean_steps"] == 6
    assert (stats[late]["p05_steps"], stats[late]["p95_steps"]) == (3, 9)
    base = SimpleNamespace(unique_description_hash="example", index_split="train")
    old, new = (PilotDataset(base, path, name).order for name in (half, late))
    assert np.array_equal(old[:24], new[:24])
    assert new[24::4].tolist() == [-4, -5, -6, -1, -2, -3]
    for label in range(12):
        before, after = (np.flatnonzero(order == -1 - label)[0] // 4 for order in (old, new))
        assert min(label, before) == min(label, after)
    with pytest.raises(ValueError, match="strictly after"):
        repeat_spacing.check_late(old, new, plan, [0] * 6 + [5] * 5 + [0])


def test_doses_read_common_blocks_and_measure_both_successive_gaps(tmp_path):
    arm = repeat_spacing.DOSE
    base = SimpleNamespace(unique_description_hash="example", index_split="train")
    for factor in (2, 1.5, 3):
        path, plan = _dose_fixture(tmp_path, factor)
        profile = repeat_spacing.audit(path, plan, arms=(arm,))[arm]
        assert profile["labels"] == 24 * (factor - 1)
        assert profile["min_steps"] == profile["max_steps"] == 2
        first = PilotDataset(base, path, arm)
        resumed = PilotDataset(base, path, arm)
        assert np.array_equal(first.order, resumed.order)
        visits = {label: [(label - 1) // 2] for label in range(1, 25)}
        for slot in np.flatnonzero(first.order < 0):
            for token in resumed[resumed.start + int(slot)]["labels"].tolist():
                visits[token].append(int(slot) // 4)
        for label, times in visits.items():
            assert len(times) == (1 + ((label - 1) // 2) % 2 if factor == 1.5 else factor)
            times.sort()
            assert all(b - a == 2 for a, b in zip(times, times[1:]))
        assert profile["seen_labels"]["10"] == 1 + sum(min(v) < 6 for v in visits.values())
        with pytest.raises(ValueError, match="unsupported"):
            repeat_spacing.rotate(first.order, dict(plan, order_seed=2), arm)


def test_wrapped_qa_rotation_separates_the_two_extra_copies():
    plan = dict(kind="anneal", factor=2, target="c01-qa", steps=8, gbs=4, length=2, repeat_tokens=15)
    order = np.arange(32)
    slots = [0, 4, 8, 12, 13, 16, 24, 28]
    order[slots] = -1 - np.arange(8)
    shifted = repeat_spacing.rotate(order, plan, repeat_spacing.HALF)
    # The first and last extra block both contain original label 1.
    assert shifted[slots].tolist() == [-6, -7, -8, -1, -2, -3, -4, -5]
    visits = list(repeat_spacing.exposure_intervals(shifted, plan, [3, 2, 2, 2, 2, 2, 1, 1]))
    assert (1, [0, 2, 3]) in visits
    assert sum(n * (len(times) - 1) for n, times in visits) == 16


@pytest.mark.parametrize("experiment,selected", [
    ("c06gap", "C-rep-half"), ("c06sweep2", "C-rep-gap1000"),
    ("c06late2", "C-rep-late"), ("c06dose15", "C-rep-sixth"),
])
def test_spacing_pairs_old_controls_without_retraining_or_rewriting(tmp_path, monkeypatch, experiment, selected):
    old, new, parent = [tmp_path / k for k in ("old", "new", "duration")]
    for path in (old, new, parent):
        path.mkdir()
        (path / "valid_sets.tsv").write_text("".join(f"all_g{i} /g{i}\n" for i in range(8)))
    cohort = dict(control_prefix=str(old), duration_prefix=str(parent))
    controls = {"A2": 50, "C-rep": 47, "B": 46}
    sources = {old: controls}
    if experiment == "c06gap":
        controls["C-fresh"] = 40
        treatments = {"C-rep-window": 45, "C-rep-half": 43}
    elif experiment == "c06dose15":
        a2 = tmp_path / "shared"
        a2.mkdir()
        cohort["a2_prefix"] = str(a2)
        sources[a2] = {"A2": controls.pop("A2")}
        controls["C-fresh"] = 40
        treatments = {selected: 43}
    else:
        cohort["spacing_prefixes"] = {}
        for arm, score in [("C-rep-window", 45), ("C-rep-half", 42)]:
            if experiment == "c06late2" and arm == "C-rep-window":
                continue
            path = tmp_path / arm
            path.mkdir()
            cohort["spacing_prefixes"][arm] = str(path)
            sources[path] = {arm: score}
        treatments = {"C-rep-gap100": 46, "C-rep-gap500": 44, "C-rep-gap1000": 43}
        if experiment == "c06late2":
            treatments = {selected: 43}
    sources[new] = treatments
    (new / "cohort.json").write_text(json.dumps(cohort))
    (tmp_path / "duration_A").mkdir()
    (tmp_path / "duration_A/pilot.log").touch()
    jobs = []
    def submit(name, command, resources, env, queue, ledger, after=None, dry=False, **kwargs):
        jobs.append((name, command, env, after))
        return str(len(jobs))
    monkeypatch.setattr(r2_anneal, "submit", submit)
    r2_anneal.launch(tmp_path, new, parent, {}, {}, experiment)
    assert [j[2]["PILOT_ARM"] for j in jobs[:-2]] == list(treatments)
    assert all(j[3] is None for j in jobs[:-2])
    assert jobs[-1][1][-len(treatments):] == list(treatments)
    assert jobs[-1][3] == jobs[-2][3] == ":".join(str(i + 1) for i in range(len(treatments)))
    for prefix, values in sources.items():
        (prefix / "bench").mkdir()
        for arm, value in values.items():
            run = prefix.name + "_" + arm
            (tmp_path / run).mkdir()
            (tmp_path / run / "pilot.log").write_text("".join(
                f"validation-all_g{i} loss at iteration 27500 | lm loss value: {value/100}\n"
                for i in range(8)))
            directory = prefix / "benchmark_small" / run / "pilot_iter27500"
            directory.mkdir(parents=True)
            (directory / "results.json").write_text(json.dumps({
                "n-shot": {"piqa": 0}, "config": {"limit": None},
                "n-samples": {"piqa": {"effective": 100, "original": 100}},
                "results": {"piqa": {"acc_norm,none": value/100}}}))
            (prefix / "bench" / f"{arm}.json").write_text(json.dumps({
                "version": r2_anneal.BENCH_VERSION, "items_sha256": "shared",
                "tasks": {"piqa": {"bpb": value/100, "choice_nll": 0.5, "acc": 0.3, "label": False}}}))
    r2_anneal.report(new, experiment)
    r2_anneal.collect(new, experiment, ["piqa"])
    for filename, column in [("anneal.tsv", "minus_A2"), ("bench.tsv", "minus_A2"),
                             ("benchmark_small/scores.tsv", "delta_vs_A2")]:
        assert all(not (path / filename).exists() for path in sources if path != new)
        with (new / filename).open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert {r["arm"] for r in rows} == {arm for values in sources.values() for arm in values}
        row = next(r for r in rows if r["arm"] == selected)
        assert float(row[column]) == pytest.approx(-0.07)
        if experiment == "c06late2":
            assert float(row[column.replace("A2", "C-rep-half")]) == pytest.approx(0.01)
        if filename == "anneal.tsv":
            assert float(row["minus_C-rep"]) == pytest.approx(-0.04)
            assert float(row["minus_B"]) == pytest.approx(-0.03)
            if experiment == "c06sweep2":
                assert float(row["minus_C-rep-window"]) == pytest.approx(-0.02)
                assert float(row["minus_C-rep-half"]) == pytest.approx(0.01)


def test_phase_archive_only_restores_requested_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "CACHE", tmp_path)
    monkeypatch.setattr(transfer, "RUNS", ["mix_r2_ph_m1_s1234"])
    model = transfer.model(transfer.RUNS[0])
    root = str(model.parent.relative_to(tmp_path))
    files = ["config.json", "model.safetensors", "tokenizer.json", "export_meta.json"]
    rows = [dict(path=str(model.relative_to(tmp_path) / name), bytes=2, mode=0o600, mtime_ns=10**9,
                 sha256=hashlib.sha256(b"{}").hexdigest()) for name in files]
    index = json.dumps(dict(roots=[root], files=rows, directories=[])).encode()
    monkeypatch.setattr(transfer, "INDEX_SHA256", hashlib.sha256(index).hexdigest())
    def download(key, dest, *flags, archive):
        assert archive == transfer.ARCHIVE
        if key == "index.json":
            dest.write_bytes(index)
        else:
            assert key == root + "/" and flags == ("--recursive",)
            (dest / model.name).mkdir()
            for name in files:
                (dest / model.name / name).write_bytes(b"{}")
    monkeypatch.setattr(polaris_archive, "_get", download)
    transfer.restore()
    assert (model / "model.safetensors").read_bytes() == b"{}"


def test_phase_transfer_pairs_and_rejects_incomplete_results(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "OUTPUT", tmp_path)
    counts = {f"mmlu_{i}": 246 for i in range(57)}
    counts.update(mmlu_0=266, race=1045, truthfulqa_mc2=817)
    for i, run in enumerate(transfer.RUNS):
        result = transfer.results(run)
        result.parent.mkdir(parents=True)
        data = {
            "config": {"limit": None, "model_args": {"pretrained": str(transfer.model(run))}},
            "n-shot": dict.fromkeys(counts, 0),
            "n-samples": {t: {"original": n, "effective": n} for t, n in counts.items()},
            "results": {t: {"acc,none": 0.2 + (i / 100 if t == "race" else 0), "sample_len": n}
                        for t, n in zip(transfer.TASKS, (14042, 1045, 817))},
        }
        result.write_text(json.dumps(data))
    transfer.collect()
    original = (tmp_path / "paired.tsv").read_bytes()
    with (tmp_path / "paired.tsv").open() as f:
        rows = {(r["task"], r["seed"]): r for r in csv.DictReader(f, delimiter="\t")}
    assert len(rows) == 16
    assert float(rows["race", "1235"]["ph_m1"]) == pytest.approx(0.23)
    assert float(rows["mean3", "mean"]["bench_minus_m1_pp"]) == pytest.approx(1 / 3)
    assert float(rows["mean3", "1236"]["bench_minus_choice9_pp"]) == pytest.approx(-1 / 3)
    data["n-samples"]["mmlu_0"]["effective"] -= 1
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="incomplete"):
        transfer.collect()
    assert (tmp_path / "paired.tsv").read_bytes() == original


def test_phase_transfer_skips_scheduled_and_finished_models(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "OUTPUT", tmp_path)
    monkeypatch.setattr(transfer.subprocess, "check_output",
                        lambda *a, **kw: "mix-r2-phase-transfer|77|PENDING|afterok:76\n")
    transfer.launch(False)
    first = transfer.results(transfer.RUNS[0])
    first.parent.mkdir(parents=True)
    first.touch()
    read, launched = [], []
    monkeypatch.setattr(transfer, "scores", read.append)
    monkeypatch.setattr(transfer, "collect", lambda: None)
    monkeypatch.setattr(transfer.subprocess, "run", lambda cmd, env, check: launched.append(env))
    monkeypatch.setenv("LIMIT", "5")
    monkeypatch.setenv("NUM_FEWSHOT", "4")
    monkeypatch.setenv("EVAL_DIR", "/wrong")
    transfer.evaluate()
    assert read == transfer.RUNS[:1]
    assert launched[0]["MODEL"].split() == [str(transfer.model(r)) for r in transfer.RUNS[1:]]
    assert not {"LIMIT", "NUM_FEWSHOT", "EVAL_DIR"}.intersection(launched[0])
