"""CPU checks for the Polaris margin follow-up and its scheduler handoffs."""

import shlex
import subprocess
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from ladder.margin import pretrain_data as data
from ladder.margin import run_margin_48h as plan


class Packed:
    """A small sequential sampler with the same pre-shift document reads as GPTDataset."""

    def __init__(self):
        tokens = np.arange(4096 * 8 + 1, dtype=np.int32)
        tokens.flags.writeable = False
        self.dataset = SimpleNamespace(
            sequence_lengths=[len(tokens)],
            get=lambda idx, offset, length: tokens[offset : offset + length],
        )
        self.shuffle_index = np.tile(np.arange(8), 12)
        self.config = SimpleNamespace(add_extra_token_to_sequence=True)
        self.unique_description_hash = data.PUBLIC_CACHE_ID

    def __len__(self):
        return len(self.shuffle_index)

    def __getitem__(self, idx):
        pos = self.shuffle_index[idx] * 4096
        return self.dataset.get(0, offset=pos, length=4097)


def test_refresh_by_absolute_sample_not_read_order(monkeypatch):
    monkeypatch.setattr(data, "SAMPLES", 80)
    fixed, fresh = (data.install(Packed(), c) for c in data.COMBINED)
    restart = data.install(Packed(), "rep10-refresh30")
    old = data.install(Packed(), "noise30")
    assert len(fresh) == len(fixed) == 96
    for i in range(8):
        np.testing.assert_array_equal(fresh[i], old[i])
        np.testing.assert_array_equal(fixed[i], old[i])
    # Read backwards across both the 22k branch boundary (8/10) and other restarts.
    for i in range(79, 7, -1):
        original = fixed.shuffle_index[i]
        np.testing.assert_array_equal(fixed[i], fixed[original])
        np.testing.assert_array_equal(fresh[i], restart[i])
        assert not np.array_equal(fixed[i], fresh[i])
        clean = Packed()[original][:-1].reshape(-1, 128)
        masks = [np.any(x[i][:-1].reshape(-1, 128) != clean, axis=1) for x in (fixed, fresh)]
        np.testing.assert_array_equal(*masks)
        if original < 7:
            j = (i // 8) * 8
            adjacent = j + np.flatnonzero(fixed.shuffle_index[j : j + 8] == original + 1)[0]
            assert fresh[i][-1] == fresh[adjacent][0]


def test_schedule_and_dependencies():
    graph = list(plan.jobs())
    seen, ranks, sft, outputs = {}, {}, set(), set()
    gates = plan.lanes(graph)
    waves = Counter()
    for key, deps, env, cmd in graph:
        assert key not in seen and set(deps) <= seen.keys()
        seen[key] = env
        if key.startswith(("base-", "eval-")):
            assert "--qos=polaris_idle" in cmd and "--gpus-per-node=1" in cmd
            if key in gates:
                assert gates[key] in seen
            if key.startswith("eval-"):
                assert deps == [key[5:]] and env == seen[key[5:]]
            elif deps:
                assert env["RUN"] == seen[deps[0]]["RUN"]
            continue
        assert plan.STD in cmd and "--qos=polaris_idle" not in cmd
        assert all(d in ranks for d in deps)
        ranks[key] = 1 + max((ranks[d] for d in deps), default=0)
        waves[ranks[key]] += 4 if key.startswith("sft-") else 16
        if key.startswith("sft-"):
            sft.add((env["PRETRAIN_RUN"], env["SFT_MARGIN_D"]))
            assert "MARGIN_DATA" not in env and "INIT_SEED" not in env
            if not key.startswith("sft-old-"):
                assert env["PRETRAIN_RUN"] in outputs
        elif key.startswith("decay-"):
            outputs.add(env["RUN"])
            if "BRANCH_PARENT" not in env:
                assert seen[deps[0]]["RUN"] == env["RUN"]
    assert len(seen) == 142 and len(ranks) == 64 and len(gates) == 70
    assert len(outputs) == 22 and len(sft) == 32
    assert len(waves) == 20 and set(waves.values()) == {32}
    assert {run for run, d in sft if d == "0"} == outputs


def test_shell_handoffs(tmp_path, monkeypatch):
    for k in ("BRANCH_PARENT", "INIT_SEED", "MARGIN_DATA", "SBATCH_QOS", "RUN"):
        monkeypatch.setenv(k, "stale")
    env = plan.environment()
    assert "SBATCH_QOS" not in env
    env.update(DRY_RUN="1", VENV="", OUT_ROOT=str(tmp_path))
    jobs = {name: params for name, _, params, _ in plan.jobs()}

    def cmd(name, **options):
        log = subprocess.check_output(
            ["bash", "ladder/train.sh"],
            cwd=plan.REPO,
            text=True,
            env={**env, **jobs[name], **options},
        )
        return shlex.split(log.splitlines()[-1])

    for key in ("decay-A-rep20-R", "decay-B-clean-0"):
        args = cmd(key)
        assert args[args.index("--ckpt-step") + 1] == "22000"
        assert args[args.index("--load") + 1] == jobs[key]["BRANCH_PARENT"]
        assert "--exit-on-missing-checkpoint" in args
        assert ("--token-margin-reverse" in args) == key.endswith("R")
        assert args[args.index("--token-margin") + 1] == ("0" if key.endswith("0") else "0.02")
        dest = tmp_path / "runs" / jobs[key]["RUN"] / "ckpt/tpp50"
        assert args[args.index("--save") + 1] == str(dest)
        dest.mkdir(parents=True)
        (dest / "latest_checkpointed_iteration.txt").write_text("24000")
        resume = cmd(key)
        assert resume[resume.index("--load") + 1] == str(dest) and "--ckpt-step" not in resume
    for key in ("main-C-clean-F", "decay-C-rep20-R"):
        args = cmd(key)
        assert args[args.index("--init-seed") + 1] == "2345"
        assert args[args.index("--seed") + 1] == "1234"
    for condition in data.COMBINED:
        args = cmd(f"decay-D-{condition}-F")
        assert args[:2] == ["-m", "ladder.margin.pretrain_data"]
        assert "--init-seed" not in args
    with pytest.raises(subprocess.CalledProcessError):
        cmd("main-C-clean-F", BRANCH_PARENT="/some/ckpt/main")


def test_simulated_submission_and_retry(tmp_path, monkeypatch):
    graph = list(plan.jobs())
    gates = plan.lanes(graph)
    submitted = {}
    states = {}

    def fake(command, **kwargs):
        if command[0] == "squeue":
            return ""
        if command[0] == "sacct":
            return "".join(f"{job}|{state}\n" for job, state in states.items())
        assert command[0] == "sbatch"
        key = command[command.index("-J") + 1]
        job = str(1000 + len(states))
        submitted[key] = command
        states[job] = "COMPLETED"
        return job

    monkeypatch.setattr(subprocess, "check_output", fake)

    def submit():
        plan.submit_jobs(graph, {}, tmp_path, "", retry_failed=True, afterany=gates)

    submit()
    ids = dict(line.split("\t") for line in (tmp_path / "jobs.tsv").read_text().splitlines())
    assert len(ids) == 142
    for key, deps, _, _ in graph:
        cond = ["afterok:" + ":".join(ids[d] for d in deps)] if deps else []
        if key in gates:
            cond.append("afterany:" + ids[gates[key]])
        assert [v for v in submitted[key] if v.startswith("--dependency")] == (
            ["--dependency=" + ",".join(cond)] if cond else []
        )
    submitted.clear()
    submit()
    assert not submitted
    bad = "eval-sft-D-rep10-fixed30-R-0"
    states[ids[bad]] = "FAILED"
    submit()
    assert list(submitted) == [bad]
    assert not any(v.startswith("--dependency") for v in submitted[bad])


def test_checkpoint_preflight(tmp_path):
    step = tmp_path / "iter_0022000"
    step.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("22000")
    with pytest.raises(ValueError, match="Incomplete"):
        plan.check_input(tmp_path, 22000)
    (step / ".metadata").touch()
    (step / "__0_0.distcp").touch()
    plan.check_input(tmp_path, 22000)
    with pytest.raises(ValueError, match="27500"):
        plan.check_input(tmp_path, 27500)


def test_base_result_requires_exact_export(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(plan, "BASE", tmp_path)
    _, _, env, _ = next(plan.history())
    root = tmp_path / env["RUN"]
    dest = root / "tpp50_iter27500_main"
    dest.mkdir(parents=True)
    (dest / "results.json").write_text("{}")
    tasks = [f"bench{i}" for i in range(18)]
    row = dict(run=env["RUN"], tag="tpp50", iteration=27500, task_set="main", tasks=tasks)
    row.update({"score/" + t: 0.5 for t in tasks})
    (root / "summary.jsonl").write_text(json.dumps(row))
    assert len(plan.base_result(env)) == 18
    assert plan.base_result(dict(env, TAGS="main", ITERS="22000")) is None
    row["limit"] = 5
    (root / "summary.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Unexpected suite"):
        plan.base_result(env)
