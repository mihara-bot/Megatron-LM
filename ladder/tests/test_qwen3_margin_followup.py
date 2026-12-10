"""Exercise the seed-specific training paths and the paired, temperature-controlled analysis."""

import json
import os
import shlex
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from ladder.margin import report_qwen3_margin_followup as report
from ladder.margin import run_qwen3_margin_followup as follow
from ladder.margin import run_qwen3_r2_margin_matrix as legacy


def test_order_and_unique_checkpoints():
    graph = list(follow.jobs("weak"))
    jobs = {}
    for key, parents, env, opts in graph:
        assert key not in jobs and set(parents) <= jobs.keys()
        jobs[key] = (parents, env, opts)
    for phase in ("r2", "r3"):
        prefix = list(follow.jobs(phase))
        assert prefix == graph[:len(prefix)]
    names = set()
    for phase, seeds in [("r2", follow.NEW_SEEDS), ("r3", (1234,))]:
        for seed in seeds:
            for pre in follow.ARMS:
                k = f"{phase}-{seed}-{pre[0]}"
                parents, train, _ = jobs["main-" + k]
                assert parents == (["original-ready"] if phase == "r2" else ["report-r2"])
                assert train["RUN"] not in names
                names.add(train["RUN"])
                for sf in follow.ARMS:
                    parents, env, _ = jobs[f"sft-{k}-{sf[0]}"]
                    assert "tpp50-" + k in parents and env["PRETRAIN_RUN"] == train["RUN"]
                    shell = 'source ladder/sft/common.sh; printf "%s" "$SFT_DIR"'
                    path = subprocess.check_output(["bash", "-ec", shell], cwd=follow.REPO,
                               env={**legacy.environment(), **env}, text=True)
                    assert Path(path).name == follow.run_name(phase, seed, pre, sf)
                    assert path not in names
                    names.add(path)
    assert "report-grid" in jobs["report-r2"][0]
    assert len(jobs["report-grid"][0]) == 56
    assert len(jobs["report-weak"][0]) == 14
    assert {jobs[key][1]["MODEL"] for key in jobs["report-grid"][0]} == {
        str(follow.ROOT / "ckpts" / ("sft" if s else "runs") / legacy.model_name(p, s)
            / "hf" / ("iter_8652" if s else "tpp50_iter27500"))
        for p in legacy.STAGES for s in (None, *legacy.STAGES)
    }


def test_extend_submission_keeps_completed_r2_jobs(tmp_path, monkeypatch):
    submitted = {}

    def scheduler(args, **kwargs):
        if args[0] == "squeue":
            return ""
        if args[0] == "sacct":
            return "\n".join(f"{job_id}|COMPLETED" for job_id in submitted.values())
        assert args[0] == "sbatch"
        name = args[args.index("-J") + 1]
        assert name not in submitted
        submitted[name] = str(1000 + len(submitted))
        return submitted[name]

    monkeypatch.setattr(subprocess, "check_output", scheduler)
    for phase in ("r2", "r3", "r3", "weak"):
        follow.submit_jobs(follow.jobs(phase), {}, tmp_path, "qmf-", retry_failed=True)
        ledger = dict(l.split() for l in (tmp_path / "jobs.tsv").read_text().splitlines())
        assert set(ledger) == {k for k, *_ in follow.jobs(phase)}
        assert all(submitted["qmf-" + name] == job_id for name, job_id in ledger.items())


@pytest.mark.parametrize("rung,seed,fork,end", [("r2", 2345, 22000, 27500), ("r3", 1234, 28000, 35000)])
def test_real_train_commands(tmp_path, rung, seed, fork, end):
    graph = {k: e for k, _, e, _ in follow.jobs()}
    key = f"{rung}-{seed}-r02"
    def command(script, job):
        env = {**legacy.environment(), **graph[job], "VENV": "", "OUT_ROOT": str(tmp_path),
               "SFT_DATA_DIR": str(tmp_path), "DRY_RUN": "1", "SFT_EVAL": "0"}
        out = subprocess.check_output(["bash", script], cwd=follow.REPO, env=env, text=True)
        return shlex.split(out.splitlines()[-1])

    def flag(args, name):
        return args[args.index(name) + 1]

    main = command("ladder/train.sh", "main-" + key)
    branch = command("ladder/train.sh", "tpp50-" + key)
    assert flag(main, "--seed") == flag(branch, "--seed") == str(seed)
    assert flag(main, "--exit-interval") == flag(branch, "--ckpt-step") == str(fork)
    assert flag(branch, "--load") == flag(main, "--save")
    assert flag(branch, "--exit-interval") == str(end)
    (tmp_path / "stats.json").write_text(json.dumps(dict(examples=624, epochs=3, rows_out=1872,
                                        pipeline=dict(examples_per_step=312), seq_len=4096)))
    sft = command("ladder/sft/train_sft.sh", "sft-" + key + "-f02")
    assert flag(sft, "--pretrained-checkpoint") == flag(branch, "--save")
    assert flag(sft, "--train-iters") == "6" and flag(sft, "--seed") == str(seed)
    assert "--token-margin-reverse" in main and "--token-margin-reverse" not in sft


def test_conditional_paths_and_temperature_matching():
    def point(acc, counts):
        return dict(pass_at_1=acc, solution_coverage=0.3), {"common": Counter(counts), "sparse": Counter(x=1)}

    grids = {"zero": {t: point(0.9, {"a": 4}) for t in legacy.TEMPS},
             "r02": {"0.6": point(0.6, {"a": 2, "b": 2})}}
    grids["zero"]["1.2"] = point(0.605, {"a": 4})
    rev, ctl = report.compare_temperatures({}, grids, ["zero"], "r02")
    assert rev["common_boards"] == 1 and rev["different_path_probability"] == pytest.approx(2/3)
    assert ctl["temperature"] == 1.2 and ctl["within_one_percentage_point"]
    assert ctl["different_path_probability"] == 0 and ctl["pass_at_1_gap"] == pytest.approx(0.005)
    assert report.common_probabilities([{}, {}]) == (0, [None, None])


def test_r3_export_and_grid_sweep_use_the_final_checkpoint(tmp_path):
    env = {**legacy.environment(), **follow.training_env("r3", 1234, follow.ARMS[2]),
           "VENV": str(tmp_path), "OUT_ROOT": str(tmp_path), "EVAL_ROOT": str(tmp_path / "evals")}
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "activate").touch()
    # Run the real worker and common.sh, replacing only GPU export and inference.
    bash = bindir / "bash"
    bash.write_text('#!/bin/sh\ncase "$1" in\n'
                    'ladder/sft/export.sh) exit 0 ;;\n'
                    'ladder/sft/eval.sh) echo "$MODEL|$TASKS|$TEMPERATURE|$EVAL_ROOT" ;;\n'
                    '*) exec /bin/bash "$@" ;;\nesac\n')
    bash.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env["PATH"]
    run = tmp_path / "runs" / env["PRETRAIN_RUN"]
    tracker = run / "ckpt/tpp50/latest_checkpointed_iteration.txt"
    tracker.parent.mkdir(parents=True)
    tracker.write_text("27500")
    command = ["/bin/bash", "-ec", legacy.evaluation_body("pretrained", legacy.TEMPS)]
    assert subprocess.run(command, cwd=follow.REPO, env=env, capture_output=True).returncode != 0
    tracker.write_text("35000")
    rows = [l.split("|") for l in subprocess.check_output(command, cwd=follow.REPO, env=env,
                                                          text=True).splitlines()]
    assert {r[0] for r in rows} == {str(run / "hf/tpp50_iter35000")}
    assert rows[1][1:] == ["harp_multi grid_shortest_multi", "0.6", str(tmp_path / "evals/test")]
    assert [(r[1], r[2], r[3]) for r in rows[2:]] == [
        ("grid_shortest_multi", t, str(tmp_path / "evals/fresh")) for t in legacy.TEMPS
    ]


def test_paired_interaction_and_per_seed_variability():
    effects = []
    for seed, rr in [(1234, 0.65), (2345, 0.75)]:
        values = {("zero", "zero"): 0.4, ("r02", "zero"): 0.5, ("zero", "r02"): 0.5,
                  ("r02", "r02"): rr, ("zero", "f02"): 0.45}
        scores = [dict(seed=seed, pretrain=p, sft=s, task="gsm8k", split="original", **{"pass@1": v})
                  for (p, s), v in values.items()]
        paths = {(split, p, s): {"board": Counter(a=4)} for p, s in values for split in ("test", "fresh")}
        effects.extend(report.paired_rows(seed, scores, paths))
    summaries = {r["contrast"]: r for r in report.summarize_pairs(effects) if r["task"] == "gsm8k"}
    assert summaries["reverse_stage_interaction"]["mean_delta"] == pytest.approx(0.10)
    assert summaries["double_reverse_minus_sft_only"]["mean_delta"] == pytest.approx(0.20)
    assert summaries["reverse_stage_interaction"]["seed_sd"] == pytest.approx(0.1 / 2**0.5)
