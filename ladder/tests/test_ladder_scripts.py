"""CPU-only tests for the ladder scripts: train.sh schedule, sweep.sh job graph, launch/chain.sbatch,
analysis/scaling.py.

    python -m pytest ladder/tests -p no:cacheprovider -o addopts=""

No GPU, SLURM or Megatron import needed: train.sh, sweep.sh and chain.sbatch run with DRY_RUN=1 (they
only print the commands), and scaling.py is exercised on fake runs whose TensorBoard files follow a known scaling law.
The scaling.py tests need numpy and scipy (collect also tensorboard) and are skipped without them.
"""
import importlib.util
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CONFIGS = sorted(p.stem for f in ("llama3", "qwen3") for p in (REPO / "ladder/configs").glob(f"{f}_r*.sh"))
FAKE_ENV = {"TRAIN_DATA": "x", "VALID_DATA": "x", "TOKENIZER": "x"}
HEAD_VARS = ("HEAD", "MARGIN_D", "MARGIN_REVERSE", "HEAD_SCALE", "SFN_WEIGHT",
             "RESID", "MHC_RECOMPUTE", "MHC_FUSED", "MHC_TRANSITIONS", "MHC_BLUEPRINT", "MHC_BLUEPRINT_TAG",
             "MHC_BLUEPRINT_PARTS", "MHC_BLUEPRINT_T", "MHC_BLUEPRINT_SHUFFLE", "INIT_SEED", "MHC_PROBE_OUT",
             "EVAL_ONLY", "EVAL_STEP", "SAVE_KEEP")   # head.sh, hc.sh, train.sh; cleared unless a test sets them
VALID_TAG = "lm loss validation"   # what Megatron's torch SummaryWriter writes, spaces included


# ---- helpers ------------------------------------------------------------------------------------
def config_vars(config):
    """The config's variables, as train.sh sees them (LR/MBS defaults included)."""
    out = subprocess.run(
        ["bash", "-c", f"source ladder/configs/{config}.sh; "
                       "echo $N_EFF $GBS $SEQ_LEN $TPP_MAX $SAVE_INTERVAL $EVAL_INTERVAL $NODES; "
                       "echo $BRANCH_TPPS; echo $LR_GRID"],
        cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    keys = ["N_EFF", "GBS", "SEQ_LEN", "TPP_MAX", "SAVE_INTERVAL", "EVAL_INTERVAL", "NODES"]
    v = dict(zip(keys, map(int, out[0].split())))
    v["BRANCH_TPPS"] = [int(t) for t in out[1].split()]
    v["LR_GRID"] = out[2].split()
    return v


def train_cmd(config, out_root, **env):
    """Megatron arguments train.sh would launch, as a list."""
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(out_root), "CONFIG": config, "DRY_RUN": "1",
            **{k: str(v) for k, v in env.items()}}
    for k in ("MODE", "TPP", "STOP_TPP", "LR", "OPT", *HEAD_VARS):
        if k not in env:
            full.pop(k, None)
    res = subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env=full, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return shlex.split(res.stdout.strip().splitlines()[-1])


def train_run(config, out_root, **env):
    """train.sh DRY_RUN result (stdout, stderr, return code) without asserting success."""
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(out_root), "CONFIG": config, "DRY_RUN": "1",
            **{k: str(v) for k, v in env.items()}}
    for k in ("MODE", "TPP", "STOP_TPP", "LR", "OPT", *HEAD_VARS):
        if k not in env:
            full.pop(k, None)
    return subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env=full, capture_output=True, text=True)


def arg(cmd, flag, cast=int):
    return cast(cmd[cmd.index(flag) + 1]) if flag in cmd else None


def run_sweep(**env):
    full = {**os.environ, "DRY_RUN": "1", **{k: str(v) for k, v in env.items()}}
    for k in ("LRS", "UPTO", "QOS", "NODES", "OPT", *HEAD_VARS):
        if k not in env:
            full.pop(k, None)
    return subprocess.run(["bash", "ladder/sweep.sh"], cwd=REPO, env=full, capture_output=True, text=True)


def sbatch_jobs(stderr):
    """Parse the commands sweep.sh prints, "env VAR=value ... sbatch --opt=value ...":
    [{name, nodes, qos, time, dep, export: {VAR: value}}]."""
    jobs = []
    for line in stderr.splitlines():
        words = line.split()
        if not words or words[0] != "env" or "sbatch" not in words:
            continue
        i = words.index("sbatch")
        export = dict(kv.split("=", 1) for kv in words[1:i])
        opts = dict(re.findall(r"--([a-z-]+)=(\S+)", " ".join(words[i + 1:])))
        assert "export" not in opts, "Polaris refuses sbatch --export=ALL,VAR=value"
        dep = opts.get("dependency", "")
        jobs.append({"name": opts["job-name"], "nodes": int(opts["nodes"]), "qos": opts.get("qos"),
                     "time": opts["time"], "dep": dep.removeprefix("afterok:"), "export": export})
    return jobs


# ---- train.sh schedule --------------------------------------------------------------------------
@pytest.mark.parametrize("config", CONFIGS)
def test_train_schedule_invariants(config, tmp_path):
    v = config_vars(config)
    tok = v["GBS"] * v["SEQ_LEN"]
    stable = train_cmd(config, tmp_path)
    e_max = arg(stable, "--train-iters")
    save, retain = arg(stable, "--save-interval"), arg(stable, "--save-retain-interval")
    assert save == v["SAVE_INTERVAL"]
    assert retain % save == 0, "Megatron asserts save_retain_interval % save_interval == 0"
    assert e_max % v["EVAL_INTERVAL"] == 0, "the stable run must validate at its last iteration"
    assert abs(e_max * tok / v["N_EFF"] / v["TPP_MAX"] - 1) < 0.05
    assert arg(stable, "--lr-wsd-decay-iters") == e_max - e_max * 4 // 5
    assert "--exit-signal-handler" in stable, "a preempted run must save before it exits"

    for t in v["BRANCH_TPPS"]:
        br = train_cmd(config, tmp_path, MODE="branch", TPP=t)
        assert "--exit-signal-handler" in br
        start, end = arg(br, "--ckpt-step"), arg(br, "--exit-interval")
        bsave, bretain = arg(br, "--save-interval"), arg(br, "--save-retain-interval")
        # same dataset index as the stable run, so the branch reads the batches the stable run would
        assert arg(br, "--train-iters") == e_max
        assert start == end * 4 // 5 and end * 4 % 5 == 0
        assert start % retain == 0, "the stable run must keep the checkpoint the branch starts from"
        assert end % v["EVAL_INTERVAL"] == 0, "the branch must validate at its exit iteration"
        assert bretain == end and bretain % bsave == 0 and start % bsave == 0 and bsave <= save
        assert arg(br, "--lr-decay-iters") == end and arg(br, "--lr-wsd-decay-iters") == end - start
        assert "--override-opt-param-scheduler" in br
        assert abs(end * tok / v["N_EFF"] / t - 1) < 0.05


def test_train_stop_tpp_exits_at_decay_start(tmp_path):
    stable = train_cmd("llama3_r1", tmp_path)
    stop = train_cmd("llama3_r1", tmp_path, STOP_TPP=20)
    br = train_cmd("llama3_r1", tmp_path, MODE="branch", TPP=20)
    assert arg(stop, "--exit-interval") == arg(br, "--ckpt-step")
    assert arg(stop, "--train-iters") == arg(stable, "--train-iters")   # same data order and schedule
    assert arg(stop, "--lr-wsd-decay-iters") == arg(stable, "--lr-wsd-decay-iters")


def test_mix_r1_config_is_the_r1_tpp20_branch(tmp_path):
    """llama3_mix_r1 (data_mixing proxy): the llama3_r1 model and batch in one WSD run to TPP 20, with the schedule
    of the R1 TPP20 branch (which runs, on its own data order, after a stable run to TPP 100)."""
    mix = train_cmd("llama3_mix_r1", tmp_path, OPT="muon")
    br = train_cmd("llama3_r1", tmp_path, OPT="muon", MODE="branch", TPP=20)
    for flag in ("--num-layers", "--hidden-size", "--ffn-hidden-size", "--num-attention-heads", "--num-query-groups",
                 "--seq-length", "--global-batch-size", "--micro-batch-size", "--lr-warmup-iters"):
        assert arg(mix, flag) == arg(br, flag), flag
    assert arg(mix, "--train-iters") == arg(mix, "--lr-decay-iters") == arg(br, "--lr-decay-iters") == 7000
    assert arg(mix, "--lr-wsd-decay-iters") == arg(br, "--lr-wsd-decay-iters") == 1400
    assert "--exit-interval" not in mix and "--ckpt-step" not in mix
    assert arg(mix, "--lr", float) == 3.4e-3                                    # its own default, not R1's
    assert arg(train_cmd("llama3_mix_r1", tmp_path, OPT="muon", LR="2e-3"), "--lr", float) == 2e-3
    assert arg(train_cmd("llama3_r1", tmp_path, OPT="muon"), "--lr", float) == 1e-3


def test_mix_r2_config_is_the_r2_tpp20_branch(tmp_path):
    """llama3_mix_r2: the same proxy at R2 (data_mixing verification of the RegMix mixtures at a third scale)."""
    mix = train_cmd("llama3_mix_r2", tmp_path, OPT="muon")
    br = train_cmd("llama3_r2", tmp_path, OPT="muon", MODE="branch", TPP=20)
    for flag in ("--num-layers", "--hidden-size", "--ffn-hidden-size", "--num-attention-heads", "--num-query-groups",
                 "--seq-length", "--global-batch-size", "--micro-batch-size", "--lr-warmup-iters"):
        assert arg(mix, flag) == arg(br, flag), flag
    assert arg(mix, "--train-iters") == arg(mix, "--lr-decay-iters") == arg(br, "--lr-decay-iters") == 11000
    assert arg(mix, "--lr-wsd-decay-iters") == arg(br, "--lr-wsd-decay-iters") == 2200
    assert "--exit-interval" not in mix and "--ckpt-step" not in mix
    assert arg(mix, "--lr", float) == 2.1e-3                                    # its own default, not R2's
    assert arg(train_cmd("llama3_mix_r2", tmp_path, OPT="muon", LR="2e-3"), "--lr", float) == 2e-3


def test_train_eval_only(tmp_path):
    """EVAL_ONLY=1 validates the run's own last checkpoint: --skip-train, --load of that checkpoint, no --save; without
    it a run at its target stops before its "== run" line (data_mixing/mix_sweep.sh relies on both)."""
    def header(res):
        assert res.returncode == 0, res.stderr
        m = re.search(r"^== run .* target iteration (\d+),", res.stdout, re.M)
        return int(m.group(1)) if m else None

    target = header(train_run("llama3_r1", tmp_path, RUN="r"))
    ckpt = tmp_path / "runs/r/ckpt/main"
    ckpt.mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text(str(target))
    res = train_run("llama3_r1", tmp_path, RUN="r")
    assert header(res) is None and "nothing to do" in res.stdout
    assert header(train_run("llama3_r1", tmp_path, RUN="r", EVAL_ONLY=1)) == target
    cmd = train_cmd("llama3_r1", tmp_path, RUN="r", EVAL_ONLY=1)
    assert "--skip-train" in cmd and "--save" not in cmd and arg(cmd, "--load", str) == str(ckpt)
    branch = train_cmd("llama3_r1", tmp_path, RUN="r", EVAL_ONLY=1, MODE="branch", TPP=20)
    assert arg(branch, "--load", str) == str(tmp_path / "runs/r/ckpt/tpp20") and "--ckpt-step" not in branch
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(tmp_path), "CONFIG": "llama3_r1", "RUN": "empty", "EVAL_ONLY": "1"}
    res = subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env=full, capture_output=True, text=True)
    assert res.returncode != 0 and "no checkpoint" in res.stderr


def test_train_fork_and_phase_plan(tmp_path):
    """FORK_CKPT / FORK_ITER: a stable run's first start loads another run's checkpoint at that iteration, on its own
    schedule, and later starts resume its own; PHASE_PLAN: data_mixing.pretrain_phase instead of pretrain_gpt.py.
    Both are for MODE=stable only (data_mixing/mix_sweep.sh "fork" and "decay_groups")."""
    parent, own = tmp_path / "runs/p/ckpt/main", tmp_path / "runs/f/ckpt/main"
    fork = dict(OPT="muon", RUN="f", FORK_CKPT=parent, FORK_ITER=5600)
    cmd = train_cmd("llama3_mix_r1", tmp_path, **fork)
    assert arg(cmd, "--load", str) == str(parent) and arg(cmd, "--ckpt-step") == 5600 and "--exit-on-missing-checkpoint" in cmd
    assert arg(cmd, "--save", str) == str(own) and arg(cmd, "--train-iters") == 7000 and cmd[0] == "pretrain_gpt.py"
    assert "--override-opt-param-scheduler" not in cmd and "--exit-interval" not in cmd
    own.mkdir(parents=True)
    (own / "latest_checkpointed_iteration.txt").write_text("6000")
    cmd = train_cmd("llama3_mix_r1", tmp_path, **fork)
    assert arg(cmd, "--load", str) == str(own) and "--ckpt-step" not in cmd
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(tmp_path), "CONFIG": "llama3_mix_r1", "RUN": "g",
            "FORK_CKPT": str(parent), "FORK_ITER": "5600"}
    res = subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env=full, capture_output=True, text=True)
    assert res.returncode != 0 and "no checkpoint at iteration 5600" in res.stderr
    cmd = train_cmd("llama3_mix_r1", tmp_path, OPT="muon", PHASE_PLAN="/x/plan.json")
    assert cmd[:2] == ["-m", "data_mixing.pretrain_phase"]
    res = train_run("llama3_r1", tmp_path, MODE="branch", TPP=20, PHASE_PLAN="/x/plan.json")
    assert res.returncode != 0 and "MODE=stable only" in res.stderr


def test_train_rejects_unknown_branch(tmp_path):
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(tmp_path), "CONFIG": "llama3_r1", "DRY_RUN": "1",
            "MODE": "branch", "TPP": "30"}
    res = subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env=full, capture_output=True, text=True)
    assert res.returncode != 0 and "not in BRANCH_TPPS" in res.stderr


def test_tied_config_differs_from_r1_only_in_tying(tmp_path):
    """llama3_r1_tied is llama3_r1 without --untie-embeddings-and-output-weights and nothing else, so both
    read the same batches (same --train-iters, seed, data) and their validation losses pair."""
    untie = "--untie-embeddings-and-output-weights"
    assert config_vars("llama3_r1_tied")["N_EFF"] == config_vars("llama3_r1")["N_EFF"]
    for env in ({}, {"MODE": "branch", "TPP": 20}, {"MODE": "branch", "TPP": 50}):
        r1 = train_cmd("llama3_r1", tmp_path, OPT="muon", LR="2.8e-3", **env)
        tied = train_cmd("llama3_r1_tied", tmp_path, OPT="muon", LR="2.8e-3", **env)
        assert untie in r1 and untie not in tied
        assert any("/runs/llama3_r1_tied_muon_lr2.8e-3/" in x for x in tied)
        rest = [x.replace("/runs/llama3_r1_tied_", "/runs/llama3_r1_") for x in tied]
        assert rest == [x for x in r1 if x != untie]


def test_tied_config_rejects_margin_head(tmp_path):
    res = train_run("llama3_r1_tied", tmp_path, HEAD="hfn")
    assert res.returncode != 0 and "untied" in res.stderr and "pretrain_gpt.py" not in res.stdout


# ---- LM head + token margin (ladder/configs/head.sh) ----------------------------------------------
HEAD_CASES = [
    ({}, [], ""),
    ({"HEAD": "nfn"}, ["--lm-head-feature-norm", "nfn", "--token-margin", "0"], "_nfn_d0"),
    ({"HEAD": "hfn", "MARGIN_D": "0.02"},
     ["--lm-head-feature-norm", "hfn", "--token-margin", "0.02", "--lm-head-feature-norm-scale", "60"],
     "_hfn_d0.02"),
    ({"HEAD": "sfn", "MARGIN_D": "0.02", "MARGIN_REVERSE": "1"},
     ["--lm-head-feature-norm", "sfn", "--token-margin", "0.02", "--token-margin-reverse",
      "--lm-head-feature-norm-scale", "60", "--soft-feature-norm-weight", "1e-3"],
     "_sfn_rev_d0.02"),
    ({"HEAD": "hfn", "HEAD_SCALE": "40"},
     ["--lm-head-feature-norm", "hfn", "--token-margin", "0", "--lm-head-feature-norm-scale", "40"],
     "_hfn_d0_s40"),
    ({"HEAD": "sfn", "MARGIN_D": "0.05", "SFN_WEIGHT": "1e-2"},
     ["--lm-head-feature-norm", "sfn", "--token-margin", "0.05", "--lm-head-feature-norm-scale", "60",
      "--soft-feature-norm-weight", "1e-2"],
     "_sfn_d0.05_t1e-2"),
]
HEAD_FLAGS = ("--lm-head-feature-norm", "--token-margin", "--token-margin-reverse",
              "--lm-head-feature-norm-scale", "--soft-feature-norm-weight")


def head_flags(cmd):
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] in HEAD_FLAGS:
            out.append(cmd[i])
            if cmd[i] != "--token-margin-reverse":
                out.append(cmd[i + 1])
                i += 1
        i += 1
    return out


@pytest.mark.parametrize("env,flags,tag", HEAD_CASES)
def test_train_head_args_and_run_name(tmp_path, env, flags, tag):
    cmd = train_cmd("llama3_r1", tmp_path, LR="2e-3", **env)
    assert head_flags(cmd) == flags
    run = f"llama3_r1_adamw_lr2e-3{tag}"
    assert arg(cmd, "--save", str) == str(tmp_path / "runs" / run / "ckpt" / "main")
    # a branch forks from the stable run of the same head
    br = train_cmd("llama3_r1", tmp_path, LR="2e-3", MODE="branch", TPP=20, **env)
    assert arg(br, "--load", str) == str(tmp_path / "runs" / run / "ckpt" / "main")
    assert head_flags(br) == flags
    # lr_fit.py keys logs by the plan header: the head tag rides on the optimizer field
    header = train_run("llama3_r1", tmp_path, LR="2e-3", **env).stdout.splitlines()[0]
    assert header.startswith(f"== llama3_r1 + adamw{tag}: N_eff ")


@pytest.mark.parametrize("env", [
    {"MARGIN_D": "0.1"},                                   # margin on the plain head
    {"HEAD": "hfn", "MARGIN_REVERSE": "1"},                # reverse without a margin
    {"HEAD": "xfn"},
    {"HEAD": "hfn", "MARGIN_D": "-1"},
    {"HEAD": "hfn", "HEAD_SCALE": "0"},
    {"HEAD": "sfn", "MARGIN_REVERSE": "2", "MARGIN_D": "0.1"},
])
def test_train_rejects_bad_head(tmp_path, env):
    res = train_run("llama3_r1", tmp_path, **env)
    assert res.returncode != 0 and res.stderr.strip() and "pretrain_gpt.py" not in res.stdout


def test_head_tag_matches_scaling_parse_cmd(tmp_path):
    scaling = load_scaling()   # parse_cmd is stdlib
    for env, _, tag in HEAD_CASES:
        cmd = train_cmd("llama3_r1", tmp_path, OPT="muon", **env)
        path = tmp_path / "cmd.sh"
        path.write_text(shlex.join(cmd))
        assert scaling.parse_cmd(str(path))["opt"] == f"muon{tag}"


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("opt", ["muon", "muon_gu", "muon_ph", "muon_ph_gu"])
def test_muon_splits(config, opt, tmp_path):
    cmd = train_cmd(config, tmp_path, OPT=opt, LR="1e-3")
    assert arg(cmd, "--optimizer", str) == "muon"
    assert "--muon-no-split-qkv" not in cmd
    assert ("--muon-split-qkv-per-head" in cmd) == ("_ph" in opt)
    assert ("--muon-split-gateup" in cmd) == ("_gu" in opt)
    assert f"/{config}_{opt}_lr1e-3/" in arg(cmd, "--save", str)
    path = tmp_path / "cmd.sh"
    path.write_text(shlex.join(cmd))
    assert load_scaling().parse_cmd(str(path))["opt"] == opt


def test_export_dry_run(tmp_path):
    ckpt = tmp_path / "runs" / "llama3_r1_muon_lr2e-3_hfn_d0.02" / "ckpt" / "tpp50"
    ckpt.mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("17500")
    env = {**os.environ, "DRY_RUN": "1", "CONFIG": "llama3_r1", "TOKENIZER": "/tok", "CKPT": str(ckpt),
           "HEAD": "hfn", "MARGIN_D": "0.02"}
    for k in ("ITER", "OUT", "MARGIN_REVERSE", "HEAD_SCALE", "SFN_WEIGHT"):
        env.pop(k, None)
    res = subprocess.run(["bash", "ladder/export/export_hf.sh"], cwd=REPO, env=env, capture_output=True,
                         text=True)
    assert res.returncode == 0, res.stderr
    cmd = shlex.split(res.stdout.strip().splitlines()[-1])
    assert head_flags(cmd)[:2] == ["--lm-head-feature-norm", "hfn"]
    assert arg(cmd, "--load", str) == str(ckpt) and "--ckpt-step" not in cmd
    assert arg(cmd, "--hf-export-dir", str) == str(ckpt.parent.parent / "hf" / "tpp50_iter17500")
    assert arg(cmd, "--tensor-model-parallel-size") == 1


def test_sweep_passes_head():
    res = run_sweep(CONFIG="llama3_r1", LRS="2e-3", UPTO=20, OPT="muon", HEAD="hfn", MARGIN_D="0.02")
    assert res.returncode == 0, res.stderr
    jobs = sbatch_jobs(res.stderr)
    assert len(jobs) == 2
    for j in jobs:
        assert j["export"]["HEAD"] == "hfn" and j["export"]["MARGIN_D"] == "0.02"
        assert "_hfn_d0.02-" in j["name"]
    assert run_sweep(CONFIG="llama3_r1", HEAD="hfn", MARGIN_REVERSE="1").returncode != 0


# ---- sweep.sh -----------------------------------------------------------------------------------
@pytest.mark.parametrize("config", CONFIGS)
def test_sweep_full_grid(config):
    v = config_vars(config)
    res = run_sweep(CONFIG=config)
    assert res.returncode == 0, res.stderr
    jobs = sbatch_jobs(res.stderr)
    assert len(jobs) == len(v["LR_GRID"]) * (1 + len(v["BRANCH_TPPS"]))
    stables = [j for j in jobs if j["export"]["MODE"] == "stable"]
    assert [j["export"]["LR"] for j in stables] == v["LR_GRID"]
    for j in jobs:
        assert j["nodes"] == v["NODES"] and j["qos"] is None
        assert j["export"]["CONFIG"] == config and j["export"]["OPT"] == "adamw"
    for s in stables:
        assert s["dep"] == "" and "STOP_TPP" not in s["export"] and s["time"] == "72:00:00"
        branches = [j for j in jobs if j["dep"] == f"dry:{s['name']}"]
        assert sorted(int(b["export"]["TPP"]) for b in branches) == v["BRANCH_TPPS"]
        for b in branches:
            assert b["export"]["MODE"] == "branch" and b["export"]["LR"] == s["export"]["LR"]


def test_sweep_upto_screen_and_options():
    res = run_sweep(CONFIG="llama3_r3", UPTO=20, LRS="8e-4 1e-3", QOS="polaris_idle", NODES=2, OPT="muon")
    assert res.returncode == 0, res.stderr
    jobs = sbatch_jobs(res.stderr)
    assert len(jobs) == 4                                   # 2 LRs x (stable + TPP20 branch)
    for j in jobs:
        assert j["nodes"] == 2 and j["qos"] == "polaris_idle" and j["export"]["OPT"] == "muon"
    stables = [j for j in jobs if j["export"]["MODE"] == "stable"]
    assert {j["export"]["LR"] for j in stables} == {"8e-4", "1e-3"}
    assert all(j["export"]["STOP_TPP"] == "20" for j in stables)
    assert all(j["export"]["TPP"] == "20" for j in jobs if j["export"]["MODE"] == "branch")


def test_sweep_does_not_leak_config_lr():
    # the config's LR default must not reach the jobs: each job gets exactly one LR, its own
    jobs = sbatch_jobs(run_sweep(CONFIG="llama3_r1", LRS="5e-4").stderr)
    assert {j["export"]["LR"] for j in jobs} == {"5e-4"}


@pytest.mark.parametrize("upto", ["30", "200"])
def test_sweep_rejects_bad_upto(upto):
    res = run_sweep(CONFIG="llama3_r1", UPTO=upto)
    assert res.returncode != 0 and "UPTO" in res.stderr and "sbatch" not in res.stderr


def test_sweep_dry_run_has_no_side_effects():
    before = (REPO / "logs").exists()
    run_sweep(CONFIG="llama3_r1")
    assert (REPO / "logs").exists() == before


# ---- launch/chain.sbatch, launch/job_env.sh -----------------------------------------------------
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_SUBMIT_DIR", "SLURM_JOB_NODELIST", "SLURM_NNODES",
              "SLURM_RESTART_COUNT")


def run_chain(tmp_path, chain_text, **env):
    """chain.sbatch outside SLURM with DRY_RUN=1: every step runs its ENTRY in dry-run mode, in order."""
    chain = tmp_path / "chain.sh"
    chain.write_text(chain_text)
    full = {**os.environ, **FAKE_ENV, "OUT_ROOT": str(tmp_path / "out"), "DRY_RUN": "1", "NNODES": "4",
            "CHAIN": str(chain), "CHAIN_LOGS": str(tmp_path / "logs"), "CHAIN_RETRY_WAIT": "0",
            "PYTHON": sys.executable, **{k: str(v) for k, v in env.items()}}
    for k in ("MODE", "TPP", "STOP_TPP", "LR", "OPT", "CONFIG", "RUN", "NAME", "ENTRY", "MASTER_PORT",
              *HEAD_VARS, *SLURM_VARS):
        if k not in env:
            full.pop(k, None)
    return subprocess.run(["bash", "ladder/launch/chain.sbatch"], cwd=REPO, env=full, capture_output=True,
                          text=True)


def chain_steps(stdout):
    """[{id, name, attempt, rc, cmd}] from a dry-run chain; cmd = the step's last output line, split."""
    steps, cur = [], None
    for line in stdout.splitlines():
        m = re.match(r"== \S+ \S+ step (\S+) (\S+) \(attempt (\d+)\)", line)
        if m:
            cur = {"id": m.group(1), "name": m.group(2), "attempt": int(m.group(3)), "out": []}
            continue
        m = re.match(r"== \S+ \S+ step (\S+) exit (\d+)", line)
        if m and cur is not None:
            out = [o for o in cur.pop("out") if o.strip()]
            cur.update(rc=int(m.group(2)), cmd=shlex.split(out[-1]) if out else [])
            steps.append(cur)
            cur = None
        elif cur is not None:
            cur["out"].append(line)
    return steps


def test_chain_r3_followup_dry_run(tmp_path):
    """The R3 follow-up chain: step order, run names as sweep.sh names the jobs, and STOP_TPP of one step
    not leaking into the next (2.8e-3 must continue to TPP_MAX)."""
    res = run_chain(tmp_path, (REPO / "ladder/chains/llama3_r3_lr_followup.sh").read_text())
    assert res.returncode == 0, res.stdout + res.stderr
    steps = chain_steps(res.stdout)
    assert [s["id"] for s in steps] == ["1", "2", "3", "4", "5"]   # no endpoints yet: no conditional steps
    assert [s["name"] for s in steps] == [
        "llama3_r3-muon-lr4e-3-main", "llama3_r3-muon-lr4e-3-tpp20", "llama3_r3-muon-lr2.8e-3-main",
        "llama3_r3-muon-lr4e-3-main", "llama3_r3-muon-lr4e-3-tpp50"]
    assert all(s["rc"] == 0 and s["cmd"] for s in steps)
    lrs = [arg(s["cmd"], "--lr", float) for s in steps]
    assert lrs == [4e-3, 4e-3, 2.8e-3, 4e-3, 4e-3]
    v = config_vars("llama3_r3")
    e_max = arg(steps[2]["cmd"], "--train-iters")
    assert arg(steps[2]["cmd"], "--exit-interval") is None             # no STOP_TPP left over from step 1
    assert arg(steps[0]["cmd"], "--exit-interval") == 9600              # decay start of TPP20
    assert arg(steps[3]["cmd"], "--exit-interval") == 24000             # decay start of TPP50
    assert all(arg(s["cmd"], "--train-iters") == e_max for s in steps)  # same dataset index everywhere
    assert e_max == 60000 and v["TPP_MAX"] == 100
    assert not (tmp_path / "logs").exists()                              # a dry run writes no logs


def write_qwen3_r3_endpoints(logs, lr_star, k=0.01):
    """Fake final validation losses for qwen3_r3 runs: L_T + k ln(lr / lr*_T)^2, for every grid LR."""
    logs.mkdir(exist_ok=True)
    plan = ["   TPP20         11200      14000       22.02B     20.2",
            "   TPP50         28000      35000       55.05B     50.4",
            "   TPP100        56000      70000      110.10B    100.8"]
    runs = {"tpp20": ("branch", 14000, 2.70), "tpp50": ("branch", 35000, 2.60), "main": ("stable", 70000, 2.55)}
    for lr in ("7e-4", "1e-3", "1.4e-3", "2e-3", "2.8e-3", "4e-3", "5.6e-3"):
        for tag, (mode, end, base) in runs.items():
            loss = base + k * math.log(float(lr) / lr_star[tag]) ** 2
            (logs / f"qwen3_r3-muon-lr{lr}-{tag}-9.0.out").write_text("\n".join(
                [f"== qwen3_r3 + muon: N_eff 1091858944, 1572864 tokens/iter, warmup 500, LR {lr}", *plan,
                 f"== run /o/runs/qwen3_r3_muon_lr{lr}, mode {mode} ({tag}), target iteration {end}, 4 x 8 GPUs",
                 f" validation loss at iteration {end} | lm loss value: {loss:.6E} | lm loss PPL: 1.3E+01 | "])
                + "\n")


def test_chain_qwen3_r3_sweep_dry_run(tmp_path):
    """Without results the sweep stops after the TPP20 stage; each step has the right schedule."""
    res = run_chain(tmp_path, (REPO / "ladder/chains/qwen3_r3_lr_sweep.sh").read_text())
    assert res.returncode == 0, res.stdout + res.stderr
    steps = chain_steps(res.stdout)
    assert [s["id"] for s in steps] == [f"{p}20-{lr}" for lr in ("2e-3", "2.8e-3", "1.4e-3", "4e-3")
                                        for p in ("s", "b")]
    assert "no TPP20 result: stop" in res.stdout
    for s in steps:
        assert arg(s["cmd"], "--train-iters") == 70000
        assert arg(s["cmd"], "--exit-interval") == (11200 if s["id"].startswith("s") else 14000)
    assert not (tmp_path / "logs").exists()


def test_chain_qwen3_r3_sweep_adaptive(tmp_path):
    """lr* 3.6e-3 / 2.6e-3 / 1.9e-3: 4e-3 wins TPP20 at the end of the first points, so 5.6e-3 is added;
    TPP50 runs 2.8e-3 / 4e-3 / 2e-3; TPP100 runs 2e-3 / 2.8e-3, and 1.4e-3 below the better one."""
    pytest.importorskip("numpy")                 # endpoint reads the logs with lr_fit.py
    write_qwen3_r3_endpoints(tmp_path / "logs", {"tpp20": 3.6e-3, "tpp50": 2.6e-3, "main": 1.9e-3})
    res = run_chain(tmp_path, (REPO / "ladder/chains/qwen3_r3_lr_sweep.sh").read_text())
    assert res.returncode == 0, res.stdout + res.stderr
    steps = chain_steps(res.stdout)
    a = [f"{p}20-{lr}" for lr in ("2e-3", "2.8e-3", "1.4e-3", "4e-3", "5.6e-3") for p in ("s", "b")]
    b = [f"{p}-{lr}" for lr in ("2.8e-3", "4e-3", "2e-3") for p in ("s50", "b20", "b50")]
    c = ["s100-2e-3", "s100-2.8e-3", "s100-1.4e-3"]
    assert [s["id"] for s in steps] == a + b + c
    exits = {"s20": 11200, "b20": 14000, "s50": 28000, "b50": 35000, "s100": None}
    for s in steps:
        assert arg(s["cmd"], "--exit-interval") == exits[s["id"].split("-")[0]], s["id"]
        assert arg(s["cmd"], "--lr", float) == float(s["id"].split("-", 1)[1])
    assert "best at TPP20: 4e-3" in res.stdout and "best at TPP50: 2.8e-3" in res.stdout
    assert "best at TPP100: 2e-3" in res.stdout


def test_chain_names_match_sweep_job_names(tmp_path):
    res = run_chain(tmp_path, "export CONFIG=llama3_r1 OPT=muon HEAD=hfn MARGIN_D=0.02\n"
                              "step a - LR=2e-3 MODE=stable STOP_TPP=20\n"
                              "step b a LR=2e-3 MODE=branch TPP=20\n")
    assert res.returncode == 0, res.stdout + res.stderr
    names = [s["name"] for s in chain_steps(res.stdout)]
    sweep = run_sweep(CONFIG="llama3_r1", LRS="2e-3", UPTO=20, OPT="muon", HEAD="hfn", MARGIN_D="0.02")
    assert names == [j["name"] for j in sbatch_jobs(sweep.stderr)]


def test_chain_needs_retry_skip_and_stop(tmp_path):
    calls = tmp_path / "calls"
    stub = tmp_path / "entry.sh"
    stub.write_text(f'echo "$NAME ${{FAIL:-0}}" >> {calls}\nexit ${{FAIL:-0}}\n')
    chain = (f"export ENTRY={stub}\n"
             "step a - NAME=a FAIL=1\n"          # fails twice (1 retry)
             "step b a NAME=b\n"                 # needs a: skipped
             "step c - NAME=c\n"                 # runs; FAIL of step a did not leak
             "step d - NAME=d\n"                 # skip file
             "step e c,a NAME=e\n"               # needs a too: skipped
             "step f c NAME=f\n")
    ctrl = tmp_path / "ctrl"
    (tmp_path / "ctrl.skip-d").touch()
    res = run_chain(tmp_path, chain, CHAIN_CTRL=ctrl)
    assert res.returncode == 1, res.stdout + res.stderr      # step a failed
    assert calls.read_text().split("\n")[:-1] == ["a 1", "a 1", "c 0", "f 0"]
    assert "step b: skipped, step a did not succeed" in res.stdout
    assert "step e: skipped, step a did not succeed" in res.stdout
    assert "step d: skipped" in res.stdout
    assert "succeeded: c f failed: a" in res.stdout
    # stop file: no step starts, clean exit
    calls.unlink()
    (tmp_path / "ctrl.stop").touch()
    res = run_chain(tmp_path, chain, CHAIN_CTRL=ctrl)
    assert res.returncode == 0 and not calls.exists()
    # malformed step arguments fail that step only
    (tmp_path / "ctrl.stop").unlink()
    res = run_chain(tmp_path, f"export ENTRY={stub}\nstep a - NAME=a oops\nstep b - NAME=b\n", CHAIN_CTRL=ctrl)
    assert res.returncode == 1 and "'oops' is not VAR=value" in res.stderr


def test_chain_endpoint_and_below(tmp_path):
    pytest.importorskip("numpy")                 # lr_fit.py imports it
    logs = tmp_path / "logs"
    logs.mkdir()
    header = ["== llama3_r3 + muon: N_eff 933176832, 1572864 tokens/iter, warmup 500, LR 4e-3",
              "   TPP20          9600      12000       18.87B     20.2",
              "   TPP50         24000      30000       47.19B     50.6",
              "   TPP100        48000      60000       94.37B    101.1"]
    val = " validation loss at iteration {} | lm loss value: {} | lm loss PPL: 1.3E+01 | "
    (logs / "llama3_r3-muon-lr4e-3-tpp20-7.0.out").write_text("\n".join(header + [
        "== run /o/runs/llama3_r3_muon_lr4e-3, mode branch (tpp20), target iteration 12000, 4 x 8 GPUs",
        val.format(11000, "2.600000E+00"), val.format(12000, "2.579000E+00")]) + "\n")
    (logs / "llama3_r3-muon-lr4e-3-main-7.1.out").write_text("\n".join(header + [   # not finished yet
        "== run /o/runs/llama3_r3_muon_lr4e-3, mode stable (main), target iteration 60000, 4 x 8 GPUs",
        val.format(24000, "2.700000E+00")]) + "\n")
    res = run_chain(tmp_path, 'L=$(endpoint llama3_r3-muon-lr4e-3-tpp20); echo "L=[$L]"\n'
                              'M=$(endpoint llama3_r3-muon-lr4e-3-main); echo "M=[$M]"\n'
                              'below "$L" 2.5783 1.5e-3 && echo below-with-margin\n'
                              'below "$L" 2.5783 || echo not-below\n'
                              'below "$M" 9 || echo empty-is-not-below\n')
    assert res.returncode == 0, res.stdout + res.stderr
    assert "L=[2.579]" in res.stdout and "M=[]" in res.stdout
    for word in ("below-with-margin", "not-below", "empty-is-not-below"):
        assert word in res.stdout


def test_job_env_defaults():
    def env_of(**env):
        full = {k: v for k, v in os.environ.items()
                if k not in ("TOKENIZER", "DATA_ROOT", "TRAIN_DATA", "VALID_DATA", "VALID_SETS", "OUT_ROOT",
                             "MASTER_ADDR", "MASTER_PORT", "NNODES", "ENTRY", "CONFIG", "VAL_GROUPS", *SLURM_VARS)}
        full.update(env)
        out = subprocess.run(["bash", "-uc", "source ladder/launch/job_env.sh; env"], cwd=REPO, env=full,
                             capture_output=True, text=True, check=True).stdout
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    q = env_of(CONFIG="qwen3_r1")
    assert q["TOKENIZER"] == "/fast/public/tokenizers/qwen3"
    assert q["DATA_ROOT"] == "/fast/public/datasets/megatron_data/qwen3/climbmix_v1_m1"
    assert q["TRAIN_DATA"] == q["DATA_ROOT"] + "/train_merged"
    assert q["VALID_DATA"].endswith("/val_all/val") and "VALID_SETS" not in q
    assert (q["MASTER_ADDR"], q["NNODES"], q["ENTRY"]) == ("localhost", "1", "ladder/train.sh")
    l = env_of(CONFIG="llama3_r3", VAL_GROUPS="1", TOKENIZER="/tok", NNODES="4", SLURM_JOB_ID="20005")
    assert l["TOKENIZER"] == "/tok"
    assert l["DATA_ROOT"] == "/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1"
    assert l["VALID_SETS"] == l["DATA_ROOT"] + "/val_groups/valid_sets.tsv"
    assert l["TRAIN_DATA"] == l["DATA_ROOT"] + "/train_merged"
    assert env_of(CONFIG="llama3_r1", DATA_ROOT="/custom")["TRAIN_DATA"] == "/custom/train_merged"
    assert (l["NNODES"], l["MASTER_PORT"]) == ("4", "20005")


@pytest.mark.parametrize("script", ["ladder/launch/slurm.sbatch", "ladder/launch/chain.sbatch",
                                    "ladder/launch/job_env.sh", "ladder/chains/llama3_r3_lr_followup.sh",
                                    "ladder/chains/qwen3_r3_lr_sweep.sh"])
def test_launch_scripts_parse(script):
    assert subprocess.run(["bash", "-n", script], cwd=REPO).returncode == 0


# ---- analysis/scaling.py ------------------------------------------------------------------------
def load_scaling():
    spec = importlib.util.spec_from_file_location("ladder_scaling", REPO / "ladder/analysis/scaling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TRUE = dict(A=400.0, B=410.0, E=1.8, alpha=0.34, beta=0.28)
LR_STAR = {"llama3_r1": 1.1e-3, "llama3_r2": 9e-4, "llama3_r3": 7.5e-4, "llama3_r4": 7e-4}


def true_loss(n, d, lr=None, lr_star=None):
    loss = TRUE["E"] + TRUE["A"] / n ** TRUE["alpha"] + TRUE["B"] / d ** TRUE["beta"]
    if lr is not None:
        loss += 0.03 * math.log(lr / lr_star) ** 2
    return loss


def write_tagged(tb_dir, items):
    """(tag, step, value) scalars into one event file."""
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    w = EventFileWriter(str(tb_dir))
    for tag_name, step, value in items:
        summ = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag_name, simple_value=value)])
        w.add_event(event_pb2.Event(step=step, wall_time=time.time(), summary=summ))
    w.close()


def write_scalars(tb_dir, points, tag_name=VALID_TAG):
    write_tagged(tb_dir, [(tag_name, step, value) for step, value in points])


def make_run(out_root, config, lr, tag, cmd, end, loss, tag_name=VALID_TAG):
    """A finished (or not) run as train.sh + Megatron leave it: cmd_<tag>_*.sh and tb/<tag>/."""
    run_dir = out_root / "runs" / f"{config}_adamw_lr{lr}"
    (run_dir / "tb" / tag).mkdir(parents=True, exist_ok=True)
    (run_dir / f"cmd_{tag}_20261121-000000.sh").write_text(shlex.join(["pretrain_gpt.py", *cmd]))
    write_scalars(run_dir / "tb" / tag, [(it, loss + 0.3 * (1 - it / end)) for it in range(500, end + 1, 500)],
                  tag_name)


@pytest.fixture(scope="module")
def fake_out_root(tmp_path_factory):
    pytest.importorskip("tensorboard")
    out = tmp_path_factory.mktemp("out_root")
    grids = {"llama3_r1": ["5e-4", "1e-3", "2e-3"], "llama3_r2": ["6e-4", "9e-4", "1.3e-3"],
             "llama3_r3": ["8e-4"], "llama3_r4": ["7e-4"]}
    for config, lrs in grids.items():
        v = config_vars(config)
        for lr in lrs:
            runs = [("main", train_cmd(config, out, LR=lr))]
            runs += [(f"tpp{t}", train_cmd(config, out, LR=lr, MODE="branch", TPP=t)) for t in v["BRANCH_TPPS"]]
            for tag, cmd in runs:
                end = arg(cmd, "--exit-interval") or arg(cmd, "--train-iters")
                d = end * v["GBS"] * v["SEQ_LEN"]
                # one LR validated on several sets (VAL_GROUPS=1): the main set is logged as '-all'
                tag_name = VALID_TAG + ("-all" if (config, lr) == ("llama3_r2", "1.3e-3") else "")
                make_run(out, config, lr, tag, cmd, end, true_loss(v["N_EFF"], d, float(lr), LR_STAR[config]),
                         tag_name)
    # a screening run stopped at the TPP20 decay start (constant LR): must be skipped
    cmd = train_cmd("llama3_r1", out, LR="3e-3", STOP_TPP=20)
    make_run(out, "llama3_r1", "3e-3", "main", cmd, arg(cmd, "--exit-interval"), 2.0)
    # a branch that has not reached its end yet: must be skipped
    cmd = train_cmd("llama3_r2", out, LR="2e-3", MODE="branch", TPP=50)
    run_dir = out / "runs" / "llama3_r2_adamw_lr2e-3"
    (run_dir / "tb" / "tpp50").mkdir(parents=True)
    (run_dir / "cmd_tpp50_20261121-000000.sh").write_text(shlex.join(["pretrain_gpt.py", *cmd]))
    write_scalars(run_dir / "tb" / "tpp50", [(500, 4.0), (1000, 3.9)])
    return out


def test_model_numbers_match_configs(tmp_path):
    sc = load_scaling()
    for config in CONFIGS:
        cmd_file = tmp_path / f"cmd_{config}.sh"
        cmd_file.write_text(shlex.join(["pretrain_gpt.py", *train_cmd(config, tmp_path)]))
        n_eff, fpt = sc.model_numbers(sc.parse_cmd(cmd_file), sc.FAMILY_VOCAB[config.split("_")[0]])
        assert n_eff == config_vars(config)["N_EFF"], config
        if config == "llama3_r1":   # hand count of Megatron's num_floating_point_operations (causal attention)
            fwd = 18 * (4 * 1024 * (1024 + 1024 * 2 / 8) + 2 * 4096 * 1024 + 6 * 1024 * 3584) + 2 * 1024 * 128256
            assert fpt == pytest.approx(3 * fwd)
        if config == "qwen3_r1":    # attention width 16*128 = 2048 != d, 8 KV groups
            fwd = 28 * (4 * 2048 * (768 + 768 * 8 / 16) + 2 * 4096 * 2048 + 6 * 768 * 2304) + 2 * 768 * 151680
            assert fpt == pytest.approx(3 * fwd)


def test_lr_optimum_recovers_vertex():
    pytest.importorskip("numpy")
    sc = load_scaling()
    pts = [(lr, 2.5 + 0.03 * math.log(lr / 8e-4) ** 2) for lr in (3e-4, 6e-4, 1.2e-3, 2.4e-3)]
    lr, loss = sc.lr_optimum(pts)
    assert lr == pytest.approx(8e-4, rel=1e-6) and loss == pytest.approx(2.5, abs=1e-9)
    assert sc.lr_optimum([(1e-3, 2.0), (2e-3, 2.5), (4e-3, 2.0)]) is None   # concave: no optimum


def test_fit_law_recovers_parameters():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    sc = load_scaling()
    N, D = np.meshgrid([3.8e8, 5.9e8, 9.3e8, 1.8e9], [20, 50, 100])
    D = (D * N).ravel()
    N = N.ravel()
    A, B, E, al, be = sc.fit_law(N, D, true_loss(N, D))
    assert E == pytest.approx(TRUE["E"], abs=0.02)
    assert al == pytest.approx(TRUE["alpha"], abs=0.02) and be == pytest.approx(TRUE["beta"], abs=0.02)
    assert np.abs(sc.law((A, B, E, al, be), N, D) - true_loss(N, D)).max() < 1e-3


def test_last_validation_reads_all_tag(tmp_path):
    """A run resumed with VAL_GROUPS=1 logs the main set as '-all' from then on: both tags are read."""
    pytest.importorskip("tensorboard")
    write_tagged(tmp_path, [(VALID_TAG, 500, 3.0), (VALID_TAG, 1000, 2.9), (VALID_TAG + "-all", 1500, 2.8),
                            (VALID_TAG + "-all_computing", 1500, 2.5)])
    sc = load_scaling()
    assert sc.last_validation(str(tmp_path), VALID_TAG) == pytest.approx({500: 3.0, 1000: 2.9, 1500: 2.8})
    assert sc.last_validation(str(tmp_path), VALID_TAG + "-all_computing") == pytest.approx({1500: 2.5})


def load_lr_fit():
    spec = importlib.util.spec_from_file_location("ladder_lr_fit", REPO / "ladder/analysis/lr_fit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lr_fit_reads_only_the_main_validation_set(tmp_path):
    log = tmp_path / "ladder-1.out"
    v = " loss at iteration {} on validation set | lm loss value: {} | lm loss PPL: 1.0E+01 | "
    log.write_text("\n".join([
        "== llama3_r1 + muon: N_eff 376738816, 1048576 tokens/iter, warmup 100, LR 1e-3",
        "== run /o/runs/llama3_r1_muon_lr1e-3, mode stable (main), target iteration 2000",
        " validation" + v.format(500, "3.000000E+00"),                       # one validation set
        " validation-all" + v.format(1000, "2.900000E+00"),                  # VAL_GROUPS=1 after a resume
        " validation-all_science_nature" + v.format(1000, "2.500000E+00"),
        " validation-all_business" + v.format(1500, "2.700000E+00"),
        " validation-0" + v.format(2000, "2.800000E+00"),                    # several sets without names
        " validation-1" + v.format(2000, "2.600000E+00"),
    ]) + "\n")
    info = load_lr_fit().parse_log(str(log))
    assert info["valid"] == {500: 3.0, 1000: 2.9, 2000: 2.8}


def test_train_valid_sets_file(tmp_path):
    sets = tmp_path / "valid_sets.tsv"
    sets.write_text("all\t/d/val_all/val\nall_science_nature\t/d/val_groups/science_nature/val\n"
                    "all_computing\t/d/val_groups/computing/val\n")
    env = {**os.environ, "TRAIN_DATA": "x", "TOKENIZER": "x", "OUT_ROOT": str(tmp_path), "CONFIG": "llama3_r1",
           "DRY_RUN": "1", "VALID_SETS": str(sets)}
    for k in ("VALID_DATA", "VALID_NAMES", "MODE", "TPP", "STOP_TPP", "LR", "OPT", *HEAD_VARS):
        env.pop(k, None)

    def run(**extra):
        return subprocess.run(["bash", "ladder/train.sh"], cwd=REPO, env={**env, **extra},
                              capture_output=True, text=True)

    res = run()
    assert res.returncode == 0, res.stderr
    cmd = shlex.split(res.stdout.strip().splitlines()[-1])
    i, j = cmd.index("--valid-data-path"), cmd.index("--validation-set-names")
    assert cmd[i + 1:i + 4] == ["/d/val_all/val", "/d/val_groups/science_nature/val", "/d/val_groups/computing/val"]
    assert cmd[j + 1:j + 4] == ["all", "all_science_nature", "all_computing"]
    assert cmd[i + 4].startswith("--") and cmd[j + 4].startswith("--") and "--multiple-validation-sets" in cmd

    res = run(VALID_DATA="x")
    assert res.returncode != 0 and "not both" in res.stderr
    res = run(VALID_SETS=str(tmp_path / "missing.tsv"))
    assert res.returncode != 0 and "does not exist" in res.stderr


def test_train_data_weighted_blend(tmp_path):
    def data_args(cmd):
        i = cmd.index("--train-data-path")
        j = next(k for k in range(i + 1, len(cmd)) if cmd[k].startswith("--"))
        return cmd[i + 1:j]

    # one prefix: the Megatron arguments are unchanged
    assert data_args(train_cmd("llama3_r1", tmp_path, TRAIN_DATA="/d/train_merged")) == ["/d/train_merged"]
    # one dataset merged into several files, weighted by token counts
    blend = "10149013319 /d/train_merged_01 9.8e9 /d/train_merged_89"
    assert data_args(train_cmd("llama3_r1", tmp_path, TRAIN_DATA=blend)) == blend.split()
    # several files need weights (unweighted: one epoch only), in "W PREFIX" pairs
    for bad in ("/d/a /d/b", "1 /d/a 2", "/d/a 1 /d/b 2"):
        res = train_run("llama3_r1", tmp_path, TRAIN_DATA=bad)
        assert res.returncode != 0 and "weights required" in res.stderr, bad


def test_collect_lr_fit_end_to_end(fake_out_root, tmp_path):
    pytest.importorskip("scipy")
    script = REPO / "ladder/analysis/scaling.py"
    csv_path = tmp_path / "results.csv"
    res = subprocess.run([sys.executable, str(script), "collect", "--out-root", str(fake_out_root),
                          "--csv", str(csv_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    # 3 + 3 + 1 + 1 LRs, each main + TPP20 + TPP50; the stopped and the unfinished run are skipped
    assert len(rows) == 8 * 3
    assert "llama3_r1_adamw_lr3e-3/main: stopped" in res.stderr
    assert "llama3_r2_adamw_lr2e-3/tpp50: no validation at end" in res.stderr
    for r in rows:
        v = config_vars(r["config"])
        assert int(r["n_eff"]) == v["N_EFF"] and r["opt"] == "adam"
        assert float(r["loss"]) == pytest.approx(
            true_loss(v["N_EFF"], float(r["tokens"]), float(r["lr"]), LR_STAR[r["config"]]), abs=1e-5)

    res = subprocess.run([sys.executable, str(script), "lr", "--csv", str(csv_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "== llama3_r1 / adam" in res.stdout and "best grid lr 1.00e-03" in res.stdout

    fit = subprocess.run([sys.executable, str(script), "fit", "--csv", str(csv_path), "--family", "llama3",
                          "--lr-fit", "--bootstrap", "5"], capture_output=True, text=True)
    assert fit.returncode == 0, fit.stderr
    assert "12 points, 4 model sizes" in fit.stdout
    m = re.search(r"L\(N,D\) = ([\d.]+) \+ \S+ / N\^([\d.]+) \+ \S+ / D\^([\d.]+)", fit.stdout)
    E, al, be = map(float, m.groups())
    # R3/R4 have one LR each, at 8e-4 / 7e-4 vs optima 7.5e-4 / 7e-4: a small, known bias
    assert E == pytest.approx(TRUE["E"], abs=0.05)
    assert al == pytest.approx(TRUE["alpha"], abs=0.03) and be == pytest.approx(TRUE["beta"], abs=0.03)
    errors = [float(x) for x in re.findall(r"error ([+-][\d.]+)", fit.stdout)]
    assert len(errors) == 3 and max(map(abs, errors)) < 0.01   # hold-out: predict R4 from R1-R3


def test_fit_refuses_too_few_sizes(tmp_path):
    pytest.importorskip("scipy")
    csv_path = tmp_path / "r.csv"
    sc = load_scaling()
    with open(csv_path, "w") as fh:
        fh.write(",".join(sc.FIELDS) + "\n")
        for k, n in enumerate((3.8e8, 5.9e8), 1):
            for tpp in (20, 50, 100):
                row = dict.fromkeys(sc.FIELDS, 0)
                row.update(run="r", tag=f"tpp{tpp}", config=f"llama3_r{k}", opt="adam", lr=1e-3, n_eff=n,
                           tokens=n * tpp, tpp=tpp, flops_per_token=6 * n, loss=true_loss(n, n * tpp))
                fh.write(",".join(str(row[k]) for k in sc.FIELDS) + "\n")
    res = subprocess.run([sys.executable, str(REPO / "ladder/analysis/scaling.py"), "fit", "--csv", str(csv_path)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "at least 3 model sizes" in res.stderr


def test_fit_leaves_out_rung_variants(tmp_path):
    """A variant of a rung (llama3_r1_tied: same N_eff, another model) must not enter the scaling-law fit."""
    pytest.importorskip("scipy")
    csv_path = tmp_path / "r.csv"
    sc = load_scaling()
    with open(csv_path, "w") as fh:
        fh.write(",".join(sc.FIELDS) + "\n")
        sizes = [(f"llama3_r{k}", n) for k, n in enumerate((3.8e8, 5.9e8, 9.3e8, 1.8e9), 1)]
        for config, n in sizes + [("llama3_r1_tied", 3.8e8)]:
            for tpp in (20, 50, 100):
                loss = true_loss(n, n * tpp) + (1.0 if config.endswith("_tied") else 0.0)
                row = dict.fromkeys(sc.FIELDS, 0)
                row.update(run="r", tag=f"tpp{tpp}", config=config, opt="adam", lr=1e-3, n_eff=n,
                           tokens=n * tpp, tpp=tpp, flops_per_token=6 * n, loss=loss)
                fh.write(",".join(str(row[k]) for k in sc.FIELDS) + "\n")
    res = subprocess.run([sys.executable, str(REPO / "ladder/analysis/scaling.py"), "fit", "--csv", str(csv_path),
                          "--family", "llama3", "--bootstrap", "0"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "left out (not a rung): llama3_r1_tied" in res.stdout and "12 points, 4 model sizes" in res.stdout
    m = re.search(r"L\(N,D\) = ([\d.]+) \+ \S+ / N\^([\d.]+) \+ \S+ / D\^([\d.]+)", res.stdout)
    E, al, be = map(float, m.groups())
    assert E == pytest.approx(TRUE["E"], abs=0.02) and al == pytest.approx(TRUE["alpha"], abs=0.02)


# ---- residual connection: Pre-Norm / mHC / DA-mHC (ladder/configs/hc.sh) --------------------------
HC_CASES = [
    ({}, [], ""),
    ({"RESID": "ihc4"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "4", "--mhc-connection-variant", "ihc",
      "--use-fused-mhc"], "_ihc4"),
    ({"RESID": "ihc3", "MHC_FUSED": "0", "MHC_RECOMPUTE": "1"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "3", "--mhc-connection-variant", "ihc",
      "--recompute-granularity", "selective", "--recompute-modules", "mhc"], "_ihc3"),
    ({"RESID": "mhc4"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "4", "--use-fused-mhc"], "_mhc4"),
    ({"RESID": "mhc3", "MHC_FUSED": "0"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "3"], "_mhc3"),
    ({"RESID": "da_middle"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "4", "--mhc-depth-layout", "middle",
      "--use-fused-mhc"],
     "_da_middle"),
    ({"RESID": "da_spread", "MHC_RECOMPUTE": "1"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "4", "--mhc-depth-layout", "spread",
      "--recompute-granularity", "selective", "--recompute-modules", "mhc", "--use-fused-mhc"],
     "_da_spread"),
] + [
    ({"RESID": f"da_spread{offset}"},
     ["--enable-mhc-connections", "--mhc-num-residual-streams", "4", "--mhc-depth-layout",
      f"spread{offset}", "--use-fused-mhc"], f"_da_spread{offset}")
    for offset in (0, 4, 8, 12)
]
HC_FLAGS = ("--mhc-connection-variant", "--enable-mhc-connections", "--mhc-num-residual-streams", "--mhc-depth-layout",
            "--recompute-granularity", "--recompute-modules", "--use-fused-mhc")


def hc_flags(cmd):
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] in HC_FLAGS:
            out.append(cmd[i])
            if cmd[i] not in ("--enable-mhc-connections", "--use-fused-mhc"):
                out.append(cmd[i + 1])
                i += 1
        i += 1
    return out


@pytest.mark.parametrize("config", ["llama3_r2", "qwen3_r2"])
@pytest.mark.parametrize("env,flags,tag", HC_CASES)
def test_train_resid_args_and_run_name(tmp_path, config, env, flags, tag):
    base = train_cmd(config, tmp_path, OPT="muon", LR="2e-3")
    cmd = train_cmd(config, tmp_path, OPT="muon", LR="2e-3", **env)
    assert hc_flags(cmd) == flags
    run = f"{config}_muon_lr2e-3{tag}"
    assert arg(cmd, "--save", str) == str(tmp_path / "runs" / run / "ckpt" / "main")
    # Same schedule, data and seed as Pre-Norm: only the residual flags differ.
    arm = [a for a in cmd if run not in a]
    if flags:
        i = arm.index(flags[0])
        assert arm[i:i + len(flags)] == flags
        del arm[i:i + len(flags)]
    assert arm == [a for a in base if f"{config}_muon_lr2e-3" not in a]
    header = train_run(config, tmp_path, OPT="muon", LR="2e-3", **env).stdout.splitlines()[0]
    assert header.startswith(f"== {config} + muon{tag}: N_eff ")


@pytest.mark.parametrize("env", [
    {"RESID": "ihc1"},
    {"RESID": "ihc4", "MHC_BLUEPRINT": "/tmp/example.json", "MHC_BLUEPRINT_TAG": "test"},
    {"RESID": "ihc4", "EVAL_ONLY": "1", "MHC_PROBE_OUT": "/tmp/probe"},
    {"RESID": "da_sideways"},
    {"RESID": "da_spread6"},
    {"RESID": "mhc"},
    {"MHC_RECOMPUTE": "1"},                     # recompute without mHC
    {"RESID": "mhc4", "MHC_FUSED": "2"},
    {"MHC_FUSED": "1"},                         # fused without mHC
])
def test_train_rejects_bad_resid(tmp_path, env):
    res = train_run("llama3_r2", tmp_path, **env)
    assert res.returncode != 0 and res.stderr.strip() and "pretrain_gpt.py" not in res.stdout


def test_sweep_passes_resid():
    res = run_sweep(CONFIG="llama3_r2", OPT="muon", LRS="2e-3", UPTO="20", RESID="da_back")
    assert res.returncode == 0, res.stderr
    jobs = sbatch_jobs(res.stderr)
    assert [j["name"] for j in jobs] == ["llama3_r2-muon-lr2e-3_da_back-main", "llama3_r2-muon-lr2e-3_da_back-tpp20"]
    assert all(j["export"]["RESID"] == "da_back" for j in jobs)


def _chain_dry_run(tmp_path, chain, **env):
    full = {**os.environ, "DRY_RUN": "1", "NNODES": "2", "CHAIN": chain, "OUT_ROOT": str(tmp_path),
            **FAKE_ENV, **env}
    for k in ("LR", "MODE", "TPP", "STOP_TPP", "RUN", "NAME", *HEAD_VARS):
        if k not in env:
            full.pop(k, None)
    return subprocess.run(["bash", "ladder/launch/chain.sbatch"], cwd=REPO, env=full, capture_output=True,
                          text=True)


def test_dahc_chain_never_touches_the_baseline(tmp_path):
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_r2.sh", FAMILY="qwen3", UPTO="50")
    assert res.returncode == 0, res.stderr
    runs = re.findall(r"== run (\S+), mode (\w+) \((\w+)\), target iteration (\d+)", res.stdout)
    arms = ["mhc4", "mhc3", "da_front", "da_middle", "da_back", "da_spread"]
    expect = []
    for a in arms:
        expect += [("main", "22000"), ("tpp20", "11000"), ("tpp50", "27500")]
    assert [(t, it) for _, _, t, it in runs] == expect
    names = {os.path.basename(r) for r, *_ in runs}
    assert names == {f"qwen3_r2_muon_lr2e-3_{a}" for a in arms}


def test_dahc_chain_uses_config_mbs_with_fused_mhc(tmp_path):
    for family in ("qwen3", "llama3"):
        res = _chain_dry_run(
            tmp_path, "ladder/chains/dahc_r2.sh", FAMILY=family, UPTO="20", ARMS="mhc4"
        )
        assert res.returncode == 0, res.stderr
        cmds = [shlex.split(l) for l in res.stdout.splitlines() if l.startswith("pretrain_gpt.py")]
        assert len(cmds) == 2 and all(arg(c, "--micro-batch-size") == 8 for c in cmds)
        assert all("--use-fused-mhc" in c for c in cmds)


def test_dahc_chain_prenorm_only_where_no_checkpoints_exist(tmp_path):
    for family, lr, ok in (("qwen3", "2e-3", True), ("qwen3", "2.8e-3", True), ("qwen3", "4e-3", False),
                           ("llama3", "2e-3", False), ("llama3", "2.8e-3", False)):
        res = _chain_dry_run(tmp_path, "ladder/chains/dahc_r2.sh", FAMILY=family, DAHC_LR=lr, ARMS="prenorm")
        assert (res.returncode == 0) == ok, (family, lr, res.stderr)
        assert (f"runs/{family}_r2_muon_lr{lr}," in res.stdout) == ok


def _kept(retain, start, target, save):
    """Regular checkpoints left on disk by a job from `start` to `target` (Megatron deletes the previous
    checkpoint at each save unless it is a multiple of the retain interval)."""
    kept, prev = [], start
    for it in range(start + save, target + 1, save):
        if prev and prev % retain == 0:
            kept.append(prev)
        prev = it
    return kept + [prev]


@pytest.mark.parametrize("config", CONFIGS)
def test_train_save_keep_starts(config, tmp_path):
    v = config_vars(config)
    save = v["SAVE_INTERVAL"]
    starts = [arg(train_cmd(config, tmp_path, MODE="branch", TPP=t), "--ckpt-step") for t in v["BRANCH_TPPS"]]
    full = train_cmd(config, tmp_path)
    e_max = arg(full, "--train-iters")
    s_max = e_max - arg(full, "--lr-wsd-decay-iters")
    tracker = tmp_path / "runs" / Path(arg(full, "--save", str)).parents[1].name / "ckpt/main"
    tracker.mkdir(parents=True)

    def retain(latest, **env):
        (tracker / "latest_checkpointed_iteration.txt").write_text(str(latest))
        got = arg(train_cmd(config, tmp_path, SAVE_KEEP="starts", **env), "--save-retain-interval")
        assert got > 0 and got % save == 0, "Megatron asserts save_retain_interval % save_interval == 0"
        return got

    # In one go, in two stages (STOP_TPP, then on), or resumed anywhere: no decay start that is still needed goes.
    last = max(v["BRANCH_TPPS"])
    stop = arg(train_cmd(config, tmp_path, STOP_TPP=last), "--exit-interval")
    assert stop == max(starts)
    for first in range(0, s_max, save):
        kept = _kept(retain(first), first, e_max, save)
        assert all(s in kept for s in [*starts, s_max] if s >= max(first, 1))
        if first < stop:
            kept = _kept(retain(first, STOP_TPP=last), first, stop, save)
            assert all(s in kept for s in starts if s >= max(first, 1))
    assert retain(stop) >= arg(full, "--save-retain-interval")   # never keeps more than the default
    if config == "qwen3_r2":
        assert _kept(retain(0, STOP_TPP=50), 0, 22000, 2200) == [8800, 17600, 22000]
        assert _kept(retain(22000), 22000, 55000, 2200) == [22000, 44000, 55000]
    assert train_run(config, tmp_path, SAVE_KEEP="few").returncode != 0


def _submit_qwen3(tmp_path, **env):
    full = {k: v for k, v in os.environ.items() if k not in ("STAGES", "ARMS_A", "ARMS_B", "AFTER", "EVAL", "TASK_SET")}
    full.update({"DRY_RUN": "1", "OUT_ROOT": str(tmp_path), **env})
    res = subprocess.run(["bash", "ladder/DAHC/submit_qwen3.sh"], cwd=REPO, env=full, capture_output=True, text=True)
    jobs = {}
    for line in res.stderr.splitlines():
        if line.startswith("+ "):
            dep = re.search(r"--dependency=(\S+)", line)
            jobs[re.search(r" -J (\S+)", line).group(1)] = (line, dep and dep.group(1).replace("\\", ""))
    return res, jobs


def test_submit_qwen3_plan(tmp_path):
    # Filters and settings left in the shell must not reach the evals.
    res, jobs = _submit_qwen3(tmp_path, CHAINS="r2-plain", STEPS="eval", TAGS="tpp20", LR="1e-3")
    assert res.returncode == 0, res.stderr
    chains = {"A": ["prenorm", "mhc4", "da_middle", "da_back"], "B": ["mhc3", "da_front", "da_spread"]}
    assert len(jobs) == 4 + 2 * 2 * 7
    assert all(name.startswith("dahc-q2-") for name in list(jobs)[:4])   # training first: lower job ids go first
    for c, arms in chains.items():
        s50, s100 = f"dahc-q2-{c}-tpp50", f"dahc-q2-{c}-tpp100"
        for name, upto in ((s50, 50), (s100, 100)):
            words = shlex.split(jobs[name][0])
            assert f"ARMS={' '.join(arms)}" in words and f"UPTO={upto}" in words
            assert {"FAMILY=qwen3", "DAHC_LR=2.8e-3", "SAVE_KEEP=starts", "--nodes=2"} <= set(words)
        assert jobs[s50][1] is None
        assert jobs[s100][1] == f"afterok:{s50}"   # no eval between two stages: the nodes pass on at once
        for a in arms:
            run = "qwen3_r2_muon_lr2.8e-3" + ("" if a == "prenorm" else f"_{a}")
            for train, suffix, tags in ((s50, "", ["tpp20", "tpp50"]), (s100, "-tpp100", ["main"])):
                line, dep = jobs[f"pre-export-q2-{a}{suffix}"]
                assert dep == f"afterok:{train},after:dahc-q2-A-tpp100:dahc-q2-B-tpp100"
                assert f"TAGS={' '.join(tags)} " in line and f"RESID={a} " in line
                line, dep = jobs[f"lm-eval-q2-{a}{suffix}"]
                assert dep == f"afterok:pre-export-q2-{a}{suffix}" and "--kill-on-invalid-dep=yes" in line
                assert "MODEL=" + " ".join(f"{tmp_path}/runs/{run}/hf/{t}_iter*" for t in tags) + " " in line
                assert "LR=2.8e-3 " in line and "TASK_SET=main " in line


def test_submit_qwen3_options(tmp_path):
    res, jobs = _submit_qwen3(tmp_path, STAGES="100", ARMS_A="mhc4", ARMS_B="", EVAL="0", AFTER="12:34")
    assert res.returncode == 0 and list(jobs) == ["dahc-q2-A-tpp100"]
    assert jobs["dahc-q2-A-tpp100"][1] == "afterany:12:34"
    res, jobs = _submit_qwen3(tmp_path, STAGES="50", ARMS_A="", ARMS_B="mhc3")
    assert res.returncode == 0
    assert jobs["pre-export-q2-mhc3"][1] == "afterok:dahc-q2-B-tpp50,after:dahc-q2-B-tpp50"
    res, jobs = _submit_qwen3(tmp_path, STAGES="50", ARMS_A="da_spread0 da_spread4", ARMS_B="da_spread8 da_spread12")
    assert res.returncode == 0, res.stderr
    for offset in (0, 4, 8, 12):
        assert f"RESID=da_spread{offset} " in jobs[f"pre-export-q2-da_spread{offset}"][0]
    for bad in ({"STAGES": "20"}, {"AFTER": "x"}, {"ARMS_A": "mhc9"}, {"ARMS_A": "mhc3"}, {"EVAL": "2"}):
        res, jobs = _submit_qwen3(tmp_path, **bad)
        assert res.returncode != 0 and not jobs and res.stderr.strip(), bad


def test_dahc_smoke_chain_uses_fresh_run_dirs(tmp_path):
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_smoke.sh", FAMILY="llama3")
    assert res.returncode == 0, res.stderr
    runs = [os.path.basename(r) for r in re.findall(r"== run (\S+),", res.stdout)]
    assert len(runs) == 7 and all(r.endswith("_dahcsmoke") for r in runs)
    assert res.stdout.count("--exit-interval 60") == 7


# ---- DA-mHC blueprints, learned transitions, seed control, probes (ladder/DAHC/README.md) -------------
BP_CASES = [
    ({"RESID": "da_front", "MHC_TRANSITIONS": "learned"}, ["--mhc-learned-transitions"], "_da_front_lt"),
    ({"RESID": "da_front", "MHC_BLUEPRINT": "/b/bp.json", "MHC_BLUEPRINT_TAG": "x22k"},
     ["--mhc-blueprint-path", "/b/bp.json"], "_da_front_bpx22k"),
    ({"RESID": "mhc4", "MHC_BLUEPRINT": "/b/bp.json", "MHC_BLUEPRINT_TAG": "m", "MHC_BLUEPRINT_PARTS": "gates",
      "MHC_BLUEPRINT_T": "0.5", "MHC_BLUEPRINT_SHUFFLE": "3"},
     ["--mhc-blueprint-path", "/b/bp.json", "--mhc-blueprint-parts", "gates", "--mhc-blueprint-temperature", "0.5",
      "--mhc-blueprint-shuffle-seed", "3"], "_mhc4_bpm-gates-t0.5-sh3"),
    ({"RESID": "da_spread", "MHC_TRANSITIONS": "learned", "MHC_BLUEPRINT": "/b/bp.json", "MHC_BLUEPRINT_TAG": "s",
      "MHC_BLUEPRINT_PARTS": "res"},
     ["--mhc-learned-transitions", "--mhc-blueprint-path", "/b/bp.json", "--mhc-blueprint-parts", "res"],
     "_da_spread_lt_bps-res"),
]
BP_FLAGS = {"--mhc-learned-transitions": 0, "--mhc-blueprint-path": 1, "--mhc-blueprint-parts": 1,
            "--mhc-blueprint-temperature": 1, "--mhc-blueprint-shuffle-seed": 1}


@pytest.mark.parametrize("env,flags,tag", BP_CASES)
def test_train_blueprint_and_transition_args(tmp_path, env, flags, tag):
    cmd = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", **env)
    got = []
    for i, a in enumerate(cmd):
        if a in BP_FLAGS:
            got += cmd[i:i + 1 + BP_FLAGS[a]]
    assert got == flags
    run = f"llama3_r2_muon_lr2e-3{tag}"
    assert arg(cmd, "--save", str) == str(tmp_path / "runs" / run / "ckpt" / "main")
    # Same schedule, data and seed as the plain arm: only these flags and the run directory differ.
    plain = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", RESID=env["RESID"])
    strip = lambda c: [a for a in c if "llama3_r2_muon_lr2e-3" not in a and a not in flags]
    assert strip(cmd) == strip(plain)


@pytest.mark.parametrize("env", [
    {"RESID": "mhc4", "MHC_TRANSITIONS": "learned"},          # no width change
    {"RESID": "da_front", "MHC_TRANSITIONS": "maybe"},
    {"RESID": "da_front", "MHC_BLUEPRINT": "/b.json"},         # no tag
    {"RESID": "da_front", "MHC_BLUEPRINT": "/b.json", "MHC_BLUEPRINT_TAG": "a/b"},
    {"RESID": "da_front", "MHC_BLUEPRINT": "/b.json", "MHC_BLUEPRINT_TAG": "a", "MHC_BLUEPRINT_PARTS": "pre"},
    {"RESID": "da_front", "MHC_BLUEPRINT": "/b.json", "MHC_BLUEPRINT_TAG": "a", "MHC_BLUEPRINT_SHUFFLE": "x"},
    {"RESID": "da_front", "MHC_BLUEPRINT_TAG": "a"},           # tag without blueprint
    {"MHC_BLUEPRINT": "/b.json", "MHC_BLUEPRINT_TAG": "a"},    # Pre-Norm
    {"RESID": "da_front", "INIT_SEED": "0"},
    {"RESID": "da_front", "MHC_PROBE_OUT": "/p"},              # probe without EVAL_ONLY
    {"RESID": "da_front", "MHC_PROBE_OUT": "/p", "EVAL_ONLY": "1", "MHC_FUSED": "1"},
    {"MHC_PROBE_OUT": "/p", "EVAL_ONLY": "1"},                 # probe of Pre-Norm
])
def test_train_rejects_bad_blueprint_settings(tmp_path, env):
    res = train_run("llama3_r2", tmp_path, OPT="muon", LR="2e-3", **env)
    assert res.returncode != 0 and res.stderr.strip() and "pretrain_gpt.py" not in res.stdout


def test_train_init_seed_keeps_the_data_seed(tmp_path):
    base = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", RESID="da_front")
    cmd = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", RESID="da_front", INIT_SEED="4321")
    assert arg(cmd, "--seed") == arg(base, "--seed") == 1234 and arg(cmd, "--init-seed") == 4321
    assert "--init-seed" not in base
    assert arg(cmd, "--save", str).endswith("runs/llama3_r2_muon_lr2e-3_da_front_is4321/ckpt/main")


def test_train_probe_mode(tmp_path):
    out = tmp_path / "probe"
    cmd = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", RESID="da_front", MODE="branch", TPP="20",
                    EVAL_ONLY="1", EVAL_STEP="11000", MHC_PROBE_OUT=str(out))
    assert cmd[:2] == ["-m", "ladder.DAHC.mhc_probe"]
    assert "--use-fused-mhc" not in cmd and "--skip-train" in cmd
    run = tmp_path / "runs" / "llama3_r2_muon_lr2e-3_da_front"
    assert arg(cmd, "--load", str) == str(run / "ckpt" / "tpp20") and arg(cmd, "--ckpt-step") == 11000
    assert arg(cmd, "--tensorboard-dir", str) == str(out / "tb")
    # A plain EVAL_ONLY run keeps validating the last checkpoint with the normal entry point.
    plain = train_cmd("llama3_r2", tmp_path, OPT="muon", LR="2e-3", RESID="da_front", EVAL_ONLY="1")
    assert plain[0] == "pretrain_gpt.py" and "--ckpt-step" not in plain


def test_dahc_arm_chain(tmp_path):
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_arm.sh", NNODES="1", RESID="da_front",
                         MHC_TRANSITIONS="learned", INIT_SEED="7")
    assert res.returncode == 0, res.stderr
    runs = re.findall(r"== run (\S+), mode (\w+) \((\w+)\), target iteration (\d+)", res.stdout)
    assert [(os.path.basename(r), t, it) for r, _, t, it in runs] == [
        ("llama3_r2_muon_lr2e-3_da_front_lt_is7", "main", "8800"),
        ("llama3_r2_muon_lr2e-3_da_front_lt_is7", "tpp20", "11000")]
    assert "step main llama3_r2-muon-lr2e-3_da_front_lt_is7-main" in res.stdout


def test_dahc_probe_chain(tmp_path):
    probes = ("da_front/main_22000:RESID=da_front,MODE=stable,EVAL_STEP=22000 "
              "mhc4/tpp20_11000:RESID=mhc4,MODE=branch,TPP=20,EVAL_STEP=11000")
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_probe.sh", NNODES="1", PROBES=probes,
                         PROBE_ROOT=str(tmp_path / "pr"))
    assert res.returncode == 0, res.stderr
    assert re.findall(r"step p\d (probe-\S+)", res.stdout) == ["probe-da_front-main_22000", "probe-mhc4-tpp20_11000"]
    cmds = [shlex.split(l) for l in res.stdout.splitlines() if l.startswith("-m ladder.DAHC.mhc_probe")]
    assert [(arg(c, "--load", str).split("/")[-3:], arg(c, "--ckpt-step")) for c in cmds] == [
        (["llama3_r2_muon_lr2e-3_da_front", "ckpt", "main"], 22000),
        (["llama3_r2_muon_lr2e-3_mhc4", "ckpt", "tpp20"], 11000)]
    assert [arg(c, "--tensorboard-dir", str) for c in cmds] == [
        str(tmp_path / "pr/da_front/main_22000/tb"), str(tmp_path / "pr/mhc4/tpp20_11000/tb")]


def test_dahc_short_teacher_chain(tmp_path):
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_short_teacher.sh", NNODES="1", RESID="da_front",
                         PROBE_ROOT=str(tmp_path / "pr"))
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    train = [shlex.split(l) for l in lines if l.startswith("pretrain_gpt.py")]
    probe = [shlex.split(l) for l in lines if l.startswith("-m ladder.DAHC.mhc_probe")]
    assert len(train) == 1 and arg(train[0], "--exit-interval") == 2200
    assert arg(train[0], "--save", str).endswith("runs/llama3_r2_muon_lr2e-3_da_front_short2200/ckpt/main")
    assert len(probe) == 1 and arg(probe[0], "--ckpt-step") == 2200
    assert arg(probe[0], "--tensorboard-dir", str) == str(tmp_path / "pr/da_front-short2200/main_2200/tb")
    # A finished teacher is not trained again (--exit-interval would go on to 4400): straight to the probe.
    ckpt = tmp_path / "runs/llama3_r2_muon_lr2e-3_da_front_short2200/ckpt/main/iter_0002200"
    ckpt.mkdir(parents=True)
    res = _chain_dry_run(tmp_path, "ladder/chains/dahc_short_teacher.sh", NNODES="1", RESID="da_front",
                         PROBE_ROOT=str(tmp_path / "pr"))
    assert res.returncode == 0 and "step teacher" not in res.stdout and "step probe" in res.stdout


def test_submit_blueprint_dry_run(tmp_path):
    runs = tmp_path / "runs"
    for resid in ("da_front", "mhc4", "mhc3"):
        for it in (4400, 8800, 22000):
            (runs / f"llama3_r2_muon_lr2e-3_{resid}/ckpt/main/iter_{it:07d}").mkdir(parents=True)
    env = {**os.environ, "DRY_RUN": "1", "OUT_ROOT": str(tmp_path)}
    res = subprocess.run(["bash", "ladder/DAHC/submit_blueprint.sh"], cwd=REPO, env=env, capture_output=True,
                         text=True)
    assert res.returncode == 0, res.stderr
    jobs = [l for l in res.stderr.splitlines() if l.startswith("+ ")]
    names = [re.search(r" -J (\S+)", j).group(1) for j in jobs]
    assert names == ["dahc-probe-teach", "dahc-probe-diag", "dahc-short-da_front"] + [
        f"dahc-bp-{a}" for a in ("a1", "a0s", "a4", "a2", "a1h", "a3", "a1s", "m4", "a2r", "m3", "s4")]
    assert all("--qos=polaris_idle" in j and "--requeue" in j for j in jobs)
    dep = {n: (re.search(r"--dependency=afterok:(\S+)", j) or [None, None])[1] for n, j in zip(names, jobs)}
    assert dep["dahc-bp-a1"] == dep["dahc-bp-m4"] == "\\<dahc-probe-teach\\>"
    assert dep["dahc-bp-a1s"] == "\\<dahc-short-da_front\\>"
    assert dep["dahc-bp-a0s"] is None and dep["dahc-bp-a4"] is None
    assert "da_spread/ckpt/main/iter_22000: left out" in res.stderr   # diag probes only what exists
