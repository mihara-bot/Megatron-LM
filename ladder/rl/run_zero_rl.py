"""Zero-RL pilot: GRPO on GSM8K straight from pretrained Llama3-R2 models (no SFT), as a Polaris job graph.

From the Megatron-LM root on Polaris, in the Megatron environment:

    python -m ladder.rl.run_zero_rl                    # print the graph; MISSING lines name absent inputs
    python -m ladder.rl.run_zero_rl --submit           # submit to polaris_idle (--qos to change)
    python -m ladder.rl.run_zero_rl --submit --retry-failed

Phase 0 (ladder/rl/zero_phase0.py) showed what a pretrained model needs for a GRPO signal on GSM8K: two worked
examples before the problem, a stop at the next "Problem:", a reward only for a boxed correct answer, and dynamic
sampling, since about 6% of groups of 8 answers have mixed rewards at the start. Each arm starts from one
pretraining margin of the 5x5 matrix (SFN head, step 27500) and trains with the same GRPO settings and question
order, at RL margin 0: does the pretraining margin change what zero-RL learns? Phase 0 found forward margins easier
to start from (strict pass@1 0.98% for f0.05 vs 0.77% for d0) and reverse ones harder (0.07% for r0.05).

Stages: data (the question pool, CPU), probe (6 updates of the first arm: native rollout with stop words,
validation, checkpoint), then per arm train, final (HF export and vLLM evaluation of the last step on the GSM8K test
set with the training prompt and temperature) and base (the same evaluation of the pretrained model).
"""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/fast/users/zhuangxinlin")
LOGS = Path("logs/zero_rl_pilot")
WORKER = "bash ladder/rl/gsm8k_stage.sh"
PRETRAIN_TAG, PRETRAIN_ITER = "tpp50", 27500
# label -> Llama3-R2 SFN pretraining run (the 5x5 matrix's pretraining margins)
ARMS = {
    "d0": "llama3_r2_muon_lr2e-3_sfn_d0",
    "f0.02": "llama3_r2_muon_lr2e-3_sfn_d0.02",
    "f0.05": "llama3_r2_muon_lr2e-3_sfn_d0.05",
    "r0.02": "llama3_r2_muon_lr2e-3_sfn_rev_d0.02",
    "r0.05": "llama3_r2_muon_lr2e-3_sfn_rev_d0.05",
}
DEFAULT_ARMS = ("d0", "f0.05")
GSM8K_FILES = ("gsm8k/main/train-00000-of-00001.parquet", "gsm8k/main/test-00000-of-00001.parquet")


def environment(steps, out_root=ROOT / "ckpts", data_root=ROOT / "data"):
    env = dict(os.environ)
    for key in ("SFT_RUN", "INIT_CKPT", "INIT_NAME", "INIT_ITER", "BASE_MODEL", "RL_RUN_DIR", "RL_MARGIN",
                "RL_MARGIN_POSITIVE_ONLY", "MARGIN_REVERSE", "EXTRA_ARGS", "DRY_RUN", "FORCE", "ITER", "CKPT", "OUT"):
        env.pop(key, None)
    env.update(
        CONFIG="llama3_r2", HEAD="sfn", MARGIN_D="0", HEAD_SCALE="60", SFN_WEIGHT="1e-3", EVAL_TASK="gsm8k_fewshot",
        TOKENIZER=str(ROOT / "tokenizers/llama-3"), VENV=str(ROOT / "envs/megatron"),
        RL_EXTRA=str(ROOT / "envs/megatron-rlvr-extra-033920da3"),
        VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"), OUT_ROOT=str(out_root), DATA_ROOT=str(data_root),
        RL_DATA=str(data_root / "rlvr/gsm8k.json"), RL_ENV_CONFIG="ladder/rl/gsm8k_zero.yaml",
        # Few-shot prompt ~300 tokens + at most 512 generated (the agent's max_new_tokens, as in phase 0).
        RL_PRESET="zero", RL_MARGIN="0", RL_PROMPTS="16", RL_LR="1e-6", RL_SEQ_LEN="1024", RL_FILTER_GROUPS="1",
        RL_STEPS=str(steps), RL_EVAL_INTERVAL="25", RL_EVAL_PROMPTS="256", RL_SAVE_INTERVAL="50",
        RL_RETAIN_INTERVAL="250", SEED="1234", NUM_SAMPLES="16", VALIDATE_SEQS="4", VALIDATE_LEN="512",
        RAYON_NUM_THREADS="12",
    )
    return env


def stage(name, parents, action, gpus, hours, qos, *, worker=WORKER, **overrides):
    resources = ["-N1", "--ntasks-per-node=1", f"--qos={qos}", "--kill-on-invalid-dep=yes", "-t", f"{hours}:00:00"]
    command = worker + " " + action
    if gpus:
        resources += [f"--gpus-per-node={gpus}", f"-c{16 * gpus}", f"--mem={64 * gpus}G"]
        command = "srun --ntasks=1 --kill-on-bad-exit=1 ht-run " + command
    else:
        resources += ["-c8", "--mem=32G"]
    return name, parents, {"GPUS_PER_NODE": str(gpus), **overrides}, resources + ["--wrap", command]


def start(arm, out_root):
    """The stage-script settings of one arm: its pretrained checkpoint and that checkpoint's HF export."""
    run = out_root / "runs" / ARMS[arm]
    return {"INIT_CKPT": str(run / "ckpt" / PRETRAIN_TAG), "INIT_NAME": f"{ARMS[arm]}_{PRETRAIN_TAG}",
            "INIT_ITER": str(PRETRAIN_ITER), "BASE_MODEL": str(run / "hf" / f"{PRETRAIN_TAG}_iter{PRETRAIN_ITER}")}


def jobs(arms=DEFAULT_ARMS, qos="polaris_idle", out_root=ROOT / "ckpts"):
    yield stage("data", [], "data", 0, 1, qos)
    yield stage("probe", ["data"], "train", 4, 3, qos, **start(arms[0], out_root), RL_PRESET="probe",
                RL_STEPS="6", RL_EVAL_INTERVAL="6", RL_SAVE_INTERVAL="6", RL_RETAIN_INTERVAL="12",
                RL_EVAL_PROMPTS="32")
    for arm in arms:
        run = start(arm, out_root)
        yield stage("train-" + arm, ["probe"], "train", 4, 48, qos, **run)
        yield stage("final-" + arm, ["train-" + arm], "final", 1, 6, qos, **run)
        yield stage("base-" + arm, ["data"], "base", 1, 6, qos, **run)


def missing(arms, out_root, data_root):
    paths = [data_root / f for f in GSM8K_FILES]
    for arm in arms:
        run = start(arm, out_root)
        paths += [Path(run["INIT_CKPT"]) / "latest_checkpointed_iteration.txt", Path(run["BASE_MODEL"]) / "config.json"]
    return [str(p) for p in paths if not p.is_file()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS), default=list(DEFAULT_ARMS),
                        help="pretraining margins; the first one also runs the probe")
    parser.add_argument("--steps", type=int, default=500, help="GRPO updates per arm (16 kept groups of 8 each)")
    parser.add_argument("--qos", default="polaris_idle")
    parser.add_argument("--out-root", type=Path, default=ROOT / "ckpts")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="resubmit failed jobs of the journal")
    args = parser.parse_args(argv)
    os.chdir(REPO)
    graph = list(jobs(args.arms, args.qos, args.out_root))
    for name, parents, env, options in graph:
        print(name, ",".join(parents) or "-", env, " ".join(options), sep="\t")
    gone = missing(args.arms, args.out_root, args.data_root)
    for path in gone:
        print(f"MISSING {path}", file=sys.stderr)
    if not args.submit:
        return
    if gone:
        raise SystemExit("not submitted: missing pretrained checkpoints, HF exports or GSM8K files (see above)")
    from ladder.margin.run_r2_margin_matrix import submit_jobs

    submit_jobs(graph, environment(args.steps, args.out_root, args.data_root), LOGS, "zrl-",
                retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
