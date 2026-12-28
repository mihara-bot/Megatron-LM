"""Plan the Qwen3 R2 plain-head Countdown replication on Polaris."""
import argparse
import os
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import submit_jobs

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/fast/users/zhuangxinlin")
LOGS = REPO / "logs/qwen3_r2_countdown_grpo"
WORKER = "bash ladder/rl/qwen3_r2_stage.sh"
# m = +/-3 (d = 0.05 at scale 60): +/-1.2 left GRPO unchanged because near-deterministic response
# tokens get an almost constant weight that Adam cancels. At -3 the relative tilt between fork
# alternatives is ~90% of its limit (old-policy probability ratio).
ARMS = (("zero", "0"), ("plus3", "3"), ("minus3", "-3"))


def environment():
    tag = "omi2_cdhalf50k_multi_x2_ep3"
    data = ROOT / "data"
    env = dict(os.environ)
    # common.sh derives the plain SFT name from the pretraining configuration.
    for key in ("PRETRAIN_RUN", "SFT_MARGIN_D", "SFT_MARGIN_REVERSE", "EXTRA_ARGS",
                "DRY_RUN", "WANDB_PROJECT", "ALLOW_UNFINISHED_PRETRAIN", "SFT_EVAL_INTERVAL"):
        env.pop(key, None)
    env.update(CONFIG="qwen3_r2", OPT="muon", LR="4e-3", PRETRAIN_TAG="tpp50", HEAD="plain",
               MARGIN_D="0", MARGIN_REVERSE="0", SFT_OPT="muon", SFT_TAG=tag,
               SFT_GBS="312", SFT_LR="0.000666667", SFT_EVAL="1", SFT_TOKENS_PER_RANK="16384",
               TOKENIZER="/fast/public/tokenizers/qwen3", VENV=str(ROOT / "envs/megatron"),
               VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"), OUT_ROOT=str(ROOT / "ckpts"),
               DATA_ROOT=str(data), SFT_DATA_DIR=str(data / "sft_megatron" / (tag + "_qwen3")),
               RL_DATA=str(data / "rlvr/countdown_half50k_k4_multi.json"),
               RL_ENV_CONFIG="ladder/rl/countdown_diagnostics.yaml", RL_PROMPTS="16", RL_LR="1e-6",
               RL_EVAL_PROMPTS="256", RL_SEQ_LEN="512", SEED="1234", RAYON_NUM_THREADS="12",
               VALIDATE_SEQS="4", VALIDATE_LEN="512")
    return env


def stage(name, parents, action, gpus, hours, margin="0"):
    resources = ["-N1", "--ntasks-per-node=1", "--qos=polaris_std_zhuangxinlin",
                 "--kill-on-invalid-dep=yes", "-t", f"{hours}:00:00"]
    command = WORKER + " " + action
    if gpus:
        resources += [f"--gpus-per-node={gpus}", f"-c{16 * gpus}", f"--mem={64 * gpus}G"]
        command = "srun --ntasks=1 --kill-on-bad-exit=1 ht-run " + command
    else:
        resources += ["-c12", "--mem=128G"]
    return name, parents, {"GPUS_PER_NODE": str(gpus), "RL_MARGIN": margin}, resources + ["--wrap", command]


def jobs():
    yield stage("data", [], "data", 0, 4)
    yield stage("sft", ["data"], "sft", 4, 48)
    yield stage("step0", ["sft"], "step0", 1, 4)
    yield stage("probe", ["sft"], "probe", 4, 1, "-1.2")
    for label, margin in ARMS:
        yield stage(label, ["step0", "probe"], "train", 4, 72, margin)
        yield stage("eval-" + label, [label], "final", 1, 12, margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="resubmit failed jobs in the recorded graph")
    args = parser.parse_args()
    os.chdir(REPO)
    if args.submit:
        submit_jobs(jobs(), environment(), LOGS, "q2cd-", retry_failed=args.retry_failed)
    else:
        for name, parents, env, cmd in jobs():
            print(name, ",".join(parents) or "-", env, " ".join(cmd), sep="\t")


if __name__ == "__main__":
    main()
