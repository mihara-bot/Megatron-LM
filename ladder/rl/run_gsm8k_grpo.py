"""GRPO margin on GSM8K after SFT: does the GRPO token margin act where the answers have many fork tokens?

From the Megatron-LM root on Polaris, in the Megatron environment:

    python -m ladder.rl.run_gsm8k_grpo                 # print the graph; MISSING lines name absent inputs
    python -m ladder.rl.run_gsm8k_grpo --submit        # submit to polaris_idle (--qos to change)
    python -m ladder.rl.run_gsm8k_grpo --submit --retry-failed

The Countdown GRPO runs with margins of ±1.2 (Llama R1, R2) and ±3 (Qwen3 R2) changed nothing: after SFT,
0.7-2% of the Countdown response tokens are forks (old-policy probability below 0.9), the others get the same
weight exp(m) and Adam cancels a constant. On GSM8K the same Llama R2 SFT model (zero-RL phase 0, temperature 1)
has 41% fork tokens, 24% in correct answers, and the m=-1.2 weight varies four times as much between tokens.

The arms start from that SFT model (the 5x5 matrix's run without margin in pretraining or SFT) and differ only in
the GRPO margin: 0, +3 and -3 on both advantage signs (as in the Countdown runs), and -3 on tokens of answers with a
positive advantage only (rescaled so a confident token keeps weight 1: the SFT analogue, where every target is a
good answer; with both signs the weight also tilts the tokens of wrong answers being pushed down). Prompt: the SFT
prompt, answers end with EOS, reward 1 for a boxed correct answer, dynamic sampling.

Stages: data (the question pool, CPU; shared with ladder/rl/run_zero_rl.py), step0 (vLLM evaluation of the SFT model
on the GSM8K test set at the training temperature), probe (6 updates of the positive-only arm), then per arm train
and final (HF export and the same evaluation of the last step).
"""

import argparse
import os
import sys
from pathlib import Path

from ladder.rl.run_zero_rl import GSM8K_FILES, ROOT, stage

REPO = Path(__file__).resolve().parents[2]
LOGS = Path("logs/gsm8k_grpo_margin")
SFT_RUN, SFT_ITER = "llama3_r2_muon_lr2e-3_sfn_d0_tpp50_sft_omi2_cdhalf50k_multi_x2_ep3_B_d0", 8652
# label -> (signed margin m, positive-advantage tokens only)
ARMS = {"zero": ("0", "0"), "plus3": ("3", "0"), "minus3": ("-3", "0"), "minus3pos": ("-3", "1")}
PROBE = "minus3pos"


def start(out_root):
    run = out_root / "sft" / SFT_RUN
    return {"INIT_CKPT": str(run / "ckpt"), "INIT_NAME": SFT_RUN, "INIT_ITER": str(SFT_ITER),
            "BASE_MODEL": str(run / "hf" / f"iter_{SFT_ITER}")}


def environment(steps, out_root=ROOT / "ckpts", data_root=ROOT / "data"):
    env = dict(os.environ)
    for key in ("SFT_RUN", "INIT_CKPT", "INIT_NAME", "INIT_ITER", "BASE_MODEL", "RL_RUN_DIR", "RL_MARGIN",
                "RL_MARGIN_POSITIVE_ONLY", "MARGIN_REVERSE", "EXTRA_ARGS", "DRY_RUN", "FORCE", "ITER", "CKPT", "OUT"):
        env.pop(key, None)
    env.update(
        CONFIG="llama3_r2", HEAD="sfn", MARGIN_D="0", HEAD_SCALE="60", SFN_WEIGHT="1e-3", EVAL_TASK="gsm8k",
        **start(out_root),
        TOKENIZER=str(ROOT / "tokenizers/llama-3"), VENV=str(ROOT / "envs/megatron"),
        RL_EXTRA=str(ROOT / "envs/megatron-rlvr-extra-033920da3"),
        VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"), OUT_ROOT=str(out_root), DATA_ROOT=str(data_root),
        RL_DATA=str(data_root / "rlvr/gsm8k.json"), RL_ENV_CONFIG="ladder/rl/gsm8k_sft.yaml",
        # SFT prompt + at most 512 generated tokens (the agent's max_new_tokens), as in the zero-RL arms.
        RL_PRESET="grpo", RL_PROMPTS="16", RL_LR="1e-6", RL_SEQ_LEN="1024", RL_FILTER_GROUPS="1",
        RL_STEPS=str(steps), RL_EVAL_INTERVAL="50", RL_EVAL_PROMPTS="256", RL_SAVE_INTERVAL="100",
        RL_RETAIN_INTERVAL="500", SEED="1234", NUM_SAMPLES="32", VALIDATE_SEQS="4", VALIDATE_LEN="512",
        RAYON_NUM_THREADS="12",
    )
    return env


def margin(label):
    m, positive_only = ARMS[label]
    return {"RL_MARGIN": m, "RL_MARGIN_POSITIVE_ONLY": positive_only}


def jobs(arms=tuple(ARMS), qos="polaris_idle"):
    yield stage("data", [], "data", 0, 1, qos)
    yield stage("step0", ["data"], "base", 1, 6, qos)
    yield stage("probe", ["data"], "train", 4, 3, qos, **margin(PROBE), RL_PRESET="probe", RL_STEPS="6",
                RL_EVAL_INTERVAL="6", RL_SAVE_INTERVAL="6", RL_RETAIN_INTERVAL="12", RL_EVAL_PROMPTS="32")
    for label in arms:
        yield stage("train-" + label, ["probe"], "train", 4, 48, qos, **margin(label))
        yield stage("final-" + label, ["train-" + label], "final", 1, 6, qos, **margin(label))


def missing(out_root, data_root):
    run = start(out_root)
    paths = [data_root / f for f in GSM8K_FILES]
    paths += [Path(run["INIT_CKPT"]) / "latest_checkpointed_iteration.txt", Path(run["BASE_MODEL"]) / "config.json"]
    return [str(p) for p in paths if not p.is_file()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--steps", type=int, default=1000, help="GRPO updates per arm (16 kept groups of 8 each)")
    parser.add_argument("--qos", default="polaris_idle")
    parser.add_argument("--out-root", type=Path, default=ROOT / "ckpts")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="resubmit failed jobs of the journal")
    args = parser.parse_args(argv)
    os.chdir(REPO)
    graph = list(jobs(args.arms, args.qos))
    for name, parents, env, options in graph:
        print(name, ",".join(parents) or "-", env, " ".join(options), sep="\t")
    gone = missing(args.out_root, args.data_root)
    for path in gone:
        print(f"MISSING {path}", file=sys.stderr)
    if not args.submit:
        return
    if gone:
        raise SystemExit("not submitted: missing SFT checkpoint, HF export or GSM8K files (see above)")
    from ladder.margin.run_r2_margin_matrix import submit_jobs

    submit_jobs(graph, environment(args.steps, args.out_root, args.data_root), LOGS, "g8m-",
                retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
