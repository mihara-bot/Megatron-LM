"""Qwen3 R2 SFN on nested OMI2 subsets. Print the graph by default, --submit uses idle."""

import argparse
import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder import polaris_archive
from ladder.margin import run_qwen3_r2_margin_matrix as qwen
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, submit_jobs

NAME = "qwen3_r2_omi2_scaling_v1"
LOG = Path("logs") / NAME
SIZES = (5000, 20000, 50000, 100000, 500000)
SEEDS = (1234, 2345, 3456)
STAGES = {"0": ("zero", "0", "0"), "F": ("f02", "0.02", "0"), "R": ("r02", "0.02", "1")}
PAIRS = tuple(pre + fin for pre in STAGES for fin in STAGES)
GBS = 200  # All five sample sizes divide exactly, including 5k.
MODULE = "python -m ladder.margin.run_omi2_scaling"
CPU = [*qwen.CPU, "--qos=polaris_idle", "-t", "06:00:00"]
INDEX_B = "ed67c44e7fe0a55815319cb28bb75012fab02ba1a2a62de8eef93589f1c325c9"


def environment():
    env = qwen.environment()
    for key in ("TARGET", "ITERS", "SFT_DATA_DIR", "SFT_TAG", "SFT_MARGIN_D", "SFT_MARGIN_REVERSE",
                "MARGIN_D", "MARGIN_REVERSE", "TASKS", "TEMPERATURE", "ALLOW_HF_MISMATCH"):
        env.pop(key, None)
    env.update(OUT_ROOT=str(ROOT / "ckpts" / NAME), EVAL_ROOT=str(REPO / LOG / "evals"),
               OMI_ROOT=str(ROOT / "data/sft_megatron" / NAME),
               HARP_ROOT=str(ROOT / "data/sft_megatron" / (qwen.TAG + "_qwen3/test")),
               SFT_GBS=str(GBS), SFT_EVAL_RESUME="1", GPUS_PER_NODE="4", ENTRY="ladder/margin/r2_matrix_stage.sh",
               HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    return env


def pretrain(seed, pre):
    return qwen.model_name(STAGES[pre], seed=None if seed == SEEDS[0] else seed)


def restore():
    """Keep the experiment separate from the shared archive cache and legacy run directories."""
    seed = int(os.environ["SEED"])
    name = os.environ["PRETRAIN_RUN"]
    if seed not in SEEDS or name not in {pretrain(seed, p) for p in STAGES}:
        raise ValueError(f"Unexpected pretraining run {name}")
    run = Path("ckpts/runs") / name
    if seed == SEEDS[0]:
        root, archive, digest = run / "ckpt", "users/zhuangxinlin/archive/20261219-B", INDEX_B
    else:
        root, archive, digest = run, polaris_archive.ARCHIVE, polaris_archive.INDEX_SHA256
    src = run / "ckpt/tpp50"
    dest = Path(os.environ["OUT_ROOT"]) / "runs" / name / "ckpt/tpp50"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            polaris_archive.restore_tree(root, Path(tmp), dest, archive, digest, subtree=src.relative_to(root))
    if (dest / "latest_checkpointed_iteration.txt").read_text().strip() != "27500" or not (
        dest / "iter_0027500/.metadata"
    ).is_file():
        raise ValueError(f"Incomplete TPP50 in {dest}")


def tag(n, epochs):
    return f"omi2_scale_{n // 1000}k_ep{epochs}"


def settings(seed, n, epochs, pair):
    pre, fin = pair
    return dict(SEED=str(seed), PRETRAIN_RUN=pretrain(seed, pre), MARGIN_D=STAGES[pre][1],
                MARGIN_REVERSE=STAGES[pre][2], SFT_MARGIN_D=STAGES[fin][1], SFT_MARGIN_REVERSE=STAGES[fin][2],
                SFT_TAG=tag(n, epochs), SFT_DATA_DIR=str(ROOT / "data/sft_megatron" / NAME /
                                                      str(seed) / tag(n, epochs)),
                EXPECTED_STEP=str(n * epochs // GBS))


EVALUATE = """source ladder/sft/common.sh
it=$(tracked_iter "$SFT_DIR/ckpt")
[[ "$it" == "$EXPECTED_STEP" ]] || { echo "Incomplete SFT $SFT_NAME: $it / $EXPECTED_STEP"; exit 1; }
TARGET=sft ITERS=latest bash ladder/sft/export.sh
export MODEL="$SFT_DIR/hf/iter_$it" TEMPERATURE=0.6
TASKS="gsm8k math" bash ladder/sft/eval.sh
TASKS=harp_multi DATA_ROOT="$HARP_ROOT" bash ladder/sft/eval.sh
"""


def jobs(seeds, repeat=False):
    for seed in seeds:
        prefix = str(seed) + "-"
        data = prefix + "data"
        yield data, [], {"SEED": str(seed)}, [
            *CPU, "-c16", "--mem=128G", "--wrap", qwen.wrapped("python -m ladder.margin.prepare_omi2_scaling")]
        for pre in STAGES:
            yield prefix + "restore-" + pre, [], dict(SEED=str(seed), PRETRAIN_RUN=pretrain(seed, pre)), [
                *CPU, "-c4", "--mem=16G", "--wrap", qwen.wrapped(MODULE + " --restore")]
        evaluations = {}
        for n, epochs in [(n, 1) for n in SIZES] + ([(50000, 10)] if repeat else []):
            ends = evaluations[n, epochs] = []
            for pair in PAIRS:
                key = prefix + f"{n // 1000}k-e{epochs}-" + pair
                env = settings(seed, n, epochs, pair)
                train = "sft-" + key
                yield train, [data, prefix + "restore-" + pair[0]], env, qwen.SFT
                yield "eval-" + key, [train], env, [*qwen.EVAL, "--wrap", qwen.wrapped(EVALUATE)]
                ends.append("eval-" + key)
        reports = {"main": [job for n in SIZES for job in evaluations[n, 1]]}
        if repeat:
            reports["repeat"] = evaluations[50000, 10] + evaluations[500000, 1]
        for label, deps in reports.items():
            report = f"python -m ladder.margin.report_omi2_scaling {seed} {label}"
            # The five-arm reports may already be marked COMPLETED in the shared journal.
            yield prefix + "report-" + label + "-3x3", deps, {}, [
                *CPU, "-c4", "--mem=16G", "--wrap", qwen.wrapped(report)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[SEEDS[0]])
    parser.add_argument("--repeat", action="store_true", help="also train 50k x 10, matched by example count")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--restore", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(REPO)
    if args.restore:
        restore()
        return
    graph = jobs(tuple(dict.fromkeys(args.seeds)), args.repeat)
    if args.submit:
        submit_jobs(graph, environment(), LOG, "omisc-", retry_failed=True)
    else:
        for name, parents, overrides, options in graph:
            print(name, ",".join(parents) or "-", overrides, shlex.join(options).replace("\n", " ; "), sep="\t")


if __name__ == "__main__":
    main()
