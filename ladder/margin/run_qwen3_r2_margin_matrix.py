"""Qwen3 R2 SFN pretrain × SFT on the frozen OMI2/Countdown/Grid mix.

From the Megatron checkout: python3 -m ladder.margin.run_qwen3_r2_margin_matrix
Add --submit to queue the graph on Polaris. --pretrain-only uses already published
training entry points. Both invocations share one submission journal.
"""

import argparse
import os
import shlex
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import (
    REPO,
    ROOT,
    TRAIN_SCRIPT,
    matrix_environment,
    submit_jobs,
)

STAGES = (("zero", "0", "0"), ("f02", "0.02", "0"), ("f05", "0.05", "0"),
          ("f10", "0.1", "0"), ("r02", "0.02", "1"), ("r05", "0.05", "1"), ("r10", "0.1", "1"))
RUN_DIR = Path("logs/qwen3_r2_sfn_grid_7x7")
TAG = "omi2_cdhalf50k_multi_x2_ep3_grid"
ORIGINAL = ("gsm8k", "math", "countdown_sft", "countdown_multi")
TRANSFER = ("harp_multi", "grid_shortest_multi")
TEMPS = ("0.4", "0.6", "0.8", "1", "1.2", "1.4")


def model_name(pre, sft=None, *, config="qwen3_r2", seed=None):
    def suffix(stage):
        return ("_rev" if stage[2] == "1" else "") + "_d" + stage[1]

    name = config + "_muon_lr2e-3_sfn" + suffix(pre)
    if seed is not None:
        name += "_seed" + str(seed)
    return name if sft is None else name + "_tpp50_sft_" + TAG + "_B" + suffix(sft)


def environment():
    env = matrix_environment()
    corpus = Path("/fast/public/datasets/megatron_data/qwen3/climbmix_v1_m1")
    data = ROOT / "data"
    for key in ("MODE", "TPP", "STOP_TPP", "WANDB_PROJECT", "SKIP_TOKENIZER_CHECK",
                "HF_DATASETS_CACHE", "SFT_EVAL_INTERVAL", "NUM_SAMPLES", "ALLOW_UNFINISHED_PRETRAIN",
                "SFT_SHUFFLE_SEED", "TPP50_ITER"):
        env.pop(key, None)
    env.update(CONFIG="qwen3_r2", LR="2e-3", SFT_LR="0.000666667", SFT_OPT="muon",
               TOKENIZER="/fast/public/tokenizers/qwen3", DATA_ROOT=str(data),
               TRAIN_DATA=str(corpus / "train_merged"), VALID_DATA=str(corpus / "val_all/val"),
               GPUS_PER_NODE="8", ENTRY="ladder/train.sh", MBS="8", VAL_GROUPS="0",
               SFT_TAG=TAG, SFT_DATA_DIR=str(data / "sft_megatron" / (TAG + "_qwen3")),
               SOURCE_MIX=str(data / "sft_megatron/r2_transfer_factorial_v1"),
               SOURCE_BUNDLE=str(data / "r2_transfer_sources_v1"),
               HELD_OUT=str(data / "r2_margin_transfer_v2"), RAYON_NUM_THREADS="12",
               EVAL_ROOT=str(REPO / RUN_DIR / "evals"), MPLBACKEND="Agg")
    return env


def wrapped(body):
    return "srun -n1 ht-run bash -c " + shlex.quote('set -euo pipefail\nsource "$VENV/bin/activate"\n' + body)


def fresh_grid_body(temperatures):
    return ('for t in ' + ' '.join(temperatures) + '; do\n'
            '  TASKS=grid_shortest_multi DATA_ROOT="$SOURCE_BUNDLE/fresh" TEMPERATURE="$t" '
            'EVAL_ROOT="$EVAL_ROOT/fresh" bash ladder/sft/eval.sh\ndone')


def evaluation_body(stage, fresh_temperatures=("0.6",)):
    model = ('$PRETRAIN_DIR/hf/tpp50_iter$(tracked_iter "$PRETRAIN_CKPT")'
             if stage == "pretrained" else '$SFT_DIR/hf/iter_$(tracked_iter "$SFT_DIR/ckpt")')
    return (f'bash ladder/margin/r2_matrix_stage.sh {stage}\nsource ladder/sft/common.sh\n'
            f'export MODEL="{model}"\n'
            'TASKS="harp_multi grid_shortest_multi" DATA_ROOT="$SFT_DATA_DIR/test" TEMPERATURE=0.6 '
            'EVAL_ROOT="$EVAL_ROOT/test" bash ladder/sft/eval.sh\n' + fresh_grid_body(fresh_temperatures))


CPU = ["-N1", "--ntasks=1", "--kill-on-invalid-dep=yes"]
EVAL = [*CPU, "--gpus-per-node=1", "-c16", "--mem=128G", "--qos=polaris_idle", "-t", "48:00:00"]
SFT = ["-N1", "--gpus-per-node=4", "-c64", "--mem=256G", "--qos=polaris_idle",
       "--kill-on-invalid-dep=yes", "-t", "24:00:00", TRAIN_SCRIPT]
DATA_JOB = ('python -m ladder.margin.prepare_qwen3_grid_sft\n'
            'python ladder/sft/datasets_cache.py --root "$OUT_ROOT/hf_datasets_cache" '
            '"$SFT_DATA_DIR/train.parquet" "$SFT_DATA_DIR/valid.parquet"')


def jobs(pretrain_only=False):
    pre_resources = ["-N2", "--kill-on-invalid-dep=yes", "-t", "24:00:00", TRAIN_SCRIPT]
    if not pretrain_only:
        yield "data", [], {}, [*CPU, "-c16", "--mem=128G", "-t", "06:00:00", "--wrap", wrapped(DATA_JOB)]

    ends = []
    for pre in STAGES:
        key, d, rev = pre
        params = dict(MARGIN_D=d, MARGIN_REVERSE=rev)
        branch = "tpp50-" + key
        yield "main-" + key, [], dict(params, MODE="stable", STOP_TPP="50",
                                      EXTRA_ARGS="--save-retain-interval 22000"), pre_resources
        yield branch, ["main-" + key], dict(params, MODE="branch", TPP="50"), pre_resources
        if pretrain_only:
            continue
        for sft in (None, *STAGES):
            parent = [branch, "data"]
            overrides = params.copy()
            name = "pre-eval-" + key
            stage = "pretrained"
            if sft is not None:
                pair = key + "-" + sft[0]
                overrides.update(SFT_MARGIN_D=sft[1], SFT_MARGIN_REVERSE=sft[2])
                train = "sft-" + pair
                yield train, parent, dict(overrides, GPUS_PER_NODE="4", ENTRY="ladder/margin/r2_matrix_stage.sh"), SFT
                parent, name, stage = [train], "eval-" + pair, "final"
            yield name, parent, overrides, [*EVAL, "--wrap", wrapped(evaluation_body(stage))]
            ends.append(name)
    if not pretrain_only:
        yield "plot", ends, {}, [*CPU, "-c8", "--mem=32G", "-t", "06:00:00", "--wrap",
                                 wrapped("python -m ladder.margin.report_qwen3_r2_margin_matrix")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--pretrain-only", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    graph = jobs(args.pretrain_only)
    if args.submit:
        submit_jobs(graph, environment(), RUN_DIR, "q2mx-", retry_failed=True)
    else:
        for name, parents, overrides, options in graph:
            print(name, ",".join(parents) or "-", overrides, shlex.join(options).replace("\n", " ; "), sep="\t")


if __name__ == "__main__":
    main()
