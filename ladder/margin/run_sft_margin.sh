#!/bin/bash
# Token margin in the SFT loss (protocol B, ladder/sft/common.sh) on the three llama3_r1 TPP50 models: plain, hfn d=0.02
# and sfn d=0.02. Everything else is the SFT of ladder/sft/run_sft.sh: same data, order, LR, batch, steps and eval, so
# each run pairs with the finished no-margin SFT of the same model (..._tpp50_sft_omi2_500k_ep10).
# Run from the Megatron-LM root with the Megatron uv environment active:
#   bash ladder/margin/run_sft_margin.sh                     # reverse margin d=0.02 on the three models
#   DS="0.02 0.05" bash ladder/margin/run_sft_margin.sh      # two margin sizes, six chains
#   STARTS=plain bash ladder/margin/run_sft_margin.sh        # one model
#   DRY_RUN=1 bash ladder/margin/run_sft_margin.sh           # print the SFT runs, submit nothing
# Once, for the same T = 1 eval of the finished no-margin SFTs (three 1-GPU jobs):
#   STEPS=eval-t1 IDLE=1 RUNGS=r1 bash ladder/sft/run_sft.sh
#
#   STARTS   plain hfn sfn (default: all three)
#   DS       SFT margins d (default 0.02). Logit margin m = 60 d on plain and hfn (0.02 -> 1.2, 0.05 -> 3), d ||h|| on sfn
#   REVERSE  1 (default): cos + d, flattens the distribution over the answers in the data | 0: cos - d, sharpens it
#   IDLE     1 (default): idle nodes, preemptible and resumed. 0 takes the 32 GPUs of the standard QoS, which a running
#            or queued pretraining chain needs
#   STEPS    default train,export,eval,eval-t1 (ladder/sft/run_sft.sh); eval-t1 alone evaluates finished runs at T = 1
#
# Per chain: train (2 GPUs, ~3.5 h) -> export (1 GPU) -> eval at T = 0.6 and at T = 1 (1 GPU each, ~3.5 h). The pre-SFT reference jobs find their
# results and exit at once. Disk: ~80 GB per chain until the intermediate checkpoints are deleted after the export.
# sfn keeps its norm penalty here and its no-margin SFT does not: STARTS=sfn DS=0 REVERSE=0 is the penalty-only control.
# Never rerun this while its jobs are queued or running: two jobs would write the same run directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

STARTS=${STARTS:-plain hfn sfn}
DS=${DS:-0.02}
REVERSE=${REVERSE:-1}
export IDLE=${IDLE:-1} STEPS=${STEPS:-train,export,eval,eval-t1}

chains=""
for start in $STARTS; do
    case "$start" in
        plain) chains+=" r1-plain" ;;
        hfn | sfn) chains+=" r1-$start-d0.02" ;;
        *) echo "STARTS: use plain, hfn and / or sfn, got $start" >&2; exit 1 ;;
    esac
done

if [ "${DRY_RUN:-0}" = 1 ]; then      # run_sft.sh below then calls this instead of sbatch
    sbatch() { echo "dry"; }
    export -f sbatch
fi
for d in $DS; do
    SFT_MARGIN_D=$d SFT_MARGIN_REVERSE=$REVERSE RUNGS=r1 CHAINS="${chains# }" bash ladder/sft/run_sft.sh
done
