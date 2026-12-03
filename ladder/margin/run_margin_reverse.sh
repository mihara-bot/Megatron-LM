#!/bin/bash
# Reverse token margin (cos + d instead of cos - d) on llama3_r1: hfn and sfn, d = 0.02, from pretraining to pass@k.
# The counterparts of the r1 hfn / sfn d = 0.02 runs of ladder/margin/run_margin_pretrain.sh: same LR (2.8e-3), data
# order, schedule and SFT, only MARGIN_REVERSE=1 differs. Run from the Megatron-LM root with the uv environment active:
#   bash ladder/margin/run_margin_reverse.sh              # both heads, standard QoS
#   IDLE=1 bash ladder/margin/run_margin_reverse.sh       # every job on idle nodes (--qos=polaris_idle)
#   HEADS=hfn bash ladder/margin/run_margin_reverse.sh    # one head
#
# Per head, chained with afterok (times of the d = 0.02 runs):
#   stable  1 node, 0 -> 14000, ~4 h
#   branch  1 node, the TPP50 decay 14000 -> 17500, ~1 h: runs/llama3_r1_muon_lr2.8e-3_<head>_rev_d0.02/ckpt/tpp50
#   SFT     ladder/sft/run_sft.sh, chain r1-<head>-rev-d0.02: train (2 GPUs, ~3.5 h; same head, no margin) -> export
#           -> eval (1 GPU, ~3.5 h), plus the pre-SFT reference
# Disk: ~95 GB per head, 63 GB of it the 11 SFT checkpoints.
# Never rerun this while its jobs are queued or running: two jobs would write the same run directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p logs

HEADS=${HEADS:-hfn sfn}
export IDLE=${IDLE:-0}      # also read by run_sft.sh
case "$IDLE" in
    0) QOS=() ;;
    1) QOS=(--qos=polaris_idle) ;;
    *) echo "IDLE must be 0 or 1, got $IDLE" >&2; exit 1 ;;
esac
for head in $HEADS; do
    case "$head" in hfn | sfn) ;; *) echo "HEADS: use hfn and / or sfn, got $head" >&2; exit 1 ;; esac
done

for head in $HEADS; do
    job=llama3_r1-muon-lr2.8e-3_${head}_rev_d0.02
    run=(CONFIG=llama3_r1 OPT=muon LR=2.8e-3 HEAD="$head" MARGIN_D=0.02 MARGIN_REVERSE=1)
    stable=$(env "${run[@]}" MODE=stable STOP_TPP=50 \
        sbatch --parsable --nodes=1 --time=12:00:00 ${QOS[@]+"${QOS[@]}"} --job-name="$job-main" ladder/launch/slurm.sbatch)
    branch=$(env "${run[@]}" MODE=branch TPP=50 \
        sbatch --parsable --nodes=1 --time=6:00:00 ${QOS[@]+"${QOS[@]}"} --dependency="afterok:$stable" \
        --job-name="$job-tpp50" ladder/launch/slurm.sbatch)
    echo "== $job: stable $stable -> tpp50 branch $branch"
    RUNGS=r1-rev CHAINS="r1-$head-rev-d0.02" AFTER=$branch bash ladder/sft/run_sft.sh
done
