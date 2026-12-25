#!/bin/bash
# Submit one four-stream Ladder run on Polaris. For a preview, set DRY_RUN=1.
# CONFIG=llama3_r3 RESID=ihc4 bash ladder/launch/hc4_idle.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${CONFIG:-}" in
    llama3_r[123]|qwen3_r[123]) ;;
    *) echo "Set CONFIG to llama3_r1..r3 or qwen3_r1..r3" >&2; exit 1 ;;
esac
case "${RESID:-}" in
    ihc4|mhc4) ;;
    *) echo "Set RESID to ihc4 or mhc4" >&2; exit 1 ;;
esac
case "${DRY_RUN:-0}" in
    0|1) ;;
    *) echo "DRY_RUN must be 0 or 1" >&2; exit 1 ;;
esac

# Model configs supply the measured batch sizes. train.sh selects the HC4
# kernels on every node and keeps the normal schedule and optimizer saves.
export CONFIG RESID GPUS_PER_NODE=4 ENTRY=ladder/train.sh
export OPT=${OPT:-muon} LR=${LR:-2e-3} SEED=${SEED:-1234}
export MHC_FUSED=${MHC_FUSED:-1} MHC_RECOMPUTE=${MHC_RECOMPUTE:-0}
export OUT_ROOT=${OUT_ROOT:-$HOME/ckpts/hc4} PRETRAIN_DATA_CACHE=${PRETRAIN_DATA_CACHE:-$HOME/ckpts/data_cache}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

submit=(sbatch --qos=polaris_idle --nodes=1 --gpus-per-node="$GPUS_PER_NODE"
        --cpus-per-task=48 --mem=230G --requeue --job-name="hc4-$CONFIG-$RESID"
        ladder/launch/slurm.sbatch)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    echo "${submit[*]}"
    source ladder/launch/job_env.sh
    NNODES=1 NODE_RANK=0 exec bash "$ENTRY"
fi
mkdir -p logs
exec "${submit[@]}"
