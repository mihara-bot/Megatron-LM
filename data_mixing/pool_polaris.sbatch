#!/bin/bash
# CPU job for the ClimbMix pool on Polaris: data_mixing/pool_polaris.sh $STEP (no GPU). See that script.
#
# Submit from the Megatron-LM repo root with the Megatron environment activated (sbatch exports it):
#   mkdir -p /fast/users/$USER/runs
#   STORAGE=s3 STEP=download sbatch --cpus-per-task=32 --mem=64G --job-name=pool-download data_mixing/pool_polaris.sbatch
#   STORAGE=s3 STEP=text sbatch --job-name=pool-text data_mixing/pool_polaris.sbatch
#   STORAGE=s3 FAMILY=llama3 STEP=tok sbatch --job-name=pool-llama3 data_mixing/pool_polaris.sbatch
# Every step continues where it stopped: submit the same job again after a failure or a timeout.
# Jobs may use 128 of a node's 192 CPUs in total, so a 128-CPU job makes the node's free GPUs unusable for everyone.
# Hence 64 CPUs and the idle QoS (preemptible, requeued); best on a node whose GPUs are all busy: --nodelist=htvNN.
# Log: /fast/users/<user>/runs/<job name>-<jobid>.out, created only when the job starts.
#SBATCH --job-name=dm-pool
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --qos=polaris_idle
#SBATCH --requeue
#SBATCH --time=24:00:00
#SBATCH --output=/fast/users/%u/runs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
: "${STEP:?set STEP, e.g. STEP=text or STEP=tok}"
echo "[dm-pool] $(date) host $(hostname) dir $PWD python $(command -v python) STORAGE=${STORAGE:-} FAMILY=${FAMILY:-llama3} STEP=$STEP"
if [ "$STEP" = regmix_v21 ]; then
    srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run bash data_mixing/regmix_v21.sh stage
else
    srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run bash -e data_mixing/pool_polaris.sh "$STEP"
fi
