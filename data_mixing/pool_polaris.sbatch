#!/bin/bash
# CPU job for the ClimbMix pool on Polaris: data_mixing/pool_polaris.sh $STEP (128 CPUs, no GPU).
#
# Submit from the Megatron-LM repo root with the Megatron environment activated (sbatch exports it):
#   mkdir -p /fast/users/$USER/runs
#   STEP=test sbatch data_mixing/pool_polaris.sbatch                                  # tests, minutes
#   STEP=text sbatch --job-name=pool-text data_mixing/pool_polaris.sbatch             # plan + build + verify
#   FAMILY=llama3 STEP=tok sbatch --job-name=pool-llama3 data_mixing/pool_polaris.sbatch   # tokenize + report
# The download needs internet and runs on the login host instead: bash data_mixing/pool_polaris.sh download.
# Every step is resumable: submit the same job again after a failure or a timeout.
# Log: /fast/users/<user>/runs/<job name>-<jobid>.out, created only when the job starts (squeue shows PD before).
#SBATCH --job-name=dm-pool
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=/fast/users/%u/runs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
: "${STEP:?set STEP, e.g. STEP=text or STEP=tok}"
echo "[dm-pool] $(date) host $(hostname) dir $PWD python $(command -v python) FAMILY=${FAMILY:-llama3} STEP=$STEP"
srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run bash -e data_mixing/pool_polaris.sh "$STEP"
