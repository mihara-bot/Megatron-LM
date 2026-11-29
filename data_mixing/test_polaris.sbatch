#!/bin/bash
# data_mixing tests on Polaris: unit tests plus the end-to-end test, which also tokenizes synthetic data
# with ladder/data. CPU only: no GPU is requested, so the job does not wait for a free GPU or count toward
# the 32-GPU standard quota (with --gpus-per-node=1 it once sat ~3 h in the queue for a 30 s run).
#
# Submit from the Megatron-LM repo root with the Megatron environment activated (sbatch exports it):
#   mkdir -p /fast/users/$USER/runs
#   FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch
# Log: /fast/users/<user>/runs/dm-test-<jobid>.out. Slurm creates it only when the job starts: while
# `squeue -u $USER` shows PD (pending, reason in the last column) there is no log yet.
# Success = the log ends with "all data_mixing tests passed".
#SBATCH --job-name=dm-test
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/fast/users/%u/runs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1   # progress shows up in the log as it happens
echo "[dm-test] $(date) host $(hostname) dir $PWD python $(command -v python) FAMILY=${FAMILY:-llama3}"
srun --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run bash -e data_mixing/tokenize_polaris.sh test
