#!/bin/bash
# From the repo root on Polaris, use sbatch ladder/DAHC/dense/hres.sh.
#SBATCH --job-name=hres-r2
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --qos=polaris_idle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?run with sbatch from the repo root}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONPATH="$PWD:${PYTHONPATH:-}"
out=${HRES_OUT:-$HOME/runs/hres_r2_v1}
for family in llama3 qwen3; do
    unset DATA_ROOT VALID_DATA VAL_GROUPS TRAIN_DATA
    export CONFIG=${family}_r2
    source ladder/launch/job_env.sh
    seeds=(1234)
    if [[ $family == llama3 ]]; then seeds+=(5678); fi
    srun --ntasks=1 --kill-on-bad-exit=1 ht-run "${PROBE_PYTHON:-$HOME/envs/megatron/bin/python}" \
        "${HRES_SCRIPT:-ladder/DAHC/dense/hres.py}" --family "$family" --valid "$VALID_DATA" \
        --init-seed "${seeds[@]}" --out "$out"
done
