#!/bin/bash
# Scheduled by submit.py on one idle GPU.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
unset DATA_ROOT VALID_DATA VALID_SETS VAL_GROUPS TRAIN_DATA TOKENIZER
export CONFIG="${2}_r2" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
source ladder/launch/job_env.sh
exec srun --ntasks=1 --kill-on-bad-exit=1 ht-run "${PROBE_PYTHON:-$HOME/envs/megatron/bin/python}" \
    -m ladder.DAHC.ticket.probe "$@" --train "$TRAIN_DATA" --valid "$VALID_DATA"
