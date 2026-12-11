#!/bin/bash
# Build the items of the "bench" objective (data_mixing/bench_items.py), once per task set and lm-eval version.
# No GPU (a login node is fine); the vLLM environment, where lm-eval is installed (ladder/EVAL.md), offline from
# EVAL_DATA_DIR as ladder/eval/lm_eval.sh runs. From the repo root:
#   VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash data_mixing/bench_items.sh
# Variables (defaults): TASK_SET / TASKS (ladder/eval/task_sets.sh, small), PER_TASK (1000 documents per task; 0 =
#   every training document), SEED (0), EVAL_DATA_DIR (/fast/users/zhuangxinlin/data/lm_eval_hf),
#   OUT (/fast/users/zhuangxinlin/data/bench_items/<task set>_train_n<PER_TASK>.jsonl, <task set>_train_all.jsonl
#   for PER_TASK=0; the n1000 file is the default BENCH_ITEMS of data_mixing/mix_sweep.sh), DRY_RUN=1 (print the
#   command)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
source ladder/eval/task_sets.sh            # -> TASKS, TASK_SET_NAME
VLLM_PYTHON=${VLLM_PYTHON:-python}
EVAL_DATA_DIR=${EVAL_DATA_DIR:-/fast/users/zhuangxinlin/data/lm_eval_hf}
PER_TASK=${PER_TASK:-1000}
if [ "$PER_TASK" = 0 ]; then SIZE=all; else SIZE=n$PER_TASK; fi
OUT=${OUT:-/fast/users/zhuangxinlin/data/bench_items/${TASK_SET_NAME}_train_${SIZE}.jsonl}
case "$OUT" in /*) ;; *) OUT=$REPO/$OUT ;; esac

cmd=("$VLLM_PYTHON" "$REPO/data_mixing/bench_items.py" --tasks "$TASKS" --per-task "$PER_TASK" --seed "${SEED:-0}"
     --data-dir "$EVAL_DATA_DIR" --out "$OUT")
echo "+ ${cmd[*]}"
if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi
if [ ! -d "$EVAL_DATA_DIR" ]; then
    echo "$EVAL_DATA_DIR does not exist: run ladder/eval/download_datasets.sh first" >&2; exit 1
fi
cd "$EVAL_DATA_DIR"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 PYTHONSAFEPATH=1
exec bash "$REPO/ladder/sft/eval/run_isolated.sh" "${cmd[@]}"
