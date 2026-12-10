#!/bin/bash
# Benchmarks of decay-phase runs at the end of the decay; data_mixing/r2_anneal.py submits it on one GPU after
# the arms. Per run: export pilot_iter27500, the 12 small zero-shot lm-eval tasks, and data_mixing/bench_bpb.py on
# BENCH_ITEMS. Then the paired tables benchmark_small/scores.tsv and bench.tsv under the run prefix.
#   bash data_mixing/r2_anneal_eval.sh PREFIX EXPERIMENT LABEL...
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
prefix=$(realpath "${1:?expected experiment run prefix}")
experiment=${2:?expected the r2_anneal experiment}
shift 2
if [ $# -eq 0 ]; then echo "expected run labels" >&2; exit 2; fi
export CONFIG=llama3_r2 OPT=muon LR=2e-3 HEAD=plain MARGIN_D=0 MARGIN_REVERSE=0
export OUT_ROOT=$(dirname "$(dirname "$prefix")")
export TAGS=pilot ITERS=27500 TASK_SET=small SEED=1234 TOKENS=auto LOG_SAMPLES=1
export VLLM_PYTHON=${VLLM_PYTHON:-/fast/users/zhuangxinlin/envs/vllm/bin/python}
export EVAL_ROOT="$prefix/benchmark_small"
BENCH_ITEMS=${BENCH_ITEMS:-/fast/users/zhuangxinlin/data/bench_items/small_train_n1000.jsonl}
unset NUM_FEWSHOT LIMIT TASKS EVAL_DIR MODEL_ARGS FORCE
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
mkdir -p "$prefix/bench"
for label in "$@"; do
    run=${prefix}_$label
    test -f "$run/DONE"
    export RUN=$(basename "$run")
    bash ladder/eval/export.sh
    model=$run/hf/pilot_iter$ITERS
    MODEL="$model" EVAL_DIR="$EVAL_ROOT/$RUN/pilot_iter$ITERS" bash ladder/eval/lm_eval.sh
    python data_mixing/bench_bpb.py --model "$model" --items "$BENCH_ITEMS" --out "$prefix/bench/$label.json" \
        --skip-current
done
source ladder/eval/task_sets.sh
python -m data_mixing.r2_anneal --experiment "$experiment" --collect "$prefix" "$TASKS"
touch "$prefix/eval_small.DONE"
