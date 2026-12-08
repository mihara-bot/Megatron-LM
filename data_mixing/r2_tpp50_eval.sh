#!/bin/bash
# Evaluate all three final branches at the last stable step and at the end of decay.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
prefix=$(realpath "${1:?expected experiment run prefix}")
suite=${2:?expected small or code}
export CONFIG=llama3_r2 OPT=muon LR=2e-3 HEAD=plain MARGIN_D=0 MARGIN_REVERSE=0
export OUT_ROOT=$(dirname "$(dirname "$prefix")")
export TAGS=pilot ITERS="22000 27500" TASK_SET=small SEED=1234 TOKENS=auto LOG_SAMPLES=1
export VLLM_PYTHON=${VLLM_PYTHON:-/fast/users/zhuangxinlin/envs/vllm/bin/python}
export EVAL_ROOT="$prefix/benchmark_$suite"
unset NUM_FEWSHOT LIMIT TASKS EVAL_DIR MODEL_ARGS FORCE
case "$suite" in
    small) ;;
    code) export TASKS=humaneval,mbpp ;;
    *) echo "expected small or code" >&2; exit 2 ;;
esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
if [ "$suite" = small ]; then
    for name in target_large target; do
        python data_mixing/pilot_report.py "$prefix" --arms A C-short C-long --target-name "$name" \
            --baseline-prefix-log "${prefix}_prefix/pilot.log" > "$prefix/$name.tsv.tmp"
        mv "$prefix/$name.tsv.tmp" "$prefix/$name.tsv"
    done
fi
for arm in A C-short C-long; do
    run=${prefix}_$arm
    test -f "$run/DONE"
    export RUN=$(basename "$run")
    bash ladder/eval/export.sh
    for it in $ITERS; do
        MODEL="$run/hf/pilot_iter$it" EVAL_DIR="$EVAL_ROOT/$RUN/pilot_iter$it" bash ladder/eval/lm_eval.sh
    done
done
source ladder/eval/task_sets.sh
python -m data_mixing.r2_tpp50 --collect "$prefix" "$suite" "$TASKS"
touch "$prefix/eval_$suite.DONE"
