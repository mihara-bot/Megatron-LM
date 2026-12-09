#!/bin/bash
# On one evaluation GPU, export the two endpoints and run the same held-out task per arm.
set -euo pipefail
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
prefix=$(realpath "${1:?expected run prefix printed by pilot_submit}")
arms=${2:-AEBC}
if [ "$#" -eq 1 ] && [ -f "${prefix}_D/DONE" ]; then arms=AEBCD; fi
case "$arms" in AE|ABC|AEBC|AEBCD|D) ;; *) echo "expected AE, ABC, AEBC, AEBCD or D" >&2; exit 1 ;; esac
backfill=${3:-}
if [[ -n "$backfill" && ( "$arms" != D || "$backfill" != --backfill ) ]]; then
    echo "--backfill applies to the standalone D evaluation" >&2; exit 1
fi
read -r target LR intervention final CONFIG < <(python - "$prefix/cohort.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(r["target"], r["lr"], r["treatment_end"], r["end"], r.get("config", "llama3_r1"))
PY
)
case "$target" in
    c11-code) TASKS=mmlu_high_school_computer_science ;;
    c01-qa) TASKS=gsm8k ;;
    c05-business) TASKS=mmlu_professional_accounting ;;
    *) echo "unknown target $target" >&2; exit 1 ;;
esac
OUT_ROOT=$(dirname "$(dirname "$prefix")")
export OUT_ROOT LR CONFIG OPT=muon HEAD=plain MARGIN_D=0 MARGIN_REVERSE=0 TAGS=pilot
export TASKS NUM_FEWSHOT=0 LOG_SAMPLES=1 VLLM_PYTHON=${VLLM_PYTHON:-/fast/users/zhuangxinlin/envs/vllm/bin/python}
export EVAL_ROOT="$prefix/benchmark"
unset LIMIT EVAL_DIR
if [ "$backfill" = --backfill ]; then
    export SEED=1234 TOKENS=auto TASK_SET=small
    unset FORCE MODEL_ARGS
fi
export ITERS=$intervention
if [ "$final" != "$intervention" ]; then ITERS+=" $final"; fi
for ((i = 0; i < ${#arms}; i++)); do
    dir=${prefix}_${arms:i:1}
    if [ "${DRY_RUN:-0}" != 1 ] && [ ! -f "$dir/DONE" ]; then echo "arm incomplete: $dir" >&2; exit 1; fi
    RUN=$(basename "$dir")
    export RUN
    bash ladder/eval/export.sh
    for it in $ITERS; do
        MODEL="$dir/hf/pilot_iter$it" bash ladder/eval/lm_eval.sh
        if [[ "$backfill" = --backfill && "$CONFIG" = llama3_r2 ]]; then
            # Match the historical full 12-task suite, including its default shot counts.
            (unset TASKS NUM_FEWSHOT
             EVAL_ROOT="$prefix/benchmark_small" MODEL="$dir/hf/pilot_iter$it" bash ladder/eval/lm_eval.sh)
        fi
    done
done
if [[ "$backfill" = --backfill && "${DRY_RUN:-0}" != 1 ]]; then
    python data_mixing/pilot_report.py "$prefix" --factorial > "$prefix/D_comparisons.tsv.tmp"
    mv "$prefix/D_comparisons.tsv.tmp" "$prefix/D_comparisons.tsv"
    touch "$prefix/eval_D.DONE"
fi
