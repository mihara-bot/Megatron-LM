#!/bin/bash
# On one evaluation GPU, export the two endpoints and run the same held-out task per arm.
set -euo pipefail
prefix=$(realpath "${1:?expected run prefix printed by pilot_submit}")
arms=${2:-AEBC}
case "$arms" in AE|ABC|AEBC) ;; *) echo "expected AE, ABC or AEBC" >&2; exit 1 ;; esac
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
    done
done
