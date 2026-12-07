#!/bin/bash
# Run on a single GPU in the usual Polaris ht-run environment.
# TRANSFER_DATA contains the pilot/ and test/ directories from prepare_margin_transfer.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
split=${1:-pilot}
case "$split" in
    pilot|test) ;;
    *) echo "usage: bash ladder/margin/eval_transfer_r2.sh [pilot|test]" >&2; exit 2 ;;
esac

export DATA_ROOT="${TRANSFER_DATA:-/fast/users/zhuangxinlin/data/r2_margin_transfer_v2}/$split"
export EVAL_ROOT="${TRANSFER_RESULTS:-$PWD/logs/r2_sfn_5x5/transfer_v2_results}/$split"
export TEMPERATURE=${TEMPERATURE:-0.6}
export VLLM_PYTHON=${VLLM_PYTHON:-/fast/users/zhuangxinlin/envs/vllm/bin/python}
for task in harp_multi grid_shortest_multi; do test -s "$DATA_ROOT/$task.jsonl" || { echo "Missing $DATA_ROOT/$task.jsonl" >&2; exit 1; }; done
MODEL=$(python3 - <<'PY'
from ladder.margin.run_r2_margin_matrix import ROOT, STAGES, sft_name

for sft in STAGES:
    if sft[0] in ("zero", "f02", "r02"):
        print(ROOT / "ckpts" / "sft" / sft_name(STAGES[0], sft) / "hf" / "iter_8652")
PY
)
export MODEL
if [[ $split == pilot ]]; then
    # Sample more HARP solutions for blind review, keeping the grid budget matched to v1.
    TASKS=harp_multi NUM_SAMPLES=${NUM_SAMPLES:-64} bash ladder/sft/eval.sh
    TASKS=grid_shortest_multi NUM_SAMPLES=${NUM_SAMPLES:-16} exec bash ladder/sft/eval.sh
fi
TASKS="harp_multi grid_shortest_multi" NUM_SAMPLES=${NUM_SAMPLES:-64} exec bash ladder/sft/eval.sh
