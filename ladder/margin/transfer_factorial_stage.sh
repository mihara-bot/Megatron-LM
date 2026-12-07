#!/bin/bash
# One worker per node, launched by run_transfer_factorial.py from the Megatron checkout.
set -euo pipefail
source "$VENV/bin/activate"
case "${1:-sft}" in
    data)
        python -m ladder.margin.prepare_transfer_mixes --base "$BASE_DATA" --bundle "$SOURCE_BUNDLE" \
            --held-out "$HELD_OUT" --output "$MIX_ROOT" --tokenizer "$TOKENIZER"
        for arm in grid harp both; do
            python ladder/sft/datasets_cache.py --root "$OUT_ROOT/hf_datasets_cache" \
                "$MIX_ROOT/$arm/train.parquet" "$MIX_ROOT/$arm/valid.parquet"
        done
        ;;
    sft)
        export SFT_DATA_DIR="$MIX_ROOT/$ARM"
        source ladder/sft/common.sh
        [[ $(tracked_iter "$PRETRAIN_CKPT") == 27500 ]] || { echo "Expected R2 TPP50 iteration 27500"; exit 1; }
        exec bash ladder/margin/r2_matrix_stage.sh sft
        ;;
    eval)
        source ladder/sft/common.sh
        if [[ $ARM != base ]]; then
            [[ $(tracked_iter "$SFT_DIR/ckpt") == 8652 ]] || { echo "Expected final SFT iteration 8652"; exit 1; }
            TARGET=sft ITERS=8652 bash ladder/sft/export.sh
        fi
        export MODEL="$SFT_DIR/hf/iter_8652"
        if [[ $ARM != base ]]; then
            TASKS="harp_multi grid_shortest_multi" DATA_ROOT="$HELD_OUT/test" \
                EVAL_ROOT="$FACTOR_ROOT/test" bash ladder/sft/eval.sh
        fi
        TASKS=grid_shortest_multi DATA_ROOT="$SOURCE_BUNDLE/fresh" \
            EVAL_ROOT="$FACTOR_ROOT/fresh" bash ladder/sft/eval.sh
        ;;
    report)
        export MPLBACKEND=Agg
        exec python -m ladder.margin.report_transfer_factorial --results "$FACTOR_ROOT" \
            --held-out "$HELD_OUT" --bundle "$SOURCE_BUNDLE"
        ;;
    *) echo "Unknown transfer stage: $1" >&2; exit 2 ;;
esac
