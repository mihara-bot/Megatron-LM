#!/bin/bash
# Worker entry points for run_r2_margin_matrix.py, executed from the Megatron checkout.
set -euo pipefail
source "$VENV/bin/activate"
stage=${1:-sft}
case "$stage" in
    data)
        python ladder/margin/prepare_r2_mixed_sft.py
        python ladder/sft/datasets_cache.py --root "$OUT_ROOT/hf_datasets_cache" \
            "$SFT_DATA_DIR/train.parquet" "$SFT_DATA_DIR/valid.parquet"
        ;;
    sft)
        # Save on epoch boundaries and preemption; the next save may reclaim the previous one.
        # A retention interval past the final iteration preserves only the latest checkpoint.
        retain=$(python -c 'import json, os; s=json.load(open(os.environ["SFT_DATA_DIR"]+"/stats.json")); print((s["epochs"]+1)*(s["examples"]//int(os.environ["SFT_GBS"])))')
        export EXTRA_ARGS="--save-retain-interval $retain"
        exec bash ladder/sft/train_sft.sh
        ;;
    pretrained|final)
        source ladder/sft/common.sh
        if [[ $stage == pretrained ]]; then
            export TARGET=pretrained
            it=$(tracked_iter "$PRETRAIN_CKPT")
            [[ $it == "${TPP50_ITER:-27500}" ]] || { echo "Incomplete TPP50 checkpoint: $it"; exit 1; }
            export MODEL="$OUT_ROOT/runs/$PRETRAIN_RUN/hf/tpp50_iter$it"
        else
            export TARGET=sft
            it=$(tracked_iter "$SFT_DIR/ckpt")
            target=$(python -c 'import json,os; print(json.load(open(os.environ["SFT_DATA_DIR"]+"/stats.json"))["rows_out"]//int(os.environ["SFT_GBS"]))')
            [[ $it == "$target" ]] || { echo "Incomplete SFT checkpoint: $it / $target"; exit 1; }
            export MODEL="$SFT_DIR/hf/iter_$it"
        fi
        ITERS=latest bash ladder/sft/export.sh
        TASKS="gsm8k math countdown_sft countdown_multi" TEMPERATURE=0.6 bash ladder/sft/eval.sh
        if [[ $stage == final ]]; then
            for t in 0.4 0.8 1 1.2 1.4; do
                TASKS=countdown_multi TEMPERATURE=$t bash ladder/sft/eval.sh
            done
        fi
        ;;
    plot)
        export MPLBACKEND=Agg
        exec python ladder/margin/plot_r2_margin_matrix.py
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
