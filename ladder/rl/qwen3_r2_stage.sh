#!/usr/bin/env bash
# Run one stage of the Qwen3 R2 Countdown graph from its submitting checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
source "$VENV/bin/activate"
export PYTHONPATH="$PWD:$(dirname "$VENV")/megatron-rlvr-extra-033920da3${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NNODES=1 NODE_RANK=0 MASTER_ADDR=localhost MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
source ladder/sft/common.sh
export SFT_RUN=$SFT_NAME
stage=${1:?expected a graph stage}

if [[ $stage == data ]]; then
    [[ $(tracked_iter "$PRETRAIN_CKPT") == 27500 ]] || { echo "Expected Qwen TPP50 step 27500" >&2; exit 1; }
    python - "$TOKENIZER" <<'PY'
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
if (len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (151669, None, 151645, 151643):
    raise ValueError("Unexpected Qwen3 R2 tokenizer or special tokens")
PY
    if [[ ! -f $RL_DATA ]]; then
        python -m ladder.rl.prepare_countdown --data-root "$DATA_ROOT" \
            --sft-dir "$DATA_ROOT/sft/countdown_half50k_k4/multi" --output "$RL_DATA"
    fi
    # Pin the exact ordered split used for the Llama R2 comparison.
    echo "3de6b73dc743b1ea1637863ba2c7bfe90c21a070c0b1329ad68118bbae763d0e  $RL_DATA" | sha256sum -c -
    python ladder/margin/prepare_r2_mixed_sft.py --allow-tokenizer-drops
    python ladder/sft/datasets_cache.py --root "$OUT_ROOT/hf_datasets_cache" \
        "$SFT_DATA_DIR/train.parquet" "$SFT_DATA_DIR/valid.parquet"
    exit 0
fi

sft_steps=$(python - "$SFT_DATA_DIR/stats.json" "$SFT_GBS" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    print(json.load(f)["rows_out"] // int(sys.argv[2]))
PY
)
if [[ $stage == sft ]]; then
    bash ladder/sft/train_sft.sh
fi
[[ $(tracked_iter "$SFT_DIR/ckpt") == "$sft_steps" ]] || { echo "SFT checkpoint has not reached $sft_steps" >&2; exit 1; }
if [[ $stage == sft ]]; then exit 0; fi

export RL_PRESET=epoch RL_STEPS=16088 RL_SAVE_INTERVAL=2000 RL_RETAIN_INTERVAL=20000 RL_EVAL_INTERVAL=250
if [[ $stage == probe ]]; then
    export RL_PRESET=probe RL_STEPS=12 RL_EVAL_INTERVAL=12 RL_SAVE_INTERVAL=12 RL_RETAIN_INTERVAL=24
fi
export RL_RUN_DIR="$OUT_ROOT/rlvr/$SFT_RUN/$(basename "$RL_DATA" .json)/${RL_PRESET}_m${RL_MARGIN}_lr${RL_LR}_s${RL_SEQ_LEN}_seed${SEED}"
case "$stage" in
    probe|train)
        bash ladder/rl/train_countdown.sh
        python -m ladder.rl.check_countdown_run "$RL_RUN_DIR" "$RL_STEPS" "$RL_EVAL_INTERVAL"
        ;;
    step0|final)
        model_run=$SFT_DIR
        export ITER=$sft_steps
        eval_args=(--tasks countdown_rl_validation --num-samples 8 --max-problems 256)
        if [[ $stage == final ]]; then
            model_run=$RL_RUN_DIR
            export ITER=$RL_STEPS
            eval_args=(--tasks countdown_sft countdown_multi --num-samples 32)
        fi
        export CKPT="$model_run/ckpt" OUT="$model_run/hf/iter_$ITER"
        bash ladder/export/export_hf.sh
        bash ladder/sft/eval/run_isolated.sh "$VLLM_PYTHON" ladder/sft/eval/eval_vllm.py \
            --model "$OUT" --data-root "$DATA_ROOT" --output-dir "$model_run/countdown_eval/$stage" \
            --temperature 1 --top-p 1 --seed "$SEED" --max-total-tokens "$RL_SEQ_LEN" \
            --no-greedy --countdown-diagnostics "${eval_args[@]}"
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
