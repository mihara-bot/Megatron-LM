#!/usr/bin/env bash
# Run one stage of a GSM8K GRPO graph (ladder/rl/run_zero_rl.py, ladder/rl/run_gsm8k_grpo.py) from its checkout.
#   data          write the question pool RL_DATA (ladder/rl/prepare_gsm8k.py) unless it exists
#   train         GRPO from INIT_CKPT (checked to be at INIT_ITER; the probe is a short train), then verify the run
#   final | base  vLLM evaluation of the last GRPO step | of the starting model BASE_MODEL (HF) on EVAL_TASK with
#                 the training temperature; a finished evaluation is skipped (FORCE=1 redoes it)
# The launchers set INIT_CKPT, INIT_NAME (the run directory under $OUT_ROOT/rlvr), INIT_ITER, BASE_MODEL, EVAL_TASK
# and the RL_* settings of ladder/rl/train_countdown.sh. DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?expected a graph stage: data | train | final | base}
run() {
    if [[ ${DRY_RUN:-0} == 1 ]]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi
}
if [[ ${DRY_RUN:-0} != 1 ]]; then source "$VENV/bin/activate"; fi
export PYTHONPATH="$PWD${RL_EXTRA:+:$RL_EXTRA}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NNODES=1 NODE_RANK=0 MASTER_ADDR=localhost MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))

case "$stage" in
    entropy-scan|entropy-collect|entropy-report)
        run python -m ladder.rl.zero_entropy "${stage#entropy-}"
        exit 0 ;;
esac

if [[ $stage == data ]]; then
    if [[ ! -s $RL_DATA ]]; then
        run python -m ladder.rl.prepare_gsm8k --data-root "$DATA_ROOT" --output "$RL_DATA"
    fi
    exit 0
fi

: "${INIT_CKPT:?}" "${INIT_NAME:?}" "${INIT_ITER:?}" "${BASE_MODEL:?}" "${EVAL_TASK:?}"
export INIT_CKPT INIT_NAME
margin_tag=m${RL_MARGIN:-0}
if [[ ${RL_MARGIN_POSITIVE_ONLY:-0} == 1 ]]; then margin_tag+=pos; fi
pool_dir="$OUT_ROOT/rlvr/$INIT_NAME/$(basename "$RL_DATA" .json)"
export RL_RUN_DIR="$pool_dir/${RL_PRESET}_${margin_tag}_lr${RL_LR}_s${RL_SEQ_LEN}_seed${SEED}"

evaluate() {  # evaluate MODEL_DIR OUTPUT_DIR
    if [[ -s $2/summary.json && ${FORCE:-0} != 1 ]]; then   # eval_vllm writes summary.json, <task>.jsonl
        echo "$2/summary.json exists"; return
    fi
    run bash ladder/sft/eval/run_isolated.sh "$VLLM_PYTHON" ladder/sft/eval/eval_vllm.py \
        --model "$1" --data-root "$DATA_ROOT" --output-dir "$2" --tasks "$EVAL_TASK" \
        --temperature 1 --top-p 1 --num-samples "${NUM_SAMPLES:-16}" --seed "$SEED" --token-stats --resume
}

case "$stage" in
    train|entropy-train)
        iter_file="$INIT_CKPT/latest_checkpointed_iteration.txt"
        if [[ ${DRY_RUN:-0} != 1 || -f $iter_file ]]; then
            # $(<file): Megatron writes the iteration without a final newline, on which `read` fails under set -e
            start=$(<"$iter_file")
            [[ $start == "$INIT_ITER" ]] || { echo "$INIT_CKPT is at $start, expected $INIT_ITER" >&2; exit 1; }
        fi
        if [[ $stage == entropy-train ]]; then
            bash ladder/rl/train_countdown.sh --policy-temperature "${ZT_TRAIN_T:?}"
        else
            bash ladder/rl/train_countdown.sh
        fi
        run python -m ladder.rl.check_countdown_run "$RL_RUN_DIR" "$RL_STEPS" "$RL_EVAL_INTERVAL" \
            --env-id ladder_gsm8k --rollouts-per-step "$((RL_PROMPTS * 8))"
        ;;
    final|entropy-final)
        export CKPT="$RL_RUN_DIR/ckpt" ITER=$RL_STEPS OUT="$RL_RUN_DIR/hf/iter_$RL_STEPS"
        bash ladder/export/export_hf.sh
        if [[ $stage == entropy-final ]]; then
            run python -m ladder.rl.zero_entropy final "$OUT"
        else
            evaluate "$OUT" "$RL_RUN_DIR/gsm8k_eval/final"
        fi
        ;;
    entropy-base)
        run python -m ladder.rl.zero_entropy base "$BASE_MODEL"
        ;;
    base)
        evaluate "$BASE_MODEL" "$pool_dir/base_eval"
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
