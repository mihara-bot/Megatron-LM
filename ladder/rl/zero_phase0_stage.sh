#!/usr/bin/env bash
# One zero-RL phase-0 job (ladder/rl/zero_phase0.py submits it): the vLLM eval of one HF model on each task in
# TASKS, at the GRPO rollout settings (temperature 1, top-p 1), with per-token statistics, into OUT_DIR/<task>.
# --resume keeps finished chunks of 64 problems, so a preempted idle job loses at most one chunk.
# Required: MODEL, OUT_DIR, TASKS, DATA_ROOT, VLLM_PYTHON. Optional: NUM_SAMPLES (64), MAX_PROBLEMS (1024),
# SEED (1234), FORCE=1 (redo a task whose summary.json exists), DRY_RUN=1 (print the commands only).
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MODEL:?}" "${OUT_DIR:?}" "${TASKS:?}" "${DATA_ROOT:?}" "${VLLM_PYTHON:?}"
MODEL=$(python3 -m ladder.polaris_archive --prepare "$MODEL")
if [[ ${DRY_RUN:-0} != 1 && ! -f $MODEL/config.json ]]; then
    echo "$MODEL is not an exported HF model (no config.json)" >&2; exit 1
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for task in $TASKS; do
    out=$OUT_DIR/$task
    if [[ -f $out/summary.json && ${FORCE:-0} != 1 ]]; then
        echo "$out/summary.json exists, skipped (FORCE=1 redoes it)"; continue
    fi
    extra=()
    # The Countdown GRPO runs capped prompt plus answer at 512 tokens (train_countdown.sh RL_SEQ_LEN).
    if [[ $task == countdown_* ]]; then extra=(--max-total-tokens 512); fi
    cmd=("$VLLM_PYTHON" ladder/sft/eval/eval_vllm.py --model "$MODEL" --data-root "$DATA_ROOT" --output-dir "$out"
         --tasks "$task" --num-samples "${NUM_SAMPLES:-64}" --max-problems "${MAX_PROBLEMS:-1024}"
         --temperature 1 --top-p 1 --seed "${SEED:-1234}" --no-greedy --token-stats --resume ${extra[@]+"${extra[@]}"})
    echo "+ ${cmd[*]}"
    if [[ ${DRY_RUN:-0} == 1 ]]; then continue; fi
    bash ladder/sft/eval/run_isolated.sh "${cmd[@]}"
done
