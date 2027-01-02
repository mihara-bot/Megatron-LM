# Sourced by ladder/train.sh AFTER the ordinary Qwen rung, optimizer and run name.
# Preserve the 28-pass layer budget (N_EFF and all WSD endpoints) for four shared layers.
case "$CONFIG" in
    qwen3_r1|qwen3_r2|qwen3_r3) ;;
    *) echo "LoopLM needs CONFIG=qwen3_r1, qwen3_r2 or qwen3_r3" >&2; exit 1 ;;
esac
case "${LOOPLM_WINDOW:-}" in
    0|1|2|4) ;;
    *) echo "Set LOOPLM_WINDOW=0, 1, 2 or 4" >&2; exit 1 ;;
esac
if [[ $HEAD != plain || $RESID != prenorm || ${MODEL_ARGS[0]} != --num-layers ||
      ${MODEL_ARGS[1]} != 28 || -n ${FORK_CKPT:-}${BRANCH_PARENT:-}${MARGIN_DATA:-} ]]; then
    echo "LoopLM expects the plain 28-layer Qwen R recipe and its own checkpoints" >&2; exit 1
fi
if [[ ${LOOPLM_SWEEP:-0} == 1 ]]; then
    if [[ ${EVAL_ONLY:-0} != 1 || -n ${VALID_SETS:-} || $VALID_DATA =~ [[:space:]] ||
          ! ${LOOPLM_EVAL_ITERS:-10} =~ ^[1-9][0-9]*$ ]]; then
        echo "LoopLM sweep requires EVAL_ONLY=1, one validation set and positive eval iters" >&2
        exit 1
    fi
fi
MODEL_ARGS[1]=4
MODEL_ARGS+=(--looplm-num-loops 7 --looplm-history-window "$LOOPLM_WINDOW")
RUN+="_looplm4x7_w${LOOPLM_WINDOW}"
