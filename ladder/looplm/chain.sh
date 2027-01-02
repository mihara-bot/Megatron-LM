# Sourced by ladder/launch/chain.sbatch. Each arm gets its own trunk, decay and eval.
export CONFIG=${CONFIG:-qwen3_r2} OPT=muon HEAD=plain RESID=prenorm VAL_GROUPS=0
export EVAL_ONLY=0 LOOPLM_SWEEP=0
unset VALID_SETS
budget=${LOOPLM_TPP:-20}
case "$budget" in 20|50|100) ;; *) echo "LOOPLM_TPP must be 20, 50 or 100" >&2; exit 1 ;; esac
for w in ${LOOPLM_WINDOWS:-0 1 2 4}; do
    name="${CONFIG}_looplm4x7_w${w}_tpp${budget}"
    arm=("LOOPLM_WINDOW=$w")
    if [[ -n ${LOOPLM_LR:-} ]]; then arm+=("LR=$LOOPLM_LR"); fi
    dep=-
    if [[ ${LOOPLM_EVAL_ONLY:-0} != 1 ]]; then
        step "stable$w" - "NAME=${name}_stable" "${arm[@]}" MODE=stable "STOP_TPP=$budget"
        dep=stable$w
    fi
    target=(MODE=stable)
    if [[ $budget != 100 ]]; then
        target=(MODE=branch "TPP=$budget")
        if [[ ${LOOPLM_EVAL_ONLY:-0} != 1 ]]; then
            step "decay$w" "$dep" "NAME=${name}_decay" "${arm[@]}" "${target[@]}"
            dep=decay$w
        fi
    fi
    step "eval$w" "$dep" "NAME=${name}_eval" "${arm[@]}" "${target[@]}" \
         EVAL_ONLY=1 LOOPLM_SWEEP=1
done
