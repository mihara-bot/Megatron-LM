# Sourced by ladder/launch/chain.sbatch. One arm per allocation. The directory includes
# the budget, so a short run can never silently become a full-length rewind.
family=${1:?}; width=${2:?}; init=${3:?}; arm=${4:?}; budget=${5:?}; root=${6:?}
name=ht-${family}_n${width}_is${init}-$arm-$budget
dir=$root/train/$name
ticket=$dir/ticket.json
if [[ $DRY != 1 ]]; then
    source "$HOME/envs/megatron/bin/activate" || exit 1
    printf '%s  %s\n' "${TICKET_SHA256:?run through ticket.submit}" "$ticket" | sha256sum --check - || exit 1
    exec 9>"$dir/train.lock"
    flock -n 9 || exit 1
fi
unset DATA_ROOT TRAIN_DATA VALID_DATA VALID_SETS TOKENIZER VAL_GROUPS VALID_NAMES VENV
unset FORK_CKPT FORK_ITER MHC_PROBE_OUT MHC_BLUEPRINT MHC_BLUEPRINT_TAG MHC_BLUEPRINT_PARTS
unset MHC_BLUEPRINT_T MHC_BLUEPRINT_SHUFFLE MARGIN_DATA REGMIX_V21_PLAN PHASE_PLAN EVAL_ONLY
unset EXTRA_ARGS WANDB_PROJECT ENTRY SKIP_TOKENIZER_CHECK
unset HC4_P0 HC4_P1 HC4_P2 HC4_P3 HC4_P4
export CONFIG=${family}_r2 OPT=muon SEED=1234 INIT_SEED=$init RESID=mhc$width
export MBS=8 MIN_LR=0 GPUS_PER_NODE=8 HEAD=plain MHC_FUSED=0 MHC_RECOMPUTE=0 MHC_TRANSITIONS=fixed
export HRES_TICKET_DIAGNOSTICS=$dir/diagnostics
export OUT_ROOT=$dir SAVE_KEEP=starts PRETRAIN_DATA_CACHE=$HOME/ckpts/data_cache
case "$family" in llama3) export LR=2e-3 ;; qwen3) export LR=2.8e-3 ;; *) exit 1 ;; esac
export CHAIN_LOGS=$dir
if [[ $arm != original ]]; then export EXTRA_ARGS="--mhc-ticket-path $ticket"; fi
case "$budget" in
    smoke)
        # Exercise both distributed checkpoint writing and strict resume before a long run.
        CHAIN_RETRIES=0
        final=main; target=20
        marker=$dir/runs/$name/ckpt/main/latest_checkpointed_iteration.txt
        current=0
        if [[ $DRY != 1 && -f $marker ]]; then current=$(cat "$marker") || exit 1; fi
        if (( current < 10 )); then
            step smoke - RUN="$name" MODE=stable EXTRA_ARGS="${EXTRA_ARGS:-} --exit-interval 10" || exit 1
            if [[ $DRY != 1 && $(cat "$marker") != 10 ]]; then exit 1; fi
        fi
        if (( current < target )); then
            step resume - RUN="$name" MODE=stable \
                EXTRA_ARGS="${EXTRA_ARGS:-} --exit-on-missing-checkpoint --exit-interval 20" || exit 1
        fi ;;

    20|50)
        step stable - RUN="$name" MODE=stable STOP_TPP="$budget" || exit 1
        step decay stable RUN="$name" MODE=branch TPP="$budget" \
            EXTRA_ARGS="${EXTRA_ARGS:-} --exit-on-missing-checkpoint" || exit 1
        final=tpp$budget; target=$((550*budget)) ;;
    100)
        step stable - RUN="$name" MODE=stable || exit 1
        final=main; target=55000 ;;
    *) exit 1 ;;
esac
if [[ $DRY != 1 ]]; then
    current=$(cat "$dir/runs/$name/ckpt/$final/latest_checkpointed_iteration.txt") || exit 1
    [[ $current == "$target" ]] || exit 1
    echo "$JOB $final $target" > "$dir/done"
fi
