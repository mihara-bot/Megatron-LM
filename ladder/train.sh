#!/bin/bash
# Ladder training entry point: the same script runs on every node, on both clusters.
# The launchers in ladder/launch/ only set the distributed variables below and call it.
#
# Schedule. Each rung (config) has one "stable" WSD run to TPP_MAX and decay branches at BRANCH_TPPS:
#   end iteration E(T)  = T * N_EFF tokens, rounded to a multiple of Q = lcm(5/4*SAVE_INTERVAL, EVAL_INTERVAL)
#   decay start S(T)    = 0.8 * E(T)   (a multiple of SAVE_INTERVAL, so the stable run has that checkpoint;
#                                       E(T) a multiple of EVAL_INTERVAL, so a branch validates at its end)
#   stable run          : warmup, constant LR, 1-sqrt decay over the last 20% of E(TPP_MAX)
#   branch at T         : loads the stable checkpoint at S(T), decays to 0 over [S(T), E(T)], stops at E(T)
# Every run of a rung passes --train-iters E(TPP_MAX), so Megatron builds the same dataset index
# (same epochs, same shuffle) and a branch reads exactly the batches the stable run would have read.
# Branches stop through --exit-interval instead.
#
# Required environment:
#   CONFIG        ladder/configs/<CONFIG>.sh, e.g. llama3_r1 (model shape, batch, schedule, LR)
#   TRAIN_DATA    Megatron prefix (without .bin/.idx), or a weighted blend "W1 PREFIX1 W2 PREFIX2 ..." for one
#                 dataset merged into several files (e.g. where the filesystem caps the file size); weights =
#                 token counts, so every file is read at the same rate. Several files without weights are refused:
#                 Megatron would then build one epoch only and cap the run at the data size.
#   VALID_DATA    one or more prefixes, space-separated (VALID_NAMES: optional names, same order)
#                 or VALID_SETS instead of both: a file with one "<name> <prefix>" line per set, e.g.
#                 the valid_sets.tsv of data_mixing/v1_val_groups.py (the launchers set it with VAL_GROUPS=1)
#   TOKENIZER     HF tokenizer directory
#   OUT_ROOT      shared directory for runs and the dataset index cache
# Optional:
#   OPT           ladder/configs/opt/<OPT>.sh: adamw (default) | muon | muon_ph | muon_gu | muon_ph_gu
#   MODE          stable (default) | branch | pilot (data_mixing/pilot_submit.py sets its fork and plan)
#   BRANCH_PARENT optional ckpt/main input for a new branch. Resume always uses the child's own saves.
#   TPP           branch target (MODE=branch), one of the config's BRANCH_TPPS
#   STOP_TPP      stable run only: stop at S(STOP_TPP) instead of finishing (LR sweeps stop at 100;
#                 rerunning later without STOP_TPP continues the same run to TPP_MAX)
#   FORK_CKPT, FORK_ITER
#                 stable run only: start from another run's checkpoint (FORK_CKPT, its ckpt/main) at FORK_ITER
#                 instead of from scratch, on the same schedule; once this run has a checkpoint of its own it
#                 resumes from that (data_mixing/mix_sweep.sh "fork")
#   PHASE_PLAN    stable run only: the training data's mixture changes at an iteration
#                 (data_mixing/phase_dataset.py; data_mixing/mix_sweep.sh "decay_groups" writes it)
#   HEAD, MARGIN_D, MARGIN_REVERSE, HEAD_SCALE, SFN_WEIGHT
#                 LM head + token margin, see ladder/configs/head.sh (default: plain head)
#   RESID, MHC_RECOMPUTE, MHC_FUSED
#                 residual connection: Pre-Norm (default), iHC, mHC or DA-mHC, see ladder/configs/hc.sh
#   LR, MBS, SEED, RUN (run directory name, default <CONFIG>_<OPT>_lr<LR><HEAD_TAG><HC_TAG><SEED_TAG>), WANDB_PROJECT, VENV
#   INIT_SEED     weight-initialization seed (--init-seed); SEED keeps the data order, so the run pairs with the
#                 one without INIT_SEED batch for batch (a seed-noise control). Run tag _is<INIT_SEED>
#   SAVE_KEEP     stable run only, which regular checkpoints stay on disk: all (default), every multiple of the gcd
#                 of the branch decay starts; or starts, only what a decay phase starts from (R2: 8800 / 22000 /
#                 44000) plus at most a few multiples in between. The last checkpoint always stays
#   PRETRAIN_DATA_CACHE  GPT shuffle indices (default $OUT_ROOT/data_cache)
#   NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT, GPUS_PER_NODE   (set by the launchers)
#   DRY_RUN=1     print the plan and the command, launch nothing
#   EVAL_ONLY=1   validate the run's last checkpoint (--skip-train): no training, nothing saved. For a run
#                 stopped during the validation after its last save (data_mixing/mix_sweep.sh uses it)
#   EVAL_STEP     with EVAL_ONLY=1: validate this iteration's checkpoint instead of the last one
#   MHC_PROBE_OUT with EVAL_ONLY=1 and an mHC RESID: run ladder/DAHC/mhc_probe.py, which records the mHC
#                 mappings over the validation tokens into this directory (rank files; ladder/DAHC/blueprint.py
#                 merges them). Uses the native mHC path (MHC_FUSED=0) and writes its command file there
#   SKIP_TOKENIZER_CHECK=1   skip ladder/data/check_tokenizer.py (tokenizer vs config vs data)
#   TORCH_ELASTIC_SHUTDOWN_TIMEOUT   seconds the ranks get to save after a SIGTERM (default 100)
#   LOOPLM_WINDOW 0 (BaseLoop), 1, 2 or 4: Qwen R 4x7 history experiment (ladder/looplm)
#   LOOPLM_SWEEP=1 with EVAL_ONLY=1: read out every loop on a fixed validation subset
#   EXTRA_ARGS    appended to the Megatron arguments
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
# CUDA_HOME, CPATH and TRITON_*_PATH for Triton / torch.compile (the image's own ENV is not in our jobs).
source ladder/env/cuda_env.sh

: "${CONFIG:?set CONFIG, e.g. CONFIG=llama3_r1}"
source "ladder/configs/${CONFIG}.sh"
OPT=${OPT:-adamw}
source "ladder/configs/opt/${OPT}.sh"
source ladder/configs/head.sh
if [ -n "${MHC_PROBE_OUT:-}" ]; then MHC_FUSED=${MHC_FUSED:-0}; fi   # the fused read does not return H_pre
source ladder/configs/hc.sh
configure_hc4_training
if [ -n "${MHC_PROBE_OUT:-}" ]; then
    if [[ "$RESID" == ihc* ]]; then echo "MHC_PROBE_OUT needs H_res and cannot probe iHC" >&2; exit 1; fi
    if [ "${EVAL_ONLY:-0}" != 1 ] || [ "$RESID" = prenorm ] || [ "$MHC_FUSED" != 0 ]; then
        echo "MHC_PROBE_OUT needs EVAL_ONLY=1, an mHC RESID and MHC_FUSED=0" >&2; exit 1
    fi
    export MHC_PROBE_OUT
fi
if [ -n "${VALID_SETS:-}" ]; then
    if [ -n "${VALID_DATA:-}" ] || [ -n "${VALID_NAMES:-}" ]; then
        echo "set VALID_SETS or VALID_DATA/VALID_NAMES, not both" >&2; exit 1
    fi
    VALID_SETS=$(python3 -m ladder.polaris_archive --map "$VALID_SETS")
    if [ ! -f "$VALID_SETS" ]; then echo "VALID_SETS=$VALID_SETS does not exist" >&2; exit 1; fi
    VALID_NAMES=$(awk 'NF { printf "%s ", $1 }' "$VALID_SETS")
    VALID_DATA=$(awk 'NF { printf "%s ", $2 }' "$VALID_SETS")
fi
: "${TRAIN_DATA:?}" "${VALID_DATA:?}" "${TOKENIZER:?}" "${OUT_ROOT:?}"
read -r -a TRAIN_LIST <<< "$TRAIN_DATA"
if [[ $TRAIN_DATA == *"/fast/users/zhuangxinlin/"* ]]; then
    TRAIN_DATA=$(python3 -m ladder.polaris_archive --map "${TRAIN_LIST[@]}")
    read -r -a TRAIN_LIST <<< "$TRAIN_DATA"
fi
TRAIN_PREFIXES=("${TRAIN_LIST[@]}")   # without the weights, for check_tokenizer.py
if [ "${#TRAIN_LIST[@]}" -gt 1 ]; then
    num_re='^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$'
    TRAIN_PREFIXES=()
    for ((k = 0; k < ${#TRAIN_LIST[@]}; k++)); do
        if ((k % 2 == 1)); then TRAIN_PREFIXES+=("${TRAIN_LIST[k]}")
        elif ! [[ ${TRAIN_LIST[k]} =~ $num_re ]]; then TRAIN_PREFIXES=(); break; fi
    done
    if ((${#TRAIN_LIST[@]} % 2 == 1)) || [ "${#TRAIN_PREFIXES[@]}" -eq 0 ]; then
        echo "TRAIN_DATA with several files must be \"W1 PREFIX1 W2 PREFIX2 ...\" (weights required): $TRAIN_DATA" >&2
        exit 1
    fi
fi

MODE=${MODE:-stable}
SEED=${SEED:-1234}
SEED_TAG=""
SEED_ARGS=()
if [ -n "${INIT_SEED:-}" ]; then
    if ! [[ $INIT_SEED =~ ^[1-9][0-9]*$ ]]; then echo "INIT_SEED must be a positive integer, got $INIT_SEED" >&2; exit 1; fi
    SEED_TAG="_is${INIT_SEED}"
    SEED_ARGS=(--init-seed "$INIT_SEED")
fi
if [[ -n ${BRANCH_PARENT:-} && -z ${RUN:-} ]]; then
    echo "BRANCH_PARENT requires an explicit child RUN" >&2; exit 1
fi
RUN=${RUN:-${CONFIG}_${OPT}_lr${LR}${HEAD_TAG}${HC_TAG}${SEED_TAG}}
if [[ -n ${LOOPLM_WINDOW:-} || ${LOOPLM_SWEEP:-0} == 1 ]]; then
    source ladder/looplm/config.sh
fi
RUN_DIR=$(python3 -m ladder.polaris_archive --map "$OUT_ROOT/runs/$RUN")
if [ -n "${FORK_CKPT:-}" ]; then FORK_CKPT=$(python3 -m ladder.polaris_archive --map "$FORK_CKPT"); fi
if [ -n "${PILOT_PARENT:-}" ]; then PILOT_PARENT=$(python3 -m ladder.polaris_archive --map "$PILOT_PARENT"); fi
PRETRAIN_DATA_CACHE=${PRETRAIN_DATA_CACHE:-$OUT_ROOT/data_cache}

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
if [ "$NODE_RANK" -ge "$NNODES" ]; then
    echo "NODE_RANK=$NODE_RANK but NNODES=$NNODES: check how the launcher maps the cluster's variables" >&2
    exit 1
fi

# ---- schedule -----------------------------------------------------------------------------------
TOK_PER_ITER=$((GBS * SEQ_LEN))
if [ $((SAVE_INTERVAL % 4)) -ne 0 ]; then echo "SAVE_INTERVAL must be a multiple of 4" >&2; exit 1; fi
gcd() { local a=$1 b=$2 t; while [ "$b" -ne 0 ]; do t=$((a % b)); a=$b; b=$t; done; echo "$a"; }
Q_A=$((SAVE_INTERVAL * 5 / 4))
Q=$((Q_A / $(gcd "$Q_A" "$EVAL_INTERVAL") * EVAL_INTERVAL))   # lcm
end_iter() {   # E(T): T * N_EFF tokens, rounded to a multiple of Q iterations
    echo $(( (($1 * N_EFF) + TOK_PER_ITER * Q / 2) / (TOK_PER_ITER * Q) * Q ))
}
decay_start() { echo $(( $(end_iter "$1") * 4 / 5 )); }
latest_iter() {   # iteration in a checkpoint directory's tracker file, 0 if none
    local f=$1/latest_checkpointed_iteration.txt
    if [ -f "$f" ]; then cat "$f"; else echo 0; fi
}

E_MAX=$(end_iter "$TPP_MAX")
S_MAX=$(decay_start "$TPP_MAX")
# The stable run keeps only the checkpoints the branches start from: every multiple of the gcd of the
# branch decay starts (all multiples of SAVE_INTERVAL). Other regular saves are resume points only and
# are deleted once the next one lands; the final save at E(TPP_MAX) is kept.
RETAIN=0
for t in $BRANCH_TPPS; do RETAIN=$(gcd "$(decay_start "$t")" "$RETAIN"); done
if [ "$RETAIN" -eq 0 ]; then RETAIN=$SAVE_INTERVAL; fi
MAIN_CKPT=$RUN_DIR/ckpt/main
if [ -n "${BRANCH_PARENT:-}" ]; then
    if [[ $MODE != branch || ${EVAL_ONLY:-0} == 1 ]]; then
        echo "BRANCH_PARENT requires MODE=branch and a separate RUN" >&2; exit 1
    fi
    BRANCH_PARENT=$(python3 -m ladder.polaris_archive --map "$BRANCH_PARENT")
    if [[ $BRANCH_PARENT != /*/ckpt/main || $BRANCH_PARENT == "$MAIN_CKPT" ]]; then
        echo "Expected another run's absolute ckpt/main path: $BRANCH_PARENT" >&2; exit 1
    fi
fi
if [ "${DRY_RUN:-0}" != 1 ]; then
    python3 -m ladder.polaris_archive "$RUN_DIR" "${TRAIN_PREFIXES[@]}" "${FORK_CKPT:-}" "${PILOT_PARENT:-}" "${BRANCH_PARENT:-}"
fi

print_plan() {
    # ladder/analysis/lr_fit.py keys runs by this header: the head tag keeps margin runs apart from the
    # plain-head run with the same LR (empty for the plain head, so existing logs parse as before).
    echo "== $CONFIG + $OPT${HEAD_TAG}${HC_TAG}: N_eff $N_EFF, $TOK_PER_ITER tokens/iter, warmup $WARMUP_ITERS, LR $LR"
    echo "   LM head: ${HEAD_ARGS[*]:-plain}"
    echo "   residual: ${HC_ARGS[*]:-pre-norm}"
    if (( ${#HC4_ENV[@]} )); then echo "   HC4: ${HC4_ENV[*]}"; fi
    echo "   save every $SAVE_INTERVAL (stable run keeps multiples of $RETAIN), validate every $EVAL_INTERVAL, branch ends on multiples of $Q"
    printf "   %-8s %10s %10s %12s %8s\n" target decay_from end tokens TPP
    for t in $BRANCH_TPPS $TPP_MAX; do
        local e s
        e=$(end_iter "$t"); s=$(decay_start "$t")
        awk -v t="$t" -v s="$s" -v e="$e" -v k="$TOK_PER_ITER" -v n="$N_EFF" \
            'BEGIN { printf "   TPP%-5s %10d %10d %11.2fB %8.1f\n", t, s, e, e*k/1e9, e*k/n }'
    done
}

SCHED_ARGS=(
    --train-iters "$E_MAX"
    --lr "$LR"
    --min-lr "$MIN_LR"
    --lr-warmup-iters "$WARMUP_ITERS"
    --lr-decay-style WSD
    --lr-wsd-decay-style minus_sqrt
)
PRETRAIN=(pretrain_gpt.py)
if [ -n "${MARGIN_DATA:-}" ]; then
    if [[ $CONFIG != qwen3_r2 || $RUN != *"_${MARGIN_DATA}" ||
          -n "${REGMIX_V21_PLAN:-}${PHASE_PLAN:-}${FORK_CKPT:-}${MHC_PROBE_OUT:-}" ||
          ! ( ( $MODE = stable && ${STOP_TPP:-} = 50 ) || ( $MODE = branch && ${TPP:-} = 50 ) ) ]]; then
        echo "MARGIN_DATA requires its own Qwen3 R2 TPP50 run (ladder/margin/run_pretrain_data.py)" >&2
        exit 1
    fi
    PRETRAIN=(-m ladder.margin.pretrain_data)
fi
if [ -n "${REGMIX_V21_PLAN:-}" ]; then
    if [ "$MODE" != stable ] || [ -n "${PHASE_PLAN:-}${FORK_CKPT:-}${MHC_PROBE_OUT:-}${STOP_TPP:-}" ]; then
        echo "RegMix v2.1 requires a full static run" >&2; exit 1
    fi
    PRETRAIN=(-m data_mixing.pretrain_regmix_v21)
fi
case "$MODE" in
stable)
    TAG=main
    CKPT=$MAIN_CKPT
    TARGET=$E_MAX
    SCHED_ARGS+=(--lr-decay-iters "$E_MAX" --lr-wsd-decay-iters $((E_MAX - S_MAX)))
    if [ -n "${STOP_TPP:-}" ] && [ "$STOP_TPP" != "$TPP_MAX" ]; then
        TARGET=$(decay_start "$STOP_TPP")
        SCHED_ARGS+=(--exit-interval "$TARGET")
    fi
    LOAD_ARGS=(--load "$CKPT")
    if [ -n "${FORK_CKPT:-}" ] && [ "$(latest_iter "$CKPT")" -eq 0 ]; then
        : "${FORK_ITER:?FORK_CKPT needs FORK_ITER, the iteration to start from}"
        if [ ! -d "$FORK_CKPT/iter_$(printf %07d "$FORK_ITER")" ] && [ "${DRY_RUN:-0}" != 1 ]; then
            echo "FORK_CKPT=$FORK_CKPT has no checkpoint at iteration $FORK_ITER" >&2; exit 1
        fi
        LOAD_ARGS=(--load "$FORK_CKPT" --ckpt-step "$FORK_ITER" --exit-on-missing-checkpoint)
    fi
    if [ -n "${PHASE_PLAN:-}" ]; then PRETRAIN=(-m data_mixing.pretrain_phase); fi
    case "${SAVE_KEEP:-all}" in
    all) ;;
    starts)
        # Megatron deletes the previous checkpoint when the next one lands, unless it is a multiple of RETAIN. So
        # only the decay starts this job still passes matter: from the checkpoint it resumes at (deleted by the
        # first new save otherwise) to TARGET (the last save, kept). Use the largest interval that keeps them.
        from=$(latest_iter "$CKPT"); RETAIN=0
        for s in $(for t in $BRANCH_TPPS; do decay_start "$t"; done) "$S_MAX"; do
            if [ "$s" -ge "$from" ] && [ "$s" -lt "$TARGET" ]; then RETAIN=$(gcd "$s" "$RETAIN"); fi
        done
        if [ "$RETAIN" -eq 0 ]; then RETAIN=$S_MAX; fi ;;
    *) echo "SAVE_KEEP must be all or starts, got $SAVE_KEEP" >&2; exit 1 ;;
    esac
    SAVE_ARGS=(--save "$CKPT" --save-interval "$SAVE_INTERVAL" --save-retain-interval "$RETAIN")
    ;;
branch)
    : "${TPP:?MODE=branch needs TPP, one of: $BRANCH_TPPS}"
    case " $BRANCH_TPPS " in *" $TPP "*) ;; *) echo "TPP=$TPP is not in BRANCH_TPPS ($BRANCH_TPPS)" >&2; exit 1 ;; esac
    TAG=tpp$TPP
    CKPT=$RUN_DIR/ckpt/$TAG
    MAIN_CKPT=${BRANCH_PARENT:-$MAIN_CKPT}
    TARGET=$(end_iter "$TPP")
    S=$(decay_start "$TPP")
    SCHED_ARGS+=(--lr-decay-iters "$TARGET" --lr-wsd-decay-iters $((TARGET - S))
                 --override-opt-param-scheduler --exit-interval "$TARGET")
    if [ "$(latest_iter "$CKPT")" -gt 0 ]; then
        LOAD_ARGS=(--load "$CKPT")                         # resume this branch
    else
        start=$MAIN_CKPT/iter_$(printf %07d "$S")
        if [ ! -d "$start" ] && [ "${DRY_RUN:-0}" != 1 ]; then
            echo "branch TPP$TPP starts from $start, which does not exist yet (stable run at $(latest_iter "$MAIN_CKPT"))" >&2
            exit 1
        fi
        LOAD_ARGS=(--load "$MAIN_CKPT" --ckpt-step "$S")   # fork from the stable run
        if [ -n "${BRANCH_PARENT:-}" ]; then LOAD_ARGS+=(--exit-on-missing-checkpoint); fi
    fi
    # Megatron needs retain % save == 0, and E(T) is generally not a multiple of SAVE_INTERVAL. Save
    # every (E-S)/k instead, the smallest k that keeps it within SAVE_INTERVAL: S = 4(E-S), so the saves
    # land on S + j(E-S)/k and the last one on E; retain E keeps only that one.
    span=$((TARGET - S)); k=$(( (span + SAVE_INTERVAL - 1) / SAVE_INTERVAL ))
    while [ $((span % k)) -ne 0 ]; do k=$((k + 1)); done
    SAVE_ARGS=(--save "$CKPT" --save-interval $((span / k)) --save-retain-interval "$TARGET")
    ;;
pilot)
    # Retain the parent train-iters and WSD schedule: reducing train-iters changes
    # the GPT shuffle cache. The plan instead bounds the loader and the exit step.
    : "${PILOT_PARENT:?}" "${PILOT_START:?}" "${PILOT_END:?}" "${PILOT_EVAL:?}" "${PILOT_PLAN:?}" "${PILOT_ARM:?}"
    TAG=pilot
    CKPT=$RUN_DIR/ckpt/$TAG
    TARGET=$PILOT_END
    EVAL_INTERVAL=$PILOT_EVAL
    PRETRAIN=(-m data_mixing.pretrain_pilot)
    pilot_retain=${PILOT_TREATMENT_END:-$TARGET}
    if [ -n "${PILOT_TPP:-}" ]; then
        case " $BRANCH_TPPS " in *" $PILOT_TPP "*) ;; *) echo "unknown pilot TPP $PILOT_TPP" >&2; exit 1 ;; esac
        decay_end=$(end_iter "$PILOT_TPP")
        pilot_retain=$(decay_start "$PILOT_TPP")
        SCHED_ARGS+=(--lr-decay-iters "$decay_end" --lr-wsd-decay-iters $((decay_end - pilot_retain))
                     --override-opt-param-scheduler)
    else
        SCHED_ARGS+=(--lr-decay-iters "$E_MAX" --lr-wsd-decay-iters $((E_MAX - S_MAX)))
    fi
    SCHED_ARGS+=(--exit-interval "$TARGET")
    if [ "$(latest_iter "$CKPT")" -gt 0 ]; then
        LOAD_ARGS=(--load "$CKPT")
    else
        LOAD_ARGS=(--load "$PILOT_PARENT" --ckpt-step "$PILOT_START" --exit-on-missing-checkpoint)
    fi
    SAVE_ARGS=(--save "$CKPT" --save-interval "$PILOT_EVAL")
    if [[ $CONFIG == llama3_r2 ]]; then
        # Retain the treatment endpoint for export, and the latest checkpoint for resume.
        SAVE_ARGS+=(--save-retain-interval "$pilot_retain")
    fi
    ;;
*)
    echo "MODE must be stable, branch or pilot, got $MODE" >&2; exit 1 ;;
esac
if [ "$MODE" != stable ] && [ -n "${FORK_CKPT:-}${PHASE_PLAN:-}" ]; then
    echo "FORK_CKPT and PHASE_PLAN are for MODE=stable only (MODE=$MODE)" >&2; exit 1
fi

if [ "${EVAL_ONLY:-0}" = 1 ]; then   # the last checkpoint of this run (or branch), validated as it is
    if [ "$(latest_iter "$CKPT")" -eq 0 ] && [ "${DRY_RUN:-0}" != 1 ]; then
        echo "EVAL_ONLY=1: no checkpoint in $CKPT" >&2; exit 1
    fi
    LOAD_ARGS=(--load "$CKPT")
    if [[ ${LOOPLM_SWEEP:-0} == 1 ]]; then
        # Never silently compare a preempted run's partial checkpoint to a finished arm.
        EVAL_STEP=${EVAL_STEP:-$TARGET}
    fi
    if [ -n "${EVAL_STEP:-}" ]; then
        if [ ! -d "$CKPT/iter_$(printf %07d "$EVAL_STEP")" ] && [ "${DRY_RUN:-0}" != 1 ]; then
            echo "EVAL_STEP=$EVAL_STEP: no checkpoint $CKPT/iter_$(printf %07d "$EVAL_STEP")" >&2; exit 1
        fi
        LOAD_ARGS+=(--ckpt-step "$EVAL_STEP")
    fi
    SAVE_ARGS=(--skip-train)
# Already at the target: Megatron would load it and train past it, so stop here.
elif [ "$(latest_iter "$CKPT")" -ge "$TARGET" ]; then
    echo "$RUN/$TAG already reached iteration $TARGET ($CKPT); nothing to do"
    exit 0
fi

# ---- data, logging ------------------------------------------------------------------------------
read -r -a VALID_LIST <<< "$VALID_DATA"
# Frozen cohort TSVs may contain the old M1 prefixes. Keep the TSVs unchanged.
if [[ $VALID_DATA == *"/fast/users/zhuangxinlin/megatron_data/"*"/climbmix_v1_m1/"* ]]; then
    VALID_DATA=$(python3 -m ladder.polaris_archive --map "${VALID_LIST[@]}")
    read -r -a VALID_LIST <<< "$VALID_DATA"
fi
DATA_ARGS=(
    --train-data-path "${TRAIN_LIST[@]}"
    --valid-data-path "${VALID_LIST[@]}"
    --data-cache-path "$PRETRAIN_DATA_CACHE"
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "$TOKENIZER"
    --tokenizer-hf-no-include-special-tokens
    --num-workers 4
    --no-create-attention-mask-in-dataloader
    --seed "$SEED"
    ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
)
EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL" --full-validation)
if [ "${#VALID_LIST[@]}" -gt 1 ]; then
    EVAL_ARGS+=(--multiple-validation-sets)
    if [ -n "${VALID_NAMES:-}" ]; then
        read -r -a NAMES <<< "$VALID_NAMES"
        EVAL_ARGS+=(--validation-set-names "${NAMES[@]}")
    fi
fi

if [[ ${LOOPLM_SWEEP:-0} == 1 ]]; then
    PRETRAIN=(-m ladder.looplm.evaluate)
    EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL" --eval-iters "${LOOPLM_EVAL_ITERS:-10}"
               --looplm-eval-loops 28 --exit-on-missing-checkpoint)
fi

TB_DIR=$RUN_DIR/tb/$TAG
CMD_DIR=$RUN_DIR
if [ -n "${MHC_PROBE_OUT:-}" ]; then
    # Keep the probed run's directory untouched: --skip-train writes no TensorBoard, but be explicit.
    PRETRAIN=(-m ladder.DAHC.mhc_probe)
    TB_DIR=$MHC_PROBE_OUT/tb
    CMD_DIR=$MHC_PROBE_OUT
elif [ -n "${HRES_TICKET_DIAGNOSTICS:-}" ]; then
    PRETRAIN=(-m ladder.DAHC.ticket.pretrain)
    export HRES_TICKET_DIAGNOSTICS="$HRES_TICKET_DIAGNOSTICS/$TAG"
fi
LOG_ARGS=(
    --log-interval 10
    --log-throughput
    --tensorboard-dir "$TB_DIR"
    --log-timers-to-tensorboard
    --log-validation-ppl-to-tensorboard
    --log-memory-to-tensorboard
)
if [ -n "${WANDB_PROJECT:-}" ]; then
    LOG_ARGS+=(--wandb-project "$WANDB_PROJECT" --wandb-exp-name "$RUN-$TAG" --wandb-save-dir "$RUN_DIR/wandb")
fi

SYSTEM_ARGS=(
    --micro-batch-size "$MBS"
    --global-batch-size "$GBS"
    --bf16
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
    --cross-entropy-loss-fusion
    --manual-gc
    --manual-gc-interval 100
    --ckpt-format torch_dist
    --distributed-timeout-minutes 30
    # On SIGTERM (Slurm preemption, time limit, scancel) every rank finishes its iteration, saves a
    # checkpoint there and exits, instead of losing up to SAVE_INTERVAL iterations. That save is a resume
    # point like any other: the next regular save deletes it (--save-retain-interval). See
    # TORCH_ELASTIC_SHUTDOWN_TIMEOUT below for how long the ranks get.
    --exit-signal-handler
)

read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
ARGS=("${MODEL_ARGS[@]}" ${HEAD_ARGS[@]+"${HEAD_ARGS[@]}"} ${HC_ARGS[@]+"${HC_ARGS[@]}"} "${OPT_ARGS[@]}" "${SCHED_ARGS[@]}" "${DATA_ARGS[@]}" "${EVAL_ARGS[@]}"
      "${LOG_ARGS[@]}" "${SYSTEM_ARGS[@]}" "${LOAD_ARGS[@]}" "${SAVE_ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"})

if [ "$NODE_RANK" = 0 ]; then
    print_plan
    echo "== run $RUN_DIR, mode $MODE ($TAG), target iteration $TARGET, $NNODES x $GPUS_PER_NODE GPUs"
    if [ "${LOAD_ARGS[1]}" != "$CKPT" ]; then echo "   starts from ${LOAD_ARGS[*]}"; fi
    if [ -n "${PHASE_PLAN:-}" ]; then echo "   data mixture by phase: $PHASE_PLAN"; fi
    if [ -n "${MHC_PROBE_OUT:-}" ]; then echo "   mHC probe of ${LOAD_ARGS[*]} -> $MHC_PROBE_OUT"; fi
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${PRETRAIN[@]}" "${ARGS[@]}"; echo
    exit 0
fi

# Tokenizer must match the config (TOKENIZER_VOCAB) and the data (manifest written by tokenize_dataset.py).
# A Llama-3 tokenizer on Qwen3 data or the reverse trains without any error, so stop here instead.
# Node 0 only; on SLURM, srun --kill-on-bad-exit takes the other nodes down with it.
if [ "$NODE_RANK" = 0 ] && [ "${SKIP_TOKENIZER_CHECK:-0}" != 1 ]; then
    : "${TOKENIZER_VOCAB:?ladder/configs/${CONFIG}.sh must set TOKENIZER_VOCAB}"
    python ladder/data/check_tokenizer.py --tokenizer "$TOKENIZER" --expect-vocab "$TOKENIZER_VOCAB" \
        "${TRAIN_PREFIXES[@]}" "${VALID_LIST[@]}"
fi

if [ -n "${MHC_PROBE_OUT:-}" ]; then mkdir -p "$MHC_PROBE_OUT" "$PRETRAIN_DATA_CACHE"
else mkdir -p "$RUN_DIR/tb" "$RUN_DIR/ckpt" "$PRETRAIN_DATA_CACHE"; fi
if [ "$NODE_RANK" = 0 ]; then
    printf '%q ' "${PRETRAIN[@]}" "${ARGS[@]}" > "$CMD_DIR/cmd_${TAG}_$(date +%Y%m%d-%H%M%S).sh"
fi

# Slurm sends SIGTERM to torchrun as well as to the ranks, and torchrun then gives the ranks this many
# seconds before SIGKILL (torch's default is 30). A rank acts on it after its current training or
# validation iteration (a validation stops there and reports nothing), then saves (~1 s for llama3_r1).
# Polaris idle QoS: SIGKILL 120 s (GraceTime) after the preemption SIGTERM, so stay below that. But the
# node epilog (/opt/polaris/gpu-handoff-v1) wants the GPUs free 30 s after the job ends, which on a
# preemption is at once, and drains the node otherwise: a stop or save that takes longer than that
# costs the cluster a node (on 2026-12-05 four, all from SIGTERMs during a 5-min final validation).
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT=${TORCH_ELASTIC_SHUTDOWN_TIMEOUT:-100}
exec python -m torch.distributed.run \
    --nnodes "$NNODES" --node-rank "$NODE_RANK" --nproc-per-node "$GPUS_PER_NODE" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    "${PRETRAIN[@]}" "${ARGS[@]}"
