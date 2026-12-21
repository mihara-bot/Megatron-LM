#!/bin/bash
# Qwen3-R2: Pre-Norm, mHC-4, mHC-3 and the four DA-mHC layouts to TPP20 / TPP50 / TPP100 at LR 2.8e-3, each followed
# by its HF export and lm-eval (Polaris, standard QoS). Run from the repo root with envs/megatron active:
#   DRY_RUN=1 bash ladder/DAHC/submit_qwen3.sh      # print the sbatch commands only
#   bash ladder/DAHC/submit_qwen3.sh
#
# Two training chains (ladder/chains/dahc_r2.sh) of 2 nodes each, together the 32-GPU standard cap, in two stages:
#   stage 50    stable runs to 22000, TPP20 and TPP50 branches  -> export + eval of tpp20 / tpp50
#   stage 100   the stable runs continue to 55000 (TPP100)      -> export + eval of main
# All training is submitted first, and stage 100 waits for its stage 50 only, so it takes over the two nodes the moment
# they are freed. Every export also waits until the last stage of both chains has started (after:): a 1-GPU job that
# starts between two stages takes the chain over the 32-GPU cap, and other users' jobs get its nodes meanwhile (this
# happened on 2026-12-20). The price: the tpp20 / tpp50 evals run only when a chain has finished and the cap has room.
# Evals wait for their export.
# Time at 855 ms/iter for Pre-Norm and ~1.2x that for mHC: chain A ~34 h + ~38 h, chain B ~26 h + ~29 h.
# Disk: ~62 GB per run with SAVE_KEEP=starts, ~435 GB for all seven (~125 GB per run with SAVE_KEEP=all).
#
# Pre-Norm is trained again: of the 2026-11 run only the logs are left, and the benchmarks need its checkpoints. Its
# endpoints then were 2.6418 / 2.5532 / 2.5033 (TPP20 / 50 / 100); the new run should land within ~1e-3 of them.
#
# Everything resumes: after a failure or a timeout, cancel the jobs left in DependencyNeverSatisfied and run this again
# with the stages that are missing. Finished training steps, exports and evals exit at once.
#   STAGES            "50 100" (default), "50" or "100"
#   ARMS_A, ARMS_B    the runs of each chain, in training order; empty: no such chain
#   AFTER             job ids (colon-separated) the first stage waits for, whatever their result (afterany)
#   EVAL              1 (default) | 0: training only
#   TASK_SET          lm-eval task set (default main)
#   SAVE_KEEP         starts (default) | all, see ladder/train.sh
#   FORCE=1           submit although dahc-q2 jobs are queued (two jobs must never train the same run)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ARMS_A=${ARMS_A-prenorm mhc4 da_middle da_back}
ARMS_B=${ARMS_B-mhc3 da_front da_spread}
STAGES=${STAGES:-50 100}
EVAL=${EVAL:-1}
SAVE_KEEP=${SAVE_KEEP:-starts}
AFTER=${AFTER:-}
EVAL_TASKS=${TASK_SET:-main}
PEAK_LR=2.8e-3
DRY_RUN=${DRY_RUN:-0}

case "$STAGES" in "50 100"|50|100) ;; *) echo "STAGES must be \"50 100\", 50 or 100, got '$STAGES'" >&2; exit 1 ;; esac
case "$EVAL" in 0|1) ;; *) echo "EVAL must be 0 or 1, got $EVAL" >&2; exit 1 ;; esac
if [ -n "$AFTER" ] && ! [[ $AFTER =~ ^[0-9]+(:[0-9]+)*$ ]]; then
    echo "AFTER must be job ids separated by colons, got '$AFTER'" >&2; exit 1
fi
seen=" "
for resid in $ARMS_A $ARMS_B; do
    case "$resid" in
    prenorm|mhc4|mhc3|da_front|da_middle|da_back|da_spread|da_spread0|da_spread4|da_spread8|da_spread12) ;;
    *) echo "unknown arm $resid" >&2; exit 1 ;; esac
    if [[ "$seen" == *" $resid "* ]]; then echo "arm $resid is listed twice" >&2; exit 1; fi
    seen+="$resid "
done
if [ "$DRY_RUN" != 1 ]; then
    python -c "import emerging_optimizers" 2> /dev/null \
        || { echo "activate /fast/users/zhuangxinlin/envs/megatron first (Muon needs emerging_optimizers)" >&2; exit 1; }
    queued=$(squeue -h -u "$USER" -o "%i %j" | grep -E " dahc-q2-" || true)
    if [ -n "$queued" ] && [ "${FORCE:-0}" != 1 ]; then
        printf 'dahc-q2 jobs are already queued (FORCE=1 submits anyway):\n%s\n' "$queued" >&2; exit 1
    fi
    mkdir -p logs
fi

# eval_chain. No rung of its own is submitted; a filter or a setting left in the shell must not reach the evals.
unset CHAINS STEPS IDLE TAGS ITERS TASKS TASK_SET MODEL RUN LR
RUNGS=none
source ladder/eval/run_eval.sh
# An eval whose export failed can never start: cancel it instead of leaving it in the queue.
SBATCH_EVAL+=(--kill-on-invalid-dep=yes)

train_stage() {   # train_stage <A|B> <50|100> <arms> <dependency or "">: prints the job id
    local name=dahc-q2-$1-tpp$2
    local cmd=(env FAMILY=qwen3 DAHC_LR="$PEAK_LR" UPTO="$2" ARMS="$3" SAVE_KEEP="$SAVE_KEEP"
               CHAIN=ladder/chains/dahc_r2.sh sbatch --parsable --nodes=2 --time=60:00:00 -J "$name")
    if [ -n "$4" ]; then cmd+=(--dependency="$4"); fi
    cmd+=(ladder/launch/chain.sbatch)
    printf '+' >&2; printf ' %q' "${cmd[@]}" >&2; echo >&2
    if [ "$DRY_RUN" = 1 ]; then echo "$name"; else "${cmd[@]}"; fi
}

LAST_STAGES=""   # ":<id>:<id>", the last stage of each chain

submit_training() {   # submit_training <A|B> <arms>: the chain's stages, each behind the one before; sets TRAIN_<A|B><stage>
    local chain=$1 arms=$2 dep="" stage train=""
    if [ -z "${arms// /}" ]; then return 0; fi
    if [ -n "$AFTER" ]; then dep=afterany:$AFTER; fi
    for stage in $STAGES; do
        train=$(train_stage "$chain" "$stage" "$arms" "$dep")
        echo "== chain $chain, TPP$stage: $train ($arms)"
        printf -v "TRAIN_$chain$stage" %s "$train"
        dep=afterok:$train
    done
    LAST_STAGES+=":$train"
}

submit_evals() {   # submit_evals <A|B> <arms>: exports and evals of every stage of the chain
    local chain=$1 arms=$2 stage resid tags suffix train
    if [ -z "${arms// /}" ]; then return 0; fi
    for stage in $STAGES; do
        if [ "$stage" = 50 ]; then tags="tpp20 tpp50"; suffix=""; else tags=main; suffix=-tpp100; fi
        train=TRAIN_$chain$stage
        for resid in $arms; do
            # eval_chain puts afterok: in front of AFTER
            eval_chain "q2-$resid$suffix" CONFIG=qwen3_r2 OPT=muon LR="$PEAK_LR" RESID="$resid" TAGS="$tags" \
                       TASK_SET="$EVAL_TASKS" AFTER="${!train},after$LAST_STAGES"
        done
    done
}

submit_training A "$ARMS_A"
submit_training B "$ARMS_B"
if [ "$EVAL" = 1 ]; then
    submit_evals A "$ARMS_A"
    submit_evals B "$ARMS_B"
fi
