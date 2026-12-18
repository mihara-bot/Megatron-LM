#!/bin/bash
# SLURM entry point (Polaris) for several runs back to back inside ONE allocation, so that the nodes stay
# held from the first run to the last.
#
# Separate jobs give their nodes back when they end. Scheduling is strict FIFO, so another user's job that
# was queued earlier (same QoS priority, lower job id) is placed first and can take one of the freed
# nodes; the next multi-node job then waits for enough nodes again. From rung 3 on, one run is the whole
# 32-GPU standard cap, so a sweep is a series of such handoffs. Here every run is an srun step of the
# same job, with the environment slurm.sbatch would give it (ladder/launch/job_env.sh).
#
# Submit from the repo root with the uv environment active (sbatch exports it), like slurm.sbatch:
#   mkdir -p logs
#   CHAIN=ladder/chains/llama3_r3_lr_followup.sh \
#       sbatch --nodes=4 --time=30:00:00 -J llama3_r3-chain ladder/launch/chain.sbatch
# Preview without SLURM: runs every step's ladder/train.sh with DRY_RUN=1 (plan + command), writes nothing:
#   DRY_RUN=1 NNODES=4 CHAIN=ladder/chains/llama3_r3_lr_followup.sh bash ladder/launch/chain.sbatch
#
# CHAIN is a bash file, sourced here, that lists the steps; what it exports applies to every step.
#   step <id> <needs> VAR=value ...
#       Runs $ENTRY (default ladder/train.sh) on every node of the job with these variables; they do not
#       leak into later steps. <needs>: "-", or comma-separated ids of steps that must have succeeded,
#       else this step is skipped. A failed step is retried CHAIN_RETRIES times (default 1) after
#       CHAIN_RETRY_WAIT s (default 150); train.sh resumes from the latest checkpoint, and exits at once
#       for a run that already reached its target. Returns 0 if the step succeeded.
#       Log: $CHAIN_LOGS/<name>-<job id>.<k>.out, k = 0, 1, ... in the order the steps start. <name> is
#       NAME=... if given, else <CONFIG>-<OPT>-lr<LR><HEAD_TAG><HC_TAG>[_is<INIT_SEED>]-<main|tppN>, the job name sweep.sh gives
#       the same run, so all logs of a run sort together (lr_fit.py reads the header, not the name).
#   endpoint <run name>
#       Validation loss at the end iteration of that run, read the way lr_fit.py reads it from
#       $CHAIN_LOGS/<run name>-*.out (e.g. endpoint llama3_r3-muon-lr4e-3-tpp20); empty until it exists.
#   below <value> <ref> [margin]
#       True if <value> is not empty and smaller than <ref> + <margin> (default 0).
# While it runs:
#   touch $CHAIN_CTRL.stop        start no further step (the running one finishes)
#   touch $CHAIN_CTRL.skip-<id>   skip step <id>, and with it every step that needs it
#   CHAIN_CTRL defaults to $CHAIN_LOGS/<job name>-<job id>, next to the job's own log.
#
# Every step uses all nodes of the job. Meant for the standard QoS. On polaris_idle a preemption requeues
# the whole job, which starts again from the first step (finished runs exit at once); the retry wait is
# longer than the 120 s GraceTime, so a preempted job is killed before it starts another step.
#SBATCH --job-name=chain
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
# polaris caps a job at 128 of each node's 192 CPUs (see slurm.sbatch).
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

set -uo pipefail   # no -e: a failed step must not end the chain
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "${BASH_SOURCE[0]}")/../.."; fi
: "${CHAIN:?set CHAIN to a chain file, e.g. CHAIN=ladder/chains/llama3_r3_lr_followup.sh}"
[ -f "$CHAIN" ] || { echo "no chain file $CHAIN" >&2; exit 1; }
JOB=${SLURM_JOB_ID:-0}
CHAIN_LOGS=${CHAIN_LOGS:-logs}
CHAIN_CTRL=${CHAIN_CTRL:-$CHAIN_LOGS/${SLURM_JOB_NAME:-chain}-$JOB}
CHAIN_RETRIES=${CHAIN_RETRIES:-1}
CHAIN_RETRY_WAIT=${CHAIN_RETRY_WAIT:-150}
DRY=${DRY_RUN:-0}
# Run variables left in the submitting shell would reach every step.
unset LR MODE TPP STOP_TPP RUN NAME

DONE=" "      # ids of the steps that succeeded
FAILED=" "    # ids of the steps that failed after their retries
K=0
stamp() { date '+%F %T'; }

step_name() {   # step_name VAR=value ...: NAME, or the sweep.sh job name of the run train.sh would train
    (
        export "$@"
        if [ -n "${NAME:-}" ]; then echo "$NAME"; exit 0; fi
        : "${CONFIG:?step needs CONFIG (or NAME)}"
        source "ladder/configs/${CONFIG}.sh" > /dev/null   # LR default
        source ladder/configs/head.sh                      # HEAD_TAG; exits on a bad head setting
        source ladder/configs/hc.sh                        # HC_TAG; exits on a bad residual setting
        tag=main
        if [ "${MODE:-stable}" = branch ]; then tag=tpp${TPP:?MODE=branch needs TPP}; fi
        echo "${CONFIG}-${OPT:-adamw}-lr${LR}${HEAD_TAG}${HC_TAG}${INIT_SEED:+_is$INIT_SEED}-${tag}"
    )
}

step() {   # step <id> <needs> VAR=value ...
    local id=$1 needs=$2; shift 2
    local k=$K n v name log attempt rc=1
    K=$((K + 1))
    if [ -e "$CHAIN_CTRL.stop" ]; then echo "== $(stamp) $CHAIN_CTRL.stop: no further steps"; exit 0; fi
    if [ -e "$CHAIN_CTRL.skip-$id" ]; then echo "== $(stamp) step $id: skipped ($CHAIN_CTRL.skip-$id)"; return 1; fi
    for n in ${needs//,/ }; do
        if [ "$n" != - ] && [[ "$DONE" != *" $n "* ]]; then
            echo "== $(stamp) step $id: skipped, step $n did not succeed"; return 1
        fi
    done
    for v in "$@"; do
        if ! [[ "$v" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
            echo "== step $id: '$v' is not VAR=value" >&2; FAILED+="$id "; return 1
        fi
    done
    if ! name=$(step_name "$@"); then echo "== step $id: bad variables: $*" >&2; FAILED+="$id "; return 1; fi
    log=$CHAIN_LOGS/$name-$JOB.$k.out
    for ((attempt = 1; attempt <= CHAIN_RETRIES + 1; attempt++)); do
        if [ "$attempt" -gt 1 ]; then
            echo "== $(stamp) step $id: retry in ${CHAIN_RETRY_WAIT} s"
            sleep "$CHAIN_RETRY_WAIT"
            if [ -e "$CHAIN_CTRL.stop" ]; then echo "== $(stamp) $CHAIN_CTRL.stop: no further steps"; exit 0; fi
        fi
        echo "== $(stamp) step $id $name (attempt $attempt): $*"
        if [ "$DRY" = 1 ]; then
            ( export "$@"; source ladder/launch/job_env.sh; NODE_RANK=0 bash "$ENTRY" ); rc=$?
        else
            echo "   log $log"
            (
                export "$@" MASTER_PORT=$((20000 + JOB % 20000 + 1000 * (k % 20)))   # a fresh port per step
                source ladder/launch/job_env.sh
                run_on_nodes
            ) >> "$log" 2>&1
            rc=$?
        fi
        echo "== $(stamp) step $id exit $rc"
        if [ "$rc" = 0 ]; then DONE+="$id "; return 0; fi
    done
    FAILED+="$id "
    return 1
}

endpoint() {   # endpoint <run name>: its validation loss at the end iteration (lr_fit.py), or nothing
    "${PYTHON:-python}" - "$CHAIN_LOGS" "$1" <<'EOF'
import os, sys
sys.path.insert(0, "ladder/analysis")
import lr_fit
logs, name = sys.argv[1], sys.argv[2]
rows = lr_fit.endpoints(lr_fit.collect(os.path.join(logs, f"{name}-*.out")))
losses = [r["loss"] for r in rows if r["loss"] is not None]
if len(losses) == 1:
    print(losses[0])
EOF
}

below() {   # below <value> <ref> [margin]: <value> is set and < <ref> + <margin>
    [ -n "$1" ] && awk -v v="$1" -v r="$2" -v m="${3:-0}" 'BEGIN { exit !(v + 0 < r + m) }'
}

echo "== $(stamp) chain $CHAIN, job $JOB (restart ${SLURM_RESTART_COUNT:-0}) on ${SLURM_JOB_NODELIST:-$(hostname)}," \
     "repo $(git rev-parse --short HEAD 2>/dev/null || echo ?)$([ "$DRY" = 1 ] && echo ", dry run")"
source "$CHAIN"
echo "== $(stamp) chain done; succeeded:${DONE% } failed:${FAILED% }"
[ "$FAILED" = " " ]
