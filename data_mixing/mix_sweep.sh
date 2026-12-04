#!/bin/bash
# Train one small model per mixture: every line of a run list is one run on one GPU.
#
#   bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/m1_lr.jsonl        # submit from the repo root, env activated
#   JOBS=8 bash data_mixing/mix_sweep.sh LIST                                   # at most 8 jobs (default 8)
#   DRY_RUN=1 bash data_mixing/mix_sweep.sh LIST                                # print the sbatch commands only
#   python data_mixing/objective.py --pool "$POOL" logs/mix_*.out               # results
#
# The runs are dealt to JOBS ordinary 1-GPU jobs (Polaris refuses job arrays); a job trains its runs one after the other.
# LIST: JSON lines {"name": ..., "groups": "m1" or {group: weight}, "lr": "3e-3", "seed": 1234}. A run is called
# mix_<name> and logs to logs/mix_<name>.out; names must be unique across lists, because a finished run is never
# trained again. Environment (defaults in brackets):
#   POOL    [/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8]  from pool_polaris.sh fetch
#   VALID_SETS [$POOL/valid_sets_fast.tsv]  2M tokens per set; runs validate once, at the end (~5 min)
#   CONFIG  [llama3_mix]   OPT [muon]   QOS [polaris_idle]   TIME [24:00:00]
#   OUT_ROOT [/fast/users/zhuangxinlin/ckpts/mix]   runs/<run>/{tb,DONE}; the checkpoints are deleted once a run is done
# Jobs on the idle QoS can be preempted: they are requeued, skip their finished runs and resume the interrupted one.
set -euo pipefail
POOL=${POOL:-/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8}
export POOL CONFIG=${CONFIG:-llama3_mix} OPT=${OPT:-muon} OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts/mix}
MIX_TASK=${MIX_TASK:-${SLURM_ARRAY_TASK_ID:-}}   # SLURM_ARRAY_TASK_ID: jobs submitted before the array was dropped

if [ -z "$MIX_TASK" ]; then   # submit
    LIST=$(realpath "${1:?run list (.jsonl)}")
    N=$(grep -c . "$LIST")
    [ -f "${VALID_SETS:-$POOL/valid_sets_fast.tsv}" ] || { echo "no pool at $POOL: run pool_polaris.sh fetch first" >&2; exit 1; }
    mkdir -p logs
    export MIX_LIST=$LIST VAL_GROUPS=1 VALID_SETS=${VALID_SETS:-$POOL/valid_sets_fast.tsv} GPUS_PER_NODE=1 ENTRY=data_mixing/mix_sweep.sh
    JOBS=${JOBS:-8}; if [ "$JOBS" -gt "$N" ]; then JOBS=$N; fi
    for ((k = 0; k < JOBS; k++)); do
        CMD=(sbatch --qos="${QOS:-polaris_idle}" --requeue --gpus-per-node=1 --cpus-per-task=16 --mem=64G
             --time="${TIME:-24:00:00}" --job-name="mix-$(basename "$LIST" .jsonl)-$k" ladder/launch/slurm.sbatch)
        if [ "${DRY_RUN:-0}" = 1 ]; then echo "MIX_TASK=$k MIX_TASKS=$JOBS ${CMD[*]}"; else MIX_TASK=$k MIX_TASKS=$JOBS "${CMD[@]}"; fi
    done
    exit 0
fi

train_line() {   # train the run on line $1 of the list; 0 = finished, 3 = preempted (saved, not at its end), else failed
    eval "$(sed -n "$1p" "$MIX_LIST" | python -c '
import json, shlex, sys
r = json.load(sys.stdin)
g = r["groups"] if isinstance(r["groups"], str) else json.dumps(r["groups"])   # bash owns $GROUPS, hence MIX_GROUPS
for k, v in {"RUN": "mix_" + r["name"], "LR": r["lr"], "SEED": r["seed"], "MIX_GROUPS": g}.items():
    print(f"export {k}={shlex.quote(str(v))}")')"
    local dir=$OUT_ROOT/runs/$RUN end
    if [ -f "$dir/DONE" ]; then echo "$RUN is done"; return 0; fi
    echo "$(date '+%F %T') $RUN -> logs/$RUN.out"
    TRAIN_DATA=$(python data_mixing/pool_weights.py --pool "$POOL" --train-tokens 1.05e9 --groups "$MIX_GROUPS" 2>> "logs/$RUN.out") || return 1
    export TRAIN_DATA
    export EXTRA_ARGS="--start-eval-at-iter 1000000000 ${EXTRA_ARGS:-}"   # only the evaluation after training
    # train.sh also exits 0 when a preempted run has saved and stopped, so "done" means the last iteration was saved
    end=$(DRY_RUN=1 bash ladder/train.sh | sed -n 's/^== run .* target iteration \([0-9]*\),.*/\1/p') || return 1
    bash ladder/train.sh >> "logs/$RUN.out" 2>&1 || return 1
    if [ -n "$end" ] && [ "$(cat "$dir/ckpt/main/latest_checkpointed_iteration.txt" 2>/dev/null)" != "$end" ]; then return 3; fi
    rm -rf "$dir/ckpt"
    touch "$dir/DONE"
}

N=$(grep -c . "$MIX_LIST")
PORT=${MASTER_PORT:-29500}
FAILED=0
mkdir -p logs
for ((i = MIX_TASK; i < N; i += ${MIX_TASKS:-$N})); do
    export MASTER_PORT=$((PORT + i))   # a fresh port per run
    rc=0; (set +e; train_line $((i + 1))) || rc=$?
    if [ "$rc" = 3 ]; then echo "preempted; the requeued job continues here"; exit 0; fi
    if [ "$rc" != 0 ]; then echo "run on line $((i + 1)) FAILED ($rc), see its log"; FAILED=1; fi
done
exit $FAILED
