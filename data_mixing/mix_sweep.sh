#!/bin/bash
# Train one small model per mixture: every line of a run list is one 1-GPU job (SLURM array task).
#
#   bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/m1_lr.jsonl        # submit from the repo root, env activated
#   DRY_RUN=1 bash data_mixing/mix_sweep.sh LIST                                # print the sbatch command only
#   python data_mixing/objective.py --pool "$POOL" logs/mix-*.out               # results
#
# LIST: JSON lines {"name": ..., "groups": "m1" or {group: weight}, "lr": "3e-3", "seed": 1234}. A run is called
# mix_<name>; names must be unique across lists, because a finished run is never trained again.
# Environment (defaults in brackets):
#   POOL    [/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8]  from pool_polaris.sh fetch
#   CONFIG  [llama3_mix]   OPT [muon]   QOS [polaris_idle]
#   OUT_ROOT [/fast/users/zhuangxinlin/ckpts/mix]   runs/<run>/{tb,DONE}; the checkpoints are deleted once a run is done
# Jobs on the idle QoS can be preempted: they are requeued and resume from their last checkpoint.
set -euo pipefail
POOL=${POOL:-/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8}
export POOL CONFIG=${CONFIG:-llama3_mix} OPT=${OPT:-muon} OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts/mix}

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then   # submit
    LIST=$(realpath "${1:?run list (.jsonl)}")
    N=$(grep -c . "$LIST")
    [ -f "$POOL/valid_sets.tsv" ] || { echo "no pool at $POOL: run pool_polaris.sh fetch first" >&2; exit 1; }
    mkdir -p logs
    export MIX_LIST=$LIST VAL_GROUPS=1 VALID_SETS=$POOL/valid_sets.tsv GPUS_PER_NODE=1 ENTRY=data_mixing/mix_sweep.sh
    CMD=(sbatch --array=0-$((N - 1)) --qos="${QOS:-polaris_idle}" --requeue --gpus-per-node=1 --cpus-per-task=16 --mem=64G
         --time=06:00:00 --job-name="mix-$(basename "$LIST" .jsonl)" ladder/launch/slurm.sbatch)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${CMD[*]}"; else "${CMD[@]}"; fi
    exit 0
fi

# one array task: line SLURM_ARRAY_TASK_ID of the list (bash already owns $GROUPS, hence MIX_GROUPS)
eval "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MIX_LIST" | python -c '
import json, shlex, sys
r = json.load(sys.stdin)
g = r["groups"] if isinstance(r["groups"], str) else json.dumps(r["groups"])
for k, v in {"RUN": "mix_" + r["name"], "LR": r["lr"], "SEED": r["seed"], "MIX_GROUPS": g}.items():
    print(f"export {k}={shlex.quote(str(v))}")')"
RUN_DIR=$OUT_ROOT/runs/$RUN
if [ -f "$RUN_DIR/DONE" ]; then echo "$RUN is done"; exit 0; fi
TRAIN_DATA=$(python data_mixing/pool_weights.py --pool "$POOL" --train-tokens 1.05e9 --groups "$MIX_GROUPS")
export TRAIN_DATA
# train.sh also exits 0 when a preempted run has saved and stopped, so "done" means the last iteration was saved
END=$(DRY_RUN=1 bash ladder/train.sh | sed -n 's/^== run .* target iteration \([0-9]*\),.*/\1/p')
bash ladder/train.sh
if [ -z "$END" ] || [ "$(cat "$RUN_DIR/ckpt/main/latest_checkpointed_iteration.txt" 2>/dev/null)" = "$END" ]; then
    rm -rf "$RUN_DIR/ckpt"
    touch "$RUN_DIR/DONE"
fi
