#!/bin/bash
# Train one small model per mixture: every line of a run list is one run on GPUS GPUs of one node (default 1).
#
#   bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/m1_lr.jsonl        # submit from the repo root, env activated
#   JOBS=8 bash data_mixing/mix_sweep.sh LIST                                   # at most 8 jobs (default: one per run)
#   CONFIG=llama3_mix_r1 GPUS=4 POOL=... bash data_mixing/mix_sweep.sh LIST     # the R1-sized proxy, 4 GPUs per run
#   CONFIG=llama3_mix_r2 GPUS=8 POOL=... bash data_mixing/mix_sweep.sh LIST     # the R2-sized proxy, 8 GPUs per run
#   DRY_RUN=1 bash data_mixing/mix_sweep.sh LIST                                # print the sbatch commands only
#   python data_mixing/objective.py --pool "$POOL" logs/mix_*.out               # results
#
# The runs are dealt to JOBS ordinary GPUS-GPU jobs (Polaris refuses job arrays); a job trains its runs one after the other.
# The default, one job per run, lets every run start as soon as GPUS GPUs of a node are free on the idle QoS.
# LIST: JSON lines {"name": ..., "groups": "m1" or {group: weight}, "lr": "3e-3", "seed": 1234}. A run is called
# mix_<name> and logs to logs/mix_<name>.out; names must be unique across lists, because a finished run is never
# trained again. Two optional keys (data_mixing/mix_list.py):
#   "decay_groups"  the mixture from the decay start S of the run's schedule on (0.8 x its iterations; the first S on
#                   "groups"), data_mixing/phase_dataset.py; runs/<run>/phase_plan.json
#   "fork"          an earlier run of the list with "decay_groups" (same groups, lr, seed): start from its checkpoint
#                   at S instead of from scratch. The parent keeps that checkpoint until its forks are done, and a
#                   job trains a parent and its forks one after the other (the default JOBS: one per parent)
# Environment (defaults in brackets):
#   POOL    [/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8]  from pool_polaris.sh fetch
#   VALID_SETS [$POOL/valid_sets_fast.tsv]  2M tokens per set; runs validate once, at the end (~5 min)
#   CONFIG  [llama3_mix]   OPT [muon]   QOS [polaris_idle]   TIME [24:00:00]
#   GPUS    [1]  GPUs per run (one node); 16 CPUs and 64 GB per GPU
#   BENCH_ITEMS [/fast/users/zhuangxinlin/data/bench_items/small_train_n1000.jsonl]  from bench_items.sh; empty = no
#           benchmark score
#   OUT_ROOT [/fast/users/zhuangxinlin/ckpts/mix]   runs/<run>/{tb,hf,bench.json,DONE}
# When a run reaches its last iteration, its final weights are exported to runs/<run>/hf/main_iter<N> (a Hugging Face
# model, ladder/export/export_hf.sh, ~0.25 GB) and kept, so the run can be scored on another target later;
# data_mixing/bench_bpb.py scores it on BENCH_ITEMS (runs/<run>/bench.json, read by objective.py); then the Megatron
# checkpoints are deleted. Runs from before this (no hf/) keep only their validation losses.
# Jobs on the idle QoS can be preempted: they are requeued, skip their finished runs and resume the interrupted one.
# A run stopped during its final validation (after its last save) is validated again without training
# (EVAL_ONLY=1 ladder/train.sh) before it is exported: its log must hold every set of VALID_SETS at the last iteration.
set -euo pipefail
POOL=${POOL:-/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_6e8}
export POOL CONFIG=${CONFIG:-llama3_mix} OPT=${OPT:-muon} OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts/mix}
export BENCH_ITEMS=${BENCH_ITEMS-/fast/users/zhuangxinlin/data/bench_items/small_train_n1000.jsonl}
MIX_TASK=${MIX_TASK:-${SLURM_ARRAY_TASK_ID:-}}   # SLURM_ARRAY_TASK_ID: jobs submitted before the array was dropped

if [ -z "$MIX_TASK" ]; then   # submit
    LIST=$(realpath "${1:?run list (.jsonl)}")
    N=$(python data_mixing/mix_list.py jobs "$LIST")   # chains: a run and its forks (without forks, lines)
    [ -f "${VALID_SETS:-$POOL/valid_sets_fast.tsv}" ] || { echo "no pool at $POOL: run pool_polaris.sh fetch first" >&2; exit 1; }
    if [ -n "$BENCH_ITEMS" ] && [ ! -f "$BENCH_ITEMS" ]; then
        echo "no BENCH_ITEMS=$BENCH_ITEMS: build it with data_mixing/bench_items.sh, or set BENCH_ITEMS= to skip the" \
             "benchmark score" >&2
        exit 1
    fi
    mkdir -p logs
    GPUS=${GPUS:-1}
    export MIX_LIST=$LIST VAL_GROUPS=1 VALID_SETS=${VALID_SETS:-$POOL/valid_sets_fast.tsv} GPUS_PER_NODE=$GPUS ENTRY=data_mixing/mix_sweep.sh
    JOBS=${JOBS:-$N}; if [ "$JOBS" -gt "$N" ]; then JOBS=$N; fi
    for ((k = 0; k < JOBS; k++)); do
        CMD=(sbatch --qos="${QOS:-polaris_idle}" --requeue --gpus-per-node="$GPUS" --cpus-per-task=$((16 * GPUS)) --mem=$((64 * GPUS))G
             --time="${TIME:-24:00:00}" --job-name="mix-$(basename "$LIST" .jsonl)-$k" ladder/launch/slurm.sbatch)
        if [ "${DRY_RUN:-0}" = 1 ]; then echo "MIX_TASK=$k MIX_TASKS=$JOBS ${CMD[*]}"; else MIX_TASK=$k MIX_TASKS=$JOBS "${CMD[@]}"; fi
    done
    exit 0
fi

final_validation() {   # final_validation <run log> <iteration>: the log has the loss of every VALID_SETS set there
    python - "$1" "$2" "$VALID_SETS" <<'PY'
import re, sys
loss = re.compile(r"validation-(\S+) loss at iteration\s+(\d+)\b(?! on test set).*?lm loss value: ")   # objective.py's
seen = {m.group(1) for line in open(sys.argv[1], errors="ignore") for m in [loss.search(line)]
        if m and m.group(2) == sys.argv[2]}
sys.exit(0 if {line.split()[0] for line in open(sys.argv[3]) if line.strip()} <= seen else 1)
PY
}

keep_final() {   # keep_final <run dir> <iteration>: export the final weights (kept) and score them on BENCH_ITEMS
    local hf=$1/hf/main_iter$2
    # an export whose Megatron vs HF logits check passed is reused (a requeued job), as ladder/eval/export.sh does
    if ! python -c 'import json, sys
v = json.load(open(sys.argv[1])).get("validation")
sys.exit(0 if v is None or v.get("passed") is True else 1)' "$hf/export_meta.json" 2> /dev/null; then
        CKPT=$1/ckpt/main ITER=$2 OUT=$hf bash ladder/export/export_hf.sh || return 1
    fi
    if [ -n "$BENCH_ITEMS" ]; then
        python data_mixing/bench_bpb.py --model "$hf" --items "$BENCH_ITEMS" --out "$1/bench.json" || return 1
    fi
}

v21_archive() (
    set +x
    source "$HOME/.config/polaris/s3.env" || exit 1
    python data_mixing/regmix_v21_archive.py "$@"
)

train_line() {   # train the run on line $1 of the list; 0 = finished, 3 = preempted (saved, not at its end), else failed
    eval "$(sed -n "$1p" "$MIX_LIST" | python -c '
import json, shlex, sys
r = json.load(sys.stdin)
g = lambda v: v if isinstance(v, str) else json.dumps(v)   # bash owns $GROUPS, hence MIX_GROUPS
for k, v in {"RUN": "mix_" + r["name"], "LR": r["lr"], "SEED": r["seed"], "MIX_GROUPS": g(r["groups"]),
             "DECAY_GROUPS": g(r.get("decay_groups", "")), "FORK": r.get("fork", ""),
             "V21_ID": r.get("v21_id", "")}.items():
    print(f"export {k}={shlex.quote(str(v))}")')"
    local dir=$OUT_ROOT/runs/$RUN end
    if [ -n "$V21_ID" ]; then
        mkdir -p "$dir" || return 1
        exec 9>"$dir/v21.lock" || return 1
        flock -n 9 || { echo "$RUN already running" >&2; return 1; }
        if [ -f "$dir/v21_id" ]; then
            [ "$(cat "$dir/v21_id")" = "$V21_ID" ] || { echo "$RUN: changed plan" >&2; return 1; }
        elif [ -e "$dir/DONE" ] || [ -e "$dir/ckpt" ]; then
            echo "$RUN: existing outputs without plan identity" >&2; return 1
        else
            echo "$V21_ID" > "$dir/v21_id" || return 1
        fi
    fi
    if [ -f "$dir/DONE" ]; then echo "$RUN is done"; return 0; fi
    if [ -n "$V21_ID" ]; then
        python -c 'import os, sys
s = os.statvfs(sys.argv[1])
if s.f_bavail * s.f_frsize < 100_000_000_000 or (s.f_files and s.f_favail < 20000):
    sys.exit("Insufficient free space or inodes for a new RegMix run")' "$dir" || return 4
    fi
    echo "$(date '+%F %T') $RUN -> logs/$RUN.out"
    export EXTRA_ARGS="--start-eval-at-iter 1000000000 ${EXTRA_ARGS:-}"   # only the evaluation after training
    # train.sh also exits 0 when a preempted run has saved and stopped, so "done" means the last iteration was saved.
    # The target from a dry run (it reads no data); EVAL_ONLY=1, because train.sh stops before printing it when the run
    # is at its target.
    end=$(TRAIN_DATA=dry-run EVAL_ONLY=1 DRY_RUN=1 bash ladder/train.sh | sed -n 's/^== run .* target iteration \([0-9]*\),.*/\1/p') \
        || return 1
    if [ -z "$end" ]; then echo "$RUN: no target iteration from a dry run of ladder/train.sh" | tee -a "logs/$RUN.out"; return 1; fi
    # the run's tokens (iterations x GBS x SEQ_LEN of its config): pool_weights checks how often it reads each cluster
    local tokens switch=$((end * 4 / 5))   # ladder/train.sh's decay start of a stable run
    tokens=$(bash -c 'source "ladder/configs/$CONFIG.sh" && echo $((GBS * SEQ_LEN))') || return 1
    local pw=(--pool "$POOL" --train-tokens $((end * tokens)) --groups "$MIX_GROUPS")
    if [ -n "$DECAY_GROUPS" ]; then
        mkdir -p "$dir"
        export PHASE_PLAN=$dir/phase_plan.json
        pw+=(--decay-groups "$DECAY_GROUPS" --decay-tokens $(((end - switch) * tokens)) --switch-iteration "$switch"
             --phase-plan "$PHASE_PLAN")
    fi
    if [ -n "$FORK" ]; then
        local parent=$OUT_ROOT/runs/mix_$FORK/ckpt/main
        if [ ! -d "$parent/iter_$(printf %07d "$switch")" ] && [ ! -f "$dir/ckpt/main/latest_checkpointed_iteration.txt" ]; then
            echo "$RUN: forks from mix_$FORK at iteration $switch, but $parent has no checkpoint there" | tee -a "logs/$RUN.out"
            return 1
        fi
        export FORK_CKPT=$parent FORK_ITER=$switch
    fi
    if [ -n "$V21_ID" ]; then
        export REGMIX_V21_PLAN="$POOL/plans/${RUN#mix_}"
        export PRETRAIN_DATA_CACHE="$dir/data_cache"
        TRAIN_DATA=$(python data_mixing/regmix_v21.py prefix --pool "$POOL" --name "${RUN#mix_}" \
            --identity "$V21_ID" --tokens "$((end * tokens))" --seed "$SEED") || return 1
    else
        TRAIN_DATA=$(python data_mixing/pool_weights.py "${pw[@]}" 2>> "logs/$RUN.out") || return 1
    fi
    export TRAIN_DATA
    bash ladder/train.sh >> "logs/$RUN.out" 2>&1 || return 1
    if [ "$(cat "$dir/ckpt/main/latest_checkpointed_iteration.txt" 2>/dev/null)" != "$end" ]; then return 3; fi
    if ! final_validation "logs/$RUN.out" "$end"; then   # stopped during the validation after the last save
        echo "$(date '+%F %T') $RUN: no validation at iteration $end in its log; validating that checkpoint" \
            | tee -a "logs/$RUN.out"
        EVAL_ONLY=1 bash ladder/train.sh >> "logs/$RUN.out" 2>&1 || return 1
        if ! final_validation "logs/$RUN.out" "$end"; then
            echo "$RUN: still no validation at iteration $end after EVAL_ONLY=1, see logs/$RUN.out" | tee -a "logs/$RUN.out"
            return 1
        fi
    fi
    keep_final "$dir" "$end" >> "logs/$RUN.out" 2>&1 || return 1
    if [ -n "$V21_ID" ] && [ "${V21_OSS:-0}" = 1 ]; then
        v21_archive publish --run "$dir" --plan "$REGMIX_V21_PLAN" --log "logs/$RUN.out" || return 4
    fi
    local forks
    forks=$(python data_mixing/mix_list.py forks "$MIX_LIST" "${RUN#mix_}") || return 1
    if [ -n "$forks" ]; then keep_only "$dir/ckpt/main" "$switch" || return 1; else rm -rf "$dir/ckpt"; fi
    touch "$dir/DONE" || return 1
    if [ -n "$V21_ID" ] && [ "${V21_OSS:-0}" = 1 ]; then
        v21_archive release --run "$dir" || return 4
    fi
    if [ -n "$FORK" ]; then release_parent "$FORK"; fi
}

keep_only() {   # keep_only <ckpt dir> <iteration>: the checkpoint the forks start from; the others are deleted
    local keep x
    keep=$1/iter_$(printf %07d "$2")
    if [ ! -d "$keep" ]; then echo "no checkpoint $keep to keep for the forks" | tee -a "logs/$RUN.out"; return 1; fi
    for x in "$1"/iter_*; do if [ "$x" != "$keep" ]; then rm -rf "$x"; fi; done
    echo "$2" > "$1/latest_checkpointed_iteration.txt"
}

release_parent() {   # release_parent <name>: delete its checkpoint once every run that forks from it is done
    local f
    for f in $(python data_mixing/mix_list.py forks "$MIX_LIST" "$1"); do
        if [ ! -f "$OUT_ROOT/runs/mix_$f/DONE" ]; then return 0; fi
    done
    rm -rf "$OUT_ROOT/runs/mix_$1/ckpt"
}

: "${VALID_SETS:?not set: jobs get it from the submission}"
TASKS=${MIX_TASKS:-$(python data_mixing/mix_list.py jobs "$MIX_LIST")}
LINES=$(python data_mixing/mix_list.py lines "$MIX_LIST" "$MIX_TASK" "$TASKS")
PORT=${MASTER_PORT:-29500}
FAILED=0
j=0
mkdir -p logs
for i in $LINES; do
    # a fresh port per run. job_env.sh already assigned each Slurm job its own port: its first run takes it, whatever
    # its row in the list, including when two sweeps share a node
    if [ -n "${SLURM_JOB_ID:-}" ]; then export MASTER_PORT=$((PORT + j * TASKS)); else export MASTER_PORT=$((PORT + i)); fi
    j=$((j + 1))
    rc=0; (set +e; train_line $((i + 1))) || rc=$?
    if [ "$rc" = 3 ]; then echo "preempted; the requeued job continues here"; exit 0; fi
    if [ "$rc" = 4 ]; then echo "storage check failed; stopping this chain" >&2; exit 4; fi
    if [ "$rc" != 0 ]; then echo "run on line $((i + 1)) FAILED ($rc), see its log"; FAILED=1; fi
done
exit $FAILED
