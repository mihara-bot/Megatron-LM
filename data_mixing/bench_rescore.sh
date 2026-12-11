#!/bin/bash
# Score finished mixture runs on BENCH_ITEMS again: data_mixing/bench_bpb.py on the final weights they kept
# (runs/<run>/hf/main_iter<N>), for the runs whose bench.json is missing, of another version (bench_bpb.VERSION) or
# from other items; FORCE=1: every run. From the repo root, the Megatron environment activated:
#   bash data_mixing/bench_rescore.sh                       # every run under $OUT_ROOT/runs with DONE and hf/
#   bash data_mixing/bench_rescore.sh RUN_DIR [...]         # these runs
#   DRY_RUN=1 bash data_mixing/bench_rescore.sh             # list the runs to score, submit nothing
#   BENCH_ITEMS=.../small_train_all.jsonl BENCH_NAME=bench_all.json bash data_mixing/bench_rescore.sh RUN_DIR [...]
#                                                           # other items, kept apart: runs/<run>/bench_all.json
#                                                           # (objective.py --bench bench_all.json reads it)
# The runs are dealt to JOBS ordinary 1-GPU jobs [4] on QOS [polaris_idle], ~1 min a run; a requeued job skips the
# runs it has scored. BENCH_ITEMS and OUT_ROOT as in data_mixing/mix_sweep.sh; BENCH_NAME [bench.json] is the file
# written in every run directory, BATCH_TOKENS bench_bpb.py's --batch-tokens (its default). The list of runs is written to
# logs/bench_rescore_<time>.txt; the jobs log to logs/bench-rescore-<k>-<job id>.out.
set -euo pipefail
export OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts/mix}
export BENCH_ITEMS=${BENCH_ITEMS:-/fast/users/zhuangxinlin/data/bench_items/small_train_n1000.jsonl}
export BENCH_NAME=${BENCH_NAME:-bench.json}
case "$BENCH_NAME" in */*|"") echo "BENCH_NAME must be a file name, got '$BENCH_NAME'" >&2; exit 1 ;; esac

if [ -z "${RESCORE_TASK:-}" ]; then   # submit
    [ -f "$BENCH_ITEMS" ] || { echo "no BENCH_ITEMS=$BENCH_ITEMS: build it with data_mixing/bench_items.sh" >&2; exit 1; }
    if [ $# -gt 0 ]; then dirs=("$@"); else dirs=("$OUT_ROOT"/runs/*/); fi
    mkdir -p logs
    LIST=$PWD/logs/bench_rescore_$(date +%Y%m%d_%H%M%S).txt
    # one line per run to score: <run dir> <its last hf/main_iter<N>>
    python - "$BENCH_ITEMS" "${FORCE:-0}" "$BENCH_NAME" "${dirs[@]}" > "$LIST.tmp" <<'PY'
import glob, os, re, sys
sys.path.insert(0, "data_mixing")
import bench_bpb
items, force, name = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
for d in sys.argv[4:]:
    d = os.path.realpath(d)
    hf = sorted(glob.glob(f"{d}/hf/main_iter*/config.json"), key=lambda p: int(re.findall(r"main_iter(\d+)", p)[-1]))
    if os.path.isfile(f"{d}/DONE") and hf and (force or not bench_bpb.is_current(f"{d}/{name}", items)):
        print(d, os.path.dirname(hf[-1]))
PY
    mv "$LIST.tmp" "$LIST"
    N=$(grep -c . "$LIST" || true)
    echo "$N runs to score -> $LIST"
    if [ "$N" = 0 ] || [ "${DRY_RUN:-0}" = 1 ]; then cat "$LIST"; rm -f "$LIST"; exit 0; fi
    JOBS=${JOBS:-4}; if [ "$JOBS" -gt "$N" ]; then JOBS=$N; fi
    export RESCORE_LIST=$LIST GPUS_PER_NODE=1 ENTRY=data_mixing/bench_rescore.sh
    for ((k = 0; k < JOBS; k++)); do
        RESCORE_TASK=$k RESCORE_TASKS=$JOBS sbatch --qos="${QOS:-polaris_idle}" --requeue --gpus-per-node=1 \
            --cpus-per-task=16 --mem=64G --time="${TIME:-12:00:00}" --job-name="bench-rescore-$k" ladder/launch/slurm.sbatch
    done
    exit 0
fi

# a job: its share of the list, lines RESCORE_TASK + 1, + 1 + RESCORE_TASKS, ...
if [ "${FORCE:-0}" = 1 ]; then skip=""; else skip=--skip-current; fi   # a requeued job skips what it has scored
N=$(grep -c . "$RESCORE_LIST")
FAILED=0
for ((i = RESCORE_TASK + 1; i <= N; i += RESCORE_TASKS)); do
    read -r dir hf < <(sed -n "${i}p" "$RESCORE_LIST")
    echo "$(date '+%F %T') $dir"
    python data_mixing/bench_bpb.py --model "$hf" --items "$BENCH_ITEMS" --out "$dir/$BENCH_NAME" \
        ${BATCH_TOKENS:+--batch-tokens "$BATCH_TOKENS"} $skip \
        || { echo "FAILED: $dir"; FAILED=1; }
done
exit $FAILED
