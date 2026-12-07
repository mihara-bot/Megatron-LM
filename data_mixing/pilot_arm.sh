#!/bin/bash
# One controller owns the log, validation recovery and DONE for the whole allocation.
set -euo pipefail
unset VALID_DATA VALID_NAMES EXTRA_ARGS STOP_TPP EVAL_ONLY
export HEAD=plain MARGIN_D=0 MARGIN_REVERSE=0 MIN_LR=0 MBS=8
dir=$OUT_ROOT/runs/$RUN
mkdir -p "$dir"
log=$dir/pilot.log
if [ -f "$dir/DONE" ]; then exit 0; fi
train=(bash ladder/train.sh)
if [[ ${1:-} == --slurm ]]; then
    export ENTRY=ladder/train.sh
    source ladder/launch/job_env.sh
    train=(run_on_nodes)
fi
"${train[@]}" 2>&1 | tee -a "$log"
tracker=$dir/ckpt/pilot/latest_checkpointed_iteration.txt
if [ "$(cat "$tracker")" != "$PILOT_END" ]; then
    echo "Stopped before iteration $PILOT_END; resume the same arm from $tracker" >&2
    exit 1
fi
# A signal at the final eval can save the checkpoint before every validation set was logged.
complete_eval() {
    PYTHONPATH="data_mixing:${PYTHONPATH:-}" python - "$log" "$VALID_SETS" "$1" <<'PY'
import sys
from objective import parse_log
sets = {line.split()[0] for line in open(sys.argv[2]) if line.strip()}
_, losses, _ = parse_log(sys.argv[1])
sys.exit(0 if sets <= losses.get(int(sys.argv[3]), {}).keys() else 1)
PY
}
for endpoint in "$PILOT_TREATMENT_END" "$PILOT_END"; do
    if ! complete_eval "$endpoint"; then
        EXTRA_ARGS="--ckpt-step $endpoint --exit-on-missing-checkpoint" EVAL_ONLY=1 \
            "${train[@]}" 2>&1 | tee -a "$log"
        complete_eval "$endpoint"
    fi
done
touch "$dir/DONE"
