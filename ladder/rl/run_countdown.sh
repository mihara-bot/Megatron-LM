#!/usr/bin/env bash
# Submit from the ladder's Megatron environment. DRY_RUN=1 prints the training command.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    smoke)    export GPUS_PER_NODE=1 RL_PROMPTS=2; default_steps=5; hours=1 ;;
    baseline) export GPUS_PER_NODE=4 RL_PROMPTS=16; default_steps=100; hours=4 ;;
    *) echo "usage: bash ladder/rl/run_countdown.sh smoke|baseline" >&2; exit 2 ;;
esac
export RL_PRESET=$1 RL_STEPS=${RL_STEPS:-$default_steps} CONFIG=llama3_r1
export ENTRY=ladder/rl/train_countdown.sh
if [[ ${DRY_RUN:-0} == 1 ]]; then
    exec bash "$ENTRY"
fi
mkdir -p logs
exec sbatch --parsable --nodes=1 --gpus-per-node="$GPUS_PER_NODE" \
    --cpus-per-task="$((16 * GPUS_PER_NODE))" --mem="$((64 * GPUS_PER_NODE))G" \
    --time="$hours:00:00" --job-name="cd-grpo-$1" ladder/launch/slurm.sbatch
