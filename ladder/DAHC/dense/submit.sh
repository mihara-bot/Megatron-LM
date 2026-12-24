#!/bin/bash
# Preview unless explicitly passed --submit. One requeueable GPU per HF checkpoint.
set -euo pipefail
if [ "${1:-}" = --worker ] || [ "${1:-}" = --veit-worker ]; then
    cd "${SLURM_SUBMIT_DIR:?expected a Slurm job}"
else
    cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
fi
case "${1:-}" in
  --veit-worker)
    shift
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
    exec srun --ntasks=1 --kill-on-bad-exit=1 ht-run "${PROBE_PYTHON:-$HOME/envs/megatron/bin/python}" \
      -m ladder.DAHC.dense.veit "$@"
    ;;
  --worker)
    shift
    family=$1; width=$2; tpp=$3; output=$4; shift 4
    export CONFIG="${family}_r2"
    unset DATA_ROOT TRAIN_DATA VALID_DATA VALID_SETS VAL_GROUPS
    source ladder/launch/job_env.sh
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
    exec srun --ntasks=1 --kill-on-bad-exit=1 ht-run "${PROBE_PYTHON:-$HOME/envs/megatron/bin/python}" \
      -m ladder.DAHC.dense.run --family "$family" --width "$width" --tpp "$tpp" \
      --train "$TRAIN_DATA" --valid "$VALID_DATA" --out "$output" "$@"
    ;;
  --submit) submit=1; shift ;;
  --dry-run) submit=0; shift ;;
  *) submit=0 ;;
esac
veit=0
if [ "${1:-}" = --veit ]; then veit=1; shift; fi
mode=${1:-pilot}
args=()
case "$mode" in
  smoke) widths=4; budgets=100; args=(--phases layout --calibration 2 --heldout 2 --length 256 --batch 1) ;;
  pilot) widths=4; budgets=100 ;;
  full) widths="4 3"; budgets="100 50 20" ;;
  *) echo "Usage: bash ladder/DAHC/dense/submit.sh [--dry-run|--submit] [--veit] [smoke|pilot|full]" >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then echo "Unexpected extra arguments" >&2; exit 2; fi
output=${PROBE_ROOT:-$HOME/runs/dahc_dense_probe_v1}
if [ "$mode" = smoke ]; then output=$output/smoke; fi
if [ "$submit" = 1 ]; then
    mkdir -p logs
    queue=$(squeue -h -u "$USER" -o '%i %j')
    active=$(awk '{print $2}' <<< "$queue")
fi
for width in $widths; do
  for tpp in $budgets; do
    for family in llama3 qwen3; do
      lr=2e-3; if [ "$family" = qwen3 ]; then lr=2.8e-3; fi
      tag=tpp${tpp}_iter$((550*tpp)); if [ "$tpp" = 100 ]; then tag=main_iter55000; fi
      run=${family}_r2_muon_lr${lr}_mhc${width}
      job=dprobe-${family}-n${width}-t${tpp}
      if [ "$mode" = smoke ]; then job=$job-smoke; fi
      forward=$output/$run/$tag
      target=$forward
      if [ "$veit" = 1 ]; then
          upstream=$job
          job=veit-${job#dprobe-}
          target=$forward/veit
      fi
      cmd=(sbatch --parsable -A polaris -p polaris -N 1 --ntasks-per-node=1 --gpus-per-node=1
           --cpus-per-task=16 --mem=64G --time=12:00:00 --qos=polaris_idle --requeue
           --output=logs/%x-%j.out --open-mode=append --job-name="$job")
      if [ "$veit" = 1 ]; then
          if [ "$submit" = 1 ] && [ ! -s "$forward/results.json" ]; then
              dep=$(awk -v name="$upstream" '$2 == name {print $1}' <<< "$queue")
              if ! [[ "$dep" =~ ^[0-9]+$ ]]; then echo "Need completed or queued $upstream" >&2; exit 1; fi
              cmd+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
          fi
          cmd+=(ladder/DAHC/dense/submit.sh --veit-worker --forward "$forward")
          if [ "$mode" = smoke ]; then cmd+=(--blocks 1); fi
      else
          cmd+=(ladder/DAHC/dense/submit.sh --worker "$family" "$width" "$tpp" "$output")
          if [ "$width" = 4 ]; then cmd+=(--penalty "${PENALTY:-0}"); fi
          if [ "${#args[@]}" -gt 0 ]; then cmd+=("${args[@]}"); fi
      fi
      if [ "$submit" = 0 ]; then printf '%q ' "${cmd[@]}"; echo; continue; fi
      if grep -Fxq "$job" <<< "$active"; then echo "queued: $job"; continue; fi
      if [ -s "$target/results.json" ]; then echo "complete: $job"; continue; fi
      test -s "$HOME/ckpts/runs/$run/hf/$tag/model.safetensors" || { echo "Missing $run/$tag" >&2; exit 1; }
      id=$("${cmd[@]}")
      echo "$job $id"
    done
  done
done
