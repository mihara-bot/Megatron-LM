#!/bin/bash
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --job-name=mix-pilot-plan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
root=${DATA_ROOT:-/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_v1_m1}
ckpts=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}
bash ladder/data/m1.sh python data_mixing.pilot_plan --root "$root" --cache "$ckpts/data_cache" \
    --out "${PILOT_PLAN:?set PILOT_PLAN to a new plan directory}" --target "${PILOT_TARGET:-c11-code}" "$@"
