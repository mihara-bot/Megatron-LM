#!/bin/bash
# Run from the Megatron-LM root with the uv environment active.
# Run the whole script or create logs/ and paste one LR block into the shell.
# Each stable job runs to iter 60000 (TPP 101, 94B tokens). TPP20 and TPP50 resume at 9600 and 24000.
# Estimated from R2 (645 ms/iter on 16 H200) scaled by FLOPs/token (x1.57): ~0.76 s/iter on 32 H200,
# so a stable job takes ~13 h, a TPP20 branch ~0.5 h, a TPP50 branch ~1.3 h, and a STOP_TPP=50 stable ~5 h.
#
# One R3 job is 4 nodes = 32 GPUs, which is the whole standard-QoS per-user cap. A second standard job
# (including any R2 job) waits until the first one finishes. So only the centre LR runs on standard
# QoS and the others run on idle QoS (preemptible; a requeued job resumes from its latest checkpoint).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Use the shared sweep launcher for custom selections and previews, e.g.
#   UPTO=20 bash ladder/run_llama_r3_lr_sweep.sh
#   QOS=polaris_idle LRS=1e-3 bash ladder/run_llama_r3_lr_sweep.sh
#   QOS=polaris_idle UPTO=50 LRS=2.8e-3 bash ladder/run_llama_r3_lr_sweep.sh
#   DRY_RUN=1 bash ladder/run_llama_r3_lr_sweep.sh
if [[ -n "${LRS:-}${UPTO:-}${QOS:-}${EXCLUDE:-}${NODES:-}${STABLE_TIME:-}${BRANCH_TIME:-}" || ${DRY_RUN:-0} == 1 ]]; then
  export CONFIG=llama3_r3 OPT=muon LRS="${LRS:-7e-4 1e-3 1.4e-3 2e-3}"
  exec bash ladder/sweep.sh
fi

mkdir -p logs

# Grid (revised 2026-11-29). The first grid (1.4e-3 / 2e-3 / 2.8e-3 + 4e-3 to TPP50) was centred on
# DeepSeek-LLM eta_opt ~ C^-0.125, from before R2 was bracketed. Llama lr* at TPP 20 / 50 / 100 (window 2):
#   R1 3.37 / 2.90 / ~2.6e-3, R2 2.07 / 1.81 / 1.61e-3. So R2/R1 = 0.61, i.e. lr* ~ N_eff^-1.1, where
#   DeepSeek predicts 0.90.
# lr* ~ 1/(d*L) * iters^-0.17 fits R1->R2 in both families: Llama predicted 0.67, measured 0.61; Qwen3 at
# fixed depth predicted 0.70, measured 0.73. From R2 to R3, d and L each grow x1.2 and GBS grows
# 1M -> 1.5M tokens. The batch effect has not been measured, so it is taken as x1 to x1.22 (sqrt B).
# Predicted R3 lr*: about 1.3-1.8 / 1.1-1.6 / 1.0-1.4e-3 at TPP 20 / 50 / 100. Even the DeepSeek rule gives
# only 1.84 / 1.61 / 1.43e-3.
#   1.4e-3: regret <= 1e-3 at every TPP in every scenario. It is the centre, runs on standard QoS, and is
#           the LR to use for other R3 runs until the sweep is fitted.
#   1e-3 and 2e-3: the low and high brackets, run to TPP100.
#   7e-4: low-side insurance in case batch size has no effect (then lr*_100 ~ 1.0e-3, and the window-2 fit
#         needs a point below 1e-3).
#   2.8e-3: run to TPP50 only. At TPP100 it is about 2x lr* or more, which is outside the fit window.
#   4e-3 is dropped: its predicted regret is 8-21e-3, and it falls outside the window at every TPP.
# The cost matches the first grid (3 full runs + 1 STOP_TPP=50) plus one full run for 7e-4.
# Follow-ups: if 2e-3 is best at TPP100 (or 2.8e-3 at TPP50), resubmit the 2.8e-3 stable job without
# STOP_TPP; it continues the same run to TPP100. If 7e-4 is best at TPP100, add 5e-4.
# Run directories are per LR and train.sh exits once a run reaches its target. If 1.4e-3 or 2e-3 from
# the first grid are already queued or running, skip their blocks (check squeue). Otherwise a second job
# would train the same run directory.

# ---- lr 1.4e-3 (standard QoS) ----
J=$(CONFIG=llama3_r3 OPT=muon LR=1.4e-3 MODE=stable \
  sbatch --parsable --nodes=4 --time=72:00:00 --job-name=llama3_r3-muon-lr1.4e-3-main ladder/launch/slurm.sbatch)
echo "lr 1.4e-3 stable: $J"
CONFIG=llama3_r3 OPT=muon LR=1.4e-3 MODE=branch TPP=20 \
  sbatch --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr1.4e-3-tpp20 ladder/launch/slurm.sbatch
CONFIG=llama3_r3 OPT=muon LR=1.4e-3 MODE=branch TPP=50 \
  sbatch --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr1.4e-3-tpp50 ladder/launch/slurm.sbatch

# ---- lr 1e-3 (idle QoS) ----
J=$(CONFIG=llama3_r3 OPT=muon LR=1e-3 MODE=stable \
  sbatch --parsable --qos=polaris_idle --nodes=4 --time=72:00:00 --job-name=llama3_r3-muon-lr1e-3-main ladder/launch/slurm.sbatch)
echo "lr 1e-3 stable (idle): $J"
CONFIG=llama3_r3 OPT=muon LR=1e-3 MODE=branch TPP=20 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr1e-3-tpp20 ladder/launch/slurm.sbatch
CONFIG=llama3_r3 OPT=muon LR=1e-3 MODE=branch TPP=50 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr1e-3-tpp50 ladder/launch/slurm.sbatch

# ---- lr 2e-3 (idle QoS) ----
J=$(CONFIG=llama3_r3 OPT=muon LR=2e-3 MODE=stable \
  sbatch --parsable --qos=polaris_idle --nodes=4 --time=72:00:00 --job-name=llama3_r3-muon-lr2e-3-main ladder/launch/slurm.sbatch)
echo "lr 2e-3 stable (idle): $J"
CONFIG=llama3_r3 OPT=muon LR=2e-3 MODE=branch TPP=20 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr2e-3-tpp20 ladder/launch/slurm.sbatch
CONFIG=llama3_r3 OPT=muon LR=2e-3 MODE=branch TPP=50 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr2e-3-tpp50 ladder/launch/slurm.sbatch

# ---- lr 7e-4 (idle QoS, low-side insurance) ----
J=$(CONFIG=llama3_r3 OPT=muon LR=7e-4 MODE=stable \
  sbatch --parsable --qos=polaris_idle --nodes=4 --time=72:00:00 --job-name=llama3_r3-muon-lr7e-4-main ladder/launch/slurm.sbatch)
echo "lr 7e-4 stable (idle): $J"
CONFIG=llama3_r3 OPT=muon LR=7e-4 MODE=branch TPP=20 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr7e-4-tpp20 ladder/launch/slurm.sbatch
CONFIG=llama3_r3 OPT=muon LR=7e-4 MODE=branch TPP=50 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr7e-4-tpp50 ladder/launch/slurm.sbatch

# ---- lr 2.8e-3 (idle QoS) ----
# The stable run stops at the TPP50 decay start (iter 24000, STOP_TPP=50); TPP20 / TPP50 branches.
# If 2e-3 turns out best at TPP100 (or 2.8e-3 at TPP50), resubmit this stable job without STOP_TPP:
# it continues the same run to TPP100.
J=$(CONFIG=llama3_r3 OPT=muon LR=2.8e-3 MODE=stable STOP_TPP=50 \
  sbatch --parsable --qos=polaris_idle --nodes=4 --time=72:00:00 --job-name=llama3_r3-muon-lr2.8e-3-main ladder/launch/slurm.sbatch)
echo "lr 2.8e-3 stable (idle, to TPP50): $J"
CONFIG=llama3_r3 OPT=muon LR=2.8e-3 MODE=branch TPP=20 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr2.8e-3-tpp20 ladder/launch/slurm.sbatch
CONFIG=llama3_r3 OPT=muon LR=2.8e-3 MODE=branch TPP=50 \
  sbatch --qos=polaris_idle --nodes=4 --time=24:00:00 --dependency="afterok:$J" \
  --job-name=llama3_r3-muon-lr2.8e-3-tpp50 ladder/launch/slurm.sbatch

# ---- fit the sweep ----
# Run this once jobs have finished. It reads every logs/*.out written so far; unfinished runs are listed,
# not fitted. Writes logs/lr_fit/lr_fit_llama3_r3_muon.png and logs/lr_fit/lr_points_llama3_r3_muon.csv.
# Keep --window 2.0, the same as R1/R2: the window shifts lr* by 10-15%.
# Needs numpy, scipy and matplotlib in the active environment.
# python ladder/analysis/lr_fit.py --logs 'logs/*.out' --config llama3_r3 --opt muon \
#   --window 2.0 --noise 1e-3 --out-dir logs/lr_fit
