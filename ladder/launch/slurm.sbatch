#!/bin/bash
# SLURM entry point (Polaris): one task per node, each runs ladder/train.sh with its node rank.
#
# Submit from the repo root (on shared storage) with the uv environment activated; sbatch exports
# the current environment, so CONFIG / OPT / LR / MODE / TPP / STOP_TPP ... are passed as variables:
#   mkdir -p logs
#   CONFIG=llama3_r1 OPT=muon LR=1e-3 sbatch --nodes=2 ladder/launch/slurm.sbatch
#   CONFIG=llama3_r1 LR=1e-3 MODE=branch TPP=20 sbatch --nodes=1 ladder/launch/slurm.sbatch
#   ENTRY=ladder/sft/train_sft.sh CONFIG=llama3_r1 LR=1e-3 SFT_DATA_DIR=... sbatch --nodes=1 ladder/launch/slurm.sbatch
#   VAL_GROUPS=1 CONFIG=llama3_r1 LR=1e-3 sbatch --nodes=1 ladder/launch/slurm.sbatch   # + validation per topic group
# Defaults (ladder/launch/job_env.sh) are this cluster's paths; override any of them the same way.
# Several runs back to back on the same nodes (no other job can take them in between): chain.sbatch.
#
# QoS (docs/polaris user guide, section 2):
#   standard (default, no --qos): your own standard QoS; at most 32 GPUs (4 nodes) running at once
#                                 across all your standard jobs; not preempted.
#   idle (--qos=polaris_idle)   : no per-user GPU cap, starts only on free nodes, can be stopped and
#                                 requeued at any time. Safe here: on the preemption SIGTERM train.sh saves
#                                 a checkpoint at the current iteration (--exit-signal-handler), and the
#                                 requeued job reruns this script and resumes from it.
# Each job may run 72 h in total; requeues do not reset that.
#SBATCH --job-name=ladder
#SBATCH --account=polaris
#SBATCH --partition=polaris
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
# polaris caps a job at 128 of each node's 192 CPUs (MaxCPUsPerNode=128), so no --exclusive:
# it would claim all 192 CPUs and the submission is rejected ("node configuration is not available").
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Tokenizer, data and output defaults per family (VAL_GROUPS=1: per-topic validation sets), MASTER_ADDR /
# MASTER_PORT, NNODES and ENTRY (default ladder/train.sh; ladder/sft/train_sft.sh for SFT).
source ladder/launch/job_env.sh
run_on_nodes
