# Job environment shared by ladder/launch/slurm.sbatch and ladder/launch/chain.sbatch (Polaris defaults).
# Sourced from the repo root inside the job, once the run's variables (CONFIG, VAL_GROUPS, ...) are set.
# Every default below can be overridden from the submitting shell. Defines run_on_nodes, which starts
# $ENTRY once per node of the job.

# Each family has its own tokenizer and tokenized data; the family is the config's prefix (qwen3_r1 -> qwen3).
case "${CONFIG:-}" in
    qwen3_*) FAMILY=qwen3;  DEFAULT_TOKENIZER=/fast/users/zhuangxinlin/tokenizers/qwen3 ;;
    *)       FAMILY=llama3; DEFAULT_TOKENIZER=/fast/users/zhuangxinlin/tokenizers/llama-3 ;;
esac
export TOKENIZER=${TOKENIZER:-$DEFAULT_TOKENIZER}
if [ "$FAMILY" = llama3 ]; then
    export DATA_ROOT=${DATA_ROOT:-/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1}
else
    export DATA_ROOT=${DATA_ROOT:-/fast/users/zhuangxinlin/megatron_data/qwen3/climbmix_v1_m1}
fi
export TRAIN_DATA=${TRAIN_DATA:-$DATA_ROOT/train_merged}
# VAL_GROUPS=1: validate on val_all plus its 8 topic groups (data_mixing/v1_val_groups.py lists them in
# valid_sets.tsv); TensorBoard tags lm loss validation-all and lm loss validation-all_<group>.
if [ "${VAL_GROUPS:-0}" = 1 ]; then
    export VALID_SETS=${VALID_SETS:-$DATA_ROOT/val_groups/valid_sets.tsv}
else
    export VALID_DATA=${VALID_DATA:-$DATA_ROOT/val_all/val}
fi
export OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}

if [ -n "${SLURM_JOB_NODELIST:-}" ]; then
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
fi
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
export NNODES=${SLURM_NNODES:-${NNODES:-1}}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
# ENTRY: the per-node script (default ladder/train.sh; ladder/sft/train_sft.sh for SFT).
export ENTRY=${ENTRY:-ladder/train.sh}

run_on_nodes() {   # $ENTRY on every node of the job, one task per node, NODE_RANK = the node's index
    # ht-run (Polaris launcher) binds each task to the CPUs and GPUs this job was given; keep it after srun.
    srun --ntasks="$NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 ht-run \
        bash -c 'NODE_RANK=$SLURM_NODEID exec bash "$ENTRY"'
}
