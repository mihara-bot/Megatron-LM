#!/usr/bin/env bash
# Single-node native GRPO (Countdown, or GSM8K with RL_ENV_CONFIG). The original presets default to Llama3 R1.
# The start is an SFT run (SFT_RUN), or any checkpoint: INIT_CKPT, with INIT_NAME naming the run directory
# (zero-RL from a pretrained model). RL_FILTER_GROUPS=1 drops groups whose answers all got the same reward and
# samples new questions for them (dynamic sampling).
set -euo pipefail
cd "$(dirname "$0")/../.."
CONFIG=${CONFIG:-llama3_r1}
source "ladder/configs/$CONFIG.sh"
source ladder/configs/head.sh  # LM head of the starting checkpoint: HEAD=plain (default) | nfn | hfn | sfn
: "${RL_PRESET:?use ladder/rl/run_countdown.sh}" "${RL_PROMPTS:?}" "${GPUS_PER_NODE:?}" "${RL_STEPS:?}"
OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}
if [[ $CONFIG == llama3_r1 ]]; then
    SFT_RUN=${SFT_RUN:-llama3_r1_muon_lr2.8e-3_tpp50_sft_cd50k_multi_ep3}
    TOKENIZER=${TOKENIZER:-/fast/users/zhuangxinlin/tokenizers/llama-3}
fi
if [[ -z ${INIT_CKPT:-} ]]; then
    : "${SFT_RUN:?set the SFT checkpoint for this model, or INIT_CKPT and INIT_NAME}"
    INIT_CKPT="$OUT_ROOT/sft/$SFT_RUN/ckpt"
    INIT_NAME=$SFT_RUN
fi
: "${INIT_NAME:?name the run directory for INIT_CKPT}" "${TOKENIZER:?set the matching tokenizer}"
export RL_DATA=${RL_DATA:-/fast/users/zhuangxinlin/data/rlvr/countdown_mix50k.json}
RL_MARGIN=${RL_MARGIN:-0}  # signed logit units, m = +/-d*s
# RL_MARGIN_POSITIVE_ONLY=1: the margin weight only for tokens of answers with a positive advantage (rescaled so
# a confident token keeps weight 1); the run directory gets m<RL_MARGIN>pos.
margin_tag=m$RL_MARGIN
margin_args=()
case "${RL_MARGIN_POSITIVE_ONLY:-0}" in
    0) ;;
    1) margin_tag+=pos; margin_args=(--grpo-logit-margin-positive-only) ;;
    *) echo "RL_MARGIN_POSITIVE_ONLY must be 0 or 1" >&2; exit 2 ;;
esac
RL_LR=${RL_LR:-1e-6}
RL_SEQ_LEN=${RL_SEQ_LEN:-512}
temperature_args=(--rl-default-temperature 1)
if [[ ${1:-} == --policy-temperature ]]; then
    temperature_args=(--rl-default-temperature "${2:?missing rollout temperature}" --grpo-match-rollout-temperature)
fi
SEED=${SEED:-1234}
RUN=${RL_RUN_DIR:-"$OUT_ROOT/rlvr/$INIT_NAME/$(basename "$RL_DATA" .json)/${RL_PRESET}_${margin_tag}_lr${RL_LR}_s${RL_SEQ_LEN}_seed${SEED}"}
INTERVAL=20
if [[ "$RL_PRESET" == smoke ]]; then INTERVAL=5; fi
save_args=(--save-interval "${RL_SAVE_INTERVAL:-$INTERVAL}")
filter_args=()
case "${RL_FILTER_GROUPS:-0}" in
    0) ;;
    1) filter_args=(--grpo-filter-groups-with-same-reward) ;;
    *) echo "RL_FILTER_GROUPS must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n ${RL_RETAIN_INTERVAL:-} ]]; then save_args+=(--save-retain-interval "$RL_RETAIN_INTERVAL"); fi
# Single-node jobs can share a node, so each job takes its torchrun, HTTP and coordinator ports from its Slurm id
# (an inherited MASTER_PORT is not used). All three stay below the kernel's ephemeral range (32768-60999 on
# Polaris), from which any process on the node gets ports at any time: job 9054 failed to restart because its HTTP
# port 42054 was taken. They also stay below the 20000 + id % 20000 torchrun ports of ladder/launch/job_env.sh.
port_offset=$((${SLURM_JOB_ID:-0} % 3000))
torchrun_port=$((10000 + port_offset))
http_port=$((13000 + port_offset))
coordinator_port=$((16000 + port_offset))
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Preserve the checkpoint's position limit while shortening each RL trajectory.
for i in "${!MODEL_ARGS[@]}"; do
    if [[ ${MODEL_ARGS[i]} == --seq-length ]]; then MODEL_ARGS[i+1]=$RL_SEQ_LEN; fi
done

args=(
    "${MODEL_ARGS[@]}" ${HEAD_ARGS[@]+"${HEAD_ARGS[@]}"} --inference-max-seq-length "$RL_SEQ_LEN"
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER"
    --no-use-tokenizer-model-from-checkpoint-args --tokenizer-hf-no-include-special-tokens --rl-skip-bos-token
    --vocab-size "$TOKENIZER_VOCAB" --make-vocab-size-divisible-by 128
    --bf16 --transformer-impl transformer_engine --attention-backend flash
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
    --perform-rl-step --mock-data --langrl-env-config "${RL_ENV_CONFIG:-ladder/rl/countdown.yaml}"
    --grpo-prompts-per-step "$RL_PROMPTS" --grpo-group-size 8 --grpo-iterations 1
    --global-batch-size "$((RL_PROMPTS * 8))" --micro-batch-size 1 --rl-use-sequence-packing
    --grpo-clamp-eps-lower 0.2 --grpo-clamp-eps-upper 0.2
    --grpo-kl-beta 0 --grpo-entropy-term-weight 0 --grpo-logit-margin "$RL_MARGIN" ${margin_args[@]+"${margin_args[@]}"}
    ${filter_args[@]+"${filter_args[@]}"}
    "${temperature_args[@]}" --rl-default-top-p 1 --rl-default-top-k 0
    --no-rl-partial-rollouts --rl-generation-lag 0
    --inference-coordinator-port "$coordinator_port"
    --inference-dynamic-batching-buffer-size-gb 4 --inference-dynamic-batching-num-cuda-graphs 1
    --inference-dynamic-batching-max-requests "${RL_MAX_REQUESTS:-32}" --inference-kv-cache-management-mode persist
    --inference-static-kv-memory-pointers
    --cuda-graph-impl local --te-rng-tracker
    --optimizer adam --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8
    --lr "$RL_LR" --min-lr "$RL_LR" --lr-decay-style constant --override-opt-param-scheduler
    --clip-grad 1 --weight-decay 0
    --calculate-per-token-loss --no-create-attention-mask-in-dataloader --use-distributed-optimizer
    --pretrained-checkpoint "$INIT_CKPT" --load "$RUN/ckpt" --save "$RUN/ckpt" --ckpt-format torch_dist
    --train-iters "$RL_STEPS" "${save_args[@]}" --eval-interval "${RL_EVAL_INTERVAL:-$INTERVAL}" --eval-iters 1
    --rl-prompts-per-eval "${RL_EVAL_PROMPTS:-16}" --seed "$SEED" --log-interval 1 --rl-profile --timing-log-level 1
    --log-throughput --tensorboard-dir "$RUN/tb" --log-memory-to-tensorboard
)
cmd=(env MEGATRON_RL_INFERENCE_SERVER_PORT="$http_port"
     python -m torch.distributed.run --nnodes 1 --node-rank 0 --nproc-per-node "$GPUS_PER_NODE"
     --master-addr "${MASTER_ADDR:-localhost}" --master-port "$torchrun_port" train_rl.py "${args[@]}")
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
if [[ -n ${VENV:-} ]]; then source "$VENV/bin/activate"; fi
source ladder/env/cuda_env.sh
[[ -s "$INIT_CKPT/latest_train_state.pt" || -s "$INIT_CKPT/latest_checkpointed_iteration.txt" ]] || {
    echo "Missing starting checkpoint: $INIT_CKPT" >&2; exit 1
}
[[ -s "$RL_DATA" ]] || { echo "Missing question pool: $RL_DATA (see ladder/rl/README.md)" >&2; exit 1; }
mkdir -p "$RUN/ckpt"
if [[ -s "$RUN/ckpt/latest_checkpointed_iteration.txt" ]]; then
    read -r completed < "$RUN/ckpt/latest_checkpointed_iteration.txt" || true
    if [[ $completed =~ ^[0-9]+$ ]] && (( completed >= RL_STEPS )); then
        echo "$RUN already reached step $completed"; exit 0
    fi
fi
echo "RLVR $RUN from $INIT_CKPT, question pool $RL_DATA, target $RL_STEPS updates"
exec "${cmd[@]}"
