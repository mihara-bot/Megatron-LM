#!/usr/bin/env bash
# From the Megatron-LM root, with the training environment active:
#   bash ladder/smoke_llama3_r1_shards.sh --dry-run  # check files and write the blend JSON
#   bash ladder/smoke_llama3_r1_shards.sh --submit   # one Polaris node, 20 Muon steps
# Override DATA_ROOT, TRAIN_DIR, VALID_DATA (one prefix), TOKENIZER or OUT_ROOT as needed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
    --submit)
        mkdir -p logs
        export CONFIG=llama3_r1 ENTRY=ladder/smoke_llama3_r1_shards.sh
        exec sbatch --nodes=1 --time=02:00:00 --job-name=r1-shards ladder/launch/slurm.sbatch
        ;;
    --dry-run) ;;
    '') : "${SLURM_JOB_ID:?use --submit on the login node, or --dry-run to inspect the inputs}" ;;
    *) echo "Usage: bash ${BASH_SOURCE[0]} --dry-run | --submit" >&2; exit 2 ;;
esac

if [ "${NNODES:-1}" != 1 ]; then echo "This smoke test uses one node" >&2; exit 1; fi
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
source ladder/env/cuda_env.sh
source ladder/configs/llama3_r1.sh
source ladder/configs/opt/muon.sh

DATA_ROOT=${DATA_ROOT:-/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1}
# The public release contains one merged training prefix. An explicit shard tree still wins.
if [[ -z ${TRAIN_DIR:-} && $DATA_ROOT == /fast/public/datasets/megatron_data/llama3/climbmix_v1_m1 ]]; then
    TRAIN_DIR=$DATA_ROOT/train_merged
else
    TRAIN_DIR=${TRAIN_DIR:-$DATA_ROOT/train}
fi
VALID_DATA=${VALID_DATA:-$DATA_ROOT/val_all/val}
TOKENIZER=${TOKENIZER:-/fast/users/zhuangxinlin/tokenizers/llama-3}
OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}
mkdir -p "$OUT_ROOT/runs"
run_dir=$(mktemp -d "$OUT_ROOT/runs/llama3_r1_shards.XXXXXXXX")
blend="$run_dir/data_paths.json"

# The ClimbMix Llama 3 pieces all use int32 token IDs, so .bin sizes give token-proportional weights.
# Use Megatron's JSON interface to keep thousands of prefixes off the command line.
python3 - "$TRAIN_DIR" "$VALID_DATA" "$blend" <<'PY'
import json
import sys
from pathlib import Path

train_dir, valid, output = map(Path, sys.argv[1:])
indices = ([train_dir.with_suffix(".idx")] if train_dir.name == "train_merged" and not train_dir.is_dir()
           else sorted(train_dir.resolve().rglob("*.idx")))
if not indices:
    sys.exit(f"No .idx shards under {train_dir}. Set TRAIN_DIR to the tokenized train directory.")
if len(indices) >= 32767:
    sys.exit(f"Found {len(indices)} shards. Megatron BlendedDataset supports at most 32766 prefixes.")

train = []
for index in indices:
    binary = index.with_suffix(".bin")
    if not binary.is_file():
        sys.exit(f"Missing shard data: {binary}")
    size = binary.stat().st_size
    if not size or size % 4:
        sys.exit(f"Expected nonempty int32 token data: {binary} ({size} bytes)")
    train.extend([str(size // 4), str(index.with_suffix(""))])

for suffix in (".idx", ".bin"):
    if not Path(str(valid) + suffix).is_file():
        sys.exit(f"Missing validation file: {valid}{suffix}")
output.write_text(json.dumps({"train": train, "valid": [str(valid.resolve())], "test": None}, indent=2) + "\n")
print(f"Training on {len(indices)} shards under {train_dir}; first shard: {indices[0]}")
print(f"Validation: {valid}\nBlend: {output}")
PY

steps=20
args=(
    "${MODEL_ARGS[@]}" "${OPT_ARGS[@]}"
    --per-split-data-args-path "$blend" --data-cache-path "$OUT_ROOT/data_cache"
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER" --tokenizer-hf-no-include-special-tokens
    --no-create-attention-mask-in-dataloader --num-workers 4 --seed 1234
    --micro-batch-size "$MBS" --global-batch-size "$GBS" --bf16
    --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather --cross-entropy-loss-fusion
    --train-iters "$steps" --lr "$LR" --lr-warmup-iters 2 --lr-decay-style constant
    --log-interval 1 --log-throughput --eval-interval "$steps" --eval-iters 2
    --save "$run_dir/ckpt" --save-interval "$steps" --ckpt-format torch_dist
    --tensorboard-dir "$run_dir/tb"
)
cmd=(python3 -m torch.distributed.run --nnodes=1 --nproc-per-node="${GPUS_PER_NODE:-8}"
     --master-addr="${MASTER_ADDR:-localhost}" --master-port="${MASTER_PORT:-29500}"
     pretrain_gpt.py "${args[@]}")
echo "Run directory: $run_dir"
printf '%q ' "${cmd[@]}"
echo
if [ "${1:-}" = --dry-run ]; then exit 0; fi

# All training shards share the tokenizer manifest in DATA_ROOT, the parent of train/.
python3 ladder/data/check_tokenizer.py --tokenizer "$TOKENIZER" --expect-vocab "$TOKENIZER_VOCAB" \
    "$TRAIN_DIR" "$VALID_DATA"
# The mmap readers keep file descriptors for every shard. Use the allocation's hard limit.
ulimit -Sn "$(ulimit -Hn)"
exec "${cmd[@]}"
