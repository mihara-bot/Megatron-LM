# Small proxy for data-mixing sweeps (data_mixing/mix_sweep.sh): one run per GPU, ~1B tokens. Sourced by ladder/train.sh.
# Not a scaling rung: the name must not match llama3_r*, which the ladder tests and analysis pick up.
#
# Shape: the Llama3 family rules (head_dim 128, SwiGLU FFN 3.5d, RMSNorm, RoPE 500k, untied, Llama-3.1 tokenizer).
# N_EFF = non-embedding params + lm_head:
#   per layer: q 384*384 + kv 2*384*128 + o 384*384 + mlp 3*384*1344 + 2 norms 2*384 = 1,942,272
#   8 layers 15,538,176 + final norm 384 + lm_head 384*128256 49,250,304 = 64,788,864 (R1 / 5.8)
N_EFF=64788864

TOKENIZER_VOCAB=128256
SEQ_LEN=4096              # same sequence length as the rungs, so validation packs the same way
GBS=64                    # 64 x 4096 = 262k tokens per iteration
MBS=${MBS:-16}            # one GPU: 4 grad-accum steps
NODES=1

# E(16) = 4000 iterations = 1.05B tokens, decay from 3200. No branches. Validation at 2000 and 4000 (each eval
# reads ~110M tokens); checkpoints are resume points for preemption and are deleted when a run finishes.
TPP_MAX=16
BRANCH_TPPS=""
SAVE_INTERVAL=1600
EVAL_INTERVAL=2000
WARMUP_ITERS=200

LR=${LR:-3e-3}            # placeholder until the m1 LR check (configs/sweeps/m1_lr.jsonl)
MIN_LR=${MIN_LR:-0}
LR_GRID="1.5e-3 3e-3 6e-3"

MODEL_ARGS=(
    --num-layers 8
    --hidden-size 384
    --ffn-hidden-size 1344
    --num-attention-heads 3
    --group-query-attention
    --num-query-groups 1
    --kv-channels 128
    --seq-length ${SEQ_LEN}
    --max-position-embeddings ${SEQ_LEN}
    --position-embedding-type rope
    --rotary-base 500000
    --rotary-percent 1.0
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --swiglu
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --init-method-std 0.02
)
