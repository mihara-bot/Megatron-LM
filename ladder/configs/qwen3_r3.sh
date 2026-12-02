# Qwen3 family, rung R3. Sourced by ladder/train.sh; ladder/sweep.sh also reads NODES and LR_GRID.
#
# Shape rule of the Qwen3 family: heads = max(16, d/128), 8 KV groups, kv_channels 128 (attention width
# 2048 = 4/3 d at this rung), SwiGLU FFN 3d, QK RMSNorm, RMSNorm eps 1e-6, RoPE base 1e6, 28 layers,
# untied embeddings, Qwen3 base tokenizer (len 151669, padded by Megatron to 151680 = 1185*128).
#
# N_EFF = non-embedding params + lm_head (the input embedding is a lookup, not compute):
#   per layer: q 1536*2048 + kv 2*1536*1024 + o 2048*1536 + mlp 3*1536*4608 + 2 norms 2*1536
#              + q/k norms 2*128 = 30,674,176
#   28 layers 858,876,928 + final norm 1,536 + lm_head 1536*151680 232,980,480 = 1,091,858,944
# (Llama3-R3: 933,176,832, so this rung is 1.17x larger; R1 / R2 were 1.05x / 1.02x.)
# Training FLOPs/token (Megatron, causal) 7.96e9 = 1.22x Llama3-R3, so ~0.87 s/iter where Llama3-R3 runs
# at 0.71 s/iter on 4 x 8 H200.
N_EFF=1091858944

TOKENIZER_VOCAB=151669     # len(Qwen3 base tokenizer); ladder/data/check_tokenizer.py checks it before launch
SEQ_LEN=4096
GBS=384                   # 384 x 4096 = 1.5M tokens per iteration (same as Llama3-R3)
# Per-GPU micro batch; GBS / (MBS * data-parallel size) = grad-accum steps. MBS 4 divides the batch on
# 2, 3 and 4 nodes (6 / 4 / 3 steps). Not measured for this rung: scaled from Llama3-R3 (41 GB at MBS 4,
# 104 GB at MBS 12), activations are ~1.3x (28 layers, attention width 2048), so MBS 4 needs ~50 GB and
# MBS 12 ~130 GB of the 141 GB. On Llama3-R3, MBS 4 ran only 2% slower than MBS 12.
MBS=${MBS:-4}
NODES=4                   # 8-GPU nodes per job (ladder/sweep.sh), 32 GPUs
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# Schedule (see train.sh): one stable WSD run to TPP_MAX, decay branches at BRANCH_TPPS.
TPP_MAX=100
BRANCH_TPPS="20 50"
SAVE_INTERVAL=2800          # checkpoint every N iterations (resume points and branch starts); multiple of 4
EVAL_INTERVAL=1000          # validation every N iterations
# Branch ends E(T) are multiples of lcm(5/4*SAVE_INTERVAL, EVAL_INTERVAL) = 7000:
#   E = 14000 / 35000 / 70000 iterations = TPP 20.2 / 50.4 / 100.8; decay starts 11200 / 28000 / 56000;
#   the stable run keeps the checkpoints at multiples of 5600.
# (Llama3-R3's 2400 / 1000 would put the branch ends at TPP 17.3 or 21.6 with this N_EFF.)
# TPP100 is 110B tokens, 2.2 epochs of the 50.7B-token Qwen3 ClimbMix m1 data (Llama3-R3: ~1.9).
# Fix both intervals before the first run of a rung: they decide E(TPP_MAX), and with it the data order.
WARMUP_ITERS=500

# Peak / final LR; the optimizer itself comes from ladder/configs/opt/<OPT>.sh.
# The Muon sweep is ladder/chains/qwen3_r3_lr_sweep.sh (adaptive); LR_GRID is its first round.
LR=${LR:-2e-3}
MIN_LR=${MIN_LR:-0}
LR_GRID="1.4e-3 2e-3 2.8e-3 4e-3"

MODEL_ARGS=(
    --num-layers 28
    --hidden-size 1536
    --ffn-hidden-size 4608
    --num-attention-heads 16
    --group-query-attention
    --num-query-groups 8
    --kv-channels 128
    --qk-layernorm
    --seq-length ${SEQ_LEN}
    --max-position-embeddings ${SEQ_LEN}
    --position-embedding-type rope
    --rotary-base 1000000
    --rotary-percent 1.0
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --swiglu
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --init-method-std 0.02
)
