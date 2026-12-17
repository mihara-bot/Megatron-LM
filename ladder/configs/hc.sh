# Residual connection: Pre-Norm, mHC or depth-aware mHC (DA-mHC). Sourced by ladder/train.sh and
# ladder/sweep.sh; reads the environment:
#
#   RESID          prenorm (default) | mhc4 | mhc3 | da_front | da_middle | da_back | da_spread
#                    mhc<n>   : mHC with n residual streams in every layer
#                    da_<lay> : 4 streams in one quarter of the layers, 3 in the others, fixed
#                               mean-preserving 3<->4 transitions (megatron/core/transformer/mhc_depth.py)
#   MHC_RECOMPUTE  1: recompute mHC activations (--recompute-modules mhc), for when MBS does not fit
#   MHC_FUSED      1 (default for mHC): --use-fused-mhc, the Triton kernels for every width (2026-12-17,
#                     llama3_r2 on 4 H200: mHC-4 3.5 s/iter fused vs 5.6 s native, Pre-Norm 2.5 s);
#                     0: the native torch.compile path. The fused path holds more activation memory:
#                     qwen3_r2 needs MBS=4 (ladder/chains/dahc_r2.sh sets it).
#
# Sets HC_ARGS (Megatron flags) and HC_TAG (run-name suffix, empty for Pre-Norm, so the existing
# baseline run directories keep their names). The residual does not change the data order: runs that
# differ only in RESID read the same batches, and their validation losses pair point by point.
RESID=${RESID:-prenorm}
MHC_RECOMPUTE=${MHC_RECOMPUTE:-0}
MHC_FUSED=${MHC_FUSED:-}

HC_ARGS=()
HC_TAG=""
case "$RESID" in
prenorm) ;;
mhc[2-8])
    HC_ARGS=(--enable-mhc-connections --mhc-num-residual-streams "${RESID#mhc}")
    HC_TAG="_${RESID}"
    ;;
da_front|da_middle|da_back|da_spread)
    HC_ARGS=(--enable-mhc-connections --mhc-num-residual-streams 4 --mhc-depth-layout "${RESID#da_}")
    HC_TAG="_${RESID}"
    ;;
*)
    echo "RESID must be prenorm, mhc<n>, da_front, da_middle, da_back or da_spread, got $RESID" >&2; exit 1 ;;
esac
case "$MHC_RECOMPUTE${MHC_FUSED:-0}" in 00|01|10|11) ;; *) echo "MHC_RECOMPUTE / MHC_FUSED must be 0 or 1" >&2; exit 1 ;; esac
if [ "$RESID" != prenorm ]; then
    MHC_FUSED=${MHC_FUSED:-1}
    if [ "$MHC_RECOMPUTE" = 1 ]; then HC_ARGS+=(--recompute-granularity selective --recompute-modules mhc); fi
    if [ "$MHC_FUSED" = 1 ]; then HC_ARGS+=(--use-fused-mhc); fi
elif [ "$MHC_RECOMPUTE${MHC_FUSED:-0}" != 00 ]; then
    echo "MHC_RECOMPUTE / MHC_FUSED need an mHC RESID" >&2; exit 1
fi
