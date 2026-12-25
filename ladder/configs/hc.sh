# Residual connection: Pre-Norm, iHC, mHC or depth-aware mHC (DA-mHC). See ladder/IHC.md. Sourced by ladder/train.sh and
# ladder/sweep.sh; reads the environment:
#
#   RESID          prenorm (default) | mhc4 | mhc3 | ihc4 | ihc3 | da_front | da_middle | da_back | da_spread
#                  | da_spread0 | da_spread4 | da_spread8 | da_spread12
#                    ihc<n>   : Hy4 iHC with n residual streams and a learned exit head
#                    mhc<n>   : mHC with n residual streams in every layer
#                    da_<lay> : 4 streams in one quarter of the layers, 3 in the others, fixed
#                               mean-preserving 3<->4 transitions (megatron/core/transformer/mhc_depth.py)
#   MHC_RECOMPUTE  1: recompute mHC activations (--recompute-modules mhc), for when MBS does not fit
#   MHC_FUSED      1 (default for mHC): --use-fused-mhc, the Triton kernels for every width (2026-12-17,
#                     llama3_r2 on 4 H200: mHC-4 3.5 s/iter fused vs 5.6 s native, Pre-Norm 2.5 s);
#                     0: the native PyTorch path.
#   HC4_P0..HC4_P4  Override individual four-stream training defaults below (0 or 1).
#
# Initialization and transition variants (ladder/DAHC/README.md, "Blueprints and learned transitions"):
#   MHC_TRANSITIONS       fixed (default) | learned: DA-mHC width transitions as learned mean-preserving maps
#                         (--mhc-learned-transitions); da_* only. Run tag _lt
#   MHC_BLUEPRINT         blueprint JSON (ladder/DAHC/blueprint.py merge): start the static H_pre / H_post /
#                         H_res biases at a trained model's token means (--mhc-blueprint-path)
#   MHC_BLUEPRINT_TAG     its short name in the run name (required with MHC_BLUEPRINT): run tag _bp<TAG>
#   MHC_BLUEPRINT_PARTS   all (default) | gates | res: which biases it sets; tag -gates / -res
#   MHC_BLUEPRINT_T       H_res temperature (default 1); tag -t<T>
#   MHC_BLUEPRINT_SHUFFLE seed of the depth-shuffled control (entries moved to other sublayers of the same
#                         kind and width); tag -sh<seed>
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
ihc[2-8])
    HC_ARGS=(--enable-mhc-connections --mhc-num-residual-streams "${RESID#ihc}" --mhc-connection-variant ihc)
    HC_TAG="_${RESID}"
    ;;
mhc[2-8])
    HC_ARGS=(--enable-mhc-connections --mhc-num-residual-streams "${RESID#mhc}")
    HC_TAG="_${RESID}"
    ;;
da_front|da_middle|da_back|da_spread|da_spread0|da_spread4|da_spread8|da_spread12)
    HC_ARGS=(--enable-mhc-connections --mhc-num-residual-streams 4 --mhc-depth-layout "${RESID#da_}")
    HC_TAG="_${RESID}"
    ;;
*)
    echo "RESID must be prenorm, mhc<n>, ihc<n>, da_front, da_middle, da_back, da_spread or da_spread{0,4,8,12}, got $RESID" >&2; exit 1 ;;
esac
MHC_TRANSITIONS=${MHC_TRANSITIONS:-fixed}
case "$MHC_TRANSITIONS" in
fixed) ;;
learned)
    case "$RESID" in da_*) ;; *) echo "MHC_TRANSITIONS=learned needs a DA-mHC RESID (da_*), got $RESID" >&2; exit 1 ;; esac
    HC_ARGS+=(--mhc-learned-transitions)
    HC_TAG+="_lt"
    ;;
*) echo "MHC_TRANSITIONS must be fixed or learned, got $MHC_TRANSITIONS" >&2; exit 1 ;;
esac
if [ -n "${MHC_BLUEPRINT:-}" ]; then
    if [[ "$RESID" == ihc* ]]; then echo "iHC does not support MHC_BLUEPRINT" >&2; exit 1; fi
    if [ "$RESID" = prenorm ]; then echo "MHC_BLUEPRINT needs an mHC RESID" >&2; exit 1; fi
    if ! [[ ${MHC_BLUEPRINT_TAG:-} =~ ^[A-Za-z0-9.-]+$ ]]; then
        echo "MHC_BLUEPRINT needs MHC_BLUEPRINT_TAG (letters, digits, . and -), got '${MHC_BLUEPRINT_TAG:-}'" >&2; exit 1
    fi
    HC_ARGS+=(--mhc-blueprint-path "$MHC_BLUEPRINT")
    HC_TAG+="_bp${MHC_BLUEPRINT_TAG}"
    case "${MHC_BLUEPRINT_PARTS:-all}" in
    all) ;;
    gates|res) HC_ARGS+=(--mhc-blueprint-parts "$MHC_BLUEPRINT_PARTS"); HC_TAG+="-${MHC_BLUEPRINT_PARTS}" ;;
    *) echo "MHC_BLUEPRINT_PARTS must be all, gates or res, got $MHC_BLUEPRINT_PARTS" >&2; exit 1 ;;
    esac
    if [ -n "${MHC_BLUEPRINT_T:-}" ] && [ "$MHC_BLUEPRINT_T" != 1 ]; then
        HC_ARGS+=(--mhc-blueprint-temperature "$MHC_BLUEPRINT_T"); HC_TAG+="-t${MHC_BLUEPRINT_T}"
    fi
    if [ -n "${MHC_BLUEPRINT_SHUFFLE:-}" ]; then
        if ! [[ $MHC_BLUEPRINT_SHUFFLE =~ ^[0-9]+$ ]]; then echo "MHC_BLUEPRINT_SHUFFLE must be an integer seed" >&2; exit 1; fi
        HC_ARGS+=(--mhc-blueprint-shuffle-seed "$MHC_BLUEPRINT_SHUFFLE"); HC_TAG+="-sh${MHC_BLUEPRINT_SHUFFLE}"
    fi
elif [ -n "${MHC_BLUEPRINT_TAG:-}${MHC_BLUEPRINT_PARTS:-}${MHC_BLUEPRINT_T:-}${MHC_BLUEPRINT_SHUFFLE:-}" ]; then
    echo "MHC_BLUEPRINT_TAG / _PARTS / _T / _SHUFFLE need MHC_BLUEPRINT" >&2; exit 1
fi
case "$MHC_RECOMPUTE${MHC_FUSED:-0}" in 00|01|10|11) ;; *) echo "MHC_RECOMPUTE / MHC_FUSED must be 0 or 1" >&2; exit 1 ;; esac
if [ "$RESID" != prenorm ]; then
    MHC_FUSED=${MHC_FUSED:-1}
    if [ "$MHC_RECOMPUTE" = 1 ]; then HC_ARGS+=(--recompute-granularity selective --recompute-modules mhc); fi
    if [ "$MHC_FUSED" = 1 ]; then HC_ARGS+=(--use-fused-mhc); fi
elif [ "$MHC_RECOMPUTE${MHC_FUSED:-0}" != 00 ]; then
    echo "MHC_RECOMPUTE / MHC_FUSED need an mHC RESID" >&2; exit 1
fi

# Called only by train.sh, after the model config has resolved MBS. Keep the
# environment of sweep, chain and export drivers clean between different runs.
configure_hc4_training() {
    HC4_ENV=()
    [[ $RESID == ihc4 || $RESID == mhc4 ]] || return 0
    [[ $MHC_FUSED == 1 && $MHC_RECOMPUTE == 0 && ${EVAL_ONLY:-0} != 1 ]] || return 0

    local reconstruct=0 sinkhorn=0
    case "$CONFIG:$MBS" in
        # Both variants needed activation reconstruction at MBS 12 on H200.
        llama3_r3:12) reconstruct=1 ;;
        llama3_r[12]:8|qwen3_r[12]:8|qwen3_r3:4)
            if [[ $RESID == mhc4 ]]; then sinkhorn=1; fi ;;
        *) return 0 ;;
    esac
    HC4_ENV=(HC4_P0="${HC4_P0:-1}" HC4_P1="${HC4_P1:-$reconstruct}"
             HC4_P2="${HC4_P2:-$sinkhorn}" HC4_P3="${HC4_P3:-0}" HC4_P4="${HC4_P4:-$reconstruct}")
    local setting
    for setting in "${HC4_ENV[@]}"; do
        case "${setting#*=}" in
            0|1) ;;
            *) echo "Expected 0 or 1 for $setting" >&2; exit 1 ;;
        esac
    done
    export "${HC4_ENV[@]}"
}
