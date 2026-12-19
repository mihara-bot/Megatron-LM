# DA-mHC on R2 (ladder/DAHC/README.md): mHC-4, mHC-3 and the four DA-mHC layouts, trained from scratch
# with the Pre-Norm baseline's schedule, LR 2e-3 and data order, so every validation loss pairs with the
# existing Pre-Norm run llama3_r2_muon_lr2e-3 / qwen3_r2_muon_lr2e-3 (not retrained).
# One chain per family on 2 nodes (both chains = the 32-GPU standard cap):
#   FAMILY=llama3 UPTO=20 CHAIN=ladder/chains/dahc_r2.sh \
#       sbatch --nodes=2 --time=48:00:00 -J dahc-llama3_r2 ladder/launch/chain.sbatch
#   FAMILY=qwen3  UPTO=20 CHAIN=ladder/chains/dahc_r2.sh \
#       sbatch --nodes=2 --time=48:00:00 -J dahc-qwen3_r2 ladder/launch/chain.sbatch
# UPTO=20: each arm's stable run stops at the TPP20 decay start (8800), then its TPP20 branch (11000).
# Later UPTO=50 continues the same stable runs to 22000 and adds the TPP50 branches; UPTO=100 finishes
# them at 55000. Finished steps exit at once, so a resubmission only runs what is missing.
# Time (Pre-Norm Llama3-R2: 0.65 s/iter on 16 H200; take the mHC ms/iter from the smoke test):
# UPTO=20 is 6 x 11000 iterations, ~12 h for Llama3 at 0.65 s/iter, longer by the mHC slowdown.
# ARMS overrides the arm list, e.g. ARMS="mhc4 da_middle".
# DAHC_LR overrides the LR (chain.sbatch clears LR from the submitting shell), e.g. DAHC_LR=2.8e-3.
# SAVE_KEEP=starts (ladder/train.sh) keeps fewer stable checkpoints.
# Qwen3 to TPP100 with its exports and evals: ladder/DAHC/submit_qwen3.sh.
export CONFIG=${FAMILY:?set FAMILY=llama3 or qwen3}_r2 OPT=muon LR=${DAHC_LR:-2e-3}
# Both families run at their config's MBS (8): with the Triton fused mHC read (2026-12-17) Qwen3-R2 mHC-4
# peaks at ~93 GB. MBS=4 still works (same global batch) if an arm runs out of memory.
UPTO=${UPTO:-20}
ARMS=${ARMS:-mhc4 mhc3 da_front da_middle da_back da_spread}
case "$UPTO" in 20|50|100) ;; *) echo "UPTO must be 20, 50 or 100" >&2; exit 1 ;; esac
for resid in $ARMS; do
    # Pre-Norm is trained here only where Qwen3-R2 has no plain checkpoints: 2e-3 was never trained, and of
    # 2.8e-3 only the logs are left (ladder_records). The other Pre-Norm run directories are existing
    # baselines and must not be resumed or extended by this chain.
    if [ "$resid" = prenorm ]; then
        case "$FAMILY-$LR" in
        qwen3-2e-3|qwen3-2.8e-3) ;;
        *) echo "dahc_r2.sh trains prenorm only for qwen3 at LR 2e-3 or 2.8e-3 (no checkpoints exist)" >&2; exit 1 ;;
        esac
    fi
    stop=(STOP_TPP="$UPTO")
    [ "$UPTO" = 100 ] && stop=()
    step "${resid}_main" - RESID="$resid" MODE=stable ${stop[@]+"${stop[@]}"}
    for t in 20 50; do   # BRANCH_TPPS of the R2 configs
        if [ "$t" -le "$UPTO" ]; then step "${resid}_tpp$t" "${resid}_main" RESID="$resid" MODE=branch TPP="$t"; fi
    done
done
