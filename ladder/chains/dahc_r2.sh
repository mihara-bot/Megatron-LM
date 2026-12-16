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
export CONFIG=${FAMILY:?set FAMILY=llama3 or qwen3}_r2 OPT=muon LR=2e-3
UPTO=${UPTO:-20}
ARMS=${ARMS:-mhc4 mhc3 da_front da_middle da_back da_spread}
case "$UPTO" in 20|50|100) ;; *) echo "UPTO must be 20, 50 or 100" >&2; exit 1 ;; esac
for resid in $ARMS; do
    stop=(STOP_TPP="$UPTO")
    [ "$UPTO" = 100 ] && stop=()
    step "${resid}_main" - RESID="$resid" MODE=stable ${stop[@]+"${stop[@]}"}
    for t in 20 50; do   # BRANCH_TPPS of the R2 configs
        if [ "$t" -le "$UPTO" ]; then step "${resid}_tpp$t" "${resid}_main" RESID="$resid" MODE=branch TPP="$t"; fi
    done
done
