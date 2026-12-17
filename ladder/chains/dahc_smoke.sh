# DA-mHC smoke test (ladder/DAHC/README.md): every residual arm of one R2 config for 60 iterations, to
# check that it builds, trains, and fits in memory at the config's MBS, and to read its speed. Chain file
# for ladder/launch/chain.sbatch, ~1 h on 2 nodes (the production node count, so ms/iter compares):
#   FAMILY=llama3 CHAIN=ladder/chains/dahc_smoke.sh \
#       sbatch --nodes=2 --time=3:00:00 -J dahc-smoke-llama3 ladder/launch/chain.sbatch
#   FAMILY=qwen3  CHAIN=ladder/chains/dahc_smoke.sh \
#       sbatch --nodes=2 --time=3:00:00 -J dahc-smoke-qwen3 ladder/launch/chain.sbatch
# Each step writes its own run directory ($OUT_ROOT/runs/<config>_muon_lr2e-3_<resid>_dahcsmoke) with one
# checkpoint at iteration 60; delete them afterwards: rm -rf $OUT_ROOT/runs/*_dahcsmoke
# Read: python ladder/DAHC/report.py --logs 'logs/<config>-*dahcsmoke*.out' --speed
# If an arm runs out of memory, rerun it with MHC_RECOMPUTE=1 (or MBS=4; the global batch is unchanged).
export CONFIG=${FAMILY:?set FAMILY=llama3 or qwen3}_r2 OPT=muon LR=2e-3
export EXTRA_ARGS="--exit-interval 60"
if [ "$FAMILY" = qwen3 ]; then export MBS=${MBS:-4}; fi   # as in ladder/chains/dahc_r2.sh
k=0
for resid in prenorm mhc4 mhc3 da_front da_middle da_back da_spread; do
    k=$((k + 1))
    tag=""; [ "$resid" != prenorm ] && tag="_$resid"
    step "$k" - RESID="$resid" RUN="${CONFIG}_muon_lr2e-3${tag}_dahcsmoke" NAME="${CONFIG}-muon-lr2e-3${tag}-dahcsmoke"
done
