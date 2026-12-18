# One DA-mHC experiment arm on R2 to TPP20 (ladder/DAHC/README.md, "Blueprints and learned transitions"):
# the stable run up to the TPP20 decay start (8800), then the TPP20 branch (11000). The arm's own variables
# come from the submitting shell and reach every step: RESID, MHC_TRANSITIONS, MHC_BLUEPRINT(_TAG/_PARTS/_T/
# _SHUFFLE), INIT_SEED. Schedule, LR, data order and seed are those of the existing R2 runs
# (<config>_muon_lr2e-3_<RESID>, ladder/chains/dahc_r2.sh), so validation losses pair point by point.
#   RESID=da_front MHC_TRANSITIONS=learned CHAIN=ladder/chains/dahc_arm.sh \
#       sbatch --qos=polaris_idle --requeue --nodes=1-2 --time=24:00:00 -J dahc-arm ladder/launch/chain.sbatch
# ladder/DAHC/submit_blueprint.sh submits the whole set.
export CONFIG=${FAMILY:-llama3}_r2 OPT=muon LR=${DAHC_LR:-2e-3}
: "${RESID:?set RESID, e.g. RESID=da_front}"
step main - MODE=stable STOP_TPP=20
step tpp20 main MODE=branch TPP=20
