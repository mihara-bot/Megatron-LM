# A short DA-mHC teacher for blueprints (ladder/DAHC/README.md): the R2 stable run of RESID for its first
# SHORT_ITERS iterations (default 2200, the first save), then an mHC probe of that checkpoint, written to
# $PROBE_ROOT/<RESID>-short<SHORT_ITERS>/main_<SHORT_ITERS>/blueprint.json. Same schedule, LR, data order and
# seed as the full run, in its own run directory <config>_muon_lr2e-3_<RESID>_short<SHORT_ITERS>.
#   RESID=da_front PROBE_ROOT=... CHAIN=ladder/chains/dahc_short_teacher.sh \
#       sbatch --qos=polaris_idle --requeue --nodes=1 --time=12:00:00 -J dahc-short ladder/launch/chain.sbatch
# The probe step runs on one node: submit with --nodes=1.
export CONFIG=${FAMILY:-llama3}_r2 OPT=muon LR=${DAHC_LR:-2e-3}
: "${RESID:?set RESID}" "${PROBE_ROOT:?set PROBE_ROOT}"
SHORT_ITERS=${SHORT_ITERS:-2200}
short_run=${CONFIG}_${OPT}_lr${LR}_${RESID}_short${SHORT_ITERS}
short_ckpt=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}/runs/$short_run/ckpt/main/iter_$(printf %07d "$SHORT_ITERS")
# --exit-interval stops at the first multiple of SHORT_ITERS that the run trains through: rerunning a finished
# teacher would train on to the next one, so a requeued chain goes straight to the probe.
if [ -d "$short_ckpt" ] || step teacher - RUN="$short_run" NAME="$short_run" MODE=stable \
        EXTRA_ARGS="--exit-interval $SHORT_ITERS"; then
    step probe - ENTRY=ladder/DAHC/probe.sh NAME="probe-$short_run" RUN="$short_run" MODE=stable \
        EVAL_STEP="$SHORT_ITERS" MHC_PROBE_OUT="$PROBE_ROOT/${RESID}-short${SHORT_ITERS}/main_${SHORT_ITERS}"
fi
