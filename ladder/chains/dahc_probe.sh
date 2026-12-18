# mHC probes of existing R2 checkpoints (ladder/DAHC/mhc_probe.py), one step each, on one node: every probe
# writes $PROBE_ROOT/<name>/blueprint.json (blueprint + diagnostics, ladder/DAHC/blueprint.py).
#   PROBES="<name>:VAR=value,VAR=value ..."   space-separated; the variables select the run and checkpoint,
#                                              e.g. "da_front/main_22000:RESID=da_front,MODE=stable,EVAL_STEP=22000"
#   PROBE_ROOT                                 output root
#   PROBES=... PROBE_ROOT=... CHAIN=ladder/chains/dahc_probe.sh \
#       sbatch --qos=polaris_idle --requeue --nodes=1 --time=4:00:00 -J dahc-probe ladder/launch/chain.sbatch
# The step names are probe-<name>, so the probes' logs never mix with the probed runs' own logs.
export CONFIG=${FAMILY:-llama3}_r2 OPT=muon LR=${DAHC_LR:-2e-3}
: "${PROBES:?set PROBES}" "${PROBE_ROOT:?set PROBE_ROOT}"
k=0
for spec in $PROBES; do
    name=${spec%%:*}
    vars=()
    if [ "$spec" != "$name" ]; then IFS=, read -r -a vars <<< "${spec#*:}"; fi
    step "p$k" - ENTRY=ladder/DAHC/probe.sh NAME="probe-${name//\//-}" MHC_PROBE_OUT="$PROBE_ROOT/$name" \
        ${vars[@]+"${vars[@]}"}
    k=$((k + 1))
done
