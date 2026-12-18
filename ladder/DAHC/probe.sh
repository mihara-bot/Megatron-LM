#!/bin/bash
# Per-node entry of an mHC probe step (ENTRY=ladder/DAHC/probe.sh in ladder/chains/dahc_probe.sh): validates
# one checkpoint with ladder/train.sh (EVAL_ONLY=1, MHC_PROBE_OUT set: ladder/DAHC/mhc_probe.py records the
# mHC mappings), then node 0 merges the rank files into $MHC_PROBE_OUT/blueprint.json
# (ladder/DAHC/blueprint.py). A probe whose blueprint.json exists is skipped, so a requeued chain only
# reruns what is missing. Variables: those of ladder/train.sh for the probed run (CONFIG, OPT, LR, RESID,
# MODE/TPP, RUN, MHC_TRANSITIONS, ...), EVAL_STEP and MHC_PROBE_OUT.
set -euo pipefail
: "${MHC_PROBE_OUT:?set MHC_PROBE_OUT, the probe output directory}"
if [ -f "$MHC_PROBE_OUT/blueprint.json" ]; then
    echo "$MHC_PROBE_OUT/blueprint.json exists; nothing to do"
    exit 0
fi
if [ "${NNODES:-1}" != 1 ]; then echo "probe.sh runs on one node (NNODES=$NNODES)" >&2; exit 1; fi
export EVAL_ONLY=1 MHC_PROBE_OUT
if [ "${DRY_RUN:-0}" != 1 ]; then
    mkdir -p "$MHC_PROBE_OUT"
    rm -f "$MHC_PROBE_OUT"/rank*.pt   # left by an interrupted attempt
fi
bash ladder/train.sh
if [ "${DRY_RUN:-0}" != 1 ] && [ "${NODE_RANK:-0}" = 0 ]; then
    python -m ladder.DAHC.blueprint merge "$MHC_PROBE_OUT"
fi
