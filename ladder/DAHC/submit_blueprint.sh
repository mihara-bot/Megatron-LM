#!/bin/bash
# Submit the DA-mHC blueprint / learned-transition experiment set (ladder/DAHC/README.md, "Blueprints and
# learned transitions") on Polaris. Run from the repo root with envs/megatron active (sbatch exports it):
#   bash ladder/DAHC/submit_blueprint.sh                  # everything, QoS polaris_idle
#   DRY_RUN=1 bash ladder/DAHC/submit_blueprint.sh        # print the sbatch commands only
#   ARMS="a1 a4" PROBE_SETS="teach" bash ladder/DAHC/submit_blueprint.sh
#
# Probe sets (ladder/chains/dahc_probe.sh, one node each; a probe whose blueprint.json exists is skipped):
#   teach   teacher blueprints: da_front, mhc4, mhc3 at stable iteration 22000
#   diag    Stage-0 diagnostics: da_front at 4400 / 8800 / TPP20 end, mhc4 at 4400 / TPP20 end, the other
#           layouts at 22000 (checkpoints that do not exist are left out)
#   short   short teacher: da_front trained to 2200, then probed (ladder/chains/dahc_short_teacher.sh)
# Arms (ladder/chains/dahc_arm.sh, R2 to TPP20; pair with the existing llama3_r2_muon_lr2e-3_<RESID> runs):
#   a1   da_front, blueprint of da_front at 22000 (all biases)       upper bound: does a blueprint help?
#   a0s  da_front, INIT_SEED=4321                                    seed noise at the same data order
#   a4   da_front, learned width transition                          can the narrowing choose directions?
#   a2   da_front, blueprint gates only (H_pre, H_post)              is breaking the stream symmetry enough?
#   a1h  da_front, blueprint at temperature 0.5                      a softer start (T = 1 slowed the warmup)
#   a2r  da_front, blueprint H_res only                              (predicted ~ no effect at step 0)
#   a3   da_front, blueprint shuffled across depths (seed 1)         does the per-depth structure matter?
#   a1s  da_front, blueprint of the short (2200-iteration) teacher   the cheap teacher
#   m4   mhc4, blueprint of mhc4 at 22000                            fairness: a blueprint for mHC-4 too
#   m3   mhc3, blueprint of mhc3 at 22000                            ... and for mHC-3
#   s4   da_spread, learned width transitions (10 transitions)
# Arms that need a blueprint wait for its probe job (afterok) unless the blueprint already exists.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
QOS=${QOS:-polaris_idle}
FAMILY=${FAMILY:-llama3}
OUT_ROOT=${OUT_ROOT:-/fast/users/zhuangxinlin/ckpts}
ROOT=${PROBE_ROOT:-$OUT_ROOT/dahc_probe}
PROBE_SETS=${PROBE_SETS:-teach diag short}
ARMS=${ARMS:-a1 a0s a4 a2 a1h a3 a1s m4 a2r m3 s4}
ARM_NODES=${ARM_NODES:-1-2}
DRY=${DRY_RUN:-0}
RUNS=$OUT_ROOT/runs
BASE=${FAMILY}_r2_muon_lr2e-3
if [ "$DRY" != 1 ]; then
    python -c "import emerging_optimizers" 2> /dev/null \
        || { echo "activate /fast/users/zhuangxinlin/envs/megatron first (Muon needs emerging_optimizers)" >&2; exit 1; }
    mkdir -p logs "$ROOT"
fi

submit() {   # submit <job name> <nodes> <time> <afterok job id or -> VAR=value ...: prints the job id
    local name=$1 nodes=$2 time=$3 dep=$4
    shift 4
    local cmd=(env FAMILY="$FAMILY" "$@" sbatch --parsable --qos="$QOS" --requeue --nodes="$nodes"
               --time="$time" -J "$name")
    if [ "$dep" != - ]; then cmd+=(--dependency="afterok:$dep"); fi
    cmd+=(ladder/launch/chain.sbatch)
    printf '+' >&2; printf ' %q' "${cmd[@]}" >&2; echo >&2
    if [ "$DRY" = 1 ]; then echo "<$name>"; else "${cmd[@]}"; fi
}
probe_spec() {   # probe_spec <resid> <main|tppN> <iteration>: a PROBES entry, if the checkpoint exists
    local resid=$1 tag=$2 iter=$3 vars
    if [ ! -d "$RUNS/${BASE}_$resid/ckpt/$tag/iter_$(printf %07d "$iter")" ]; then
        echo "   (no $RUNS/${BASE}_$resid/ckpt/$tag/iter_$iter: left out)" >&2; return 0
    fi
    if [ "$tag" = main ]; then vars="MODE=stable"; else vars="MODE=branch,TPP=${tag#tpp}"; fi
    printf '%s/%s_%s:RESID=%s,%s,EVAL_STEP=%s ' "$resid" "$tag" "$iter" "$resid" "$vars" "$iter"
}
probe_job() {   # probe_job <set name> <specs...>: submit the probes of a set, prints the job id ("-": none)
    local set=$1; shift
    local specs="$*"
    if [ -z "${specs// /}" ]; then echo -; return; fi
    submit "dahc-probe-$set" 1 6:00:00 - CHAIN=ladder/chains/dahc_probe.sh PROBES="$specs" PROBE_ROOT="$ROOT"
}
wants() { [[ " $1 " == *" $2 "* ]]; }

BP_DAFRONT=$ROOT/da_front/main_22000/blueprint.json
BP_MHC4=$ROOT/mhc4/main_22000/blueprint.json
BP_MHC3=$ROOT/mhc3/main_22000/blueprint.json
BP_SHORT=$ROOT/da_front-short2200/main_2200/blueprint.json

TEACH=-
SHORT=-
if wants "$PROBE_SETS" teach; then
    TEACH=$(probe_job teach "$(probe_spec da_front main 22000)$(probe_spec mhc4 main 22000)$(probe_spec mhc3 main 22000)")
fi
if wants "$PROBE_SETS" diag; then
    specs="$(probe_spec da_front main 4400)$(probe_spec da_front main 8800)$(probe_spec da_front tpp20 11000)"
    specs+="$(probe_spec mhc4 main 4400)$(probe_spec mhc4 tpp20 11000)"
    for resid in da_middle da_back da_spread; do specs+="$(probe_spec "$resid" main 22000)"; done
    probe_job diag "$specs" > /dev/null
fi
if wants "$PROBE_SETS" short; then
    SHORT=$(submit dahc-short-da_front 1 12:00:00 - CHAIN=ladder/chains/dahc_short_teacher.sh RESID=da_front \
            PROBE_ROOT="$ROOT")
fi

dep_for() {   # dep_for <blueprint> <job that writes it>: "-" if the blueprint exists or nothing writes it
    if [ -f "$1" ] || [ "$2" = - ]; then echo -; else echo "$2"; fi
}
need_bp() {   # need_bp <blueprint> <dep>: refuse an arm whose blueprint neither exists nor is being written
    if [ "$DRY" != 1 ] && [ ! -f "$1" ] && [ "$2" = - ]; then
        echo "no $1 and no probe job submitted for it (PROBE_SETS=$PROBE_SETS)" >&2; return 1
    fi
}
arm() {   # arm <id> <blueprint or -> <job that writes it or -> VAR=value ...
    local id=$1 bp=$2 writer=$3 dep=-
    shift 3
    if ! wants "$ARMS" "$id"; then return 0; fi
    if [ "$bp" != - ]; then
        dep=$(dep_for "$bp" "$writer")
        need_bp "$bp" "$dep" || return 0
    fi
    submit "dahc-bp-$id" "$ARM_NODES" 24:00:00 "$dep" CHAIN=ladder/chains/dahc_arm.sh "$@" > /dev/null
}

arm a1 "$BP_DAFRONT" "$TEACH" RESID=da_front MHC_BLUEPRINT="$BP_DAFRONT" MHC_BLUEPRINT_TAG=dafront22k
arm a0s - - RESID=da_front INIT_SEED=4321
arm a4 - - RESID=da_front MHC_TRANSITIONS=learned
arm a2 "$BP_DAFRONT" "$TEACH" RESID=da_front MHC_BLUEPRINT="$BP_DAFRONT" MHC_BLUEPRINT_TAG=dafront22k \
    MHC_BLUEPRINT_PARTS=gates
arm a1h "$BP_DAFRONT" "$TEACH" RESID=da_front MHC_BLUEPRINT="$BP_DAFRONT" MHC_BLUEPRINT_TAG=dafront22k \
    MHC_BLUEPRINT_T=0.5
arm a3 "$BP_DAFRONT" "$TEACH" RESID=da_front MHC_BLUEPRINT="$BP_DAFRONT" MHC_BLUEPRINT_TAG=dafront22k \
    MHC_BLUEPRINT_SHUFFLE=1
arm a1s "$BP_SHORT" "$SHORT" RESID=da_front MHC_BLUEPRINT="$BP_SHORT" MHC_BLUEPRINT_TAG=dafront2k
arm m4 "$BP_MHC4" "$TEACH" RESID=mhc4 MHC_BLUEPRINT="$BP_MHC4" MHC_BLUEPRINT_TAG=mhc4-22k
arm a2r "$BP_DAFRONT" "$TEACH" RESID=da_front MHC_BLUEPRINT="$BP_DAFRONT" MHC_BLUEPRINT_TAG=dafront22k \
    MHC_BLUEPRINT_PARTS=res
arm m3 "$BP_MHC3" "$TEACH" RESID=mhc3 MHC_BLUEPRINT="$BP_MHC3" MHC_BLUEPRINT_TAG=mhc3-22k
arm s4 - - RESID=da_spread MHC_TRANSITIONS=learned
