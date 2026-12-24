#!/bin/bash
# From the shared Megatron-LM checkout with the Polaris Megatron environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
scale=${SCALE:-proxy}
stages=${STAGES:-A}
case "$scale" in
    proxy) export CONFIG=llama3_mix GPUS=1 ;;
    r1|r2) export CONFIG="llama3_mix_$scale"; if [ "$scale" = r1 ]; then export GPUS=4; else export GPUS=8; fi ;;
    *) echo "SCALE must be proxy, r1 or r2" >&2; exit 1 ;;
esac
base=/fast/users/zhuangxinlin
data=$base/megatron_data/llama3
export POOL=${POOL:-$data/climbmix_regmix_v21_$scale}
export OUT_ROOT=${OUT_ROOT:-$base/ckpts/mix_v21}
export VALID_SETS="$POOL/valid_sets.tsv" OPT=muon MODE=stable
export JOBS=${JOBS:-8}
export V21_OSS=${V21_OSS:-1} SAVE_KEEP=starts
if [ "$scale" = proxy ] && [ "$stages" = C ]; then
    export QOS=${QOS:-polaris_std_shared_scaling_ladder}
fi
unset PHASE_PLAN FORK_CKPT MIX_TASK MIX_TASKS REGMIX_V21_PLAN VALID_DATA VALID_NAMES
unset INIT_SEED STOP_TPP EVAL_ONLY EVAL_STEP MHC_PROBE_OUT EXTRA_ARGS
list=$POOL/v21_${scale}_${stages//,/_}.jsonl
cli=(python data_mixing/regmix_v21.py)
args=(--pool "$POOL" --scale "$scale" --stage "$stages" --design "${DESIGN:-data_mixing/configs/sweeps/regmix_v21.csv}")
case ${1:-plan} in
    plan) "${cli[@]}" design "${args[@]}" ;;
    stage)
        if [ "$V21_OSS" = 1 ]; then
            (set +x; source "$HOME/.config/polaris/s3.env"; python data_mixing/regmix_v21_archive.py probe)
        fi
        if [ -z "${SOURCE:-}" ]; then
            source "$HOME/.config/polaris/s3.env"
            SOURCE=s3://$POLARIS_S3_BUCKET/${POLARIS_S3_USER_PREFIX%/}/megatron_data/llama3/climbmix_pool
        fi
        "${cli[@]}" stage "${args[@]}" --source "$SOURCE" --workers "${WORKERS:-8}" \
            --reference "${REFERENCE:-$data/climbmix_pool_6e8}" \
            --v1 "${V1:-/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1}"
        "${cli[@]}" prepare "${args[@]}" --output "$list" ;;
    prepare) "${cli[@]}" prepare "${args[@]}" --output "$list" ;;
    preview|submit)
        if [[ ",$stages," == *,C,* && "$stages" != C ]]; then
            echo "Use STAGES=C for the follow-up sweep. Combine A,B,C only for analysis." >&2
            exit 1
        fi
        "${cli[@]}" verify "${args[@]}" --output "$list"
        if [ "$1" = preview ]; then
            export DRY_RUN=1
        elif [ "$stages" = C ] && [ "$V21_OSS" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
            (set +x; source "$HOME/.config/polaris/s3.env"; python data_mixing/regmix_v21_archive.py probe)
        fi
        bash data_mixing/mix_sweep.sh "$list" ;;
    collect)
        "${cli[@]}" collect "${args[@]}" --root "$OUT_ROOT" --ab-logs "${AB_LOGS:-logs}" \
            --output "${RESULTS:-${list%.jsonl}.json}" ;;
    fit-c)
        search=${SEARCH_DIR:-$POOL/search_c}
        python data_mixing/regmix_v21_fit.py "${AB_RESULTS:-$POOL/v21_proxy_A_B.json}" \
            --stage-c --out "$search"
        awk -F, 'NR == 1 || $1 == "C"' data_mixing/configs/sweeps/regmix_v21.csv \
            | diff -u - "$search/search.csv"
        echo "Reproduced the frozen Stage C design." ;;
    *) echo "choose plan, stage, prepare, preview, submit, collect or fit-c" >&2; exit 1 ;;
esac
