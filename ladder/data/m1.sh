#!/bin/bash
# Launch just the M1 reader with the Polaris S3 environment, never the downstream training jobs.
set -euo pipefail
python=$1 module=$2
shift 2
case "$module" in
    ladder.data.tokenize_dataset) option=--input-root ;;
    data_mixing.pilot_plan|data_mixing.anneal_plan) option=--raw-root ;;
    *) echo "Unknown M1 reader: $module" >&2; exit 2 ;;
esac
raw=${PILOT_RAW_ROOT:-s3://bucket1/public/datasets/climbmix_v1/m1}
raw=$(python3 -m ladder.polaris_archive --map "$raw")
if [[ $raw == s3://* && -z ${AWS_ENDPOINT_URL_S3:-} ]]; then
    set +x
    source "$HOME/.config/polaris/s3.env"
fi
exec "$python" -m "$module" "$option" "$raw" "$@"
