#!/bin/bash
# The whole ClimbMix as a per-cluster pool on Polaris: download -> text -> tok (-> fetch). README.md, "The pool".
# Run from the Megatron-LM repository root in the Megatron environment. STORAGE says where the big data lives:
#   STORAGE=disk   /fast: ~963 GB for the download and ~1.4 TB per tokenizer family
#   STORAGE=s3     the Polaris object store, your own users/<name>/ prefix; only plans and val text (~0.5 GB) on /fast
#
#   export STORAGE=s3
#   STEP=download sbatch data_mixing/pool_polaris.sbatch             # disk: hfd.sh; s3: streamed, no temporary copy
#   STEP=text     sbatch data_mixing/pool_polaris.sbatch             # plan + build + verify -> TEXT
#   FAMILY=llama3 STEP=tok sbatch data_mixing/pool_polaris.sbatch    # tokenize every cluster -> OUT
#   FAMILY=llama3 TOKENS=2e9 bash data_mixing/pool_polaris.sh fetch  # s3 only: part of OUT to disk, for training
#   other steps: check (sizes + hashes of SRC) | test | estimate | plan | build | verify | dry_run (prefixes, sizes)
# Every step can be re-run and continues where it stopped.
#
# Environment (defaults in brackets):
#   FAMILY [llama3]  llama3 | qwen3 | any other name with TOK set     TOK [per family: the *base* model's tokenizer]
#   SRC    [disk: $DATA/ClimbMix            s3: <own prefix>/datasets/ClimbMix]          cluster_id=<k>/*.parquet
#   OUT    [disk: $MDATA/climbmix_pool      s3: <own prefix>/megatron_data/$FAMILY/climbmix_pool]
#   TEXT   [$DATA/climbmix_pool_$STORAGE]   always local: plan.json and the validation text
#   V1_VAL [$MDATA/climbmix_v1_m1/val_all/val]  tokenized val/all must be byte-identical to it (skipped when missing)
#   DEST   [$MDATA/climbmix_pool_$TOKENS]   fetch: where to       TOKENS  fetch: tokens per cluster (0 = everything)
#   SOURCES []  only these clusters (tok, fetch), e.g. SOURCES=14,15       MIN_FREE_GB [100]  free space left on disk
#   REVISION [15905979e830...]  gvlassis/ClimbMix commit     HF_ENDPOINT [https://hf-mirror.com]
#   HFD [/fast/users/zhuangxinlin/hfd.sh]    DL_JOBS [16]    WORKERS [$SLURM_CPUS_PER_TASK or all cores]
#   TOKENIZERS  token estimates printed by plan (NAME=PATH ..., empty to skip)
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STEP=${1:-}
FAMILY=${FAMILY:-llama3}
TOK_DIR=/fast/users/zhuangxinlin/tokenizers
QWEN3_TOK=/fast/public/tokenizers/qwen3
DATA=/fast/users/zhuangxinlin/data
MDATA=/fast/users/zhuangxinlin/megatron_data/$FAMILY
case $FAMILY in
    llama3) TOK=${TOK:-$TOK_DIR/llama-3} ;;
    qwen3)  TOK=${TOK:-$QWEN3_TOK} ;;
esac
: "${TOK:?set TOK to the tokenizer of FAMILY=$FAMILY}"
case "$STEP:${STORAGE:-}" in
    test:*|estimate:*) ;;
    *:disk) SRC=${SRC:-$DATA/ClimbMix}; OUT=${OUT:-$MDATA/climbmix_pool} ;;
    *:s3)   source "$HOME/.config/polaris/s3.env"
            MINE=s3://$POLARIS_S3_BUCKET/${POLARIS_S3_USER_PREFIX%/}
            SRC=${SRC:-$MINE/datasets/ClimbMix}; OUT=${OUT:-$MINE/megatron_data/$FAMILY/climbmix_pool} ;;
    *) echo "set STORAGE=disk or STORAGE=s3" >&2; exit 1 ;;
esac
TEXT=${TEXT:-$DATA/climbmix_pool_${STORAGE:-}}
V1_VAL=${V1_VAL:-$MDATA/climbmix_v1_m1/val_all/val}
V1_VAL=$(python3 -m ladder.polaris_archive --map "$V1_VAL")
SPEC=${SPEC:-$ROOT/data_mixing/configs/mixes/climbmix_pool.json}
REPO_ID=gvlassis/ClimbMix
REVISION=${REVISION:-15905979e830dc1a9dc91ce2587a9c2b8fa62424}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
HFD=${HFD:-/fast/users/zhuangxinlin/hfd.sh}
DL_JOBS=${DL_JOBS:-16}
TOKENIZERS=${TOKENIZERS-"llama3=$TOK_DIR/llama-3 qwen3=$QWEN3_TOK"}
MIN_FREE_GB=${MIN_FREE_GB:-100}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
PY=${PYTHON_BIN:-python}
export TMPDIR=$HOME/tmp   # never the node's /tmp (50 GiB per pod)
mkdir -p "$TMPDIR"

run() { echo "+ $*"; "$@"; }
check() {
    run "$PY" data_mixing/check_download.py --dir "$SRC" --repo "$REPO_ID" --revision "$REVISION" \
        --endpoint "$HF_ENDPOINT" --workers "$WORKERS" --download-jobs "$DL_JOBS" "$@"
}
tokenize() {
    local args=(--text-root "$TEXT" --out "$OUT" --tokenizer "$TOK" --workers "$WORKERS" --min-free-gb "$MIN_FREE_GB"
                --sources "${SOURCES:-}")
    if [ -f "$V1_VAL.bin" ]; then args+=(--compare-val-all "$V1_VAL"); else echo "no $V1_VAL.bin: val/all not compared"; fi
    run "$PY" data_mixing/pool_tokenize.py "${args[@]}" "$@"
}

case "$STEP" in
    download)
        if [ "$STORAGE" = disk ]; then   # resumes from SRC/.hfd and the *.aria2 control files
            run bash "$HFD" "$REPO_ID" --dataset --revision "$REVISION" --local-dir "$SRC" -x 4 -j 8
            check
        else
            check --download
        fi ;;
    check) check ;;
    test)
        for t in test_mixlib test_polaris_tools test_v1_val_groups; do run "$PY" data_mixing/tests/$t.py; done
        run env DM_TOKENIZER="$TOK" "$PY" data_mixing/tests/test_parquet_e2e.py
        echo "all data_mixing tests passed" ;;
    estimate) run "$PY" data_mixing/mix_text.py estimate --spec "$SPEC" ;;
    plan)
        "$PY" -c 'import sys; sys.path.insert(0, "data_mixing"); import storage
sys.exit(storage.size(storage.join(sys.argv[1], ".hfd", "check_ok.json")) is None)' "$SRC" \
            || { echo "$SRC has no .hfd/check_ok.json: run the download (or check) step first" >&2; exit 1; }
        args=(); for t in $TOKENIZERS; do args+=(--tokenizer "$t"); done
        run "$PY" data_mixing/mix_text.py plan --spec "$SPEC" --src "$SRC" --out "$TEXT" --workers "$WORKERS" ${args[@]+"${args[@]}"} ;;
    build|verify) run "$PY" data_mixing/mix_text.py "$STEP" --out "$TEXT" --workers "$WORKERS" ;;
    text) for s in plan build verify; do bash "${BASH_SOURCE[0]}" $s; done ;;
    tok) tokenize ;;
    dry_run) tokenize --dry-run ;;
    fetch)
        : "${TOKENS:?set TOKENS, the tokens to take from every cluster (0 = everything)}"
        run "$PY" data_mixing/pool_fetch.py --pool "$OUT" --out "${DEST:-$MDATA/climbmix_pool_$TOKENS}" \
            --tokens-per-cluster "$TOKENS" --sources "${SOURCES:-}" --min-free-gb "$MIN_FREE_GB" ;;
    *) echo "usage: STORAGE=<disk|s3> [FAMILY=llama3] bash data_mixing/pool_polaris.sh <download|check|test|estimate|plan|build|verify|text|dry_run|tok|fetch>" >&2
       exit 1 ;;
esac
