#!/bin/bash
# The whole ClimbMix as a per-cluster pool, all on Polaris: download -> text -> tokenize per cluster -> report.
# Run from the Megatron-LM repository root in the Megatron environment. See README.md, "The pool".
#
#   bash data_mixing/pool_polaris.sh download    # LOGIN HOST (needs internet; resumable): hfd.sh via hf-mirror.com,
#                                                #   then `check`. Long: run it under nohup or tmux.
#   bash data_mixing/pool_polaris.sh check       # sizes + sha256 of SRC against the repository listing
#   STEP=test sbatch data_mixing/pool_polaris.sbatch                 # unit + end-to-end tests (minutes)
#   STEP=text sbatch data_mixing/pool_polaris.sbatch                 # plan + build (hard links) + verify -> TEXT
#   FAMILY=llama3 STEP=tok sbatch data_mixing/pool_polaris.sbatch    # tokenize per cluster + report -> OUT
#   steps one at a time: download | check | test | estimate | plan | build | verify | text | dry_run | tokenize | report | tok
#
# Environment (defaults in brackets):
#   FAMILY  [llama3]   llama3 | qwen3 | any other name with TOK set
#   TOK     [per family: /fast/users/zhuangxinlin/tokenizers/{llama-3,qwen3}]   the *base* model's tokenizer
#   SRC     [/fast/users/zhuangxinlin/data/ClimbMix]          the download: cluster_id=<k>/*.parquet (~963 GB)
#   TEXT    [/fast/users/zhuangxinlin/data/climbmix_pool]     pool text; whole files are hard links into SRC
#   OUT     [/fast/users/zhuangxinlin/megatron_data/$FAMILY/climbmix_pool]   clusters/cluster_XX, val/, report.json
#   V1_VAL  [/fast/users/zhuangxinlin/megatron_data/$FAMILY/climbmix_v1_m1/val_all/val]  report compares val/all with it
#   REVISION [15905979e830dc1a9dc91ce2587a9c2b8fa62424]  gvlassis/ClimbMix commit (2025-05-11), pinned
#   HF_ENDPOINT [https://hf-mirror.com]   HFD [/fast/users/zhuangxinlin/hfd.sh]   DL_THREADS [4]  DL_JOBS [8]
#   TOKENIZERS ["llama3=<llama-3 dir> qwen3=<qwen3 dir>"]  token estimates printed by plan (empty to skip)
#   SOURCES  []  tokenize only these cluster ids (comma-separated), e.g. SOURCES=14,15 for a first small run
#   MIN_FREE_GB [100]  tokenize stops before a cluster that would leave less free space on OUT's filesystem
#   WORKERS [$SLURM_CPUS_PER_TASK or all cores]
#
# Disk (/fast is shared, check `df -h /fast` first): SRC ~963 GB; TEXT ~1 GB more (hard links + the cut files);
# OUT ~1.4 TB per family at 4 bytes/token, plus the cluster being merged (the largest, c12, ~0.3 TB, goes first).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
FAMILY=${FAMILY:-llama3}
TOK_DIR=/fast/users/zhuangxinlin/tokenizers
case $FAMILY in
    llama3) DEFAULT_TOK=$TOK_DIR/llama-3 ;;
    qwen3)  DEFAULT_TOK=$TOK_DIR/qwen3 ;;
    *)      DEFAULT_TOK= ;;
esac
TOK=${TOK:-$DEFAULT_TOK}
SPEC=${SPEC:-$ROOT/data_mixing/configs/mixes/climbmix_pool.json}
SRC=${SRC:-/fast/users/zhuangxinlin/data/ClimbMix}
TEXT=${TEXT:-/fast/users/zhuangxinlin/data/climbmix_pool}
OUT=${OUT:-/fast/users/zhuangxinlin/megatron_data/$FAMILY/climbmix_pool}
V1_VAL=${V1_VAL:-/fast/users/zhuangxinlin/megatron_data/$FAMILY/climbmix_v1_m1/val_all/val}
REPO_ID=${REPO_ID:-gvlassis/ClimbMix}
REVISION=${REVISION:-15905979e830dc1a9dc91ce2587a9c2b8fa62424}
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
HFD=${HFD:-/fast/users/zhuangxinlin/hfd.sh}
DL_THREADS=${DL_THREADS:-4}
DL_JOBS=${DL_JOBS:-8}
TOKENIZERS=${TOKENIZERS-"llama3=$TOK_DIR/llama-3 qwen3=$TOK_DIR/qwen3"}
MIN_FREE_GB=${MIN_FREE_GB:-100}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
PYTHON_BIN=${PYTHON_BIN:-python}
MIX="$PYTHON_BIN data_mixing/mix_text.py"

run() {
    echo "+ $*"
    "$@"
}

need_tok() { : "${TOK:?set TOK to the tokenizer of FAMILY=$FAMILY}"; }

step_download() {
    mkdir -p "$SRC"
    # hfd.sh resumes from its file list (SRC/.hfd) and aria2c from its *.aria2 control files: re-run after a failure
    run env HF_ENDPOINT="$HF_ENDPOINT" bash "$HFD" "$REPO_ID" --dataset --revision "$REVISION" --local-dir "$SRC" \
        -x "$DL_THREADS" -j "$DL_JOBS"
    step_check
}
step_check() {
    run "$PYTHON_BIN" data_mixing/check_download.py --local-dir "$SRC" --repo "$REPO_ID" --revision "$REVISION" \
        --endpoint "$HF_ENDPOINT" --workers "$WORKERS"
}
step_test() {
    need_tok
    run "$PYTHON_BIN" data_mixing/tests/test_mixlib.py
    run "$PYTHON_BIN" data_mixing/tests/test_polaris_tools.py
    run "$PYTHON_BIN" data_mixing/tests/test_v1_val_groups.py
    run env DM_TOKENIZER="$TOK" "$PYTHON_BIN" data_mixing/tests/test_parquet_e2e.py
    echo "all data_mixing tests passed"
}
step_estimate() { run $MIX estimate --spec "$SPEC"; }
step_plan() {
    [ -f "$SRC/.hfd/check_ok.json" ] || { echo "no $SRC/.hfd/check_ok.json: run the check step first" >&2; exit 1; }
    local tok_args=()
    for t in $TOKENIZERS; do tok_args+=(--tokenizer "$t"); done
    run $MIX plan --spec "$SPEC" --src "$SRC" --out "$TEXT" --workers "$WORKERS" ${tok_args[@]+"${tok_args[@]}"}
}
step_build()    { run $MIX build --out "$TEXT" --workers "$WORKERS" --link; }
step_verify()   { run $MIX verify --out "$TEXT" --workers "$WORKERS"; }
pool_tokenize() {
    need_tok
    local only=()
    if [ -n "${SOURCES:-}" ]; then only=(--sources "$SOURCES"); fi
    run "$PYTHON_BIN" data_mixing/pool_tokenize.py --text-root "$TEXT" --out "$OUT" --tokenizer "$TOK" \
        --workers "$WORKERS" --min-free-gb "$MIN_FREE_GB" ${only[@]+"${only[@]}"} "$@"
}
step_dry_run()  { pool_tokenize --dry-run; }
step_tokenize() { pool_tokenize; }
step_report() {
    local cmp=()
    if [ -f "$V1_VAL.bin" ]; then cmp=(--compare-val-all "$V1_VAL"); else echo "no $V1_VAL.bin: val/all not compared"; fi
    run "$PYTHON_BIN" data_mixing/report_tokenized.py --text-root "$TEXT" --tok-root "$OUT" --family "$FAMILY" \
        ${cmp[@]+"${cmp[@]}"}
}

case "${1:-}" in
    download|check|test|estimate|plan|build|verify|dry_run|tokenize|report) "step_$1" ;;
    text) step_plan; step_build; step_verify ;;
    tok)  step_tokenize; step_report ;;
    *) echo "usage: [FAMILY=llama3] bash data_mixing/pool_polaris.sh <download|check|test|estimate|plan|build|verify|text|dry_run|tokenize|report|tok>" >&2
       exit 1 ;;
esac
