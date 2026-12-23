#!/bin/bash
# Offline GSM8K / MATH / AMC-2023 / Countdown pass@k of Hugging Face model directories with vLLM
# (ladder/sft/eval/eval_vllm.py; settings in ladder/sft/eval/math_passk.yaml: the pipeline's tasks, prompts and
# graders, 64 samples + greedy per problem, all problems). Any HF causal LM works: the exports of
# ladder/sft/export.sh, or a reference model. One GPU, an environment with vLLM:
#   MODEL="$OUT_ROOT/sft/<sft run>/hf/iter_*" VLLM_PYTHON=<vllm env>/bin/python \
#     sbatch -J sft-eval -A polaris -p polaris -N 1 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=16 \
#     --mem=128G -t 24:00:00 -o logs/%x-%j.out --wrap 'srun --ntasks=1 ht-run bash ladder/sft/eval.sh'
#
# Required:
#   MODEL        one or more HF directories, space-separated; globs are expanded when the job runs, so a
#                pattern such as ".../hf/iter_*" picks up every export present by then (in iteration order)
# Optional:
#   EVAL_ROOT    where results go (default <Megatron-LM>/logs/sft_evals): <EVAL_ROOT>/<run>/<name> for a model at
#                <run dir>/hf/<name> (the layout export.sh writes: <run> is the SFT run, or the pretraining run for the
#                pre-SFT reference), else <EVAL_ROOT>/<parent dir name>/<name>; plus a suffix when TASKS /
#                NUM_SAMPLES / MAX_PROBLEMS / TEMPERATURE are set, so they never overwrite the standard results
#   EVAL_DIR     output directory, for a single MODEL (overrides the layout above)
#   SFT_EVAL_RESUME=1   save and reuse finished chunks across preemptions. For already queued jobs,
#                touch "$EVAL_ROOT/.resume" before launch. An explicit 0 disables the marker.
#   DATA_ROOT    eval data root (default /fast/users/zhuangxinlin/data)
#   VLLM_PYTHON  python of the vLLM environment (default: python); ladder/env/setup_vllm_env.sh builds one. It runs
#                through ladder/sft/eval/run_isolated.sh, without the submitting shell's PYTHONPATH / package libraries
#   TASKS, NUM_SAMPLES, MAX_PROBLEMS, TEMPERATURE   override math_passk.yaml (TEMPERATURE=1 -> <name>_T1)
#   ALLOW_HF_MISMATCH=1   warn instead of failing when the vLLM environment's transformers / tokenizers differ from
#                the versions in the model's export_meta.json (the Megatron environment's)
#   FORCE=1      re-evaluate a model whose summary.json exists; DRY_RUN=1 print the commands only
# Output: <eval dir>/{summary.json,<task>.jsonl}; one line per model in <eval dir>/../summary.jsonl (per run) and in
# <EVAL_ROOT>/summary.jsonl (every run), with run / name / iteration / output and the metrics.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
: "${MODEL:?set MODEL to one or more Hugging Face model directories (ladder/sft/export.sh writes them)}"
DATA_ROOT=${DATA_ROOT:-/fast/users/zhuangxinlin/data}
VLLM_PYTHON=${VLLM_PYTHON:-python}
EVAL_ROOT=${EVAL_ROOT:-$REPO/logs/sft_evals}
case "$EVAL_ROOT" in /*) ;; *) EVAL_ROOT=$REPO/$EVAL_ROOT ;; esac

EVAL_ARGS=()
SUFFIX=""
if [ -n "${TASKS:-}" ]; then
    read -r -a T <<< "$TASKS"
    EVAL_ARGS+=(--tasks "${T[@]}"); SUFFIX+="_${TASKS// /_}"
fi
if [ -n "${NUM_SAMPLES:-}" ]; then EVAL_ARGS+=(--num-samples "$NUM_SAMPLES"); SUFFIX+="_n${NUM_SAMPLES}"; fi
if [ -n "${MAX_PROBLEMS:-}" ]; then EVAL_ARGS+=(--max-problems "$MAX_PROBLEMS"); SUFFIX+="_p${MAX_PROBLEMS}"; fi
if [ -n "${TEMPERATURE:-}" ]; then EVAL_ARGS+=(--temperature "$TEMPERATURE"); SUFFIX+="_T${TEMPERATURE}"; fi
if [ "${ALLOW_HF_MISMATCH:-0}" = 1 ]; then EVAL_ARGS+=(--allow-hf-version-mismatch); fi
case "${SFT_EVAL_RESUME:-auto}" in
    auto) if [ -f "$EVAL_ROOT/.resume" ]; then EVAL_ARGS+=(--resume); fi ;;
    1) EVAL_ARGS+=(--resume) ;;
    0) ;;
    *) echo "SFT_EVAL_RESUME must be auto, 0 or 1" >&2; exit 2 ;;
esac

# Expand globs now (inside the job), drop the trailing slash, order iterations numerically.
MODELS=()
read -r -a model_paths <<< "$MODEL"
MODEL=$(DRY_RUN="${DRY_RUN:-0}" python3 -m ladder.polaris_archive --prepare "${model_paths[@]}")
for m in $MODEL; do
    if [ ! -d "$m" ]; then
        echo "MODEL entry $m is not a directory (not exported yet? see ladder/sft/export.sh)" >&2
        [ "${DRY_RUN:-0}" = 1 ] || exit 1
    fi
    MODELS+=("${m%/}")
done
SORTED=()
while IFS= read -r m; do
    if [ -n "$m" ]; then SORTED+=("$m"); fi
done < <(printf '%s\n' ${MODELS[@]+"${MODELS[@]}"} | sort -V)
MODELS=(${SORTED[@]+"${SORTED[@]}"})
if [ -n "${EVAL_DIR:-}" ] && [ "${#MODELS[@]}" -ne 1 ]; then
    echo "EVAL_DIR names one output directory; MODEL has ${#MODELS[@]} entries" >&2; exit 1
fi
if [ -n "${EVAL_DIR:-}" ]; then
    case "$EVAL_DIR" in /*) ;; *) EVAL_DIR=$REPO/$EVAL_DIR ;; esac
fi

run_of() {   # the run a model directory belongs to: <run> for <run dir>/hf/<name>, else its parent directory's name
    local parent
    parent=$(dirname "$1")
    if [ "$(basename "$parent")" = hf ]; then basename "$(dirname "$parent")"; else basename "$parent"; fi
}
eval_dir() {   # default output directory of a model directory: <EVAL_ROOT>/<run>/<name><suffix>
    echo "$EVAL_ROOT/$(run_of "$1")/$(basename "$1")${SUFFIX}"
}
echo "== results: ${EVAL_DIR:-$EVAL_ROOT/<run>/<name>$SUFFIX}"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for m in ${MODELS[@]+"${MODELS[@]}"}; do
    out=${EVAL_DIR:-$(eval_dir "$m")}
    if [ -f "$out/summary.json" ] && [ "${FORCE:-0}" != 1 ]; then
        echo "$m: $out/summary.json exists, skipped (FORCE=1 redoes it)"; continue
    fi
    cmd=("$VLLM_PYTHON" ladder/sft/eval/eval_vllm.py --model "$m" --data-root "$DATA_ROOT" --output-dir "$out"
         ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"})
    echo "+ ${cmd[*]}"
    if [ "${DRY_RUN:-0}" = 1 ]; then continue; fi
    bash ladder/sft/eval/run_isolated.sh "${cmd[@]}"   # without the Megatron shell's PYTHONPATH / torch libraries
    python3 - "$out/summary.json" "$(run_of "$m")" "$(dirname "$out")/summary.jsonl" "$EVAL_ROOT/summary.jsonl" <<'EOF'
import json, os, sys
summary, run, dests = sys.argv[1], sys.argv[2], dict.fromkeys(os.path.realpath(d) for d in sys.argv[3:])
s = json.load(open(summary))
model = s["model"]
meta = os.path.join(model, "export_meta.json")
iteration = json.load(open(meta)).get("iteration") if os.path.exists(meta) else None
row = {"run": run, "model": model, "name": os.path.basename(model), "iteration": iteration,
       "output": os.path.dirname(summary),
       **s["metrics"], **{k: s[k] for k in ("num_samples", "greedy", "max_problems", "temperature", "tasks")}}
for dest in dests:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "a") as f:
        f.write(json.dumps(row) + "\n")
EOF
done
