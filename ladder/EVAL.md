# Pretraining eval: HF export + lm-eval on vLLM

Pretraining checkpoints are exported to plain Hugging Face models (`ladder/export/export_hf.sh`, the exporter SFT
uses too) and evaluated with lm-evaluation-harness on its vLLM backend. These are two jobs in two environments: the
export runs in the Megatron environment, the eval in the vLLM one.

| step | script | env | GPUs | output |
|---|---|---|---|---|
| datasets (once) | `ladder/eval/download_datasets.sh`, then `check_datasets.sh` | any python3 / vLLM | 0 | `$EVAL_DATA_DIR/<org>/<name>` |
| lm-eval install (once) | `pip install -e` (below) | vLLM | 0 | lm_eval in the vLLM venv |
| export | `ladder/eval/export.sh` | Megatron | 1 | `<run>/hf/<tag>_iter<N>` |
| eval | `ladder/eval/lm_eval.sh` | vLLM | 1 per model in parallel (`run_eval.sh`: 2) | `logs/pretrain_evals/<run>/<tag>_iter<N>/results.json`, `summary.jsonl` |
| both, per run | `ladder/eval/run_eval.sh` | (submits) | | export job, then eval job with afterok |

## 1. Once per cluster

Datasets: the polaris nodes cannot reach the Hub. This script was moved from compass-merge. It fetches the task
repos through hf-mirror with `hfd.sh` (taken from next to the repo, or set `HFD`) into
`/fast/users/zhuangxinlin/data/lm_eval_hf`. lm-eval then runs from that directory with the Hub offline, because
`load_dataset("<org>/<name>")` looks for a directory at that relative path before it asks the Hub.

```bash
TASK_SET=main bash ladder/eval/download_datasets.sh    # what the default task set reads; no TASK_SET = every set
```

Then check the result against the installed lm-eval, which decides which repo each task reads (lm-eval versions
differ: social_iqa reads `allenai/social_i_qa` in one, `lighteval/siqa` in another). `check_datasets.sh` builds every
task offline from that directory, as lm-eval does when it evaluates. It prints OK / MISS / FAIL per task and PART
for downloads hfd.sh did not finish, then the `EVAL_DATASETS="..." bash ladder/eval/download_datasets.sh` call for
what is missing. No GPU is needed. Rerun it after every lm-eval update:

```bash
VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash ladder/eval/check_datasets.sh   # TASK_SET=core ... likewise
```

lm-eval goes into the vLLM venv built by `ladder/env/setup_vllm_env.sh`, never into the Megatron venv. Install it
from the clone next to Megatron-LM as an editable package. Use the venv's own interpreter, so that pip cannot be
another environment's. Constrain the install to the venv's lock, so that transformers / tokenizers keep the versions
of the Megatron environment and torch / vLLM do not move:

```bash
cd ../lm-evaluation-harness
/fast/users/zhuangxinlin/envs/vllm/bin/python -m pip install -e . -c /fast/users/zhuangxinlin/envs/vllm/requirements.lock
cd ../Megatron-LM
bash ladder/sft/eval/run_isolated.sh /fast/users/zhuangxinlin/envs/vllm/bin/python ladder/env/check_vllm_env.py --lm-eval
```

- A venv built before `--seed` was added to the setup script has no pip of its own (`No module named pip`). Use
  `uv pip install --python <venv>/bin/python -e . -c <venv>/requirements.lock` instead.
- `minerva_math` (TASK_SET=all) also needs the `[math]` extra.

## 2. Export (Megatron env, 1 GPU)

```bash
CONFIG=llama3_r1 OPT=muon LR=2.8e-3 HEAD=hfn MARGIN_D=0.02 \
  sbatch -J pre-export -A polaris -p polaris -N 1 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=16 \
  --mem=128G -t 02:00:00 -o logs/%x-%j.out --wrap 'srun --ntasks=1 ht-run bash ladder/eval/export.sh'
```

- **Which run:** `export.sh` names the run as `ladder/train.sh` does: `<CONFIG>_<OPT>_lr<LR><head tag>`. `OPT`
  defaults to muon, and `RUN` overrides the name. The head variables must be the run's own; `load_checkpoint`
  refuses another head.
- **What gets exported:** a SphereFace-R head is folded into a plain `lm_head`, so a margin run exports to the same
  Llama / Qwen3 architecture as its baseline. The token margin itself only shapes the training loss. Every export
  checks Megatron's logits against the exported model's.
- **Which checkpoints:** `ITERS=final` (the default) exports, for each checkpoint directory (`TAGS`, default every
  one), the checkpoint where the LR has decayed to 0. For `tpp<T>` that is the `--exit-interval` of the branch; for
  `main` it is `--train-iters` (TPP_MAX). Both are read from the last `cmd_<tag>_*.sh` the run wrote. Some tags are
  skipped with a note: a stable run stopped at `STOP_TPP` (it is mid-schedule), and a branch that is still running.
- **LR trajectories:** `ITERS=all` exports every kept checkpoint. These are mid-schedule, not decayed.
- **Tokenizer:** the training run's own, read from its command.

## 3. Eval (vLLM env, one GPU per model)

With several GPUs, `lm_eval.sh` evaluates the models in parallel, one per GPU (`GPUS`, default the job's
`CUDA_VISIBLE_DEVICES`). Each model's run is unchanged, so the results are the same as on one GPU. Each model's
output then goes only to its log, and the summaries are written in model order after all have finished.
`run_eval.sh` gives the eval job `EVAL_GPUS` (default 2) GPUs, so a run's TPP20 and TPP50 exports evaluate at once:
two Llama3-R2 exports, 12 small tasks, took 183 s on 2 GPUs against about 350 s on one (2026-12-17).

```bash
MODEL="$OUT_ROOT/runs/llama3_r1_muon_lr2.8e-3_hfn_d0.02/hf/*_iter*" VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python \
  sbatch -J lm-eval -A polaris -p polaris -N 1 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=16 \
  --mem=128G -t 06:00:00 -o logs/%x-%j.out --wrap 'srun --ntasks=1 ht-run bash ladder/eval/lm_eval.sh'
```

**Tasks.** `TASK_SET=main` is the default (since 2026-12-18). It holds the 18 tasks of `small`, `extra6` and `probe`
that moved from TPP20 to TPP50 on the DA-mHC R2 runs (`task_signal.py`, below), all 0-shot:

| group | tasks |
|---|---|
| language modelling | lambada_standard, lambada_openai |
| commonsense | hellaswag, piqa, ladder_csqa_cloze, xstorycloze_en |
| knowledge / science | triviaqa, ladder_mmlu_cloze, mmlu_continuation, arc_easy, arc_challenge, sciq |
| reading | record, squad_completion |
| math / code (gold bits per byte) | ladder_gsm8k_bpb, ladder_math500_bpb, ladder_mbpp_bpb, ladder_humaneval_bpb |

Of these, ladder_gsm8k_bpb, lambada (perplexity), record and hellaswag also showed the HC vs Pre-Norm loss gap
(0.014-0.021) at 2 SE or more. None separates the HC variants (loss range 0.005). `main` writes to `<name>_main/`
and has no `avg_score`, since it mixes accuracies with bits per byte; compare per task.

`TASK_SET=small`, the former default, holds 12 log-likelihood tasks, 0-shot, and keeps the suffix-free directories:

- hellaswag, arc_easy, arc_challenge, piqa, winogrande, openbookqa
- sciq, boolq, lambada_openai, copa, social_iqa, commonsense_qa

`TASK_SET=extra6` adds a separate evaluation for checkpoints with or without existing `small` results.
It runs MMLU-Continuation, MMLU, RACE-High, ReCoRD, MultiRC and TruthfulQA MC2.
The two MMLU formats score the same questions. Compare their accuracies separately.
ReCoRD reports exact match and F1. The other five tasks report accuracy.
The preset writes to `<name>_extra6/` and leaves `avg_score` null so the original 12-task mean stays comparable.
Both `download_datasets.sh` and `check_datasets.sh` accept `TASK_SET=extra6`.

`TASK_SET=probe` holds candidate tasks for 0.4-1B models, screened before any of them joins a default set
(`ladder/eval/task_signal.py`, below). It writes to `<name>_probe/` and, like `extra6`, has no `avg_score`. It runs:

- the ladder's own tasks in `ladder/eval/tasks/` (`lm_eval.sh` always passes `--include_path` for them), 0-shot:
  - `ladder_csqa_cloze` and `ladder_mmlu_cloze`: CommonsenseQA and MMLU (all subjects in one task) scored on the
    answer text. lm-eval's `commonsense_qa` and `mmlu` score the letters, which these models do not use (chance at
    R2). Metrics are acc, acc_norm, `choice_nll` (the gold choice's per-byte share, as `data_mixing/bench_bpb.py`) and
    gold bits per byte.
  - `ladder_{gsm8k,math500,humaneval,mbpp}_bpb`: bits per byte of the reference solution given the problem. The
    generated answers of these benchmarks are at 0 at this scale. `bits_per_byte` is pooled over documents, and
    `bpb_mean`, the per-document mean, carries the standard error.
- `xstorycloze_en`, `lambada_standard`, `squad_completion` and `triviaqa`.

`TASK_SET=probe bash ladder/eval/download_datasets.sh` fetches its repos (MATH-500, cimec/lambada and
hazyresearch/based-squad are new), and `TASK_SET=probe ... check_datasets.sh` builds every task, the ladder ones
included.

**Which tasks carry signal.** `ladder/eval/task_signal.py` reads `summary.jsonl` files and compares, per task metric,
the runs matched by `--runs` between two tags (`--early tpp20 --late tpp50`). It reports z above chance, the
training gain in standard errors, the spread between runs, rank agreement and the smallest difference two models
must have to clear 2 SE. With `--seed-runs`, seed replicates such as `mix_r2_*_s<seed>` add seed SD and F (arm
variance over seed variance). Each metric gets a verdict: keep, noisy, flat (no gain from TPP20 to TPP50) or random.
Standard library only:

```bash
python3 ladder/eval/task_signal.py --summary logs/pretrain_evals/summary.jsonl \
    --runs 'llama3_r2_muon_lr2e-3(_mhc3|_mhc4|_da_.*)?' --md logs/pretrain_evals/task_signal_r2.md
```

On the DA-mHC R2 small + extra6 results (2026-12-18), eight metrics are kept: hellaswag, arc_easy, arc_challenge,
piqa, lambada_openai, record (em and f1) and mmlu_continuation. boolq, commonsense_qa and mmlu are at chance;
the others do not move between TPP20 and TPP50.

`core`, `extended` and `all` are compass-merge's presets. Each one adds to the previous: mmlu, race, wikitext, ... in
`core`; generation tasks in `extended` and `all`. `TASKS=a,b` overrides the preset, `NUM_FEWSHOT` sets the shots for
every task, and `LIMIT` caps each task, for smoke tests.

**Token convention** (`TOKENS=auto`). Ladder data is tokenized EOS-only: `text + EOS`, no BOS. For a ladder export
(any directory with `export_meta.json`), lm-eval therefore runs with `add_bos_token=False,prefix_token_id=<EOS id>`:

- The Llama-3 tokenizer would otherwise prepend `<|begin_of_text|>`. These models never saw that token; its embedding
  row was only ever touched by weight decay.
- The vLLM backend's prefix token, used as the context of empty-context requests and as the first token of
  `loglikelihood_rolling` (wikitext), would otherwise be the BOS. With this setting it is the EOS, which precedes
  every document in training.

The EOS id comes from the export's `config.json`. The Qwen3 base tokenizer has no BOS and gets the same EOS prefix.
Other models (official checkpoints, as references) keep lm-eval's defaults. `TOKENS=eos` or `TOKENS=default`
forces one convention, and the results then go to their own directory.

**Outputs.** Results go to `logs/pretrain_evals` in the Megatron-LM checkout (`EVAL_ROOT` overrides it), not next to
the checkpoints. For a model at `<run dir>/hf/<name>`:

- `logs/pretrain_evals/<run>/<name>/results.json`, which is lm-eval's `results_<date>.json`, plus the log.
- One line in `logs/pretrain_evals/<run>/summary.jsonl` (this run) and in `logs/pretrain_evals/summary.jsonl` (every
  run, for comparisons across runs) with:
  - run, tag and iteration, LM head and margin;
  - `score/<task>` (acc_norm, else acc);
  - `avg_score` over accuracy metrics, null for `main`, `extra6` and `probe`;
  - every `<task>/<metric>`.

A TASK_SET other than `small` (`main` included) or a TASKS / NUM_FEWSHOT / LIMIT / TOKENS setting adds a suffix to
the output directory, so a subset never overwrites the full results. A model whose `results.json` exists is skipped (`FORCE=1` reruns it).

**Safeguards.**

- Before each model, the script checks that lm_eval and vllm import from the vLLM venv.
- It also checks that transformers / tokenizers equal the versions in `export_meta.json`. `ALLOW_HF_MISMATCH=1`
  only warns.
- Exports that failed their logits check are refused.

## mHC / DA-mHC models

Hugging Face has no hyper-connection architecture, so `export.sh` with `RESID=mhc<n>|da_*` (`ladder/configs/hc.sh`)
exports a LadderMHCForCausalLM. Its model code (`ladder/export/hf_mhc/`) is copied next to the weights and named in
`config.json`'s `auto_map`:

- **Model code.** It reuses transformers' Llama / Qwen3 attention, MLP and norms and adds the hyper connections as
  Megatron computes them (read, Sinkhorn, write, the DA-mHC width changes, the stream mean at the exit). The
  hyper-connection parameters stay FP32.
- **transformers** loads the export with `trust_remote_code=True`.
- **vLLM** has no such architecture either, so it runs the same code on its Transformers backend
  (`model_impl="transformers"`) with its own attention and KV cache. `lm_eval.sh` adds both model arguments for
  any export whose `config.json` has an `auto_map` (`lm_eval_util.py model-args`).
- **Checks.**
  - The usual Megatron vs HF logits check of every export.
  - `tests/unit_tests/models/test_hf_export_mhc.py`: FP32 equality with Megatron for n = 4, n = 3 and DA-mHC
    widths, with Llama and Qwen3 attention.

Llama3-R2 mHC-4 at iteration 4400 passed the export check: mean KL 9e-4 over 4 × 512 random tokens. Its per-token
prompt log-probabilities agree between vLLM and transformers (2026-12-17).

## 4. Chains

`ladder/eval/run_eval.sh` submits, per run, the export job and then the eval job (afterok). The default chains are
the token-margin runs and their baselines: R2 and R1 × plain / hfn / sfn. `RUNGS=dahc` (Llama3) and `RUNGS=dahc-qwen3`
are the DA-mHC arms with their Pre-Norm baselines (ladder/DAHC/README.md; `ladder/DAHC/submit_qwen3.sh` trains the Qwen3
arms and submits their evals behind the training). `RUNGS`, `CHAINS`, `IDLE` and `AFTER=<job>`
work as in `ladder/sft/run_sft.sh`, and `DRY_RUN=1` prints the sbatch commands. `STEPS=eval TASK_SET=core` re-runs
only the eval, with a larger set.

## Tests

`python -m pytest ladder/tests/test_eval_scripts.py -p no:cacheprovider -o addopts=""` runs on the CPU and needs no
dependencies. It covers:

- export.sh: run naming, tag / checkpoint selection, head passthrough, skip logic;
- lm_eval.sh: commands, token convention, output layout, refused exports;
- lm_eval_util.py collect;
- run_eval.sh: job graph.

The first GPU check is one export with `TASKS=arc_easy,hellaswag LIMIT=200`.

## Polaris archive

The December 13 CDE archive is at `s3://bucket1/users/zhuangxinlin/archive/20261213-CDE/`.
The training, export and evaluation scripts stage archived inputs under
`/fast/users/zhuangxinlin/archive_cache/20261213-CDE/` and leave the old paths absent. Only the named R1 and seeded Qwen3 runs in
`ladder/polaris_archive.py` and the listed data directories are eligible. Existing
directories are left alone. Dry runs skip the download.

To stage a run before reserving GPUs, run this from the checkout on Polaris.

```bash
python3 -m ladder.polaris_archive --prepare /fast/users/zhuangxinlin/archive_cache/20261213-CDE/ckpts/runs/llama3_r1_muon_lr2.8e-3
```

Allow 5.7–20.1 GiB per run on `/fast`. The helper uses `polaris-data`, checks
the index and file digests, then renames the temporary directory into place.
Resumed runs write new checkpoints and exports in the same cache. Keep these files until the new outputs are saved elsewhere. M1 uses
[the public Parquet and Llama3 datasets](../data_mixing/README.md) independently of this archive.
