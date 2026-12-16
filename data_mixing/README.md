# data_mixing: mixed pretraining text, then Megatron data

[Polaris 数据配比实验报告（2026-12-14）](report/2026-12-14/README.md) · [图表版](report/2026-12-14/report.html) · [12 月 13 日版](report/2026-12-13/README.md)

Builds a pretraining mixture as **text** (parquet) on the data cluster, copies it to the training cluster,
and tokenizes it there with the unchanged `ladder/data` scripts, once per tokenizer family. The text step is
tokenizer-free, so llama3, qwen3 and later DeepSeek all train on exactly the same documents.

Independent of pretrain_LLM_pipeline: the v1 build (ClimbMix v1 m1, 50B) is used only through the values
frozen in `configs/climbmix_v1_m1_reference.json`.

Two kinds of output:
- **A pool** (`climbmix_pool`, below): the whole ClimbMix, one Megatron prefix per cluster, every training
  document once. A mixture is then just a set of BlendedDataset weights over the 20 prefixes: m1 for R3/R4,
  and any mixture a data-mixing method proposes, with no re-tokenization. Built entirely on Polaris.
- **A fixed mix** (`climbmix_m1_200b`): one mixture materialized as text, repeats included, merged into one
  prefix. Built on orion, tokenized on Polaris. The pool replaces it for R3/R4 (same documents and validation
  sets, the m1 weights applied at training time).

## The pool: the whole ClimbMix per cluster (`climbmix_pool`, Polaris)

- **Content:** every cluster's stream minus the v1 head validation documents (`val/all` = v1 `val_all`) and
  minus its last 5M tokens (`val/<group>`, the same sets as m1_200b). About 347.4B Llama-3 tokens, each document
  once, in stream order: a cluster starts with its v1 50B training documents.
- **Source:** `gvlassis/ClimbMix` at commit `15905979e830` (2025-05-11), 3313 parquet files, 962.8 GB.
- **`STORAGE=disk` or `STORAGE=s3`** says where the download and the tokenized data live. The steps are the same:

| | `disk` | `s3` (Polaris object store, your own prefix) |
|---|---|---|
| download | `hfd.sh`, then size + hash of every file | streamed from hf-mirror into the bucket, hashed on the way and again after |
| `/fast` needed | ~963 GB + ~1.4 TB per family | ~0.5 GB (plan and validation text) + what a run fetches |
| clusters | one prefix each | shards of at most 80 GB |
| training | reads `OUT` directly | `fetch` copies a part to `/fast` first |

```bash
cd Megatron-LM && source /fast/users/zhuangxinlin/envs/megatron/bin/activate
export STORAGE=s3
STEP=download sbatch --cpus-per-task=32 --mem=64G --job-name=pool-download data_mixing/pool_polaris.sbatch
STEP=text sbatch --job-name=pool-text data_mixing/pool_polaris.sbatch                  # plan + build + verify
FAMILY=llama3 STEP=tok sbatch --job-name=pool-llama3 data_mixing/pool_polaris.sbatch   # ~4 h on 64 CPUs
FAMILY=llama3 TOKENS=1e9 bash data_mixing/pool_polaris.sh fetch     # first 1B tokens of every cluster, ~80 GB
```

- **No second copy of the text.** `plan.json` holds row ranges of the source files; `pool_tokenize.py` reads them
  there and writes each final prefix directly, in stream order. `build` writes only the validation sets.
- **Output (`OUT`):** `clusters/cluster_XX-NN`, `val/all/val`, `val/<group>/val`, `manifest_pool.json` (for
  `check_tokenizer.py`) and `domains.json` (per cluster: group, m1 weight, tokens, shards).
- **Checks:** `plan` compares every cluster's rows and bytes with the reference; every prefix must hold exactly the
  planned documents and bytes; `val/all` must be byte-identical to the tokenized v1 `val_all`, before any cluster starts.
- **Training:** a local `OUT` (or a fetched copy) has `train_data_m1.txt`, the m1 mixture as `TRAIN_DATA`, and
  `valid_sets.tsv` for `VALID_SETS` (with `VAL_GROUPS=1`). Any other mixture is another set of weights over the same prefixes.
- **Other mixtures:** `pool_weights.py` turns weights for the 8 groups into `TRAIN_DATA` (within a group, clusters keep
  their m1 proportions) and checks how often a run of `--train-tokens` reads each cluster:
  `export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool DIR --train-tokens 2e9 --groups '{"education": 0.4, "computing": 0.6}')"`.
- **Objective of a mixture:** `python data_mixing/objective.py --pool DIR logs/*.out` reads the training logs and prints,
  per run, the mean loss over the 8 groups (primary), the cluster-weighted mean (robustness check), bits per byte, and
  `bench` and `choice` when the run has a benchmark score (below).
- **Benchmark targets (`bench`, `choice`):** the 11 multiple-choice tasks of lm-eval's `small` set (lambada_openai has
  no training split and is skipped), 0-shot, on up to 1000 documents per task from their training splits, so the
  documents that choose a mixture are not the ones `ladder/eval/lm_eval.sh` reports. Every choice of every document is
  scored. `bench` = bits per byte of the right answers, mean over the tasks except the label tasks; `choice` = minus
  the log of the right answer's share of the choices, a choice weighing exp(its log-likelihood per byte), mean over
  all 11 tasks (per byte: with whole log-likelihoods the shortest choice takes the share, ~37 nats on hellaswag). The label tasks are boolq
  (" yes" / " no") and commonsense_qa (" A" .. " E"): their answer is one token, the same few in every document, so its
  bpb is mostly the model's prior for the label; across the first 12 regmix2 runs its spread was 10-60x that of the
  other tasks (sd 0.44 and 0.22 against 0.007-0.04) and decided most of the 11-task mean. `choice` is not affected by
  that prior. `bench.json` also has every task's accuracy (`acc`, `acc_byte`) and the old 11-task mean (`bench_all`).
  Every task counts the same in both targets. `bench_items.sh` builds the items once (vLLM env, lm-eval, offline;
  ~30 s, 10,400 items):
  `VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash data_mixing/bench_items.sh`
  -> `/fast/users/zhuangxinlin/data/bench_items/small_train_n1000.jsonl`. `bench_bpb.py` scores a Hugging Face model on
  them exactly as lm-eval encodes a loglikelihood request under the ladder convention (no BOS, EOS as the prefix token),
  which `tests/test_bench.py` checks against lm-eval itself.
- **Sweeps:** `bash data_mixing/mix_sweep.sh LIST.jsonl` trains one small model (`ladder/configs/llama3_mix.sh`, 1.05B
  tokens, 1 GPU) per line of a run list (mixture, LR, seed). By default every run is its own 1-GPU job on the idle QoS,
  which starts as soon as one GPU is free (`JOBS=8` deals the runs to 8 jobs instead); preempted runs resume. At its last iteration a run is exported to
  `runs/<run>/hf/main_iter4000` (kept, ~0.25 GB, so it can be scored on a later target) and scored on `BENCH_ITEMS`
  (`runs/<run>/bench.json`); then its Megatron checkpoints are deleted. `bench_rescore.sh` scores the kept weights of
  finished runs again when `bench.json` is missing, from an older `bench_bpb.py` (`bench.json` version 1: the 11-task
  mean, no `choice`) or from other items (`DRY_RUN=1` lists them; ~1 min a run, `JOBS` 1-GPU jobs); `objective.py`
  leaves out, with a warning, the scores of another version. `regmix.py` samples the mixtures (`--start K` continues a
  sweep with new ones) and fits the results: `fit --list A --list B --target group|cluster|bench|choice` also reports
  what the other targets predict for the chosen mixtures. Whether a choice holds at a larger scale:
  `CONFIG=llama3_mix_r1 GPUS=4 POOL=.../climbmix_pool_2e9 bash data_mixing/mix_sweep.sh LIST`, the llama3_r1 model in
  one run to TPP 20 (7000 iterations, 7.34B tokens, the schedule of the R1 TPP20 branch; ~3.7 h on 4 GPUs). Its pool
  needs `TOKENS=2e9` per cluster: with 6e8, m1 and the group-best mixture read some clusters up to twice. The third scale is `CONFIG=llama3_mix_r2 GPUS=8 POOL=.../climbmix_pool_3e9`, the llama3_r2 model to TPP 20 (11000 iterations, 11.5B tokens, the R2 TPP20 branch schedule, LR 2.1e-3; ~4 h on 8 GPUs) with `configs/sweeps/verify_r2.jsonl` (m1, group-best and bench-best, 3 seeds each). Its pool needs `TOKENS=3e9`: bench-best reads 2.37B tokens of cluster 6 and 2.30B of cluster 12 (0.8 passes at 3e9, 1.2 at 2e9). `configs/sweeps/m1_seeds_bench.jsonl` trains m1 with 3 more
  seeds, for the seed noise of the benchmark targets (the first m1 seed runs kept no weights); seeds 1235 and 1236 are
  also reruns of `m1_s1235` / `m1_s1236`, so they show the GPU nondeterminism of one seed.
- **Fetched pools are nested:** `TOKENS=1e9` holds the first documents of `TOKENS=2e9`. A cluster smaller than
  `TOKENS` is taken whole. BlendedDataset repeats a cluster when the mixture asks for more than it holds.
- **Resuming:** run the same step again. On disk, `tok` and `fetch` stop before leaving less than `MIN_FREE_GB` (100).

## The first mix: `climbmix_m1_200b`

- **Purpose:** 200B Llama-3.1 tokens for Llama3 R3 and R4 at TPP100. R3 needs 60000 x 384 x 4096 = 94.4B
  tokens and R4 needs 85000 x 512 x 4096 = 178.3B. Both use the same merged prefix, and Megatron samples
  from all of it.
- **Weights:** the v1 m1 cluster weights (α=0.5), copied, not recomputed, so R3/R4 see the same distribution
  as R1/R2.
- **Order within a cluster:** each cluster continues its v1 stream after the v1 validation documents.
  The v1 50B training documents are therefore the start of pass `e0`.
- **Repeats:** clusters whose quota exceeds their documents are read again (`e1`, `e2`, ...). At 200B that
  is 13 clusters, up to 3.35 passes (c15), about 23B repeated tokens (11.5%).
- **Validation:**
  - `val/all` is the v1 `val_all`: the same 16,228 documents in the same order, about 10M tokens. Curves stay
    comparable with R1/R2.
  - `val/<group>`: the last 5M tokens of every cluster, which the v1 50B build never read. They are taken
    out of training and grouped by the 8 labels in `configs/climbmix_groups_v1.json` (5–20M tokens per
    group, 100M in total).

`python data_mixing/mix_text.py estimate --spec data_mixing/configs/mixes/climbmix_m1_200b.json` prints the
per-cluster quotas and passes from the reference numbers. It does not read any data.

## Pipeline

```
orion (one big CPU node, plain bash)            Polaris (SLURM CPU job per family)
  run_orion.sh test       synthetic e2e test
  run_orion.sh plan   ->  plan.json               copy OUT (without .cache/)
  run_orion.sh build  ->  train/ val/       ==>   tokenize_polaris.sh verify    files.sha256 check
  run_orion.sh verify ->  files.sha256, _DONE     tokenize_polaris.sh tokenize  ladder/data/tokenize_dataset.py
                                                  tokenize_polaris.sh merge     ladder/data/merge_indexed.py (train/)
                                                  tokenize_polaris.sh inspect   ladder/data/inspect_indexed.py
                                                  tokenize_polaris.sh report    exact counts vs plan -> report.json
                                                  tokenize_polaris.sh cleanup   delete train pieces
```

### 1. orion: text

```bash
cd Megatron-LM
bash data_mixing/run_orion.sh test        # first time: the end-to-end test on synthetic parquet
bash data_mixing/run_orion.sh plan        # minutes: footers, indexing, cuts, hash checks
bash data_mixing/run_orion.sh build       # copying; re-run the same command after an interruption
bash data_mixing/run_orion.sh verify      # files.sha256, manifest.json, _DONE
```

Defaults: `SRC=/mnt/oss-zhuangxinlin/ClimbMix`, `OUT=/mnt/oss-zhuangxinlin/climbmix_mix/m1_200b`,
`WORKERS=64`. Raise `WORKERS` until the storage is the bottleneck. `plan` also estimates the token counts
with the tokenizers in `TOKENIZERS` (llama3 and qwen3 by default).

What `plan` checks before writing anything:
- **Source download:** every cluster's footer rows and text bytes equal the reference, i.e. the same download.
- **v1 validation:** the first `val_docs` documents of every cluster have the reference byte count and
  sha256, and the rebuilt `val_all` order matches the reference sha256.
- **v1 training documents:** pass `e0` of every cluster contains its v1 50B training documents.
- **Repeats:** no cluster needs more than `max_epochs` passes.

### 2. Copy to Polaris

Copy `OUT` without `.cache/` to `/fast/users/zhuangxinlin/data/climbmix_mix/m1_200b`, and only after `_DONE`
exists. `verify` writes `_DONE` last, and `build` or a failed `verify` deletes it.

### 3. Polaris: tokenize, one job per family

```bash
cd Megatron-LM                                    # Megatron environment activated; sbatch exports it
mkdir -p /fast/users/$USER/runs                   # SLURM logs: /fast/users/<user>/runs/<job name>-<jobid>.out
FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch                            # first time: tests (CPU only)
FAMILY=llama3 sbatch --job-name=tok-llama3 data_mixing/tokenize_polaris.sbatch  # verify..report, 128 CPUs
FAMILY=qwen3  sbatch --job-name=tok-qwen3  data_mixing/tokenize_polaris.sbatch  # in parallel
# later: FAMILY=deepseek TOK=/path/to/its/base/tokenizer sbatch --job-name=tok-deepseek ...
FAMILY=llama3 bash data_mixing/tokenize_polaris.sh cleanup   # after report.json says "ok": true
```

**What `report` checks:**
- **Per-file counts:** every planned file was tokenized with exactly the planned documents and UTF-8 bytes.
- **Merged prefix:** `train_merged` holds every training token.
- **val/all:** byte-identical to the v1 tokenized `val_all` of the same family.
- **Requirements:** the token totals meet the spec's requirements. These are Llama numbers; other families
  are checked against them as a rough bound.

**What `report` prints:** exact tokens and share per cluster, and the environment for training.

Disk: about 4 bytes per token for the pieces and the same again for `train_merged`, so ~0.8 TB each at 200B,
until cleanup.

### 4. Training

`ladder/train.sh` needs no change. Before launching, set the variables that `report` printed:

```bash
export DATA_ROOT=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_m1_200b
export VALID_DATA="$DATA_ROOT/val/all/val $DATA_ROOT/val/science_nature/val $DATA_ROOT/val/consumer/val \
  $DATA_ROOT/val/games_arts/val $DATA_ROOT/val/health/val $DATA_ROOT/val/education/val $DATA_ROOT/val/society/val \
  $DATA_ROOT/val/business/val $DATA_ROOT/val/computing/val"
export VALID_NAMES="all science_nature consumer games_arts health education society business computing"
```

- **Data order:** `TRAIN_DATA` defaults to `$DATA_ROOT/train_merged`. Never add `--split`: the merged file is
  ordered by cluster, and Megatron's per-epoch document shuffle is what mixes it.
- **Epoch check:** on the first run, check that the log says `total number of epochs: 1` for the training set.
- **Validation tags:** with several validation sets, the TensorBoard tags are `lm loss validation-<name>`.
  R1/R2 logged `lm loss validation`, so compare their curves with `-all`. `ladder/analysis/scaling.py` and
  `lr_fit.py` read both as the main validation loss.
- **Eval cost:** about 110M validation tokens per eval, roughly +3.5% (R4) or +4.7% (R3) at `EVAL_INTERVAL=500`.
- **v1 groups too:** the m1_200b stream starts after the v1 validation documents, so the v1 group sets below are
  held out for R3/R4 as well. A `VALID_SETS` file (`<name> <prefix>` per line, read by `ladder/train.sh` instead of
  `VALID_DATA`/`VALID_NAMES`) can list the v1 `all_<group>` sets, for comparison with R1/R2, next to these.

## The v1 data (50B): validation by topic group

R1/R2 validate on the v1 `val_all` (16,228 documents, ~10M tokens). `v1_val_groups.py` splits it into the 8 groups
of `configs/climbmix_groups_v1.json` without tokenizing anything: the v1 build also tokenized each cluster's
validation documents on their own (`val/cluster_XX/val`), and a group's set is the merge of its clusters' prefixes.
Before writing, it checks the cluster document counts against the reference and that `val_all` holds exactly the
documents of the 20 cluster prefixes (compared by the hashes of their tokens).

```bash
# per family, seconds (done for llama3 and qwen3 on 2026-11-29; running it again rewrites the same files)
FAMILY=llama3 STEP=v1groups sbatch --job-name=v1g-llama3 --cpus-per-task=8 --mem=32G --time=00:30:00 \
    data_mixing/tokenize_polaris.sbatch
# training: val_all plus the 8 groups
VAL_GROUPS=1 CONFIG=llama3_r1 OPT=muon LR=2.8e-3 sbatch --nodes=1 ladder/launch/slurm.sbatch
```

- **Output:** `<v1 root>/val_groups/<group>/val.{bin,idx,json}` and `valid_sets.tsv`, which lists `all` (= `val_all`)
  first, then `all_<group>`. With `VAL_GROUPS=1` the launchers pass it to `ladder/train.sh` as `VALID_SETS`.
- **Tags:** `lm loss validation-all`, `lm loss validation-all_business`, ... The `all_` prefix marks the sets as
  parts of `val_all`. The m1_200b `<group>` sets hold other documents (the tail of each cluster).
- **Sizes (llama3):** science_nature, games_arts and education ~2.0M tokens each; health, society and computing
  ~1.0M; consumer (cluster 12) and business (cluster 5) ~0.5M.
- **Comparing:** the group sets hold exactly the tokens of `val_all`. Their token-weighted mean is close to the
  `all` loss but not equal, because Megatron packs each set into its own 4096-token samples.
- **Noise in the small groups:** full validation gives each data-parallel rank one sample per step. When a set's
  sample count is not a multiple of the DP size, the ranks that run out repeat a sample, a different one at each
  eval. For the 0.5M-token groups (~122 samples) this is up to 7 repeated samples, about 0.005–0.01 nats of
  jitter between evals. It is negligible for `all`.
- **Cost:** twice the validation tokens (~20M per eval), about +0.7% compute at 1M tokens per iteration and
  `EVAL_INTERVAL=500`. Training batches do not change: the training dataset does not depend on the validation sets.

## Output layout (orion `OUT`, copied as is)

```
plan.json                                 operations, cuts, hashes, estimates (written by plan)
train/cluster_XX/e<p>_<source file>.parquet   pass p of cluster XX: source files copied whole, sliced at the cuts
val/all/val.parquet                       v1 val_all (text, cluster_id)
val/<group>/val.parquet                   tail validation documents of the group's clusters, shuffled
files.sha256  manifest.json  _DONE        written by verify
.cache/                                   footer + index caches: do not copy
```

`ladder/data/tokenize_dataset.py` mirrors this tree, so on Polaris each `val/<name>/val` is a ready-made
Megatron prefix and `train/` is merged into `train_merged`.

## Semantics

- **Stream:** a cluster's documents are the non-empty `text` values of its parquet files in name order.
  Null and empty texts are skipped, as `tokenize_dataset.py` skips them.
- **Cuts:** every stream is cut into
  `[head val: the reference val_docs] [train region] [tail val: the last documents, >= tail bytes]`.
- **Quota:** a cluster's quota is `weight x train_tokens x bytes_per_token`, in bytes, with the reference
  weights and bytes/token. Training reads the region from its start until the quota is reached, and the
  document that crosses it is included, as in the v1 builder. When the region is exhausted, reading
  restarts at the region start.
- **Files:** a pass becomes whole-file copies, plus slices at the head, the tail and the crossing file.
  `--rechunk` rewrites every file instead, with `row_group_rows` rows per row group, for sources whose row
  groups are too large for `tokenize_dataset.py` to split across workers.
- **Token counts:** before tokenizing they are estimates: bytes divided by the reference tokenizer's
  bytes/token. `report` gives the exact counts.

## New mixes

Write a spec in `configs/mixes/`:
- `weights` is `"reference"`, `{"alpha": a}` or `{"explicit": {"<cluster>": w}}`;
- also set `train_tokens`, `max_epochs` and `val_tail_tokens_per_cluster`.

Then run `run_orion.sh` with `SPEC=... OUT=...`. Mixes with the same reference and
`val_tail_tokens_per_cluster` have identical validation sets, whatever their weights, so their validation
losses are comparable.

## Tests

```bash
python data_mixing/tests/test_mixlib.py         # stdlib: plans vs a brute-force reading (mix and pool), frozen numbers
python data_mixing/tests/test_polaris_tools.py  # stdlib: verify_files, report_tokenized, check_download, pool layout
python data_mixing/tests/test_parquet_e2e.py    # pyarrow + numpy: plan/build/verify/resume on synthetic parquet
python data_mixing/tests/test_bench.py          # stdlib parts of the bench target; DM_TOKENIZER=... adds torch scoring,
# DM_TOKENIZER=... DM_EVAL_DATA_DIR=... <vllm python> also checks the scores against lm-eval and builds real items
DM_TOKENIZER=/path/to/tokenizer python data_mixing/tests/test_parquet_e2e.py   # + tokenize, compared with ladder/data
# DM_S3_ROOT=s3://bucket/users/<you>/dev/<new name> also runs the pool part on the object store
```

On Polaris, `FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch` (or `STEP=test sbatch
data_mixing/pool_polaris.sbatch`) runs all of them in the Megatron environment, including the real tokenize;
the log ends with `all data_mixing tests passed`. All of them also run under pytest
(`-p no:cacheprovider -o addopts=""`).

## Paired R1 continuations on the v1 50B m1 merged stream

A follows the original sampler. E redistributes the same packed blocks within each
window to balance the target label-token count per global optimizer step, preserving
the relative order within target-bearing and background blocks. B uses A's
exact order and multiplies the per-token CE by a fixed target/background coefficient.
C replaces a random subset of target-free blocks with additional pure-target blocks.
Their documents come from the same 50B corpus and have never appeared in the parent
prefix, the baseline branch or the common suffix. C rounds its cumulative target quota
to the nearest complete block at each window boundary. D uses E's exact block order
and B's token weights, looking up each moved block's original label spans. The
frozen plan's E exposure counts also apply to D. All five arms then read the same
target-free suffix at unit weight.

The default fork is the full Llama3 R1 m1 Muon checkpoint at iteration 5600,
LR 2.8e-3, seed 1234, GBS 256 and context 4096. It continues the parent's stable LR,
optimizer state and 35000-iteration shuffle. The default treatment is 960 steps
(1.007B tokens per arm), with 32-step windows and 160 additional common background
steps (168M tokens). Evaluate target, val_all and all eight v1 groups every 160 steps,
including 6560 before and 6720 after the common suffix. Validation uses unweighted CE
and masks padding of the final data-parallel batch.

For the plain Llama3 R2 replication, fork the stable Muon checkpoint at step 8800,
using its LR of 2e-3 and two nodes with four GPUs per node. R1 and R2 then start at about 15.6
and 15.7 tokens per effective parameter respectively. R2 uses its own 55000-step
shuffle. The intervention ends at 9760 and the shared background ends at 9920.
The target definition, token budget, validation sets and zero-shot benchmark match R1.
Prepare a separate plan with `pilot_prepare.sbatch --start 8800 --train-iters 55000
--cache-hash HASH`, selecting the cache of the R2 parent's tokenizer and data path.
Pass `--config llama3_r2 --gpus 4` when submitting a new run from this plan.

On Polaris, activate the Megatron environment and run the following from the repo root.

```bash
mkdir -p logs
export PILOT_PLAN=/fast/users/$USER/ckpts/pilot_plans/r1_c11_code_v1
sbatch data_mixing/pilot_prepare.sbatch
# After preparation, inspect effective exposure and the size of the held-out target.
cat "$PILOT_PLAN/plan.json"
head "$PILOT_PLAN/exposure.tsv"
python -m pytest -q -o addopts= -p no:cacheprovider data_mixing/tests/test_pilot.py
python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN" --dry-run
# Optional short GPU integration check for all arms, with separate checkpoints.
python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN" --smoke-steps 2
# Production submissions. The second command reuses the queued or completed A.
python -m data_mixing.pilot_submit ae --plan "$PILOT_PLAN"
python -m data_mixing.pilot_submit abc --plan "$PILOT_PLAN"
# Or submit all five arms, B/C/D depending on A/E.
# python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN"
# Set RUN_PREFIX to the absolute run prefix printed at submission.
python data_mixing/pilot_report.py "$RUN_PREFIX"
```

The planner reads the original train cache and pairs each tokenized piece with the
same parquet row groups listed in its tokenizer manifest. On Polaris, the pilot,
anneal and dataset preparation launchers now read M1 from
`s3://bucket1/public/datasets/climbmix_v1/m1`.
`ladder/data/m1.sh` loads the personal Polaris S3 configuration for the reader.
Override `PILOT_RAW_ROOT` with a local M1 directory or another S3 prefix.
Llama3 training and validation use `/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1`.
Qwen3 keeps its own tokenized corpus. Generated data, sampler caches and experiment
outputs stay in the user's workspace. The R1 stratified pool is a different dataset.

The default target selects c11 documents containing
a recognized fenced code language or a Python function definition. Alternatives are
`PILOT_TARGET=c01-qa` (question/solution documents) and `PILOT_TARGET=c05-business`
(the entire business cluster). The target metric measures document-level language
modeling on independently held-out v1 documents selected by the same rule.
After training, run the secondary task on one evaluation GPU in the Megatron environment:
`bash data_mixing/pilot_eval.sh "$RUN_PREFIX" AE` (also accepts `ABC`, `AEBC`, `AEBCD` and `D`).
This exports the treatment and common-background endpoints and saves zero-shot lm-eval
results and individual examples under `$RUN_PREFIX/benchmark`. The preselected tasks
are MMLU high-school computer science for c11, GSM8K for c01 and MMLU professional
accounting for c05. The c11 score measures computer science multiple-choice accuracy.
A single plan shares A across phases. A different target or checkpoint creates its
own set of controls. Preparation arguments such as `--window`, `--steps`, `--tail`
and `--factor` follow the sbatch script name. Use a new plan directory for a new
specification. `exposure.tsv` lists target tokens at every optimizer step.
`group_exposure.tsv` records per-step token counts for every background topic group.
`extra_docs.npy` lists the original unique document IDs added by C.

Interpret A/E alongside the change in step coverage, P95 gaps and per-step token
dispersion. For B/C compare the realized C share in the report with B's explicit
coefficient (factor times A's share). Background documents co-packed with target text
stay in C's retained blocks. Compare the other group losses as well as val_all.

### Add D to the completed R1 and R2 short experiments

From the experiment checkout on Polaris, use each historical run prefix so D inherits
the frozen plan, parent checkpoint, validation sets and original GPU geometry
(R1 1 × 8, R2 2 × 4). Each command submits D and its dependent one-GPU evaluation
on standard QoS. Append `--dry-run` to preview the pair. Repeating the command
reuses active jobs and completed stages.

```bash
runs=/fast/users/zhuangxinlin/ckpts/runs
python -m data_mixing.pilot_submit d --cohort "$runs/pilot_c11-code_r1m1_5600_12cd9"
python -m data_mixing.pilot_submit d --cohort "$runs/pilot_r2_c11-code_88bf370c6e29cb11"
```

Both endpoints receive the original zero-shot MMLU high-school computer science
evaluation under `benchmark`. R2 also gets the historical 12-task suite under
`benchmark_small`. `D_comparisons.tsv` pairs D's unweighted target and all-domain
losses with the archived A/E/B scores. The interaction is `(D − B) − (E − A)`
in nats per token. A negative value means spreading samples reduces loss more
at double target weight than at unit weight.

#### Short-experiment results with D

Both D runs and their evaluations finished on 2026-12-10 (seed 1234). The first
checkpoint for each model is the end of the 960-step intervention. The second
follows 160 identical target-free steps at unit weight. The table reports unweighted
cross-entropy in nats/token on the same 38 held-out code documents (23,222 tokens).
Lower is better.

| Model | Step | A (original) | E (spread) | B (weighted) | C (resampled) | D (spread + weighted) | D − E | D − B | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | 6560 | 2.168662 | 2.168628 | 2.148438 | 2.096372 | 2.152515 | -0.016113 | +0.004077 | +0.004111 |
| R1 | 6720 | 2.243418 | 2.249939 | 2.212131 | 2.185419 | 2.206873 | -0.043066 | -0.005258 | -0.011779 |
| R2 | 9760 | 1.987881 | 1.986854 | 1.971454 | 1.936029 | 1.968202 | -0.018652 | -0.003252 | -0.002225 |
| R2 | 9920 | 2.031059 | 2.037258 | 2.010675 | 1.997206 | 2.011338 | -0.025920 | +0.000663 | -0.005536 |

On the all-domain validation set at the final checkpoint, D's loss was 2.973918
for R1 and 2.840805 for R2, respectively 0.000543 and 0.000222 above B. Both
differences are within noise (see below).

R2 downstream scores are percentages. The mean gives each of the first 12 tasks
equal weight. The final column reports zero-shot MMLU high-school computer science
accuracy on 100 questions.

| Step | Arm | HellaSwag | ARC-Easy | ARC-Challenge | PIQA | WinoGrande | OpenBookQA | SciQ | BoolQ | LAMBADA-OpenAI | COPA | SocialIQA | CommonsenseQA | 12-task mean | MMLU HS CS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9760 | A | 44.09 | 58.71 | 32.17 | 70.13 | 53.04 | 34.60 | 84.80 | 61.10 | 34.15 | 71.00 | 39.66 | 23.10 | 50.55 | 28.00 |
| 9760 | E | 44.40 | 57.74 | 31.91 | 70.29 | 51.70 | 33.80 | 84.00 | 60.55 | 33.84 | 70.00 | 39.56 | 22.19 | 50.00 | 26.00 |
| 9760 | B | 44.54 | 58.33 | 31.91 | 70.40 | 52.80 | 35.20 | 84.70 | 61.41 | 36.31 | 67.00 | 39.66 | 21.38 | 50.30 | 28.00 |
| 9760 | C | 44.59 | 58.96 | 32.51 | 69.48 | 52.01 | 35.20 | 85.00 | 60.55 | 35.20 | 69.00 | 40.07 | 22.03 | 50.38 | 29.00 |
| 9760 | D | 44.32 | 59.22 | 32.42 | 70.02 | 51.62 | 34.80 | 85.40 | 60.61 | 33.84 | 72.00 | 39.71 | 21.13 | 50.43 | 23.00 |
| 9920 | A | 44.29 | 57.83 | 31.66 | 69.42 | 52.33 | 34.60 | 82.50 | 51.01 | 33.13 | 72.00 | 39.36 | 19.16 | 48.94 | 25.00 |
| 9920 | E | 44.52 | 57.53 | 32.42 | 69.04 | 51.30 | 34.40 | 82.30 | 50.95 | 31.55 | 72.00 | 39.61 | 20.07 | 48.81 | 28.00 |
| 9920 | B | 44.33 | 57.41 | 31.23 | 69.15 | 52.25 | 34.00 | 82.90 | 51.83 | 32.12 | 71.00 | 39.30 | 20.07 | 48.80 | 22.00 |
| 9920 | C | 44.41 | 58.04 | 31.83 | 69.59 | 52.17 | 33.40 | 83.00 | 52.11 | 31.28 | 71.00 | 39.15 | 20.15 | 48.84 | 28.00 |
| 9920 | D | 44.44 | 57.95 | 31.66 | 69.59 | 51.30 | 34.20 | 82.40 | 56.54 | 33.59 | 72.00 | 39.51 | 20.80 | 49.50 | 24.00 |

On the same MMLU task, R1-D answered 29/100 questions correctly at step 6560
and 23/100 at step 6720. At those checkpoints the other arms scored 22 and 15
for A, 22 and 22 for E, 22 and 17 for B, and 21 and 19 for C.

#### Interpretation

Every arm ran once, so the noise floor has to come from the runs themselves.
Two facts set it. First, the 38-document target set moves by up to 0.015
nats/token between consecutive checkpoints of the same arm at constant LR.
Second, E hardly changes the schedule. A already places target tokens in 876
of 960 steps on R1 and 888 on R2, with a P95 gap of one step. E only lowers the
per-step standard deviation of target tokens from about 1,480 to 780. E − A is
therefore close to a null contrast. Over all 14 checkpoints of both models it
has mean +0.0019 and standard deviation 0.0040. Treat paired target differences
below about 0.008 nats/token as noise.

Contrasts over all seven checkpoints of each model (target CE, nats/token):

| Contrast | R1 range | R2 range | Mean of 14 | SD of 14 |
|---|---:|---:|---:|---:|
| E − A | −0.0067 to +0.0070 | −0.0030 to +0.0062 | +0.0019 | 0.0040 |
| D − B | −0.0053 to +0.0067 | −0.0033 to +0.0087 | +0.0007 | 0.0043 |
| (D − B) − (E − A) | −0.0118 to +0.0041 | −0.0064 to +0.0073 | −0.0012 | 0.0051 |

Weighting and resampling contrasts by phase. The first two checkpoints are
160 and 320 steps into the intervention:

| Contrast | R1 5760 / 5920 | R1 6560 | R1 6720 | R2 8960 / 9120 | R2 9760 | R2 9920 |
|---|---:|---:|---:|---:|---:|---:|
| B − A | +0.0110 / +0.0034 | −0.0202 | −0.0313 | +0.0034 / +0.0058 | −0.0164 | −0.0204 |
| D − E | +0.0091 / +0.0029 | −0.0161 | −0.0431 | +0.0054 / +0.0131 | −0.0187 | −0.0259 |
| C − A | −0.0234 / −0.0497 | −0.0723 | −0.0580 | −0.0399 / −0.0431 | −0.0519 | −0.0339 |
| C − B | −0.0344 / −0.0531 | −0.0521 | −0.0267 | −0.0433 / −0.0489 | −0.0354 | −0.0135 |

- **Spreading had no detectable effect at unit or double weight.** E − A,
  D − B and the interaction all stay within the noise floor. An earlier reading
  took the negative final interaction as evidence for spreading at double
  weight. It rested on the two final checkpoints, where E − A happened to be
  +0.006 on both models. At the other checkpoints E − A ranges from −0.007 to
  +0.007. With A already this uniform, these arms cannot test spreading.
- **Doubling the target weight lowered target loss, but slowly.** B and D
  trailed their unit-weight partners at the first two checkpoints in all four
  comparisons, by 0.003 to 0.013. They led from 480 to 640 steps onward, by
  0.016 to 0.020 at the end of the intervention.
- **Fresh target documents beat reweighting.** C gives the target the same
  effective share as B (0.32%) by adding new documents. It led B at every
  checkpoint, by 0.032 to 0.059 during the intervention. C also doubles the
  unique target tokens. The comparison is therefore new data against
  reweighting the same data, not sampling against weighting at equal unique
  data.
- **The common suffix does not test retention.** It removes every
  target-bearing block. A's target loss rose by 0.075 on R1 and 0.043 on R2
  over its 160 steps while the all-domain loss kept falling. Differences after
  the suffix measure forgetting while the target is withheld. The TPP-50
  experiment below uses a natural suffix instead.
- **No arm had a measurable cost outside the target.** All-domain and group
  losses differ by less than 0.001 between arms, the same size as E − A on
  those sets.
- **Downstream scores carry no signal at this scale.** MMLU high-school
  computer science has 100 questions, a binomial standard error of about four
  questions near 25%, and every arm is near chance. R1-A scored 15/100 at step
  6720. BoolQ fell from about 61% to 51% in every R2 arm during the 160 suffix
  steps, so R2-D's 0.56-point lead in the 12-task mean reflects answer bias.
  BoolQ contributes 0.46 points of it. CommonsenseQA is at chance (about 20%).

The Polaris cohort directories in the commands above contain the source tables.
`loss_deltas.tsv` records A/E/B/C at every checkpoint, `D_comparisons.tsv`
records the factorial contrasts, D's own trajectory is in its run's `pilot.log`,
and `benchmark` and `benchmark_small` contain the harness scores. The A/E/B/C run
directories (logs and checkpoints) have been removed. D's checkpoints remain.

## Llama R2 code sampling through TPP 50

Use the Megatron environment in the experiment checkout on Polaris. Preview the
graph locally with `python -m data_mixing.r2_tpp50 --dry-run`. The submission
entry point is `python -m data_mixing.r2_tpp50`. It schedules a standard-QoS
CPU preparation job. After the data audit succeeds it submits the following
stages in sequence, using two nodes with four GPUs each for training.

| Stage | Initial checkpoint | Last step | Training data |
|---|---|---:|---|
| Shared A prefix | stable Muon R2 at 8800 | 21040 | Original ClimbMix |
| A | shared prefix at 21040 | 27500 | Original ClimbMix |
| C-short | same prefix at 21040 | 27500 | Double code sampling through 22000 |
| C-long | stable Muon R2 at 8800 | 27500 | Double code sampling through 22000 |

The two C arms read identical blocks from step 21041 onward. All three arms
read the original consecutive sampler positions for the 5500-step suffix.
The global batch is 256 sequences of 4096 tokens. The sampler uses the parent's
55000-step cache and seed 1234. The LR stays at 0.002 through step 22000 and
decays to zero at 27500 with the native TPP-50 minus-square-root schedule.
The shared prefix has its own checkpoint directory so the 21040 fork remains
available for both continuations.

The planner uses 16-step windows for the extra code quota and excludes every
document even partially visible to A through step 27500. Exact token-sequence
duplicates in the merged corpus and matches to the original target validation
documents are excluded from the fresh pool. Before packing extras it reserves
at least 1000 documents and one million tokens for `target_large`. The original
`target` set remains available for comparisons with the short pilot.
`$OUT_ROOT/pilot_plans/r2_c11_tpp50_duration_v1/plan.json` records the realized
target exposure and available fresh inventory. An insufficient inventory ends
preparation with the available and required counts.

The CPU job prints the run prefix under `$OUT_ROOT/runs/r2_c11_tpp50_<plan id>`.
Its `jobs.tsv` records the training and evaluation receipts. Reusing the same
entry point picks up the frozen plan, queued jobs and completed stages.
The single-GPU evaluations use the 22000 and 27500 checkpoints for every arm.
`benchmark_small/scores.tsv` contains the historical 12 zero-shot tasks and
their equal-weight mean. `benchmark_code/scores.tsv` contains greedy HumanEval
(zero-shot) and MBPP (three-shot) pass@1. Both use the full task splits.
Code evaluation uses the harness's existing code execution backend. Its offline
dependencies can be prepared with the existing download script:

```bash
EVAL_DATASETS="openai/openai_humaneval google-research-datasets/mbpp" EVAL_METRICS=code_eval \
    bash ladder/eval/download_datasets.sh
```

Unweighted validation CE and paired differences at available checkpoints are in
`target_large.tsv` and `target.tsv` under the run prefix. All three training arms
must have validation on both endpoints before downstream evaluation.

### Results (`r2_c11_tpp50_3d02fc976563`, seed 1234)

All three arms finished on 2026-12-09. The table gives the difference from A in
unweighted CE (nats/token) on `target_large` (1,503 documents, 1.0M tokens).
C-short doubles code for the 960 steps 21041–22000; C-long doubles it for
8801–22000. The LR decays from 22000.

| Step | A | C-short − A | C-long − A |
|---:|---:|---:|---:|
| 21500 | 1.939092 | −0.0379 | −0.0825 |
| 22000 | 1.937884 | −0.0624 | −0.0929 |
| 22500 | 1.860504 | −0.0211 | −0.0463 |
| 23500 | 1.787054 | −0.0107 | −0.0321 |
| 25000 | 1.714757 | −0.0071 | −0.0252 |
| 27500 | 1.639432 | −0.0060 | −0.0217 |

- **The decay removes most of the lead built at constant LR.** C-short keeps
  about 10% of its lead at 22000 (0.006 of 0.062) and C-long about 25% (0.022 of
  0.093). A short intervention measured right after it ends, as in the
  short experiments above, therefore overstates the lasting effect by roughly an
  order of magnitude.
- **Longer exposure lasts longer.** C-long's lead at 27500 is 3.6 times
  C-short's. This experiment has no A rerun, so the noise at 27500 is
  unmeasured. C-short's 0.006 is at the size of the short experiments' noise floor.
- **The 38-document `target` set agrees at the end.** At 27500 it gives −0.0082
  for C-short and −0.0208 for C-long. During the stable phase it is noisier than
  `target_large`.
- **No cost elsewhere.** At 27500 the all-domain loss differs from A by less
  than 0.00004 for both arms.
- **Downstream scores carry no signal.** HumanEval and MBPP pass@1 are at most
  2/164 and 4/500 for every arm and checkpoint. C-long's 12-task mean at 27500
  is 0.98 points below A, mostly from BoolQ (−5.0) and CommonsenseQA (−2.9),
  the two answer-prior tasks.

## Llama R2 code arms during the decay

The TPP-50 results show that the decay erases most of a stable-phase lead, so this
experiment intervenes during the decay itself and measures every arm on the final model.
All arms fork from the TPP-50 experiment's A checkpoint at 22000 and train through
27500 with A's TPP-50 schedule and geometry (two nodes with four GPUs each). Each one
reads the same natural blocks as A from step 22001, except where noted:

| Run | Plan arm | Training data | Compared with |
|---|---|---|---|
| A2 | A | A's blocks again | A: the run-to-run noise floor |
| B | B | A's blocks, target label tokens weighted 2× | A: reweighting |
| Burst | Burst | A's blocks; in each 20-step window every target-bearing block moves into the middle step(s) | A: clustered versus natural order |
| C-fresh | C-fresh | target-free blocks replaced with unseen code documents (code share 2×) | A: more unique data |
| C-rep | C-rep | C-fresh's positions, filled with the code tokens A trains on in this phase (its target label pieces, in A's order) | B: repetition versus weighting at equal unique data |

A2 repeats A exactly, so A2 − A measures GPU nondeterminism at the endpoint. C-fresh and
C-rep give the target the same token share and differ only in whether the extra tokens
are new. C-rep repeats the pieces of code documents that A actually trains on, not whole
documents. GPTDataset shuffles fixed-length samples, so the rest of a long document falls
elsewhere in the run. C-fresh excludes every document visible to A through 27500, the `target` and
`target_large` sets of the TPP-50 plan, and their content duplicates. All arms validate
on the TPP-50 cohort's sets every 500 steps, so A's own log is a valid baseline.

Use the Megatron environment in the experiment checkout on Polaris:

```bash
python -m data_mixing.r2_anneal --dry-run   # preview the graph
python -m data_mixing.r2_anneal             # CPU planning job, then all arms
ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal   # training arms on idle QoS
```

The CPU job writes `$OUT_ROOT/pilot_plans/r2_c11_anneal_v1` with `data_mixing/anneal_plan.py`.
This plan uses version 2 of `plan.json`, which lists each arm's order, extra-token buffer
and loss weighting. It then submits the five arms on standard QoS, with no dependencies
between them, and a CPU report that waits for all five. The report writes `anneal.tsv`
under the printed run prefix `r2_c11_anneal_<plan id>`. For every 500-step checkpoint
and for `target_large`, `target`, `all` and the mean of the eight group losses, it gives
each arm's loss, its difference from A, and its difference from A2. Each arm takes about
2.3 hours.

### Results (`r2_c11_anneal_4c24368618ea`, seed 1234)

All five arms and the report finished on 2026-12-10 on idle QoS. Preempted arms resumed
from their checkpoints. In this phase A trains on 9,672,451 target tokens (0.17% of the
phase). The C arms add the same number again in 2,361 blocks that replace target-free
blocks, so C-rep's buffer is exactly one pass over A's pieces. The table gives the
difference from A in unweighted CE (nats/token) on `target_large` (1,503 documents,
1.0M tokens).

| Step | A | A2 − A | Burst − A | B − A | C-rep − A | C-fresh − A |
|---:|---:|---:|---:|---:|---:|---:|
| 22500 | 1.860504 | +0.0009 | +0.0068 | −0.0003 | +0.0047 | −0.0359 |
| 23000 | 1.821826 | −0.0002 | +0.0120 | −0.0044 | −0.0027 | −0.0438 |
| 24000 | 1.761234 | +0.0006 | +0.0055 | −0.0136 | −0.0140 | −0.0528 |
| 25000 | 1.714757 | +0.0006 | +0.0010 | −0.0170 | −0.0207 | −0.0544 |
| 26000 | 1.676523 | +0.0000 | −0.0010 | −0.0209 | −0.0279 | −0.0538 |
| 27500 | 1.639432 | −0.0000 | −0.0004 | −0.0242 | −0.0333 | −0.0547 |

- **The endpoint noise is about 0.001.**
  - A2 − A stays within 0.001 on `target_large` at every checkpoint, and within 0.002 on `target`.
  - A2 replays A's order, so it measures only GPU nondeterminism.
  - Burst only reorders target blocks within 20-step windows, and it also ends within 0.0004 of A. Order noise at the end of the decay is therefore of the same size.
  - The 0.004 floor of the short experiments came from mid-run checkpoints on the 38-document set.
- **Extra samples beat loss weights at equal unique data.**
  - B and C-rep both expose the model to the same 9.67M target tokens twice. B does it by weighting the loss, C-rep by training on the tokens again in separate blocks.
  - C-rep ends 0.009 below B (−0.033 against −0.024).
  - C-rep starts above A (+0.005 at 22500) and overtakes B around 24000.
  - This gap comes from a single seed.
- **New data adds the most.** C-fresh ends at −0.055, another 0.021 below C-rep. Its lead at 27500 splits as follows:
  - 0.024 from doubling exposure through weighting (B);
  - 0.009 from delivering the repeat as samples (C-rep − B);
  - 0.021 from new documents (C-fresh − C-rep).
- **C-fresh saturates, while the repetition arms are still improving.**
  - C-fresh is already at −0.036 by 22500 and stays between −0.053 and −0.057 from 24000.
  - Its extra tokens are spread evenly over the phase (0.82M–0.93M per 500 steps), so the plateau does not come from running out of documents.
  - B and C-rep are still falling at 27500, by 0.0007 and 0.0012 over the last 500 steps. A longer decay could widen their leads.
- **Order within a 20-step window does not matter at the end.** Burst has exactly A's exposure. It is worse while the LR is high (+0.012 at 23000) and back at A by 25500.
- **Data added during the decay is worth far more than data added before it.**
  - C-fresh adds 9.67M fresh code tokens during the decay and ends 0.055 below A.
  - In the TPP-50 experiment, C-long added 23.3M (5,685 blocks) before the decay and ended 0.022 below the same A.
  - Per added token, the decay-phase arm gives about six times the final gain.
- **The 38-document `target` set agrees.** At 27500 it gives −0.0004 for A2, −0.0011 for Burst, −0.0261 for B, −0.0347 for C-rep and −0.0531 for C-fresh.
- **No lasting cost elsewhere.** At 22500 the group mean is 0.0014 above A for C-rep and 0.0010 above for B. From 23000 on, `all` and the group mean stay within ±0.0004 of A for every arm, and at 27500 within +0.0002.

To lower a domain's final loss, raise its share during the decay and use new documents.
Without new documents, repeat the existing ones as extra samples rather than raising their
loss weight. Confirming the 0.009 gap between B and C-rep needs a second data-order seed for
those two arms.

## Llama R2 decay arms: a second domain and a higher dose

These follow-ups check whether the code results hold for a large, less isolated domain, and
how the gain grows with the dose. They use the same fork, schedule, geometry and 20-step windows
as the code arms above. `--experiment` selects the experiment; `c11` (the default) is the code
experiment above.

| Experiment | Target | Factor | Runs | Baseline |
|---|---|---:|---|---|
| `c06` | c06-research: the whole cluster 6, Scientific Research and Electronics (12.3% of m1) | 2 | A2, B, C-fresh, C-rep | its own A2 |
| `c11x3` | c11-code | 3 | C-fresh | the TPP-50 A, and A2 of the code experiment |

- **Why c06.**
  - Doubling it to about 25% takes about 14% of the share from every other group, so the cost elsewhere
    becomes measurable. Code at 0.17% could not show it.
  - It shares the science_nature group with c07, c09 and c16, so the per-cluster sets show transfer
    within the group.
  - The regmix2 benchmark objectives prefer more science than the validation loss does.
- **Validation sets for c06.** The plan writes its own sets, because the duration plan's sets are code.
  - `target`: the 806 v1 validation documents of cluster 6, 0.49M tokens.
  - `target_large`: at least 1000 unseen c06 training documents and one million tokens, reserved
    before C-fresh draws from the rest.
  - The cohort also validates on the v1 validation set of each of the 19 other clusters
    (`cluster_XX`), on `all` and on the eight groups.
- **Why c11x3.** The unseen code pool holds 24.4M tokens. ×3 needs 19.3M of them, so ×3 is the
  highest dose the 50B stream supports.
- **Exposure.** `plan.json` records `group_tokens`: every group's training tokens in the phase
  under A's order and under C's order.

```bash
ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal --experiment c06
ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal --experiment c11x3
python -m data_mixing.r2_anneal --experiment c06 --dry-run   # preview the graph
```

Outputs:
- **Prefixes.** The run prefixes are `r2_<experiment>_anneal_<plan id>`.
- **`anneal.tsv`.** The report now lists every validation set of the cohort.
  - `minus_A` compares with the TPP-50 A only where the two cohorts validate on the same set with
    the same prefix. For c06 that means `all` and the groups, not the targets or clusters.
  - `minus_A2` is empty for c11x3, which has no rerun of its own.
- **Benchmarks (c06 only).** One standard-QoS GPU job (`data_mixing/r2_anneal_eval.sh`) runs after
  the arms and scores each run's 27500 checkpoint. All results are paired with A2.
  - `benchmark_small/scores.tsv` has the 12 small lm-eval tasks.
  - `bench.tsv` has the `data_mixing/bench_bpb.py` scores on `BENCH_ITEMS`. `bench9`, `choice9` and
    `acc9` are the means over the nine tasks that are not label tasks, as in regmix2.

### Results: c06-research ×2 (`r2_c06_anneal_4515ec847c77`, seed 1234)

All four runs, the report and the benchmark job finished on 2026-12-11 on idle QoS.

- **Exposure.** In this phase A trains on 0.702B c06 tokens, 12.2% of the 5.77B-token phase.
  - The C arms add the same number again in 171,354 blocks. C-fresh's blocks come from 1,273,231 unseen documents. That raises c06 to 24.3%.
  - Every other group loses about 14% of its tokens, siblings c07, c09 and c16 included (`group_tokens`).
  - B keeps every block and weights the rest of the data by 0.861.
- **Validation sets.** `target_large` has 1,798 documents (1.0M tokens) and `target` has 806 (0.49M).

The table gives the difference from A2 in unweighted CE, as `target_large` / group mean:

| Step | A2 `target_large` | A2 group mean | B − A2 | C-rep − A2 | C-fresh − A2 |
|---:|---:|---:|---:|---:|---:|
| 22500 | 2.625948 | 2.681474 | −0.0029 / +0.0086 | +0.0026 / +0.0156 | −0.0227 / +0.0028 |
| 23000 | 2.601650 | 2.658439 | −0.0079 / +0.0103 | −0.0028 / +0.0179 | −0.0268 / +0.0046 |
| 24000 | 2.567244 | 2.623286 | −0.0130 / +0.0096 | −0.0088 / +0.0161 | −0.0326 / +0.0048 |
| 25000 | 2.539582 | 2.594619 | −0.0174 / +0.0099 | −0.0140 / +0.0157 | −0.0347 / +0.0050 |
| 26000 | 2.513651 | 2.570332 | −0.0206 / +0.0097 | −0.0174 / +0.0145 | −0.0353 / +0.0051 |
| 27500 | 2.489584 | 2.545903 | −0.0237 / +0.0092 | −0.0213 / +0.0132 | −0.0364 / +0.0051 |

- **The target gains, but by less than code did.**
  - At 27500, C-fresh is −0.036 on `target_large`, B −0.024 and C-rep −0.021. The 806-document `target` set agrees: −0.035, −0.022 and −0.019.
  - Code at the same factor gained −0.055.
  - B and C-rep are still falling at 27500, by 0.0017 and 0.0023 over the last 1000 steps.
- **Every other cluster pays.**
  - All 19 other clusters end worse than A2 in all three arms.
  - The order is the same on every cluster: C-fresh pays least, then B, then C-rep.
  - C-fresh's cost ranges from +0.0022 (c09) to +0.0105 (c13), with a median of +0.0068.
  - The games_arts clusters (8, 13–15) pay the most, +0.0075 to +0.0105. The computing clusters (11, 18) pay less, +0.0036 and +0.0037.
  - Among the siblings, c09 pays the least of any cluster, c16 is below the median (+0.0044) and c07 is at it (+0.0068). Transfer within the group is therefore uneven.
  - The cost is set by 23000 and then stays flat for C-fresh and B. C-rep's cost falls from +0.018 at 23000 to +0.013.
  - On the shared sets (`all` and the groups), A2 stays within 0.0014 of A at every checkpoint.
- **Weights beat repeated samples here, the reverse of code.**
  - B ends 0.0024 below C-rep on `target_large` and 0.004 below it on the group mean.
  - C-rep replaces 14% of the phase's unique background blocks with repeats. B keeps all of them, at weight 0.86.
  - For code the displaced share was 0.17%, so only the advantage of extra samples showed.
  - The second data order reproduces this gap (below): B ends 0.0026 and 0.0040 below C-rep.
- **Fresh data wins on both sides.** C-fresh has the largest target gain and the smallest cost on every cluster.
- **Benchmarks show no reliable change.** In this data order the differences from A2 at 27500 are:

  | Metric | A2 | B | C-fresh | C-rep |
  |---|---:|---:|---:|---:|
  | bench9 | 1.0771 | −0.0092 | −0.0105 | −0.0084 |
  | choice9 | 1.0184 | −0.0019 | −0.0031 | −0.0027 |
  | acc9 | 0.5739 | −0.0011 | +0.0036 | −0.0005 |
  | lm-eval macro (12 tasks), pp | 54.12 | −0.03 | +0.23 | +0.07 |

  - sciq's bpb alone falls by 0.051, 0.071 and 0.051, which accounts for 60–75% of the bench9 change.
  - In lm-eval, sciq gains 0.8–1.6 pp and hellaswag (10,042 items) loses 0.7–0.9 pp in all three arms. The other tasks have mixed signs.
  - A and A2 differ only by GPU nondeterminism, and their lm-eval scores still differ by up to 0.7 pp on single tasks (winogrande, commonsense_qa) and by 0.07 pp on the macro.
  - The bench9 gains do not replicate. In the second data order, B and C-rep change bench9 by +0.0019 and +0.0012, and the two A2 runs differ by 0.0034. Across data orders, the arm differences in bench9 vary by about 0.01, as much as the effect above.
  - None of the accuracy changes is established either.

### Results: code ×3 (`r2_c11x3_anneal_5ef641282e4b`, seed 1234)

C-fresh ×3 and its report finished on 2026-12-11. The run was preempted once, during the eval
at 25000, so that checkpoint has no validation. It adds 4,723 blocks (19.35M tokens from 28,664
unseen code documents), which puts code at 0.50% of the phase. It validates on the duration
plan's sets, so its numbers compare directly with the ×2 table above. A is 1.639432 at 27500.

| Step | ×2 C-fresh − A | ×3 C-fresh − A | ×3 / ×2 |
|---:|---:|---:|---:|
| 22500 | −0.0359 | −0.0677 | 1.89 |
| 23000 | −0.0438 | −0.0820 | 1.87 |
| 24000 | −0.0528 | −0.0847 | 1.60 |
| 24500 | −0.0567 | −0.0903 | 1.59 |
| 26000 | −0.0538 | −0.0875 | 1.63 |
| 27500 | −0.0547 | −0.0886 | 1.62 |

- **The gain grows with the log of the share.**
  - At 27500, ×2 gives −0.0547 (−0.079 per nat of ln 2) and ×3 gives −0.0886 (−0.081 per nat of ln 3).
  - With A at 0, the three factors fit −0.08·ln(factor).
  - The second 9.67M fresh tokens add −0.034, 62% of what the first 9.67M added.
- **The share sets the level, not the number of tokens added.**
  - Both doses reach about 96% of their final gain by 24000 and then stay flat. ×3 stays between −0.085 and −0.090.
  - The extra tokens arrive at a constant rate, so the decay-phase loss follows the current share rather than accumulating.
- **No cost at ×3.**
  - At every checkpoint, `all` and the group mean stay within 0.0004 of A.
  - The computing group, which contains c11, ends at −0.0031.
  - The other seven groups stay between −0.0004 and +0.0011. The largest value is the 0.5M-token consumer set at 23000, where eval jitter is 0.005–0.01.
  - Code at 0.5% displaces too little data to show a cost.
- **The 38-document `target` set agrees.** It gives −0.0900 at 27500, against −0.0531 for ×2.

### What the three decay experiments show together

- **New documents are the best way to raise a domain's share during the decay.** C-fresh had the largest gain for both domains and, for c06, the smallest cost on every other cluster.
- **The gain per doubling depends on the domain.** At ×2 the gain was −0.055 for code (0.17% of the data) and −0.036 for c06-research (12%). For code, the gain follows ln(share) up to ×3.
- **Whether repeats beat weights depends on the dose.** For a small domain, repeat it as extra samples. For a large one, weight it, because repeats displace unique background data. The c06 side holds in two data orders; the code side has one so far.
- **Doubling a large domain has a measurable price.** For c06, the group mean rises by 0.005 with fresh data, 0.009 with weights and 0.013 with repeats. The noise floor is about 0.001. Benchmarks show no reliable gain in return: bench9 moves by about 0.01 between data orders.

## Llama R2 decay arms: a second data order

The B versus C-rep ranking reverses between code (C-rep 0.009 ahead) and c06 (B 0.0024 ahead), and each
comes from one data order. A2 − A measures only GPU nondeterminism, because A2 replays A's order. These
experiments repeat B and C-rep on a second order of the same phase.

- **The second order.** `anneal_plan.py --order-seed 2` permutes the phase's natural blocks with seed 2 and
  uses the result as A's order.
  - Every arm follows it. B trains on A's new order with the same weights, because the label spans
    are looked up by original position. C replaces target-free slots of the new order. C-rep repeats A's
    target pieces in the new order.
  - The fork, the blocks, the fresh pool and the validation sets are unchanged. c06s2 rebuilds the c06
    `target` and `target_large` sets with the same seed, so they hold the same documents.
  - Without `--order-seed`, plans are unchanged, and so are their ids.
- **Runs.** Each experiment runs A2, B and C-rep. A2 is A on the new order, the baseline of the other two.

| Experiment | Target | Factor | Runs | Also measures |
|---|---|---:|---|---|
| `c06s2` | c06-research | 2 | A2, B, C-rep, plus benchmarks | benchmark noise across data orders (A2 of c06s2 against A2 of c06) |
| `c11s2` | c11-code | 2 | A2, B, C-rep | data-order noise on the code sets (A2 of c11s2 against A) |

- **Pairing.** `minus_A` compares A2 with the TPP-50 A on the shared sets, which gives the data-order noise
  at the endpoint. `minus_A2` gives B and C-rep on the new order.
- **Scheduling.**
  - `ANNEAL_SERIAL=1` starts each arm after the previous one succeeds, so an experiment uses one 8-GPU job at a time.
  - `ANNEAL_AFTER=JOB` makes the first arm wait for another job. Without `ANNEAL_SERIAL`, every arm waits for it.
  - Each arm takes about 2.4 hours, so three arms take about 7.5 hours in series.

```bash
ANNEAL_SERIAL=1 python -m data_mixing.r2_anneal --experiment c06s2
ANNEAL_SERIAL=1 ANNEAL_AFTER=<last c06s2 arm> python -m data_mixing.r2_anneal --experiment c11s2
```

### Results: c06s2 (`r2_c06s2_anneal_7ad23e4be8b4`, order seed 2)

All three runs, the report and the benchmark job finished on 2026-12-11. Differences are from each order's own A2:

| | B, order 1 | B, order 2 | C-rep, order 1 | C-rep, order 2 |
|---|---:|---:|---:|---:|
| `target_large` | −0.0237 | −0.0234 | −0.0213 | −0.0209 |
| group mean | +0.0092 | +0.0091 | +0.0132 | +0.0131 |
| bench9 | −0.0092 | +0.0019 | −0.0084 | +0.0012 |

- **Weights beat repeats for c06 in both orders.** B leads C-rep by about 0.0025 on the target and 0.004 on the group mean, and is better on all 19 clusters in both orders.
- **The data order itself moves the endpoint by about 0.001.** The two A2 runs differ by 0.0004 on `target_large`, 0.0001 on the group mean and at most 0.0011 on a single cluster, the same size as GPU nondeterminism.
- **bench9 is not reliable at this scale.** The two A2 runs differ by 0.0034, and the arm differences change sign between orders.
- c11s2 (code) is running.

## RegMix follow-ups: trade-off, item noise, rank transfer, compromise, phases

Five checks of the RegMix conflict (the group-mean optimum cuts science, the benchmark optimum raises it). New tools:
`regmix.py front | pick | transfer | blend`, `mix_compare.py` (arms with seeds against a base, Welch or paired),
`objective.py` columns `choice9` / `acc9` (the nine tasks that are not label tasks; acc9: higher is better) and
`--bench NAME`, `bench_rescore.sh BENCH_NAME=`, and run lists with `decay_groups` / `fork` (`mix_list.py`,
`phase_dataset.py`).

The 65M results used below: `/fast/users/zhuangxinlin/tmp/regmix5/small.json`, built from
`logs/archive/regmix_results.json` (the 192 RegMix runs; their per-run logs were archived and deleted on 2026-12-06) with
`objective.read_bench` of every run directory, plus `objective.py` on the logs of the `best_*`, `m1_s*` and `m1b_s*` runs.

### 1. The trade-off front and the val_all target (CPU)

```bash
S=data_mixing/configs/sweeps; R=/fast/users/zhuangxinlin/tmp/regmix5/small.json
python data_mixing/regmix.py fit   --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --target all
python data_mixing/regmix.py front --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --x group --y bench --also all,cluster,choice9
python data_mixing/regmix.py front --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --x all --y bench --also group,choice9
```

`front` fits both targets, keeps the mixtures in the range of the trained ones and of these the Pareto front; the
"compromise" is the best y among mixtures predicted no worse than m1 on x. Results at 65M (2026-12-12; LOO rmse:
group 0.0062, all 0.0060, bench 0.0109):

- **val_all is not optimal at m1.** The fit predicts −0.019 for the best mixture (3.2× its LOO rmse), at TV 0.32 from m1:
  more games_arts (24%) and education (20%), less consumer (1%) and health (2%). That mixture costs bench +0.005.
- **Little benchmark gain is free.** At no group cost: bench −0.009 (science 39%, health 1%); at no val_all cost:
  bench −0.011 (science 40%). Both are about one LOO rmse of the bench fit. Past that the price rises along the
  group–bench front: the next −0.006 of bench costs +0.011 of group mean, the last −0.003 another +0.031.

### 2. Benchmark scores on every training item

```bash
PER_TASK=0 VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash data_mixing/bench_items.sh
#   -> /fast/users/zhuangxinlin/data/bench_items/small_train_all.jsonl (~16x the 10,400 items of n1000)
BENCH_ITEMS=/fast/users/zhuangxinlin/data/bench_items/small_train_all.jsonl BENCH_NAME=bench_all.json \
    bash data_mixing/bench_rescore.sh /fast/users/zhuangxinlin/ckpts/mix/runs/mix_r1_*_s*
python data_mixing/objective.py --pool $POOL logs/mix_r1_*_s*.out --bench bench_all.json --json r1_all.json
python data_mixing/mix_compare.py r1_all.json --base r1_m1
```

`bench.json` (the n1000 items, which the RegMix fits use) stays as it is.

### 3. Rank transfer from 65M to R1

An earlier sweep trained RegMix mixtures at R1 (`configs/sweeps/r1_fullpool_v1_{fit,holdout}.jsonl`, 40 runs, 38
finished; OUT_ROOT `/fast/users/zhuangxinlin/ckpts/regmix_r1_fullpool_v1`, pool `climbmix_pool_r1_strat4b_s20261206`,
with the same validation sets and bench items as the other pools). With the R1 verification runs they give 41
mixtures at both scales. The original pool's `clusters` directory is in the
[Polaris CDE archive](../ladder/EVAL.md#polaris-archive). When requested, training stages the 252.4 GiB of shards
under `/fast/users/zhuangxinlin/archive_cache/20261213-CDE/`. Legacy training lists and phase plans
are translated when read. The validation data and pool metadata stay under the original pool.

```bash
python data_mixing/objective.py --pool $POOL logs/mix_r1pool_v1_*.out logs/mix_r1_*_s*.out --json large.json
python data_mixing/regmix.py transfer --small-list $S/regmix.jsonl --small-list $S/regmix2.jsonl --small-list $S/verify1.jsonl \
    --small-list $S/m1_seeds.jsonl --small-list $S/m1_seeds_bench.jsonl --small $R \
    --large-list $S/r1_fullpool_v1_fit.jsonl --large-list $S/r1_fullpool_v1_holdout.jsonl --large-list $S/verify_r1.jsonl \
    --large-list $S/verify_r1b.jsonl --large large.json
```

| target | mixtures | Spearman 65M → R1 | 95% interval |
|---|---:|---:|---|
| group | 41 | +0.98 | [+0.94, +0.99] |
| cluster | 41 | +0.99 | [+0.96, +0.99] |
| all | 41 | +0.98 | [+0.94, +0.99] |
| bench | 25 | +0.72 | [+0.43, +0.87] |
| choice9 | 25 | +0.80 | [+0.52, +0.93] |
| acc9 | 25 | +0.76 | [+0.51, +0.89] |

The validation-loss ranking carries over almost exactly; the benchmark ranking only roughly (the first 64 RegMix runs
kept no weights, so only 25 of the 41 have a 65M benchmark score). `regmix.py pick` chooses more mixtures for a
larger scale if needed (both ends of every target, then the farthest in rank; `--pool --tokens` leaves out mixtures
that would read a cluster more than once).

### 4. Compromise mixtures at R1

`configs/sweeps/r1_compromise.jsonl`, 3 seeds each:
- `r1_mid`: halfway between m1 and bench-best (`regmix.py blend --b $S/verify_r1b.jsonl:r1_bench_s1234`); science 46%
- `r1_compromise`: the 65M group–bench compromise of section 1 (`regmix.py front ... --out ... --append`); science 39%

```bash
CONFIG=llama3_mix_r1 GPUS=4 POOL=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_3e9 \
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/r1_compromise.jsonl
python data_mixing/mix_compare.py <objective.py --json of these and the mix_r1_* runs> --base r1_m1
```

At most 0.40 passes of a cluster on the 3e9 pool. Six R1 runs, ~90 GPU hours.

### 5. A different mixture for the decay only (R1)

`configs/sweeps/r1_phase.jsonl`: per seed, `r1_ph_m1` trains m1 through the whole run and keeps its checkpoint at the
decay start (5600 of 7000); `r1_ph_bench` and `r1_ph_group` start from it and switch to bench-best / group-best for
the decay (1400 iterations, 1.47B tokens).

```bash
CONFIG=llama3_mix_r1 GPUS=4 POOL=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_3e9 \
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/r1_phase.jsonl      # 3 jobs: one per seed, ~5 h each
python data_mixing/mix_compare.py <objective.py --json of the r1_ph_* runs> --base r1_ph_m1 --paired
```

- **How a run switches.** A run with `decay_groups` trains through `data_mixing/pretrain_phase.py`
  (`ladder/train.sh` with `PHASE_PLAN`). `phase_dataset.PhaseDataset` keeps Megatron's GPT dataset per shard and
  chooses the shard of every sample itself: before the switch by the first mixture, after it by the second.
- **Nothing is read twice or skipped.** Every shard continues where the first phase stopped, so the decay reads new
  documents even from clusters the switch turns down. A plain resume with a new `TRAIN_DATA` would not do this:
  Megatron would rebuild the blend and skip the consumed samples of the new one.
- **The parent and its forks read the same data up to the switch.** The first phase depends only on its own mixture.
  This needs every shard to be read less than one epoch (`pool_weights.py` refuses 0.99 passes or more), because Megatron shuffles one
  epoch the same way whatever the requested size.
- **Fork mechanics.** `fork` starts from the parent's checkpoint at the switch (`FORK_CKPT` / `FORK_ITER`, same
  schedule, same seed). A job trains a parent and then its forks. The parent keeps only that checkpoint until all
  its forks are done.
- **Cost and pairing.** At most 0.35 passes on the 3e9 pool; ~62 GPU hours in all. The m1 parent is the paired
  control of its forks (`--paired`), and the from-scratch `r1_bench` / `r1_group` runs show how much of their effect
  the decay alone gets.

## R2 follow-ups for the December 15 results

See the [four-domain analysis](report/2026-12-15/cross_domain.md). Use the Megatron environment on
Polaris, from the repository root. These previews run locally without Slurm, GPUs or archive access.

```bash
python -m data_mixing.phase_transfer --dry-run
python -m data_mixing.r2_anneal --experiment c06gap --dry-run
```

### Transfer of the R2 phase mixtures

`python -m data_mixing.phase_transfer --submit` schedules a CPU restore followed by one GPU job.
The CPU job stages only the nine `main_iter11000` exports of `ph_m1`, `ph_bench` and `ph_choice9`
(seeds 1234–1236) in `~/archive_cache/20261214-ABCD`. It checks the archive index hash and verifies
downloaded files before publishing each export. The GPU job uses the existing ladder evaluation
with the same zero-shot tasks, automatic token convention and inference seed 1234 as the full-run study.

Results and job receipts go to `~/ckpts/mix/benchmark_r2_phase_transfer`. The collector checks the
model path and sample counts for 57 MMLU subjects, RACE and TruthfulQA MC2. In `paired.tsv`,
model scores are fractions and contrasts are percentage points. Each seed's `mean3` gives the
three tasks equal weight. The mean row then averages over seeds. Re-run with `--collect` to
rebuild the table without GPU work. Resubmission reuses complete results.

### Repeat spacing at fixed c06 exposure

The read-only preflight on Polaris checks the old plan, fork, validation paths, benchmark item hash,
replacement slots and block IDs. It computes the gaps from the actual label positions, including
the one-token shift in `PilotDataset`. Use the commands below for the first order.

```bash
python -m data_mixing.r2_anneal --experiment c06gap --check-spacing
ANNEAL_SERIAL=1 python -m data_mixing.r2_anneal --experiment c06gap
```

Each new arm reuses `C.npy` and `extra_rep.npy` from the original c06 plan. It rotates the negative
block IDs left by half their count (rounded down), preserving every token block, its lookahead,
the replacement slots and target token counts per step. The order is deterministic on resume.

| Arm | Scope of one rotation | Median gap, order 1 | Same step |
|---|---|---:|---:|
| Existing C-rep | Original order | 0 | 70.18% |
| C-rep-window | Each 20-step window | 10 | 0% |
| C-rep-half | All 5,500 steps | 2,752 | 0% |

The new cohort writes to `~/ckpts/runs/r2_c06gap_anneal_4515ec847c77`. Its `cohort.json`
records the control prefix, label gaps and order digests. Only the shifted arms train and run the
12 small tasks and bench scoring. The report reads A2, B, C-rep and C-fresh from the existing c06
cohort. Compare `target_large` at 27,500 in `anneal.tsv` using `minus_C-rep`, `minus_B` and
`minus_A2`. Check `all`, `group_mean` and the other 19 clusters for side effects.
`bench.tsv` and `benchmark_small/scores.tsv` use A2 as the reference.

The order 2 window and half-phase replications use separate experiments, `c06gap2w` and `c06gap2h`.
Each uses c06s2's A2, B and C-rep.

### Intermediate repeat gaps on both c06 orders

`c06sweep` uses the original order and `c06sweep2` uses order seed 2. Each launches three new
8-GPU arms from step 22,000 through 27,500. Each arm rotates the extra blocks by half a window
as above. For a nominal gap of G steps, use as many full 2G-step windows as fit and insert the
remainder after half of the full windows (rounded down). This keeps full windows at the start
and end of decay. It also creates a shorter gap in the middle, especially for the 1,000-step arm.

Measured gaps below use the label positions in the two frozen plans, weighted by label count.
The intervals are the 5th and 95th percentiles. No new arm repeats a label in its original step.

| Arm | Full windows | Middle window | Order 1 median [p05, p95] | Order 2 median [p05, p95] |
|---|---:|---:|---:|---:|
| C-rep-gap100 | 27 × 200 | 100 | 100 [99, 101] | 100 [99, 101] |
| C-rep-gap500 | 5 × 1,000 | 500 | 500 [251, 503] | 499 [251, 503] |
| C-rep-gap1000 | 2 × 2,000 | 1,500 | 996 [749, 1,003] | 997 [748, 1,003] |

Preview locally with `--dry-run`. On Polaris, check the plan, prior cohorts and label gaps
without submitting jobs. The check rejects a same-step repeat or a new median more than 2%
from its nominal value.

```bash
python -m data_mixing.r2_anneal --experiment c06sweep --check-spacing
python -m data_mixing.r2_anneal --experiment c06sweep2 --check-spacing
```

Omit `--check-spacing` to submit the selected order. By default its three arms can run in
parallel. The report and evaluation jobs wait for all three. Only the new models are evaluated.
Each report reads the same-order controls and both earlier spacing runs in place. Those runs
must have completed training and evaluation by the time the respective tables are collected.
In `anneal.tsv`, compare `target_large` at step 27,500 against `minus_B`, `minus_C-rep`,
`minus_C-rep-window` and `minus_C-rep-half`. Check `all` and the other 19 clusters as well.

For each repeat arm, `cohort.json` stores gap statistics and `spacing[arm].seen_labels`.
The latter counts distinct original target label positions seen by each validation and the
midpoint (24,750), including positions seen first in an extra block. Divide by the final count
for coverage. A single document can contribute many positions. Earlier coverage and repeat
gaps can change together, so this sweep alone cannot isolate their causal effects.

### Follow-ups to the [December 16 spacing report](report/2026-12-16/README.md)

Each entry below adds one independent 8-GPU run from step 22,000 through 27,500. All reuse
frozen plans and read existing controls in place. Run a local preview, then check the plans on
Polaris from the repository root in the Megatron environment.

```bash
python -m data_mixing.r2_anneal --experiment c06late --dry-run
for experiment in c06late c06late2 c11long c11long2 c01long c05long c06dose15 c06dose2 c06dose3
do
    python -m data_mixing.r2_anneal --experiment "$experiment" --check-spacing || break
done
```

Omit the check flag to submit a selected experiment. The command checks the controls again in
the CPU preparation job. Each training job has its own report and, wherever the baseline has
benchmark results, its own evaluation. All rows use the same model seed. Order 2 permutes
only the input stream.

| Priority | Experiment | Treatment | Median gap | 5th–95th percentiles |
|---|---|---|---:|---:|
| P0 | `c06late` | Research, change late copies only | 2,752 | 1,376–4,129 |
| P0 | `c06late2` | Same, order 2 | 2,750 | 1,374–4,128 |
| P1 | `c11long` | Code, half-phase | 2,712 | 2,680–2,748 |
| P1 | `c11long2` | Same, order 2 | 2,755 | 2,720–2,789 |
| P1 | `c01long` | QA, half-phase | 2,762 | 2,732–2,770 |
| P1 | `c05long` | Business, half-phase | 2,745 | 2,740–2,751 |
| P2 | `c06dose15` | Research, 1.5× | 915 | 910–919 |
| P2 | `c06dose2` | Research, 2× | 915 | 910–919 |
| P2 | `c06dose3` | Research, 3× | 917 | 910–923 |

The table describes the schedules measured on the frozen orders. A gap counts optimizer steps
between chronologically consecutive appearances of an original target label position. Three
appearances contribute two gaps. The audit splits intervals at each block boundary, accounts for
the one-token lookahead and any buffer wrap, and records coverage and the order hash in
`cohort.json`. All nine treatments have zero same-step repeats.

**P0.** `C-rep-late` starts with the exact `C-rep-half` permutation. Keep the first 85,677 extra
slots fixed and rotate the last 85,677 left by 42,838 blocks. The audit checks every moved block's
last original label against both destinations. Both must come strictly after the original, so
each label's first step is unchanged. The average gap also stays fixed. This tests the timing
of second exposures at fixed first exposures. The learning rate at the second appearance of
an individual label can still change. Use the same-order `C-rep-half` as the primary comparison.

**P1.** Compare the same-order `C-rep-half` against `C-rep` and B. The original code cohort
has validation losses only. Use `c11long2` for the paired code benchmarks. QA block rounding
wraps 1,841 labels into an additional copy. Moving the rotation cut by one block to the nearest
step boundary separates the two extra copies of these labels by one step. Their positions and
multiplicities in the repeat buffer are unchanged.

**P2.** Three appearances cannot each be half a phase apart. Use six equal groups of the 171,354
blocks from the original 2× `extra_rep.npy` for all doses. At 2×, exchange adjacent sixths.
At 1.5×, select every other source block across the full stream and use the same exchange.
At 3×, divide each half into thirds and interleave copies from both other thirds. All consecutive
gaps are between 907 and 926 steps across the three schedules. Each dose retains its own
replacement slots and per-step target counts. The launcher verifies that A, the repeat source
pieces and the target validation files match the 2× plan before reusing its A2 and buffer.

Compare the three new `C-rep-sixth` results relative to A2 and to each dose's B. The old 1.5×
buffer covered only the first half of the target stream. The old 3× buffer cycled at the token
boundary, while the new schedule repeats complete 2× blocks twice. These differences affect
which positions repeat and their context. Comparisons with the old `C-rep` at those two doses
therefore include changes beyond timing.

Read `target_large`, `all` and the available non-target sets from `anneal.tsv`. New paired
benchmark tables include differences from A2, B and C-rep. For P0 use `minus_C-rep-half` in
`anneal.tsv` and `bench.tsv`, and `delta_vs_C-rep-half` in `benchmark_small/scores.tsv`.
