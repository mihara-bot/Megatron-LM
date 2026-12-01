# data_mixing: mixed pretraining text, then Megatron data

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
  minus its last 5M tokens (`val/<group>`, the same sets as m1_200b). About 347.4B Llama-3 tokens, each
  document once, in stream order: the first `train_docs_50B` documents of each cluster prefix are the v1 50B
  training documents.
- **Source:** `gvlassis/ClimbMix` at commit `15905979e830` (2025-05-11), 3313 parquet files, 962.8 GB, downloaded
  with `hfd.sh` through hf-mirror.com. `check` compares every file's size and sha256 with the repository listing;
  `plan` then checks every cluster's rows and text bytes against the reference, i.e. the same download as orion's.
- **Disk** (`/fast` is shared; look at `df -h /fast` first):
  - `SRC` (the download): 963 GB.
  - `TEXT` (the pool text): whole source files are **hard links** into `SRC` (`build --link`), so only the cut
    files and the validation sets take space (~1 GB). Deleting `SRC` alone frees nothing while `TEXT` exists.
  - `OUT` per family: ~1.39 TB at 4 bytes/token (Llama-3 and Qwen3 vocabularies need int32). `pool_tokenize.py`
    tokenizes and merges one cluster at a time, largest first, and deletes its pieces once the merged prefix
    passes its checks, so the transient is one cluster (c12: ~0.3 TB pieces + ~0.3 TB merged), not the pool.
    It stops before a cluster that would leave less than `MIN_FREE_GB` (100) free.
  - After every needed family is tokenized, `SRC` and `TEXT/train` together can be deleted (~963 GB); the text is
    reproducible from the pinned revision, should another tokenizer be needed later.

```bash
cd Megatron-LM && source /fast/users/zhuangxinlin/envs/megatron/bin/activate
mkdir -p /fast/users/$USER/runs
# 1. login host (needs internet; resumable: run it again after an interruption), then sizes + sha256 of every file
nohup bash data_mixing/pool_polaris.sh download > /fast/users/$USER/runs/climbmix-download.log 2>&1 &
# 2. CPU jobs
STEP=test sbatch data_mixing/pool_polaris.sbatch                               # tests, minutes
STEP=text sbatch --job-name=pool-text data_mixing/pool_polaris.sbatch          # plan + build --link + verify
FAMILY=llama3 bash data_mixing/pool_polaris.sh dry_run                         # order and disk estimate, instant
FAMILY=llama3 STEP=tok sbatch --job-name=pool-llama3 data_mixing/pool_polaris.sbatch   # tokenize + report
FAMILY=qwen3  STEP=tok sbatch --job-name=pool-qwen3  data_mixing/pool_polaris.sbatch   # when the disk allows
```

- **Output (`OUT`):** `clusters/cluster_XX.{bin,idx,json}` (one prefix per cluster), `val/all/val`,
  `val/<group>/val`, `manifest_*.json` (one per tokenize run), `report.json`.
- **Checks** (`report`): every planned file tokenized with exactly its documents and bytes; every cluster prefix
  holds its pieces' documents and tokens; `val/all` byte-identical to the v1 tokenized `val_all`.
  `pool_tokenize.py` already checked each prefix's `.idx` header and `.bin` size before deleting the pieces.
- **Training:** `report` prints `TRAIN_DATA` for the m1 mixture (`"w1 $DATA_ROOT/clusters/cluster_01 ..."`, the m1
  token shares) and the validation sets. BlendedDataset reads a cluster more than once when the mixture asks
  for more than it holds (m1 at 200B: c15 ~3.3 passes, ~23B repeated tokens, as in m1_200b).
- **Resuming:** every step can be re-run. `pool_tokenize.py` skips clusters whose prefix passes its checks and
  resumes an interrupted cluster from its finished pieces. `SOURCES=14,15` limits a run to some clusters.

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
python data_mixing/tests/test_polaris_tools.py  # stdlib: verify_files, report_tokenized (mix, pool), pool_tokenize
                                                #   checks, check_download
python data_mixing/tests/test_parquet_e2e.py    # pyarrow + numpy: plan/build/verify/resume on synthetic parquet,
                                                #   mix and pool (hard links, same validation sets)
DM_TOKENIZER=/path/to/tokenizer python data_mixing/tests/test_parquet_e2e.py   # + tokenize/merge/report (mix);
                                                #   pool_tokenize read back token by token, resume, disk stop (pool)
```

On Polaris, `FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch` (or `STEP=test sbatch
data_mixing/pool_polaris.sbatch`) runs all of them in the Megatron environment, including the real tokenize;
the log ends with `all data_mixing tests passed`. All of them also run under pytest
(`-p no:cacheprovider -o addopts=""`).
