# Qwen3 R2 pretraining repetition, block shuffle and random documents

## Random documents at 5%, 10%, 20% and 30%

Use `--random-docs` for all four conditions or `--conditions randdoc5 randdoc20`
for a subset. The existing defaults and historical clean reference stay unchanged.

```bash
# From the repository root. Preview without submitting.
python3 -m ladder.margin.run_pretrain_data --random-docs
# On Polaris, check the frozen inputs before submitting the full 3 × 3 matrices.
python3 -m ladder.margin.run_pretrain_data --random-docs --check
python3 -m ladder.margin.run_pretrain_data --random-docs --submit
# Separately evaluate only ready random-document Base checkpoints.
python3 -m ladder.margin.run_pretrain_data_eval --random-docs --submit
```

Each rate is the probability of selecting a **source document**. For each
selected document, replace every ordinary token with an independent uniform
draw from Qwen3 IDs 0 through 151642. Keep all special tokens (including EOD)
in place. Document lengths, packing, sample order and the TPP50 budget stay
fixed. The realized fraction of changed tokens depends on document lengths,
special tokens and chance matches. The transformation precedes the next-token
shift and applies to both main and decay. Validation and SFT stay clean.

Seed 1234 and the source document ID determine selection and content.
The 5% set is a subset of 10%, then 20%, then 30%. Shared documents have
identical replacements across rates and margin directions. Reads seek to the
document offset so adjacent packed samples agree on their shared token.

The full sweep has 100 Idle jobs across four conditions. It trains 12 main
and 12 decay jobs, then 36 SFT runs, 36 generation evaluations and 4 reports.
Use `--sft-zero-only` with `--random-docs` to restrict SFT to 00, F0 and R0.
The separate Base launcher scans up to 24 checkpoints on the shared ladder.
Rerun it as more checkpoints finish.

## Base checkpoint evaluation on the shared ladder

Use the base evaluator from a checkout that contains this launcher. It runs
the [18-task main suite](../EVAL.md) on the pretrained weights before SFT.
The default batch is fixed at 19 checkpoints, independent of training progress.

| Data | Main at 22,000 | TPP50 at 27,500 |
| --- | --- | --- |
| clean | 0, F, R | 0, F, R |
| rep10 | 0, F, R | 0, F, R |
| noise30 | 0, F, R | 0, F, R |
| noise10 | F | — |

Main is the stable endpoint before decay. TPP50 follows another 5,500
updates. Each job selects one exact tag and iteration, checks the HF export
against Megatron, and evaluates on one GPU under
`polaris_std_shared_scaling_ladder`. For clean Main, three CPU jobs restore
only the archived Main subtrees into the data experiment directory. Each
GPU job waits for its own restore to succeed. Clean TPP50 reuses the three
validated HF exports under `~/ckpts/runs/`.

```bash
source ~/envs/megatron/bin/activate
python -m ladder.margin.run_pretrain_data_eval          # preview
python -m ladder.margin.run_pretrain_data_eval --check  # read-only input checks on Polaris
python -m ladder.margin.run_pretrain_data_eval --submit
```

Add `--all-ready` to scan all twelve conditions, including later completions.
The scan skips intermediate steps. All modes reuse verified results and
share the same Slurm journal. Repeat the submission command after a failed
job to retry it. An existing result with a different model, partial data
or missing metrics stops the check so that it can be inspected first.

All checkouts use `~/Megatron-LM-mdv1/logs/pretrain_evals/` on Polaris so
the first ten base evaluations stay visible. Look under
`<run>/<tag>_iter<step>_main/results.json` for scores, `summary.jsonl` for
the combined results, and `mdv1-jobs/` for logs and `jobs.tsv`. The earlier
SFT evaluations under `logs/qwen3_r2_margin_data_v1/evals/` are separate.

## Follow-up with zero SFT margin

From the updated Megatron-LM checkout on Polaris, preview the jobs, check
the frozen inputs, then submit to the idle queue.

```bash
python3 -m ladder.margin.run_pretrain_data --sft-zero-only
python3 -m ladder.margin.run_pretrain_data --sft-zero-only --check
python3 -m ladder.margin.run_pretrain_data --sft-zero-only --submit
```

This selects `rep2 rep5 rep20 noise10 noise50`. Each condition compares
`00`, `F0` and `R0` with the pretraining margin on the left and protocol B
SFT margin fixed at zero on the right. Clean, `rep10` and `noise30` already
have these results. The five new conditions add 15 pretraining endpoints
(432,537,600,000 input positions), 15 SFT runs and 15 evaluations.

Each condition has 13 jobs, for 65 in total. Three stable jobs feed three
TPP50 branches, then three SFTs and three evaluations. A CPU report waits
only for those three evaluations and writes `scores_pct.csv` (9 rows) and
`contrasts_pp.csv` (36 rows) under
`logs/qwen3_r2_margin_data_v1/reports/<condition>/sft0/`. The contrasts
are R0−F0, R0−00 and F0−00. To run a subset, add e.g.
`--conditions rep2 noise10` while keeping `--sft-zero-only`.

## Full 3 × 3 matrix

Omit `--sft-zero-only` for the original nine arms per condition.

```bash
python3 -m ladder.margin.run_pretrain_data
python3 -m ladder.margin.run_pretrain_data --check
python3 -m ladder.margin.run_pretrain_data --submit
```

The default is `rep10 noise30`. To expand a follow-up condition to all
nine arms, use e.g. `python3 -m ladder.margin.run_pretrain_data --conditions rep5`.
Add `--submit` in the same checkout to reuse the recorded training and
evaluation jobs. Each mode has a separate report job and output directory.
Repetition and noise are independent experiments. Both use historical clean results.

## Frozen control

Seed 1234 uses the original ClimbMix v1 m1 GPTDataset cache and the pure
[OMI2 scaling](omi2_scaling.md) 500k × 1 split. Both `--check` and `--submit`
verify all six historical train/valid index files and the train/valid Parquet
hashes, check metadata, and require all nine historical baseline arms under
`/fast/users/zhuangxinlin/Megatron-LM/logs/qwen3_r2_omi2_scaling_v1/reports/1234/main-3x3/`.
The cluster checkout containing the new code may be a separate worktree.

Megatron includes the corpus and tokenizer paths in its dataset cache keys.
`--check` is read-only. On first submission, the runner copies the frozen
indices from `~/ckpts/data_cache/` into a private cache under
`~/ckpts/qwen3_r2_margin_data_v1/data_cache/` (about 0.94 GB). It updates
the descriptions for the `/fast/public` paths and verifies the copies
before any job is queued. Later submissions verify and reuse this cache.

The 55,000-step index defines the historical sample order. TPP50 consumes
only its first 27,500 × 256 packed samples of length 4,096, or 28,835,840,000
input positions. The stable job ends at step 22,000. The branch resumes with
optimizer state for 5,500 steps of decay. No epoch restarts the LR schedule.
Both jobs use two nodes with eight GPUs each. Validation stays clean.

| Condition | Samples per pass | Passes | Positions per pass |
| --- | ---: | ---: | ---: |
| historical, noise10/30/50, randdoc5/10/20/30 | 7,040,000 | 1 | 28,835,840,000 |
| rep2 | 3,520,000 | 2 | 14,417,920,000 |
| rep5 | 1,408,000 | 5 | 5,767,168,000 |
| rep10 | 704,000 | 10 | 2,883,584,000 |
| rep20 | 352,000 | 20 | 1,441,792,000 |

- Repetition replays a nested prefix of **packed samples**, with a new
  deterministic permutation after each pass. The immutable native shuffle
  index is copied in memory. This does not deduplicate text across documents.
- Noise A selects document-aligned 128-token windows with probability 10%,
  30% or 50%. Selected windows shuffle 32 intact four-token blocks. Windows
  containing Qwen3 special/added tokens and incomplete tails stay intact.
  Rates are nested and refer to eligible windows, not changed labels.
  Reading the same document slice regenerates the same window before the
  next-token shift, even across packed sample boundaries. No corpus copy is
  written. Document windows can span a sample boundary, so a partial view
  need not preserve the token histogram of that individual packed sample.
- SFN scale 60, penalty 0.001, Muon. Each condition has three pretraining
  directions (F/0/R, magnitude 0.02 or zero). Each endpoint feeds one
  protocol B SFT in the follow-up or three in the full matrix (4 GPUs,
  GBS 200, 2,500 updates, 156,853,144 supervised tokens per run). Each
  SFT feeds a one-GPU export and evaluation. GSM8K, full
  MATH and HARP use 64 samples at T=0.6, top-p=0.95 and greedy decoding.

## Jobs and outputs

The original full matrix has 50 jobs, including two CPU reports. Each report waits
for its own nine evaluations. Checkpoints and TensorBoard logs are under
`/fast/users/zhuangxinlin/ckpts/qwen3_r2_margin_data_v1/{runs,sft}/`.
Keep `logs/qwen3_r2_margin_data_v1/jobs.tsv` in this checkout. The shared
submission helper skips recorded active/completed jobs and retries failed or
cancelled jobs. Wait for invalid dependencies to finish cancelling before
retrying. No checkpoint cleanup is scheduled.

Under `logs/qwen3_r2_margin_data_v1/`, see `evals/` and the full matrix at
`reports/<condition>/{scores_pct,contrasts_pp}.csv`. For each metric and SFT
direction, the contrasts report R−F, R−0, F−0 in percentage points. The
interaction is the new contrast minus the historical clean contrast. For
example, a positive R0−F0 interaction means R gained relative to F. Check
the sign of the new contrast separately for an actual reversal.

## 48-hour follow-up on Polaris

Use the same shared checkout as the first sweep (`~/Megatron-LM-mdv1`) and
keep its logs. From the repository root, preview first. The preview columns
are job, successful parents, previous Idle job, environment and command.

```bash
python3 -m ladder.margin.run_margin_48h
python3 -m ladder.margin.run_margin_48h --check
```

The preview is offline. The read-only cluster check verifies the original
corpus, frozen sample indices, OMI2 split and historical scores, checks the
parent trackers and checkpoint files and prints storage availability.
Allow about 0.6 TiB plus export and temporary space. Check free inodes.
After the reviewed revision is on Polaris, submit explicitly.

```bash
python3 -m ladder.margin.run_margin_48h --submit
```

Keep `logs/qwen3_r2_margin_48h/jobs.tsv`. Rerun the same command after
failed dependencies finish cancelling to resume submission. It skips jobs
recorded as active or completed. The prefix is `m48-`. Keep the checkout
and scripts unchanged while the graph is active.

| Phase | Inputs | New pretraining endpoints | Positive SFTs in the wave |
|---|---|---:|---|
| A | rep20, clean, noise50 at 22k with 0, decay with F and R | 6 | Historical rep20 and noise50, 0F |
| B | Same conditions at 22k with F, decay with 0 and R | 6 | Historical rep20 and noise50, FF |
| C | Same three conditions, F and R throughout, INIT_SEED 2345 | 6 | Historical rep20 and noise50, RF |
| D | rep10-fixed30 and rep10-refresh30, F and R throughout | 4 | Both A endpoints for rep20 and clean |

Each new endpoint also gets a zero-margin SFT. A/B retain the parent's
optimizer and data position. The first branch load uses BRANCH_PARENT
at 22,000 steps and subsequent resumes use the child tpp50 directory.
C changes only weight initialization. All four phases keep SEED=1234,
the historical sample indices and OMI2 500k × 1 protocol B.
D replays the rep10 prefix and applies noise30 to the same windows in
every pass. Both variants match on pass one. Refresh changes only the
block permutation on later passes, keyed by absolute sample position,
document and window. Validation stays clean.

The Standard QoS runs two 16-GPU jobs per pair or eight 4-GPU SFTs.
The 64 training jobs include 10 stable stages, 22 decay stages and
32 SFTs. A failed training wave blocks the next wave. The 48 hours
are a planning estimate, not an automatic cancellation time.

Idle runs up to eight single-GPU evaluations. Each waits for its model
with afterok and for the previous evaluation in its lane with afterany.
Training never waits for Idle. The 46 base jobs cover 14 historical gaps
(skipped if already complete), 10 stable checkpoints and 22 endpoints.
The 32 SFT evaluations use GSM8K, full MATH and HARP. Checkpoints live
under the existing qwen3_r2_margin_data_v1 output root, with new pretraining
names containing _m48_. Keep the original pretrain_evals and
qwen3_r2_margin_data_v1/evals directories.

After the evaluations finish, run
`python3 -m ladder.margin.run_margin_48h --report` to validate and collect
`base.csv` (native scores, including BPB) and `sft_pct.csv` (percent)
in the journal directory. This command does not schedule work.
