# Qwen3 R2 · pretraining repetition and Noise A

From the Megatron-LM checkout on Polaris, preview, check the frozen inputs, then
submit the first two conditions to the idle queue.

```bash
python3 -m ladder.margin.run_pretrain_data
python3 -m ladder.margin.run_pretrain_data --check
python3 -m ladder.margin.run_pretrain_data --submit
```

The default is `rep10 noise30`. To preview the intermediate conditions use
`python3 -m ladder.margin.run_pretrain_data --conditions rep5 noise10`.
Add `--submit` to submit just those conditions. Other optional levels are
`rep2 rep20 noise50`. These are independent experiments, with no combined
noise and repetition. There is no new clean training job.

## Frozen control

Seed 1234 uses the original ClimbMix v1 m1 GPTDataset cache and the pure
[OMI2 scaling](omi2_scaling.md) 500k × 1 split. Both `--check` and `--submit`
verify the three historical training index files and the train/valid Parquet
hashes, check metadata, and require all nine historical baseline arms under
`/fast/users/zhuangxinlin/Megatron-LM/logs/qwen3_r2_omi2_scaling_v1/reports/1234/main-3x3/`.
The cluster checkout containing the new code may be a separate worktree.

The 55,000-step index defines the historical sample order. TPP50 consumes
only its first 27,500 × 256 packed samples of length 4,096, or 28,835,840,000
input positions. The stable job ends at step 22,000. The branch resumes with
optimizer state for 5,500 steps of decay. No epoch restarts the LR schedule.
Both jobs use two nodes with eight GPUs each. Validation stays clean.

| Condition | Samples per pass | Passes | Positions per pass |
| --- | ---: | ---: | ---: |
| historical, noise10/30/50 | 7,040,000 | 1 | 28,835,840,000 |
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
  directions (F/0/R, magnitude 0.02 or zero). Each endpoint feeds three
  protocol B SFTs (4 GPUs, GBS 200, 2,500 updates, 156,853,144 supervised
  tokens) and each SFT feeds a one-GPU export and evaluation. GSM8K, full
  MATH and HARP use 64 samples at T=0.6, top-p=0.95 and greedy decoding.

## Jobs and outputs

The default graph has 50 jobs, including two CPU reports. Each report waits
for its own nine evaluations. Checkpoints and TensorBoard logs are under
`/fast/users/zhuangxinlin/ckpts/qwen3_r2_margin_data_v1/{runs,sft}/`.
Keep `logs/qwen3_r2_margin_data_v1/jobs.tsv` in this checkout. The shared
submission helper skips recorded active/completed jobs and retries failed or
cancelled jobs. Wait for invalid dependencies to finish cancelling before
retrying. No checkpoint cleanup is scheduled.

Under `logs/qwen3_r2_margin_data_v1/`, see `evals/` and
`reports/<condition>/{scores_pct,contrasts_pp}.csv`. For each metric and SFT
direction, the contrasts report R−F, R−0, F−0 in percentage points. The
interaction is the new contrast minus the historical clean contrast. For
example, a positive R0−F0 interaction means R gained relative to F. Check
the sign of the new contrast separately for an actual reversal.
