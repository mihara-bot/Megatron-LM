# Pure OMI2 data scaling on Qwen3 R2

From the Megatron-LM checkout on Polaris, preview the full graph, then submit
the missing jobs for seed 1234 to the idle queue.

```bash
python3 -m ladder.margin.run_omi2_scaling --repeat
python3 -m ladder.margin.run_omi2_scaling --repeat --submit
```

The preview lists all 114 jobs, including previously completed jobs. Keep
`logs/qwen3_r2_omi2_scaling_v1/jobs.tsv` in place. With the original 55 jobs
completed, submission adds exactly 60 jobs.

- Train F0, 0R, FR and RR at five sizes, reusing the 25 completed SFT runs.
- Train all nine combinations on 50k examples for ten epochs.
- Export and evaluate each of the 29 new models, then run two CPU reports.

The main report depends on all 45 single-epoch evaluations. The repeat report
only needs the 18 evaluations at 2,500 updates. New report names and output
directories preserve the original five-arm reports. The journal skips
completed and active jobs and retries recorded failures or cancellations.
Check Slurm accounting first if any job is still cancelling.

## Design

The first character is the pretraining margin and the second is the SFT margin.

| Pretraining / SFT | Zero | Forward | Reverse |
| --- | --- | --- | --- |
| Zero | 00 | 0F | 0R |
| Forward | F0 | FF | FR |
| Reverse | R0 | RF | RR |

Every arm uses SFN, scale 60, norm penalty 0.001 and protocol B including zero.
The nonzero margin magnitude is 0.02. Each seed starts from three verified
TPP50 checkpoints at step 27,500. Four GPUs train each SFT model and a single
GPU exports and evaluates its final checkpoint.

The first 5k, 20k, 50k, 100k and 500k rows of a shared shuffle form nested
subsets. The global batch of 200 gives exactly 25, 100, 250, 500 and 2,500
updates for one epoch. The repeat runs reuse the same 50k subset, reshuffling
after the first epoch. Each run uses one Muon schedule over its full duration
with LR 0.000666667, 3% warmup and cosine decay. Validation always uses the
same 2,000 held-out rows.

Omit `--repeat` for the 45 single-epoch runs only. To run additional seeds
separately, pass `--seeds 2345 3456`.

## Reports

Evaluation covers GSM8K, full MATH and the 154-question HARP split at T=0.6,
top-p=0.95 with 64 samples plus greedy decoding. Look under
`logs/qwen3_r2_omi2_scaling_v1/reports/1234/` for the following results.

- `main-3x3/scaling.png` shows all nine arms. Color encodes pretraining
  and line style encodes SFT.
- Both `main-3x3/` and `repeat-3x3/` include `scores_pct.csv` and
  `contrasts_pp.csv`. For nonzero margins A and B, `interaction_AB` is
  (AB − 0B) − (A0 − 00). The original `interaction` column retains the RF value.
- `repeat-3x3/500k_x1_minus_50k_x10_pp.csv` gives paired percentage-point
  differences for every arm and task. Positive values favor 500k × 1.
  Both runs have 500,000 example presentations and 2,500 updates. The file
  includes both supervised token totals, which can differ slightly.
