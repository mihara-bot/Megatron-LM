# Pure OMI2 data scaling on Qwen3 R2

Run from the Megatron-LM checkout on Polaris. The default command previews the graph.

```bash
python3 -m ladder.margin.run_omi2_scaling
python3 -m ladder.margin.run_omi2_scaling --submit
```

Seed 1234 uses 55 idle jobs. One prepares OMI2 and three restore verified TPP50
checkpoints at step 27,500 from OSS. Each of 25 four-GPU SFT runs feeds one
single-GPU export and evaluation job. The last CPU job validates and plots all results.
The submission journal at `logs/qwen3_r2_omi2_scaling_v1/jobs.tsv` tracks dependencies.
Repeating the same submission retries failed or cancelled jobs and skips recorded
successful and active jobs. Check Slurm accounting first if any job is still cancelling.

| Arm | Pretraining | SFT |
| --- | --- | --- |
| 00 | zero | zero |
| 0F | zero | forward |
| FF | forward | forward |
| R0 | reverse | zero |
| RF | reverse | forward |

All arms use SFN, scale 60, norm penalty 0.001, and protocol B including zero.
The nonzero margin magnitude is 0.02. Each seed defines one shuffled training
order. The first 5k, 20k, 50k, 100k and 500k rows form nested subsets shared
across arms. Validation always uses the same 2,000 held-out rows.
The global batch of 200 gives exactly 25, 100, 250, 500 and 2,500 updates.
Each run has a separate one-epoch Muon schedule with LR 0.000666667,
3% warmup and cosine decay. Different sizes therefore change both data and compute.

Evaluate GSM8K, full MATH and the existing 154-question HARP split at T=0.6,
top-p=0.95 with 64 samples plus greedy decoding. Under
`logs/qwen3_r2_omi2_scaling_v1/reports/1234/main/`, see `scaling.png`,
`scores_pct.csv` and `contrasts_pp.csv`. Compare RF against 0F and FF first.
The interaction is (RF − 0F) − (R0 − 00). Each seed is reported separately.

Optional extensions reuse the journal. Add `--seeds 2345 3456` for two more paired
replications. Add `--repeat` for five 50k × 10 runs with reshuffling each epoch.
The repeat report compares them to 500k × 1 at equal updates and example count.
Response token counts can differ and are included in the CSV files.
