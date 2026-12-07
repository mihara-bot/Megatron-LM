# R2 SFT data and margin experiment

All 12 conditions use the no-margin R2 SFN TPP50 pretraining checkpoint at iteration 27500. The three SFT settings are protocol B with no margin, forward 0.02 and reverse 0.02. The original OMI2 500k + Countdown half50k/multi (Countdown rows repeated twice) checkpoints at iteration 8652 and their test results come from the completed matrix and transfer evaluation. The other nine runs start from the same pretraining checkpoint.

## Prepare the training source bundle locally

Run from the repository root with the official short-answer HARP archive, the audited candidate CSV, and the frozen v2 pilot/test data.

```bash
python3 -m ladder.margin.prepare_transfer_sources \
  --harp-zip /path/to/HARP.zip \
  --candidates logs/r2_sfn_5x5/harp_multisolution_candidates.csv \
  --held-out logs/r2_sfn_5x5/transfer_data_v2 \
  --output logs/r2_sfn_5x5/r2_transfer_sources_v1
```

The bundle contains two distinct reference writeups per eligible HARP question. Both have a normalized final box matching the gold answer. Filtering uses the original four subjects, source identifiers, normalized problem text and a 0.9 sequence-similarity check against pilot/test. These checks address identifiable duplicates. Writeup counts alone cannot establish distinct mathematical strategies or exclude exposure during pretraining.

Each of 4,096 training boards supplies two uniformly sampled distinct shortest paths. The fresh evaluation split contains 160 separately generated boards. All boards use the existing four solution-count strata and are disjoint by layout from the v2 pilot and test. Training, fresh evaluation and the original held-out files are fingerprinted in the manifest.

## Prepare and run on Polaris

Sync the generated **data directory** to `/fast/users/zhuangxinlin/data/r2_transfer_sources_v1`. The cluster obtains code by Git pull. Run the launcher from the repository root. Its default invocation prints the full dependency graph.

```bash
python3 -m ladder.margin.run_transfer_factorial
python3 -m ladder.margin.run_transfer_factorial --submit
```

One CPU job materializes all three mixtures against the historical SFT parquet and tokenizer. Per epoch it places the grid rows once and the HARP rows four times, using disjoint replacement slots shared with the combined arm. For each added task it removes OMI2 and Countdown rows in proportion to their original counts and balances supervised token lengths. The preparation verifies the historical token count and enforces a 0.1% tolerance on consumed response-plus-EOS tokens. Input prompt lengths can change. The generated manifest records actual counts and budgets. All arms use the same example order, validation parquet, global batch of 312, three epochs and training schedule. The 9 SFT jobs each request 4 GPUs, the 12 evaluation jobs each request one GPU, using the account's default QoS.

The original 160-question test for each task and the fresh 160-question grid test use the same decoding budget of 64 samples plus greedy, temperature 0.6, top-p 0.95 and seed 1234. The baseline evaluation jobs only generate results for the fresh grid test. If a job fails, rerun the launcher after its failed dependency chain has settled. The submission journal lives under `logs/r2_transfer_factorial_v1/jobs.tsv`.

## Read the comparison

The final CPU job writes `comparison.csv` and `comparison.pdf` under `logs/r2_transfer_factorial_v1`. Grid coverage averages the fraction of all optimal paths recovered per board. The conditional different-path probability compares two correct draws on boards with at least four correct responses in each of the three margin settings. The CSV also gives this estimate on the intersection across all 12 models for comparisons between mixtures. An empty probability means the eligible set was empty.

HARP pass@k uses final answers. For strategy diversity, `harp_review/review.jsonl` pools four answer-correct responses per model on each jointly eligible question. Reviewers assign the same strategy label to equivalent methods within a question and mark unsound reasoning `INVALID`. Keep the model key separate until annotation is complete. Then run:

```bash
python3 -m ladder.sft.eval.harp_strategy_review score logs/r2_transfer_factorial_v1/harp_review
```
