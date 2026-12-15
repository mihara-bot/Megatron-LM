# Countdown Zero-RL

Measure whether the pretraining margin affects how often GRPO reproduces a known correct
expression or discovers a new one. Compare Llama3 R2 SFN d0, Forward 0.02/0.05 and Reverse
0.02/0.05 at TPP50 step 27,500. All arms train directly from pretraining with RL margin 0.

## New study on Polaris

Run from the Megatron checkout in the same environment as [the GSM8K pilot](../README.md).
The default account paths, tokenizer, Megatron venv and vLLM venv come from
[run_zero_rl.py](../run_zero_rl.py). The launcher checks the five starting checkpoints,
their HF exports and both Countdown evaluation sets before submitting. Use
`--data-root`, `--out-root` and `--qos` to override the data, checkpoints and queue.

```bash
python -m ladder.rl.run_zero_countdown --name v1
python -m ladder.rl.run_zero_countdown --name v1 --submit
# Resume failed jobs with the same inputs and journal
python -m ladder.rl.run_zero_countdown --name v1 --submit --retry-failed
```

The first command only prints the graph. The study directory is
`logs/zero_countdown/<name>/`. It holds `jobs.tsv`, logs, the generated `data/`, `scan/`,
`summary.csv`, `plan.json` and `results/`. Runs live under
`<out-root>/rlvr/zero_countdown/<name>/<arm>/`. Choose a new name for a changed study.
The launcher uses the shared Slurm journal and requires successful parent jobs.

1. **Prepare** builds three disjoint pools with deterministic order. The probe has 256
   problems and the test has 512. Each ordered triple has a single-solution target and a
   two-solution target. A second triple reverses the targets in each four-problem block.
   Both strata have the same target histogram. Exclude the two official test sets by
   sorted operands and target. All splits use distinct triples across splits.
2. **Scan and base** each use one GPU per arm. Scan temperatures 0.3, 0.5, 0.7, 0.9 and
   1.0 on the probe only. Evaluate the untouched test problems at T=0.7. Each problem
   gets 64 samples with top-p 1 and at most 256 new tokens. The test also gets greedy.
3. **Collect and smoke** choose one fixed training temperature per arm, then verify four
   updates on one GPU with high-signal d0 probe problems at T=0.5. Smoke weights never
   initialize training. For peak mix@8 `b`, keep temperatures with mix@8 at least
   `max(0.5*b, min(0.01, 0.8*b))`. Minimize the range of mean sampled token NLL, breaking
   ties by higher minimum then higher total mix@8. An all-zero arm stops selection.
   The plan flags selected arms below 1% mix@8. This procedure permits residual entropy gaps.
4. **Train** uses four GPUs per arm, up to 20 GPUs total. Each run uses seed 1234,
   constant Adam LR 1e-6, 1,024-token context, and 2,000 steps of 16 problems × 8 answers.
   Each of four epochs visits the same 7,750 single-solution and 250 two-solution problems.
   Uniform-reward groups stay in the batch to keep the question order and sampling budget
   aligned. Track the number of mixed groups separately. The native policy and rollout use
   the same temperature. Online validation runs every 100 steps, saves every 50 steps,
   with every 500th checkpoint retained.
5. **Post and report** use one GPU per arm for export and evaluation, then CPU aggregation.
   Compare steps 0, 500, 1,000 and 2,000 at T=0.7 and each arm's training temperature.
   Seeds are 5678 plus the step. The two temperatures share results when identical.

## Read the results

The last box must contain a valid expression using all numbers once. A boxed target with
a correct expression elsewhere receives no reward. The [solver](../../sft/countdown/countdown_solver.py)
enumerates rational solutions and merges equivalent orderings and groupings.

- `baseline.csv` compares answers scored against their own target and the paired target.
  `net1_pp` is the difference in percentage points. Other rates are fractions.
- `anchors.csv` freezes the union of classes found in the first 32 draws of the five
  untrained models, separately for fixed and per-arm temperatures. The remaining 32
  untrained draws provide the resampling control. Use the last 32 draws at each checkpoint
  to estimate gains. A class absent from the anchor may still be reachable before training.
- `questions.csv` and `summary.csv` report known-class replay probability gain,
  first-solution and second-solution discovery gains, conditional diversity and coverage
  under a 4,096 generated-token cap. The latter counts only complete draws within the cap.
- `paired.csv` gives left minus right. Class 0 pools both strata. The common replay
  comparison uses classes found by both arms. Approximate 95% intervals cluster on matched
  blocks and are suppressed below 20 blocks. They do not measure training-seed variance.
- `train_visits.csv` and `train_epochs.csv` track discoveries and replay over repeated
  visits. Each trace line records position, problem ID, canonical solution or null, box flag
  and finish reason. After a restart the latest segment supplies replayed positions.
  The full report rejects incomplete groups.

## Reproduce the December 15, 2026 study

The original jobs 9699–9703 used standalone scripts at Megatron revision `e337b320b9`.
Their data and checkpoints remain in their original directories. The new launcher uses
a separate journal and will start a fresh study with `--submit`. To rescore existing runs
without submitting jobs, use the following commands on Polaris.

```bash
study="$HOME/zero_countdown_std_20261215_1943"
runs="$HOME/ckpts/rlvr/cdz_20261215_1943"
# Fixed-temperature baselines only
python -m ladder.rl.zero_countdown.report --data-dir "$study/study" --runs "$runs" \
    --output logs/zero_countdown/recheck/baseline
# After all per-arm evaluations and traces are complete
python -m ladder.rl.zero_countdown.report --data-dir "$study/study" --runs "$runs" \
    --plan "$study/plan.json" --output logs/zero_countdown/recheck/full
```

| Arm | Original train job | Training T | Probe mix@8 | Test problems solved at step 0, T=0.7, out of 512 |
| --- | --- | --- | --- | --- |
| d0 | 9699 | 0.7 | 3.35% | 54 |
| f005 | 9700 | 1.0 | 2.22% | 17 |
| r005 | 9701 | 0.5 | 0.28% | 8 |
| f002 | 9702 | 1.0 | 0.78% | 9 |
| r002 | 9703 | 0.7 | 2.03% | 37 |

The original selected entropy range was 0.315 nats/token. No arm found both solutions
on a test question at T=0.7 before training. Report sparse subsets with their sample sizes.

## Local checks

```bash
python -m pytest -q ladder/tests/test_zero_countdown.py -p no:cacheprovider -o addopts=""
python -m ladder.rl.zero_countdown.data --output logs/zero_countdown/recheck/data \
    --exclude "$HOME/data/countdown/test_tinyzero_1024.jsonl" "$HOME/data/countdown/test_multi_1024.jsonl"
```

The data generator also accepts one JSONL file combining those two sets. Generated data,
checkpoints, raw answers and Slurm logs stay outside the source package.
