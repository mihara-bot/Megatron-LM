# Countdown Zero-RL

Measure whether the pretraining margin affects how often GRPO reproduces a known correct
expression or discovers a new one. Compare Llama3 R2 SFN d0, Forward 0.02/0.05 and Reverse
0.02/0.05 at TPP50 step 27,500. All arms train directly from pretraining with RL margin 0.

## Matched 500-step reward ablation

From the repository root, preview the Standard pair or the complete experiment.

```bash
python -m ladder.rl.run_zero_countdown --reward-ablation ab
python -m ladder.rl.run_zero_countdown --reward-ablation abcd
```

Append `--submit` to launch. The full graph waits for the AB report to succeed
before starting the Reverse pair. For manual review, submit AB alone, then extend
the same study with `--reward-ablation abcd --submit --retry-failed`. Keep the
same name, seed and paths. The job journal reuses completed stages.

| Arm | Pretraining | Training reward | Paired target |
|---|---|---|---:|
| A | Standard | contrastive | −1 |
| B | Standard | paired | 0 |
| C | Reverse 0.02 | contrastive | −1 |
| D | Reverse 0.02 | paired | 0 |

A strict hit earns 1. All other misses earn 0. There is no partial reward,
resampling of homogeneous groups or change to GRPO margin. The study writes
both designs from one ordered training split and runs a four-step smoke test for
each reward. All four arms use the original prompt, T=0.7, top-p=1, GRPO seed
1234 by default, 16 prompts × 8 answers per step and 4 training GPUs per arm.
Each arm generates 64,000 training answers. Training saves and retains every
50 steps so steps 100, 250 and 500 are available for export. Plan storage for
ten training checkpoints and three HF exports per arm.

Each starting checkpoint gets one shared step-zero evaluation. All evaluations
use 512 problems × 64 draws plus greedy, with the same seed across arms at
each checkpoint. Under logs/zero_countdown/reward-ablation-500, results-ab
contains the Standard comparison and results contains the full comparison.

- In paired.csv use classes=0. B−A and D−C measure the effect of removing
  the negative reward. C−A and D−B compare pretraining at fixed reward.
  Metrics include net1, both_targets64 and other_pass64. Differences are
  fractions. Multiply by 100 for percentage points.
- In signal.csv each row is cumulative through step 100, 250 or 500.
  mixed_no_hit counts mixed-reward groups without any correct sample.
  zero_positive_share and other_positive_share measure fractions of positive
  answer-level advantage on zero-reward answers and on correct solutions
  beyond sum and multiply-add, respectively. Blank means no positive mass.
  These fractions describe group normalization before token weighting.
- The AB and ABCD discovery anchors use the participating bases. Compare
  discovery gains within a single report. Training records are in train_visits.csv.

## Reverse experiments

From the Megatron-LM root in the Polaris environment, preview the three jobs and their
dependencies with the first command. The second submits them.

```bash
python -m ladder.rl.run_zero_countdown --reverse
python -m ladder.rl.run_zero_countdown --reverse --submit
```

Each arm starts from its own TPP50 base at step 27,500. The default is 4,000 GRPO
updates, eight epochs of 8,000 prompts, seed 1234, 16 prompts × 8 answers per update
and four GPUs per arm. Up to 12 training GPUs can run concurrently. The data order,
optimizer, save schedule and evaluation seeds match `--long --steps 4000`.
Use `--steps 2000` for four epochs or `--seed` for another training seed. Reuse the
same arguments with `--submit --retry-failed` to retry failed stages.

| Run | Pretraining | Rollout T | Demonstrations | Reward for a legal answer missing both targets |
|---|---|---:|---|---:|
| `r002` | Reverse 0.02 | 0.7 | Original | 0 |
| `r005_3num` | Reverse 0.05 | 0.5 | Two three-number examples | 0 |
| `r005_valid` | Reverse 0.05 | 0.7 | Original | +0.1 |

All three give +1 for a strict solution, −1 for a strict solution to the paired
target and 0 for invalid output. The partial reward requires an evaluable boxed
expression using each given number exactly once. A bare answer with a supporting
equation elsewhere gets no credit. Partial credit applies only during training.
The rollout trace adds an eighth field recording a legal answer to neither target.
Group normalization can give a lone +0.1 a large advantage when all other answers
receive zero. Check strict gains and the rate of solving the wrong target alongside reward.

The prompt change keeps the first example and replaces the second four-number
example with `(6 + 2) * 3 = 24`, including a failed attempt. Both example triples
are excluded from all splits. The probe crosses the original and modified prompts
with T=0.5 and T=0.7 on the same Reverse 0.05 base. Compare `r005_valid` and
`r005_3num` at the same temperature in `summary.csv` using `valid1`, `cut`,
`four_number_template`, `pass1` and `signed_mix8`. The rollout temperatures are fixed
in advance. The training comparison for `r005_3num` changes two factors together.
The independent four-step smoke test uses `r005_valid` and calibration pairs
selected by `valid_mix8`, the estimated fraction of groups with differing rewards
under the four-level rule.

Logs and results use `logs/zero_countdown/reverse-4000/`. Checkpoints use
`<out-root>/rlvr/zero_countdown/reverse-4000/`. The default study contains 16 Slurm
stages. Base and every retained multiple of 500 steps are evaluated on the original
and balanced tests. Both tests use 64 samples and a greedy answer per problem.

- In `results/summary.csv` and `results/paired.csv`, use `mode=fixed` and `classes=0`
  for the common original prompt and T=0.7. Check `valid1_gain`, `pass1_gain`,
  `pass64_gain`, `net1_gain` and `four_number_template`. The latter tracks the
  original `(a+b)*(c-d)` pattern regardless of correctness. The additional
  `mode=train` rows use each arm's rollout prompt and temperature.
- `balanced/results/summary.csv` uses the common settings. The additional
  `balanced/three_numbers/results/summary.csv` uses the modified prompt and T=0.5
  for `r005_3num` only. Compare `balanced` and `formula_frequency_part` to check
  whether more frequent formula use also improves target selection.
- In `results/train_epochs.csv`, `positive` counts +1 answers, `negative` counts
  −1 answers, and `partial` counts +0.1 answers. Compare `mixed_steps` with
  `strict_mixed_steps`, which rescored the same draws with partial credit set to zero.

### Compare with the existing Reverse 0.05 control

After both studies finish their post-training evaluations, the following CPU command
regrades saved answers for all three experiments and the existing `r005` arm. It
checks the seed, steps, base path, prompt configurations and dataset before pairing
the original-prompt T=0.7 results. It does not launch a fourth training run.

```bash
study=logs/zero_countdown/reverse-4000
python -m ladder.rl.zero_countdown.report \
    --data-dir "$study/data" --plan "$study/plan.json" \
    --runs "$HOME/ckpts/rlvr/zero_countdown/reverse-4000" \
    --control-study logs/zero_countdown/contrastive-long-4000 \
    --output "$study/vs-control"
```

Read `vs-control/paired.csv` with `right=r005_control` for new arm minus control.
For the balanced test, use `vs-control/balanced/summary.csv` with
`comparison=change_vs` and `control=r005_control` for differences of gains.

## Three-arm long run

Run from the Megatron-LM root in the Polaris Megatron environment. The first command only
previews the graph. The second submits one 2,000-step study.

```bash
python -m ladder.rl.run_zero_countdown --long
python -m ladder.rl.run_zero_countdown --long --submit
```

The study starts **d0, f005 and r005** from their respective TPP50 pretraining checkpoints.
It repeats the contrastive pilot's first epoch in a fresh directory and continues for three
more. Each arm uses four GPUs for training, up to 12 in parallel. All three share the
same prompt order, T=0.7, top-p=1, Adam LR 1e-6, GRPO seed 1234 and zero RL margin.
Each update samples 16 prompts × 8 answers, including groups with uniform rewards.
Each epoch revisits the same 8,000 problems in a new deterministic order, keeping each
pair together. This gives **256,000 training answers per arm** for four epochs.

| Option | Effect |
|---|---|
| `--steps 4000` | Eight epochs, 512,000 training answers per arm. The first four epochs have exactly the same order as the default. |
| `--seed 4321` | Run an independent GRPO seed in a separate directory, keeping data order and evaluation seeds fixed. |
| `--design paired` | Score the alternate target as 0 instead of −1 with the same prompts, schedule and tests. |
| `--submit --retry-failed` | Reuse the same study arguments and journal to retry failed stages. Recovery checkpoints are saved every 50 steps. |

The default study is `logs/zero_countdown/contrastive-long-2000/`, with weights under
`<out-root>/rlvr/zero_countdown/contrastive-long-2000/`. The default name includes the
design, step budget and any nondefault seed. A changed configuration requires a different
name. Jobs run a calibration scan and a separate four-step smoke test before training.
Online validation is every 100 steps. Each training job retains the end of each 500-step
epoch. Once that arm finishes training, one GPU exports and evaluates all retained steps.
Both the original 512 questions and the frozen 512-question balanced diagnostic are
evaluated at step 0 and at every retained step, with 64 samples and one greedy answer
per question. Evaluation seed is 5678 plus the step.

Read the following files relative to the study directory.

- `results/summary.csv` and `results/paired.csv` give levels, changes from each arm's own
  base and pairwise contrasts. Use `classes=0` for both targets together. Check
  `pass1_gain`, `pass16_gain`, `pass64_gain` and `net1_gain` alongside replay and discovery.
  The shared anchor includes only the three participating arms. Rates are fractions.
- `balanced/results/summary.csv` reports percentage points. At each `step`, use
  `comparison=change` or `change_vs` to measure gains over base or the difference of
  those gains. With A = `on_target` and B = `off_target`, the three additive parts of
  pass@1 are `formula_frequency_part` = (A+B)/4, `formula_selection_part` = (A−B)/4 and
  `other_pass1_part` for other correct answers. The `balanced` metric is A−B.
- `results/train_epochs.csv` tracks repeat visits, first and second solutions,
  positive and negative reward counts and `mixed_steps` (steps with at least one
  nonuniform reward group). The Reverse 0.05 pilot had sparse feedback at T=0.7.
  Compare realized signal and support counts before interpreting differences. Intervals
  reflect variation across question blocks within a seed.

To rescore the saved answers and traces on Polaris after the jobs finish, run

```bash
study=logs/zero_countdown/contrastive-long-2000
runs="$HOME/ckpts/rlvr/zero_countdown/contrastive-long-2000"
python -m ladder.rl.zero_countdown.report --data-dir "$study/data" --runs "$runs" \
    --plan "$study/plan.json" --output "$study/results"
python -m ladder.rl.zero_countdown.diagnostic report --study "$study/balanced"
```

## Balanced multiply-add diagnostic

Does the policy select `a*b+c` according to the requested target? In the original test,
all 12 pairs where this formula solves one target put that solution on the larger
target. The new test reverses that association within each of 128 blocks. Each block
has two triples with matching digit widths and the same two targets. The formula
solves the larger target on one triple and the smaller target on the other. Each
prompt shows one triple and one target. All 512 problems have a unique solution.
Targets range from 39 to 96. The triples exclude the two official tests and all
train, probe and test splits from v1 and contrastive.

Run from the repository root. The first command previews the graph. The second
submits the evaluation on Polaris.

```bash
python -m ladder.rl.run_zero_countdown_diagnostic
python -m ladder.rl.run_zero_countdown_diagnostic --submit
```

By default each of `d0 f005 r005` uses one GPU to evaluate two existing HF exports
in sequence, first TPP50 step 27,500 (RL step 0), then `contrastive-500` step 500.
CPU jobs prepare the data and aggregate the scores. Each question gets one greedy
answer and 64 samples at T=0.7, top-p=1. This workflow performs no training or export.
Use `--source-runs` for another directory containing `<arm>/hf/iter_500`. Use a new
`--name` when changing inputs, or `--submit --retry-failed` to retry the same study.

The default study is `logs/zero_countdown_diagnostic/contrastive-500/`. It records the
inputs in `study.json`, job IDs in `jobs.tsv` and completions under `answers/<arm>/s<step>/`.
To regenerate only the frozen questions on CPU with local copies of the official sets, run

```bash
python -m ladder.rl.zero_countdown.diagnostic prepare --study /tmp/countdown-diagnostic \
    --exclude "$HOME/data/countdown/test_tinyzero_1024.jsonl" "$HOME/data/countdown/test_multi_1024.jsonl"
```

For each triple, subtract the rate of producing the formula's solution when asked
for the other target from the rate when asked for the formula's target. The strict
verifier counts equivalent expressions. `larger` and `smaller` group these differences
by the rank of the formula's target. For each rank, `_on_target` and `_off_target`
give the two rates separately. The mean of the two differences, `balanced`, cancels any selection
rule based only on target value. Inspect both directions alongside `greedy_balanced`
and overall `pass1`. A positive balance alone cannot establish general exploitation
or exploration of a second solution.

`results/blocks.csv` contains fractions by block. `results/summary.csv` reports
percentage points with paired 95% intervals over blocks. These intervals reflect
variation across problems within one training seed. `change` is step 500 minus
step 0, and `change_vs` subtracts the control arm's change from the named arm's change.
To rescore the saved answers on CPU, run

```bash
python -m ladder.rl.zero_countdown.diagnostic report --study logs/zero_countdown_diagnostic/contrastive-500
```

## Paired-target experiment

The December 15 models reached 26/256 greedy on the probe. Exactly 26 questions allow
adding all three inputs. From updates 401 through 550 the five models used this rule
for 11,358 of 11,370 strict training hits. The next experiment measures whether a policy
uses the requested target and whether its gains extend beyond common formulas.

Preview each study separately from the Megatron checkout. Append `--submit` on Polaris
to launch a study. Each graph can use up to 20 training GPUs. Run the graphs sequentially
on a 20-GPU allocation.

```bash
python -m ladder.rl.run_zero_countdown --design contrastive --steps 500
python -m ladder.rl.run_zero_countdown --design paired --steps 500
```

These default to separate study names `contrastive-500` and `paired-500`. A 500-step
pilot runs one epoch, exports steps 250 and 500 and scores both against step zero.
Use `--steps 2000` for a fresh four-epoch experiment with two more evaluations at
1,000 and 2,000. Only a multi-epoch run measures replay on repeated training visits.
Use the same name and arguments with `--submit --retry-failed` to retry a failed study.
Changing design or budget requires a separate name.

### Controls

- Both new designs use identical ordered prompts, seed 1234, T=0.7 for every arm,
  the same strict evaluator and the same 256 probe and 512 test questions as v1.
  The scan measures signal at that temperature only. This controls sampling temperature
  across arms while leaving differences in starting entropy and reward density.
- Each update contains eight pairs. Each pair shares the exact same three numbers in
  the same order. The two targets have disjoint operation families. Only the requested
  target appears in each prompt. GRPO normalizes the eight answers to each prompt
  separately. Both members of a pair are processed before the next optimizer update.
- The [sampler](pairs.py) allocates six single/single and two single/double pairs
  per update. An epoch has 4,000 distinct triples, 7,000 single-solution questions and
  1,000 double-solution questions. Operands are distinct integers 2–64, targets 2–96.
  Triples exclude the probe and test. The official exclusions match sorted inputs and
  target. All solutions are checked under both integer and rational arithmetic.
- One single-solution sum and one single-solution multiply-add are scheduled per
  update. Including double-solution questions, 596 of 8,000 training problems allow
  direct addition and 550 allow a multiply-add in some order. V1 had 994 and 296.
  Compare the two new designs to isolate the reward change. V1 also differs in operand
  range, number of solutions, operation frequencies and temperature policy.

| Strict expression in the final box | paired | contrastive |
| --- | ---: | ---: |
| Solves the requested target | +1 | +1 |
| Solves the other target with the same operands | 0 | −1 |
| Anything else, including a bare boxed target | 0 | 0 |

A target-independent policy earns zero expected raw contrastive reward averaged
over a pair. This does not guarantee zero gradient after group normalization.
Abstaining also scores zero. Monitor strict accuracy, missing boxes and length limits
alongside the signed metric. Validation always uses binary correctness for pass@1 and
greedy. The additional online `net1` and `greedy_net1` subtract the fraction of those
same answers that solve the alternate target. Use complete pairs for this comparison.

### Pilot readout

Regrading the existing untrained probe draws at T=0.7 gives the following estimates
of the probability that eight answers have more than one reward value. Each estimate
uses 256 questions with 64 samples each. These are probe estimates before training.

| Arm | Binary mix@8 | Contrastive mix@8 |
| --- | ---: | ---: |
| d0 | 3.35% | 6.16% |
| f005 | 2.43% | 4.42% |
| r005 | 0.29% | 0.39% |
| f002 | 0.46% | 0.55% |
| r002 | 2.03% | 3.73% |

1. Check `train_epochs.csv` for mixed groups, strict hits, signed reward, swap-adjusted
   `net1` and formula counts. Paired traces append a swapped-target flag and the actual
   training reward to the five v1 fields. A mix of −1 and 0 can yield gradients with
   no strict successes. Treat sparse arms with care.
2. On the held-out test, a sum-only rule gets 59/512 and zero net score. Check
   `net1`, `greedy_net1`, `sum1`, `mul_add1` and `other_pass64` at steps 0, 250 and
   500. Use `classes=0` in `summary.csv` and `paired.csv` to pool both target strata
   for net scores. The `other_` subset is defined by the
   solver before sampling. Its 419 questions admit neither a direct sum nor a
   multiply-add. It is used for solution metrics only.
3. Compare Forward with d0 and matched Reverse on `common_replay1_gain`, then
   Reverse with d0 and matched Forward on `first32_gain` and `second32_gain`.
   Check their `other_` counterparts and support counts. In `paired.csv`, the
   Forward-minus-Reverse contrast should be positive for replay and negative for
   discovery under the proposed hypothesis. With one seed these remain pilot comparisons.

## Original v1 study on Polaris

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
  untrained models, separately for fixed and per-arm temperatures when they differ. The remaining 32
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
python -m ladder.rl.zero_countdown.data --design contrastive --output logs/zero_countdown/recheck/data \
    --exclude "$HOME/data/countdown/test_tinyzero_1024.jsonl" "$HOME/data/countdown/test_multi_1024.jsonl"
```

The data generator also accepts one JSONL file combining those two sets. Generated data,
checkpoints, raw answers and Slurm logs stay outside the source package.
