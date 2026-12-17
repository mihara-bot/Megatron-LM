# Countdown GRPO on the ladder

The [Zero-RL experiment report](report/zero_rl.md) covers the pretraining margin
experiments on GSM8K and Countdown, their results, and recommended next steps.
Earlier snapshots and supporting data are available for
[Countdown](report/2026-12-17/report.md) and [GSM8K](report/2026-12-13/report.md).

## Countdown Zero-RL from R2 SFN pretraining

`python -m ladder.rl.run_zero_countdown --reverse` previews the three
[Reverse experiments](zero_countdown/README.md#reverse-experiments) for 4,000 steps each.
Add `--submit` to run them on Polaris. The existing Reverse 0.05 control can be reused offline.

`python -m ladder.rl.run_zero_countdown --long` previews a fresh 2,000-step comparison of
d0, Forward 0.05 and Reverse 0.05. Add `--submit` to launch on Polaris. The
[long-run guide](zero_countdown/README.md#three-arm-long-run) covers the 4,000-step
option and the original and balanced tests at every epoch boundary.

`python -m ladder.rl.run_zero_countdown --design contrastive --steps 500` previews
the five-arm paired-target pilot. Use `--design paired` for the binary-reward control.
The [experiment guide](zero_countdown/README.md) covers both designs, the December 15
reproduction (`--design v1`), and scoring repeated versus newly discovered solutions.
All five runs use the two-example Countdown prompt, no SFT, and zero RL margin.

Use the [balanced multiply-add diagnostic](zero_countdown/README.md#balanced-multiply-add-diagnostic)
to evaluate the existing step 0 and 500 HF checkpoints on 512 new questions.

## Qwen3 R2 replication on Polaris

From the repository root, `python -m ladder.rl.run_qwen3_r2` prints the dependency graph.
Adding `--submit` submits it to `polaris_std_zhuangxinlin` and journals job IDs in
`logs/qwen3_r2_countdown_grpo/jobs.tsv`. Repeating the command reuses those IDs.
After a failed job and cancellation of its dependent jobs, use `--submit --retry-failed`
to resume from the saved checkpoints.

| Stage | Input and measurement |
| --- | --- |
| SFT data and training | Plain Qwen3 R2 Muon `lr4e-3/tpp50` at step 27,500. The Llama R2 mixture builder reads OMI2 500k and Countdown half50k/multi, doubles the Countdown training rows, and prepares three epochs with the Qwen tokenizer. The manifest records any exclusions. Four GPUs, Muon SFT LR 0.000666667 and 312 examples per step match the Llama comparison. The row count after tokenization determines the SFT step count. |
| SFT reference | Eight samples on the first 256 questions of the shared RL validation split yield pass@1 and pass@8 before GRPO. A separate four-GPU, 12-update native probe exercises the signed margin, EOS, backward pass, validation, and checkpoint. |
| GRPO | After both checks succeed, each of the three margins (0, +3, −3) starts from the same SFT checkpoint on four H200s. With 257,401 training questions, 16 prompts × 8 answers per update gives 16,088 updates, wrapping seven prompts in the last update. Adam LR 1e-6, seed 1234, temperature 1, top-p 1, zero KL penalty, and a 512-token total context follow the Llama run. |
| Evaluation | Every 250 updates the native engine evaluates the same 256 validation prompts. TensorBoard includes sampled pass@1, greedy accuracy, generated token counts by correctness, length-limit rate and missing-box rate. Each arm saves a rolling recovery checkpoint every 2,000 updates and a final checkpoint. |
| Final comparison | Each verified final checkpoint is exported with a Megatron/HF logits check and evaluated in the separate vLLM environment. Each TinyZero and Countdown multi test question gets 32 samples at the training temperature and total context limit. The summary includes pass@1/2/4/8/16/32 and mean distinct canonical correct equations per question, including zero for unsolved questions. |

The SFT reference results are under the SFT run's `countdown_eval/step0`. Final results
are under each GRPO run's `countdown_eval/final`, alongside its `tb` and `ckpt`
directories. The per-completion JSONL includes the problem index, sampled answer,
generated token count, verifier result and finish reason for paired comparisons.

## Llama3 R1 presets

Run from the Megatron-LM root in the Megatron environment. The recipe starts from the
plain Llama3-R1 Countdown multi-solution SFT checkpoint (protocol A, three epochs).
Megatron generates answers and trains the actor on the same GPUs. The local question
pool and tokenizer are sufficient for rollout. The separate vLLM environment can be
used for offline pass@k and solution coverage after HF export.

## Prepare the question pool once

Use the raw SFT variant directory that produced the starting checkpoint. The default
below is for the cd50k_multi_ep3 run. Both test files must already exist.

~~~bash
DATA=/fast/users/zhuangxinlin/data
export RL_DATA="$DATA/rlvr/countdown_mix50k.json"
python -m ladder.rl.prepare_countdown --data-root "$DATA" \
    --sft-dir "$DATA/sft/countdown_mix50k_k4/multi" --output "$RL_DATA"
~~~

Preparation reads source rows 0 through 327679 in the same parquet order as ladder
evaluation. It excludes SFT train and validation and both held-out test sets by
sorted operands and target, preserving repeated operands. It deduplicates the
remaining questions, shuffles with seed 42 and reserves 1024 for RL validation.
The saved order is shared across margin runs. During training the agent renders the
SFT prompt, submits its tokens without BOS to Megatron's completions endpoint and
scores the generated answer with the ladder Countdown verifier (including its
boxed-value fallback). Only generated tokens enter the policy loss.

## Test and submit

~~~bash
python -m pytest ladder/tests/test_rlvr_countdown.py -q -o addopts=""
DRY_RUN=1 bash ladder/rl/run_countdown.sh smoke
bash ladder/rl/run_countdown.sh smoke
~~~

The smoke job runs five optimizer steps on one GPU, two questions per step, eight
answers each. Check the reward, mixed-reward group fraction, validation and saved
checkpoint. The formula and gradients are also tested in the native RL suite
(run inside a Megatron GPU allocation):

~~~bash
python -m torch.distributed.run --standalone --nproc-per-node=1 -m pytest \
  tests/unit_tests/rl/test_rl_utils.py -k grpo_logit_margin -q -o addopts=""
~~~

After the smoke test, run 20 steps to measure throughput, then extend the same
baseline to 100 steps. Run the margin arms from the same SFT checkpoint.

~~~bash
RL_STEPS=20 bash ladder/rl/run_countdown.sh baseline
# After the 20-step job finishes:
bash ladder/rl/run_countdown.sh baseline
RL_MARGIN=1.2 bash ladder/rl/run_countdown.sh baseline
RL_MARGIN=-1.2 bash ladder/rl/run_countdown.sh baseline
~~~

The four-GPU configuration collects 16 questions with 8 answers each and uses all
128 answers in one packed BF16 update. The context limit is 512 tokens including
the prompt. Both presets use synchronous generation, temperature 1, no top-k or
top-p truncation, Adam at a constant 1e-6, clipping at 0.2, and zero KL and
entropy coefficients. Each run has its own checkpoint, TensorBoard directory and
RL profile below `$OUT_ROOT/rlvr`. The baseline saves and evaluates every 20 steps.
The 16-question online validation is a quick check. Use the two held-out Countdown
tests for the final comparison. For speed, take the median wall time per training
step after the first few warm-up steps, excluding evaluation and checkpointing.
Each four-GPU step generates 128 answers. The per-step JSONL profiles under
`ckpt/profiles/` break down generation, old/reference log-probs and training.
Include evaluation and checkpoint time when projecting the full job's wall time.

`RL_MARGIN` is the signed logit margin m. At m=0 the actor uses ordinary GRPO.
With m different from zero only the clipped surrogate is multiplied by
`1 / (1 - p_old + p_old * exp(-m))`, with the weight detached. Sampling, policy
ratios and reference KL use ordinary log-probabilities. With the ladder scale of
60, m=1.2 and m=-1.2 correspond to d=0.02 in the two directions, and m=±3 to d=0.05.

The weight is exactly the factor by which a target-logit shift of m scales the
log-probability gradient. After SFT almost every response token has p_old close
to 1, where the weight is the constant exp(m) (3.3 at m=1.2, 0.30 at m=-1.2).
A constant loss scale does not change Adam updates, so only the relative weight
of fork tokens (lower p_old) matters. At a 0.7/0.3 fork the low-probability token
gets 1.55x the weight of the high-probability one at m=-1.2, 2.14x at m=-3 and at
most 2.33x (the probability ratio) as m decreases. The Llama3 R1 runs at ±1.2 did
not differ from m=0, so the Qwen3 arms use ±3.

TensorBoard records `mean_reward`, `rl/mixed_reward_group_fraction` and
`rl/fork_token_fraction`, the share of scored response tokens with p_old below
0.9 (`GRPO_FORK_PROB`, also at m=0). The margin arms add mean response-token
weights `rl/margin_weight_positive` and `rl/margin_weight_negative` by advantage
sign, and `rl/margin_weight_fork` and `rl/margin_weight_confident` for tokens
below and above that probability. Their ratio is the relative tilt that survives
Adam. A weight metric of zero means the batch had no scored tokens of that kind.

Set `SFT_RUN` to select another completed plain Llama3-R1 SFT run under
`$OUT_ROOT/sft`; prepare its matching question pool and set `RL_DATA`. Use the
same checkpoint and pool throughout a comparison, including on resume.

## Zero-RL phase 0: training signal of the pretrained models

See the [Polaris Zero-RL experiment report (updated 2026-12-15, Chinese)](report/2026-12-13/report.md)
for the setup, training costs, GSM8K results, paired arithmetic evaluation, temperature scan and reverse pilot.

Before any GRPO straight from a pretrained model (no SFT), `ladder/rl/zero_phase0.py` measures with vLLM, without
training, whether such a run would get a gradient. Each model samples 64 answers at the rollout settings
(temperature 1, top-p 1) for the first 1024 GSM8K training problems, once with the SFT prompt (`gsm8k_train`) and
once after two worked examples (`gsm8k_train_fewshot`); both end an answer at "\nProblem:". The models are the five
Llama3-R2 SFN pretraining margins of the 5x5 matrix (`--rungs r1` adds the five R1 runs). The reference is the R2
SFT model the Llama R2 Countdown GRPO runs started from, on the same GSM8K problems and on the Countdown RL
validation problems at their 512-token context. Every job passes `--token-stats` to `eval_vllm.py`, which keeps
the sampled tokens' probabilities: the fork-token share (below 0.9, as `rl/fork_token_fraction`) and, for
m = ±1.2 and ±3, how much the GRPO margin weight varies between tokens. Adam cancels a constant weight, so a fork /
confident weight ratio near 1 means the margin cannot change the update; that is what made ±1.2 a no-op after SFT.

~~~bash
python3 -m ladder.rl.zero_phase0             # plan; MISSING lines name absent exports or data
python3 -m ladder.rl.zero_phase0 --submit    # one 1-GPU job per model, polaris_idle (--qos to change)
python3 -m ladder.rl.zero_phase0_report      # logs/zero_rl_phase0/report.md and table.csv
python -m pytest ladder/tests/test_zero_rl_phase0.py -p no:cacheprovider -o addopts=""
~~~

The GSM8K tasks need HF `openai/gsm8k` `main/train-00000-of-00001.parquet` under the data root, next to the test
file. The report gives, per model and prompt:

- pass@1/8/64, and boxed pass@1: the GSM8K grader otherwise accepts the last number of the text, which an RL policy
  can learn to game, so a strict reward pays only boxed answers;
- how answers end (EOS, the stop string, the length limit): a base model that never stops needs the stop string
  (Megatron inference supports stop words) or a length penalty;
- mix@G: the share of groups of G answers that are neither all wrong nor all right, the only ones with a gradient,
  and G / mix@G answers sampled per useful group with `--grpo-filter-groups-with-same-reward` (dropped groups are
  regenerated). "Pool" filters problems by solvability on half of the samples and measures the other half;
- fork-token share and margin weight ratios, for correct and wrong answers separately. In GRPO the margin weight
  multiplies the surrogate for both advantage signs, and early in zero-RL most answers are wrong.

## Zero-RL temperature scan and reverse-margin comparison

Run each phase from the Megatron-LM root in the Polaris Megatron environment. Omit `--submit` to preview a
phase, or repeat it with `--submit --retry-failed` after a preemption. The default study directory is
`logs/zero_rl_entropy/v1/`. Use the same `--name` throughout a study and a new name when changing its grid,
input paths or training plan.

~~~bash
python -m ladder.rl.run_zero_entropy scan --submit
# Wait for collect to write scan.csv before planning either training phase.
python -m ladder.rl.run_zero_entropy pilot --submit
# Inspect pilot/comparison.csv and sampling cost before committing to three longer runs.
python -m ladder.rl.run_zero_entropy matched --submit
~~~

1. **Scan** runs 15 single-GPU jobs across R2 SFN d0, f0.05 and r0.05 at T = 0.3, 0.5, 0.7, 0.9 and 1.0
   (override with `--temperatures`). Each samples 64 answers on the same first 1,024 GSM8K train problems
   with two worked examples. `scan.csv` reports strict mix@8, the probability of drawing both correct and
   incorrect answers in eight draws without replacement, and the mean sampled −log p over generated tokens
   in nats. vLLM returns the log probabilities after temperature scaling. Only boxed correct answers earn a reward.
2. **Pilot** selects the r0.05 temperature with highest mix@8, breaking ties by estimated tokens per useful
   group. It trains for 100 updates. Both training phases require positive mix@8 of at least 1% by default
   (`--min-mix 0.01`). If no temperature qualifies, inspect the scan before changing the threshold.
3. **Matched** selects one temperature per arm to minimize the initial entropy range. Ties favor a higher
   minimum mix@8, then lower total sampling cost. The launcher stops if the range exceeds `--max-gap 0.25`
   nats/token. All three runs start independently at pretraining step 27,500 and train for 500 updates.
   Temperature stays fixed during training, so the entropies can diverge later.

Training uses four GPUs per arm, RL margin 0 and the GSM8K GRPO settings below. Override either duration with
`--steps` in multiples of 25. The new launcher enables `--grpo-match-rollout-temperature` to scale current,
old and reference policy logits by the rollout temperature with top-p 1 and top-k 0. Other launchers keep
their previous defaults. Pilot and matched checkpoints are separate.

Each phase with training writes `plan.json` and `comparison.csv` in its own directory. Compare step 0 with the
final step at the **same evaluation temperature**. Each model gets T = 0.7, 1.0 and its training temperature
(duplicates removed), with 16 samples and greedy decoding on GSM8K test and 200 changed-number arithmetic
pairs from job 9469. Rates are fractions. `rare1` and `rare16` use gold answers occurring at most ten times in
GSM8K train. `both16` requires a strict hit on each member of a pair within 16 samples each. `net1` subtracts
the hit rate against the partner's answer (`swapped1`) from the actual strict pass@1.

## GSM8K GRPO: zero-RL pilot and the margin after SFT

Both graphs train with `ladder/rl/train_countdown.sh` and the agent `LadderGSM8KAgent` (`ladder/rl/gsm8k_agent.py`),
run their stages through `ladder/rl/gsm8k_stage.sh` and share the question pool `$DATA/rlvr/gsm8k.json`
(`ladder/rl/prepare_gsm8k.py`: the 7473 GSM8K training problems in a fixed shuffled order, the 1319 test problems in
file order for online validation). The reward is 1 only for a boxed correct answer. Each update keeps 16 groups of
8 answers. With `RL_FILTER_GROUPS=1` (`--grpo-filter-groups-with-same-reward`), a group whose answers all got the
same reward is dropped and replaced by a group for a new question. TensorBoard `rl/filtered_group_fraction` is
the share of groups dropped, and `rl/sampled_groups` the number of groups sampled for one update. Context: 1024
tokens with at most 512 generated, as in phase 0. Validation every 25 (zero-RL) or 50 updates on the first 256
test problems reports `ladder_gsm8k_eval_mean_*`:
- `pass_at_1` (strict) and `lenient_pass_at_1` (with the grader's last-number fallback);
- `missing_box_rate`;
- `eos_rate`, `stop_word_rate` and `length_limit_rate`;
- answer lengths, separately for correct and wrong answers.

~~~bash
python -m ladder.rl.run_zero_rl                 # zero-RL: plan; --submit; --arms d0 f0.05 (default) ...
python -m ladder.rl.run_gsm8k_grpo              # margin after SFT: plan; --submit; --arms zero plus3 minus3 minus3pos
PYTHONPATH=$PWD:/fast/users/zhuangxinlin/envs/megatron-rlvr-extra-033920da3 \
    python -m pytest ladder/tests/test_zero_rl_pilot.py -p no:cacheprovider -o addopts=""
~~~

**Zero-RL** (`run_zero_rl.py`, logs `logs/zero_rl_pilot`). Each arm starts from one pretrained Llama3-R2 SFN
model of the 5x5 matrix (step 27500, no SFT) at RL margin 0, so the question is whether the pretraining margin
changes what zero-RL learns. The prompt puts the two worked examples of `gsm8k_fewshot` before the problem. A
pretrained model goes on with a new problem instead of EOS, so generation stops at `Problem:`. Megatron matches
stop words on token IDs, so the agent passes the three ways Llama-3 tokenizes `Problem:` after a line break, and it
keeps the stop word's tokens in the answer that is trained. The graph:
- `data`: builds the question pool;
- `probe`: 6 updates;
- per arm: `train`, `final` (HF export and vLLM evaluation of the last step on the GSM8K test set, few-shot prompt,
  temperature 1, 16 samples and greedy, strict `boxed_pass@k` in the summary) and `base` (the same evaluation of
  the pretrained model).

**Margin after SFT** (`run_gsm8k_grpo.py`, logs `logs/gsm8k_grpo_margin`). The arms start from the R2 SFT model of
the Countdown runs (no margin in either stage) with the SFT prompt (EOS ends an answer). They differ in the GRPO
margin: 0, +3, −3, and −3 on tokens of answers with a positive advantage only (`RL_MARGIN_POSITIVE_ONLY=1`,
`--grpo-logit-margin-positive-only`, run directory `..._m-3pos_...`). In that mode the weight
1 / (p + (1 − p) e^m) is the usual one divided by e^m: confident tokens keep weight 1, as do all tokens of answers
with a non-positive advantage, so the balance between good and bad answers does not change. A fork token of a good
answer gets up to e^−m, about 20 at m = −3. This is the SFT analogue: in SFT every target is a good answer. With
both advantage signs, the weight also tilts the tokens of wrong answers that are being pushed down.
The graph:
- `step0`: evaluates the SFT model;
- `probe`: 6 updates of the positive-only arm;
- per arm: `train` (1000 updates by default) and `final`, evaluated on the GSM8K test set with the SFT prompt,
  temperature 1 and 32 samples.

Dynamic sampling draws a new question for every dropped group. Only kept groups count as consumed samples, so a
preempted and resumed run restarts earlier in the question order and repeats some questions.
