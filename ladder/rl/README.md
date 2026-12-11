# Countdown GRPO on the ladder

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
