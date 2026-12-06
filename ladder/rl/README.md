# Countdown GRPO on the ladder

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
60, m=1.2 and m=-1.2 correspond to d=0.02 in the two directions.
TensorBoard records `mean_reward`, `rl/mixed_reward_group_fraction` and, for the
margin arms, mean response-token weights `rl/margin_weight_positive` and
`rl/margin_weight_negative` by advantage sign. A weight metric of zero means
the batch had no scored tokens of that sign.

Set `SFT_RUN` to select another completed plain Llama3-R1 SFT run under
`$OUT_ROOT/sft`; prepare its matching question pool and set `RL_DATA`. Use the
same checkpoint and pool throughout a comparison, including on resume.
