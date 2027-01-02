# Qwen R 4×7 scalar history experiment

Reuse the rung's width, QK norm, untied vocabulary, data, Muon defaults, initial LR, 4096-token sequences and WSD schedule. The cluster defaults point to ClimbMix v1 m1. This is a separate validation of history injection under the ladder recipe. It differs from the original FineWeb-Edu run with tied embeddings.

All variants train **from scratch** with four physical decoder layers shared over seven passes. They retain the 28-layer rung's training token budget and residual projection initialization. Window 0 gives unconditioned BaseLoop. Windows 1, 2 and 4 add that many zero-initialized scalars, shared by lag and optimized in the vector group. At the start of pass t+1, the injected input is

    h[t] + sum(beta[j-1] * (h[t-j] - h[t]) for j in 1..min(w, t-1))

Passes 1 and 2 use no history. Store the pre-injection states, exclude h[0], and backpropagate through the entire trajectory. Final normalization and the vocabulary head run once in training. Reported training FLOPs count each core execution and one head, excluding the small history arithmetic. The supported path uses data parallelism, TP=PP=CP=1, BF16 and no KV cache. A dense 28-layer checkpoint cannot resume this model.

## Launch

From the repository root, with the usual ladder environment on Polaris, preview without submitting or writing any checkpoints.

```bash
DRY_RUN=1 NNODES=2 CHAIN=ladder/looplm/chain.sh bash ladder/launch/chain.sbatch
```

Submit the four arms, sequentially within one allocation. The default is Qwen R2 at the 20 TPP endpoint. Each arm runs the stable trunk, decay branch and validation sweep before the next arm starts. The default uses two nodes of eight GPUs each.

```bash
mkdir -p logs
CONFIG=qwen3_r2 CHAIN=ladder/looplm/chain.sh \
  sbatch --nodes=2 -J looplm-r2 ladder/launch/chain.sbatch
```

| CONFIG | Nodes | Width | 20 TPP endpoint | Tokens per arm | Sweep tokens at 10 batches |
|---|---:|---:|---:|---:|---:|
| qwen3_r1 | 1 | 768 | 7500 | 7.86B | 10,485,760 |
| qwen3_r2 | 2 | 1024 | 11000 | 11.53B | 10,485,760 |
| qwen3_r3 | 4 | 1536 | 14000 | 22.02B | 15,728,640 |

Change CONFIG and --nodes together. Optional environment variables:

- `LOOPLM_WINDOWS="0 4"` selects arms. Use the default four arms for collection.
- `LOOPLM_TPP=20` selects 20, 50 or 100. The 100 endpoint is the trunk itself.
- `LOOPLM_LR` overrides the rung LR for all arms. `INIT_SEED` changes the weight seed and run suffix. Keep the data seed and data paths identical across arms.
- `LOOPLM_EVAL_ONLY=1` reruns just the sweeps. `LOOPLM_EVAL_ITERS=10` sets the number of global validation batches. Use one validation prefix. Each sweep starts at validation sample zero. The training-time validation retains the rung's normal full validation at seven passes.
- `OUT_ROOT`, `TRAIN_DATA`, `VALID_DATA`, `TOKENIZER` and `MBS` follow ladder defaults. When changing data, use a separate OUT_ROOT to avoid resuming a previous experiment.

The chain sets `LOOPLM_WINDOW` per step. Without that variable, ordinary ladder runs keep their usual behavior. Checkpoint directories have a separate `_looplm4x7_wN` suffix. To resume after preemption, resubmit with the same configuration. Evaluation requires the target checkpoint. Ordinary dense HF export does not encode this recurrence.

## Collect

The evaluation entry point loads a checkpoint once and reads every completed pass from 1 through 28 on the same batch. It applies the final norm and output head before the next history injection. Prefix sharing is valid here because there is no horizon-dependent gate. Each NLL is reduced using masked loss sums and token counts across ranks. For the default R2 job, replace 12345 with the Slurm job ID.

```bash
python3 ladder/looplm/collect.py --out logs/looplm-r2-12345 --plot \
  logs/qwen3_r2_looplm4x7_w*_tpp20_eval-12345.*.out
```

The CSV has 112 rows with absolute NLL, change from seven loops and difference from BaseLoop at the same depth. Negative differences favor history. The optional PDF uses Matplotlib >=3.6. For an appendix table, select r=7,14,21,28. Compare only runs with matching validation data, seed, schedule and evaluation length.

## CPU checks

```bash
python -m pytest ladder/tests/test_looplm.py -q -p no:cacheprovider -o addopts=""
```
