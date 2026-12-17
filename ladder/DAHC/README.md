# DA-mHC on the ladder: Pre-Norm vs mHC vs depth-aware mHC (R2)

Port of compass-merge's DA-mHC (`docs/da_mhc_ladder_8b_v3_b4096.md` there; motivated by its H_res
analysis, Round 10 in `logs/Hres_analysis`), first checked on Llama3-R2 and Qwen3-R2.

**Question.** mHC widens the residual to n streams everywhere. Is the extra width needed at every depth,
or does a quarter of the layers at 4 streams (3 elsewhere) recover mHC-4, and does it matter which
quarter?

## Arms

All arms train from scratch with the Pre-Norm baseline's config, LR 2e-3, Muon, WSD schedule, seed and
data order, so their validation losses pair point by point with the existing Pre-Norm run
(`<config>_muon_lr2e-3`, not retrained). Only the residual differs (`RESID`, `ladder/configs/hc.sh`).

| RESID | streams | wide layers, Llama3-R2 (20 layers, 0-based) | wide layers, Qwen3-R2 (28) | width changes |
|---|---|---|---|---|
| `prenorm` | 1 (baseline) | - | - | - |
| `mhc4` | 4 everywhere | all | all | 0 |
| `mhc3` | 3 everywhere | none | none | 0 |
| `da_front` | 4 / 3 | 0-4 | 0-6 | 1 |
| `da_middle` | 4 / 3 | 10-14 | 14-20 | 2 |
| `da_back` | 4 / 3 | 15-19 | 21-27 | 1 |
| `da_spread` | 4 / 3 | 1, 5, 9, 13, 17 | 1, 5, 9, ..., 25 | 10 / 14 |

Every DA arm has the same budget: L/4 layers at 4 streams, 3.25 streams on average (81% of mHC-4's
residual). "middle" is the third quarter, as in compass-merge.

`spread` does not carry over literally. compass-merge's spread4 widens 2 adjacent layers in each quarter
of 32 layers, which needs L % 16 == 0. Here depth is cut into G equal segments and the second quarter of
each segment is widened: G = 4 when L % 16 == 0 (identical to compass-merge at 32 layers), else G = L/4,
i.e. one layer per 4-layer segment. That makes spread the most finely spread arm, with 10/14 width
changes instead of 8.

## Implementation

- `megatron/core/transformer/mhc_depth.py`: width schedules (`--mhc-depth-layout`
  uniform|front|middle|back|spread, peak width `--mhc-num-residual-streams`) and the fixed transitions.
  Widen k→k+1 appends the stream mean. Narrow k+1→k spreads the last stream equally over the others
  (`x_i + (x_{k+1} − x_i)/(k+1)`; for 4→3 this is `0.75 x_i + 0.25 x_4`). Both maps preserve the stream
  mean, cannot raise the stream energy, and have no parameters. For 3↔4 they are the same maps as
  compass-merge's.
- `HyperConnectionModule` / `HyperConnectionTransformerLayer`: each layer builds its mHC modules
  (mapping projection, H_pre, H_post, Sinkhorn H_res) at its own width. The residual changes width
  once, at the attention entry of the first layer of the new width, before its gates read it.
- `TransformerBlock`: expands to layer 1's width at the entry and contracts the last layer's width at the
  exit.
- `gpt_builders.py`: `--enable-mhc-connections` now also wires mHC layers into the standard GPT layer
  specs. Upstream only did it in the experimental-attention builder, so plain dense GPT + mHC used to
  fail in `TransformerBlock`.
- Limits (checked in `TransformerConfig`): non-uniform layouts need PP = 1, no MTP, no CUDA graphs, and
  the number of layers a multiple of 4.

Differences from compass-merge's mHC, so absolute numbers do not transfer:
- The exit is upstream's mean over streams; compass-merge uses a learned sigmoid-gated head.
- The ladder uses the fused path (`MHC_FUSED=1`, Triton on H200) for every width; see "Speed and memory".
- HC parameters are routed as upstream routes them: `mapping_proj.weight` (2-D) goes to Muon, while
  alphas and biases go to Adam without weight decay. compass-merge routes them the same way.

The mHC FLOPs are not in Megatron's TFLOP/s and MFU log figures; compare speed by ms/iter.

## Speed and memory (2026-12-17)

Measured on 1 node with 4 H200 (GBS unchanged, so 8 micro-batches per step at MBS 8). Values are steady
ms/iter at iterations 30–40 and peak `max allocated`. Megatron's MFU excludes the mHC FLOPs, so compare
by ms/iter. Pre-Norm Llama3-R2 runs at MFU 44%.

| Llama3-R2, MBS 8 | native | fused, upstream | fused, this branch | memory (this branch) |
|---|---|---|---|---|
| prenorm | 2488 (1.00) | | | 58 GB |
| mhc4 | 5648 (2.27) | 3735 (1.50) | 3045 (1.22) | 74 GB |
| mhc3 | 5190 (2.09) | fails (n=3) | ~2930 (1.18) | 71 GB |
| da_middle | 5987 (2.41) | fails (n=3) | 2943 (1.18) | |
| da_spread | 5479 (2.20) | fails (n=3) | 2967 (1.19) | 72 GB |

| Qwen3-R2, MBS 8 | ms/iter | memory |
|---|---|---|
| prenorm | 3299 (1.00) | 75 GB |
| mhc4 native | 6427 (1.95) | 93 GB |
| mhc4 fused, upstream | out of memory | |
| mhc4 fused, this branch | 3928 (1.19) | 93 GB |
| da_spread fused, this branch | 3841 (1.16) | 90 GB |

`MHC_FUSED=1` is the default for mHC arms, and both families train at MBS 8.

### What this branch changes in fused mHC

- **Triton fused read** (`megatron/core/fusions/fused_mhc_read.py`), used by `HyperConnectionModule`
  when the cuTile projection is unavailable (Hopper). On Hopper, upstream ran the read as a
  torch.compile projection on an FP32 copy of the n-stream input, then a separate aggregate, then a
  three-way sum of the stream gradients. The new op does the following:
  - forward: a projection + RMS + gates kernel and an aggregate kernel. Backward keeps the bf16 input
    itself, not an FP32 copy: 87 instead of 728 MiB per read for Llama3 mHC-4.
  - backward: a row kernel (gate gradients, per-row coefficients, bias/alpha partial sums) and a
    column kernel. The column kernel writes the whole stream gradient in one pass: projection, RMS,
    aggregate and residual terms, summed in FP32. It also writes split-K partials of dW, so dW is
    deterministic.
  - residual alias: the read returns the residual as an alias of its input, and the residual
    adapter passes it to the write. The residual gradient then joins the column kernel rather than
    an autograd sum over n streams.
  - precision: all dots accumulate in FP32. For bf16 activations the projection splits W into three
    bf16 parts (relative error 2e-5 vs FP64). dx uses one TF32 dot, below its bf16 rounding; dW
    splits dproj into TF32 high/low parts (3e-6). FP32 activations use 3xTF32.
  - `MHC_FUSED_READ=0` falls back to the upstream path.
  - one read, Llama3 mHC-4 (n=4, C=1280, 32k tokens): forward 0.73 → 0.26 ms, forward+backward
    2.61 → 1.33 ms. The block sizes come from sweeps on H200.
- **DA-mHC transitions** are compiled (`compiled_resize_streams`). Eager widening made an FP32 copy of
  the streams and several passes, forward and backward, and cost ~145 ms/iter for da_spread (10
  transitions). DA-mHC now costs the same as mHC-3.
- **Aggregate backward** (upstream path): eager on Hopper, ~350 ms/iter, now compiled.
- **Non-power-of-two widths.** The Triton Sinkhorn and H_post BDA backward kernels used
  `tl.arange(0, n)`; they now pad to the next power of two with masks, so n=3 runs fused.
- **Two widths under torch.compile.** Under a non-uniform layout the mHC helpers would switch to
  dynamic-shape kernels (+600 ms/iter). They are compiled once per width (`specialize_compiled_widths`).
- **Checkpoints.** DA-mHC layers are saved as non-homogeneous layers (their mHC parameter shapes
  differ).

### Where the remaining time goes

GPU kernel time of one profiled iteration, Llama3-R2 mHC-3 minus Pre-Norm: +418 ms.

| part | ms/iter | note |
|---|---|---|
| read, column backward kernel | 151 | ~1.7 TB/s; the main remaining inefficiency (H200 copies at 4.2 TB/s) |
| read, rows / projection / aggregate | 30 / 25 / 25 | at 3.2–3.9 TB/s |
| write (H_post BDA fwd + bwd, upstream Triton) | 146 | near bandwidth |
| Sinkhorn fwd + bwd | 40 | |
| casts, copies, small ops | ~20 | |

Next steps, in order of payoff:
- Fuse each write with the next read. They stream the same n-stream tensor back to back, so fusing
  saves one write plus one read of it per sublayer.
- Bring the column kernel to bandwidth (~80 ms/iter).
- Sinkhorn backward (~30 ms/iter).

## Runbook (Polaris)

The code is in `megatron/` and `ladder/`. Sync it the usual way (push here, `git pull --ff-only` on
Polaris). Activate `envs/megatron` before `sbatch`.

**1. Unit tests** (1 node, 8 GPUs):

```bash
python -m torch.distributed.run --nproc-per-node 8 -m pytest -q tests/unit_tests/transformer/test_mhc_depth.py
python -m pytest -q ladder/tests/test_ladder_scripts.py -k "resid or dahc or head"
```

`test_forward_matches_manual_reference` rebuilds every block layer by layer
(expand → resize → layer → … → mean → final norm), with and without mHC recompute.

**2. Smoke test**: every arm for 60 iterations on 2 nodes, about 1 h per family:

```bash
mkdir -p logs
FAMILY=llama3 CHAIN=ladder/chains/dahc_smoke.sh sbatch --nodes=2 --time=3:00:00 -J dahc-smoke-llama3 ladder/launch/chain.sbatch
FAMILY=qwen3  CHAIN=ladder/chains/dahc_smoke.sh sbatch --nodes=2 --time=3:00:00 -J dahc-smoke-qwen3  ladder/launch/chain.sbatch
python ladder/DAHC/report.py --logs 'logs/*dahcsmoke*.out' --speed      # ms/iter and memory per arm
```

Check three things:
- **Memory.** Pre-Norm Llama3-R2 peaks at about 57 GB at MBS 8, fused mHC-4 at 74 GB (Qwen3-R2: 93 GB).
  If an arm runs out of memory, set `MBS=4` for it (the global batch is unchanged) or
  `MHC_RECOMPUTE=1`.
- **Data-order parity** (checked for Llama3 on 2026-12-17: iterations 10–40 match to 1e-5–3e-4). The `prenorm` smoke step must reproduce the baseline's first train losses (same
  init seed and data). Compare `lm loss` at iterations 10–60 with the first job log of
  `llama3_r2_muon_lr2e-3` / `qwen3_r2_muon_lr2e-3`. The Llama3 baseline read the data under
  `/fast/users/.../megatron_data`, and `job_env.sh` now points at `/fast/public/datasets`. A mismatch
  means the HC arms would not pair with the baseline.
- **Qwen3 baseline.** There is no plain-head `qwen3_r2_muon_lr2e-3` run; the 2e-3 Qwen3-R2 runs are
  all margin-head runs. Plain Qwen3-R2 logs exist at 7e-4 / 1e-3 / 2.8e-3 / 4e-3 (TPP20 / 50). Either
  add `prenorm` to the Qwen3 chain (`ARMS="prenorm mhc4 ..."`, ~2.5 h at TPP20 on 2 nodes), or run the
  Qwen3 arms with `DAHC_LR=2.8e-3` against the existing 2.8e-3 baseline (TPP20 2.6418, TPP50 2.5532).

Then delete the smoke runs: `rm -rf $OUT_ROOT/runs/*_dahcsmoke`.

**3. TPP20 screen**: one chain per family, both together fill the 32-GPU standard cap:

```bash
FAMILY=llama3 UPTO=20 CHAIN=ladder/chains/dahc_r2.sh sbatch --nodes=2 --time=48:00:00 -J dahc-llama3_r2 ladder/launch/chain.sbatch
FAMILY=qwen3  UPTO=20 CHAIN=ladder/chains/dahc_r2.sh sbatch --nodes=2 --time=48:00:00 -J dahc-qwen3_r2  ladder/launch/chain.sbatch
```

Per arm: stable run to 8800, then the TPP20 branch to 11000. 6 arms × 11000 iterations is about 12 h for
Llama3 at Pre-Norm speed, times the mHC slowdown (from the smoke test); Qwen3 takes about 1.2× longer.
`ARMS="mhc4 da_middle"` restricts the list.

**4. Report**:

```bash
python ladder/DAHC/report.py --logs 'logs/*_r2-muon-lr2e-3*.out' 'logs/logs/*_r2-muon-lr2e-3*.out' --speed
```

It prints the endpoint loss per arm and TPP, Δ vs Pre-Norm, Δ vs mHC-4, the paired stable-phase curve
difference, and the speed table. It also writes `logs/dahc/{endpoints,curves}.csv`.

**5. Extend**: resubmit the same chains with `UPTO=50`, later `UPTO=100`. The stable runs continue
where they stopped (same run directories, same data order) and the missing branches are added.

**6. Benchmarks**: HF export + lm-eval on vLLM, the ladder's usual path (`ladder/EVAL.md`). Pre-Norm
exports as a plain Llama / Qwen3. mHC / DA-mHC export as LadderMHCForCausalLM with their model code
(`ladder/export/hf_mhc`), which vLLM runs on its Transformers backend. Each arm and its baseline is one
export job (the decayed TPP20 / TPP50 checkpoints) followed by one eval job:

```bash
IDLE=1 RUNGS=dahc bash ladder/eval/run_eval.sh          # Llama3: r2-plain + mhc4 / da_front / mhc3
IDLE=1 RUNGS=dahc-qwen3 bash ladder/eval/run_eval.sh    # Qwen3 at LR 2.8e-3
python ladder/DAHC/report.py --bench logs/pretrain_evals/summary.jsonl --configs llama3_r2      # --lr 2.8e-3 for Qwen3
```

- Branches that have not finished are skipped, and finished exports and evals are not redone, so
  resubmit as runs finish.
- `IDLE=1` runs the jobs on the preemptible idle QoS while the training chains hold the 32-GPU cap.
- The default task set `small` has 12 zero-shot log-likelihood tasks.
- The report prints the average and per-task scores per arm and tag with Δ vs Pre-Norm (positive =
  better), and writes `logs/dahc/bench.csv`.

For the six additional benchmarks, use the same final checkpoints and a separate task set.
The following commands select Pre-Norm, mHC-3 and mHC-4 on Llama3-R2. Add `r2-da_front` to
`CHAINS` when its checkpoints are ready. Use `DRY_RUN=1` to preview the submissions.

```bash
IDLE=1 RUNGS=dahc CHAINS="r2-plain r2-mhc3 r2-mhc4" TAGS="tpp20 tpp50" TASK_SET=extra6 bash ladder/eval/run_eval.sh
python ladder/DAHC/report.py --bench logs/pretrain_evals/summary.jsonl --configs llama3_r2 --task-set extra6
```

The export job reuses verified exports. The evaluation skips completed `_extra6` directories.
`logs/dahc/bench_extra6.csv` lists MMLU-Continuation, MMLU, RACE-High, MultiRC, TruthfulQA MC2
and both ReCoRD metrics (EM and F1). Keep the original `small` average for comparisons across runs.
Use the default `TASK_SET=small` separately for any missing 12-task results.

## Reading the results

- **mHC-4 vs Pre-Norm** first: if mHC-4 does not beat Pre-Norm at this scale, the DA question is moot
  here.
- **mHC-3 vs mHC-4** bounds what the 4th stream is worth. The DA arms sit between them by budget, so
  "DA-x recovers mHC-4" means DA-x − mHC-4 is small compared with mHC-3 − mHC-4.
- **Position effect**: front / middle / back / spread at equal budget. Spread also has 5–7× more width
  changes, and the transitions are fixed maps, so a spread loss can come from the transitions rather
  than from the placement.
- **Benchmarks are noisier than validation loss.** On the 12 small tasks at this scale, single-task
  differences of 1–2 points are within run-to-run noise. Read the average, and trust benchmark gaps
  only where they agree with the validation loss.
- **One seed, LR tuned for Pre-Norm only.** Do not interpret differences of a few 1e-3 without a seed
  rerun of the arms involved. mHC may also prefer a different LR.
