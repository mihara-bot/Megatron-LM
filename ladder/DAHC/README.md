# DA-mHC on the ladder: Pre-Norm vs mHC vs depth-aware mHC (R2)

Port of compass-merge's DA-mHC (`docs/da_mhc_ladder_8b_v3_b4096.md` there; motivated by its H_res
analysis, Round 10 in `logs/Hres_analysis`), first checked on Llama3-R2 and Qwen3-R2.

**Question.** mHC widens the residual to n streams everywhere. Is the extra width needed at every depth,
or does a quarter of the layers at 4 streams (3 elsewhere) recover mHC-4, and does it matter which
quarter?

See the [frozen dense probe](dense/README.md) for post-write interventions on the uniform R2 exports,
including matched windows, layout comparisons and calibration-only width selection.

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
| `da_spread0` | 4 / 3 | 0-1, 5, 10, 15 | 0-1, 7-8, 14-15, 21 | 7 / 7 |
| `da_spread4` | 4 / 3 | 1-2, 6, 11, 16 | 2-3, 9-10, 16-17, 23 | 8 / 8 |
| `da_spread8` | 4 / 3 | 2-3, 7, 12, 17 | 4-5, 11-12, 18-19, 25 | 8 / 8 |
| `da_spread12` | 4 / 3 | 3-4, 9, 14, 19 | 5-6, 12-13, 19-20, 27 | 7 / 7 |

Every DA arm has the same budget: L/4 layers at 4 streams, 3.25 streams on average (81% of mHC-4's
residual). "middle" is the third quarter, as in compass-merge.

The numbered layouts use compass-merge's offsets in a 32-layer model, measured in attention and
MLP sublayers. Each quarter gets one wide window. The 28-layer schedule matches compass-merge
exactly (2+2+2+1). At 20 layers we distribute the five wide layers as 2+1+1+1. Offset 0 starts
each quarter, 4 and 8 start a quarter and halfway through it respectively (nearest layer, ties
to even), and 12 aligns each window with the end of its quarter.

Use `da_spread4` for compass-merge's `spread`. The existing `da_spread` keeps its checkpoint
layout, widening the second layer of every four at both R2 depths. The default job lists stay
unchanged. To preview just the numbered layouts from the repository root, run

```bash
arms="da_spread0 da_spread4 da_spread8 da_spread12"
DRY_RUN=1 NNODES=2 FAMILY=llama3 ARMS="$arms" CHAIN=ladder/chains/dahc_r2.sh bash ladder/launch/chain.sbatch
DRY_RUN=1 ARMS_A="da_spread0 da_spread4" ARMS_B="da_spread8 da_spread12" bash ladder/DAHC/submit_qwen3.sh
DRY_RUN=1 RUNGS="dahc-spread dahc-qwen3-spread" bash ladder/eval/run_eval.sh
```

The smoke chain also accepts `ARMS`. For a single run set `RESID=da_spread8` (or another row
above) with `CONFIG=llama3_r2` or `CONFIG=qwen3_r2`. Standalone eval uses LR 2e-3 for Llama3
and 2.8e-3 for Qwen3. The Qwen3 submission script already includes eval by default.

## Implementation

- `megatron/core/transformer/mhc_depth.py`: width schedules (`--mhc-depth-layout`
  uniform|front|middle|back|spread|spread0|spread4|spread8|spread12, peak width
  `--mhc-num-residual-streams`) and the fixed transitions.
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
  all margin-head runs. Plain Qwen3-R2 logs exist at 7e-4 / 1e-3 / 2.8e-3 / 4e-3 (TPP20 / 50). The Qwen3
  arms use `DAHC_LR=2.8e-3`. The 2.8e-3 baseline reached 2.6418 / 2.5532 / 2.5033 at TPP20 / 50 / 100, but
  its checkpoints are gone (checked 2026-12-19: only `ladder_records` is left). Validation losses can be
  compared with those logs. Benchmarks need the baseline retrained, which `submit_qwen3.sh` does.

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

For Llama3-R2 the stable runs keep every multiple of 4400 (`SAVE_KEEP=all`), ~125 GB per run at TPP100.
`SAVE_KEEP=starts` keeps only the decay starts and a few multiples in between, ~62 GB per run.

**Qwen3 in one command** (TPP20 / 50 / 100, exports and evals, standard QoS):

```bash
DRY_RUN=1 bash ladder/DAHC/submit_qwen3.sh      # preview
bash ladder/DAHC/submit_qwen3.sh                # AFTER=<id>:<id> waits for jobs that still hold the cap
python ladder/DAHC/report.py --configs qwen3_r2 --lr 2.8e-3
python ladder/DAHC/report.py --bench logs/pretrain_evals/summary.jsonl --task-set main --configs qwen3_r2 --lr 2.8e-3
```

It submits seven runs at LR 2.8e-3 as two chains of 2 nodes: Pre-Norm, mHC-4, `da_middle`, `da_back`; and
mHC-3, `da_front`, `da_spread`. Each chain trains to TPP50 and continues to TPP100 in a second job, which
takes over the same nodes. The exports and evals (TPP20 / TPP50, then TPP100) start only after both TPP100
jobs have started, so in practice when the first chain has finished. Expect about 3 days on 32 GPUs and ~435 GB on `/fast`. The header of
the script lists the options (`STAGES`, `ARMS_A`, `ARMS_B`, `EVAL`, `TASK_SET`, ...) and how to resume.

**Keeping the nodes between jobs.** Nothing preempts a standard job, but the nodes are free for a moment when
it ends, and the first pending job that fits takes them. A 2-node job is passed over while the user's own jobs
would take it above the 32-GPU cap, so one small eval that starts first can cost it the nodes. To avoid that:

- put consecutive runs into one `chain.sbatch` job if they fit the 3-day limit: it never gives the nodes back;
- else submit the next training job while the current one still runs, with `--dependency=afterok:<current>`
  and nothing else, and before any later job of the same user;
- let exports and evals wait with `after:<next training job>`, or run them with `IDLE=1`.

**6. Benchmarks**: HF export + lm-eval on vLLM, the ladder's usual path (`ladder/EVAL.md`). Pre-Norm
exports as a plain Llama / Qwen3. mHC / DA-mHC export as LadderMHCForCausalLM with their model code
(`ladder/export/hf_mhc`), which vLLM runs on its Transformers backend. Each arm and its baseline is one
export job (the decayed TPP20 / TPP50 checkpoints) followed by one eval job:

```bash
IDLE=1 RUNGS=dahc bash ladder/eval/run_eval.sh          # Llama3: r2-plain + mhc4 / da_front / mhc3
IDLE=1 RUNGS=dahc-qwen3 bash ladder/eval/run_eval.sh    # Qwen3 at LR 2.8e-3: q2-plain-lr2.8e-3 + all six arms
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

## Blueprints and learned transitions (2026-12-18)

Two changes to how DA-mHC starts and how it changes width, motivated by compass-merge's H_res analysis
(`docs/hres_to_da_hc.md` there) and by geometric imprinting (initializing a model from a trained model's
coordinate-free structure).

**What the analysis says, in short.**
- Trained H_res is a per-layer soft permutation: q ≈ 0.84, 23 different dominant permutations in 64 sublayers.
  Replacing every H_res by its token mean costs only +0.048 nat/token, the cheapest of all replacements.
  The permutations are fixed by mid-training, while the rest of the network keeps adapting to them.
- At initialization (zero biases, gating factor 0.01) the streams are identical copies, the gates are symmetric
  and H_res is uniform. With identical streams any doubly stochastic H_res is a no-op, forward and backward
  (H g = g when the stream gradients are equal). The symmetry breaks only through the read/write gates, so
  the gates matter at step 0 and H_res matters only after that.
- The fixed 4→3 map always folds stream 4. In the frozen 8B model, keeping the right two difference directions
  mattered far more than keeping the most energy (s38: read 0.002 vs PCA 0.062 nat/token), and front-segment
  losses were not recovered later. The only width change of `da_front` is that narrowing.
- The prior evidence against expecting much from an initialization: in the compass ladder, the early lead
  shrank with the number of learned transports, and a start at the identity (orth-B1) led by only 3.5e-3 at 1k
  and was caught at 5k. Block-iHC's lead was a fixed 50–100 steps. A blueprint is therefore a cheap
  falsification test, not the main line.

**Implementation.**
- `megatron/core/transformer/mhc_blueprint.py` (`--mhc-blueprint-path`): sets each mHC module's static biases
  so that its mappings start at a trained model's token means:
  `b_pre = logit(E[H_pre] − eps)`, `b_post = logit(E[H_post]/2)` with the mean write weight kept at 1, and
  `b_res = T·log E[H_res]` (T = 1 reproduces the mean matrix). Trained gates are often saturated (0.00 / 1.00
  in the Llama3-R2 da_front probe), so gate probabilities are clipped to [0.01, 0.99] and the entries of the
  mean H_res to at least 0.01 first: every initial logit stays within ±4.6 and trainable. `T` scales all of them.
  - Gates and H_res of a sublayer always come from the same entry.
  - The mapping projections keep their random init.
  - `--mhc-blueprint-parts all|gates|res` and `--mhc-blueprint-temperature T`.
  - `--mhc-blueprint-shuffle-seed` (control): moves every entry to another sublayer of the same kind and width.
  - The blueprint needs the same layer count and widths; a mismatch is an error.
- `mhc_depth.MHCStreamTransition` (`--mhc-learned-transitions`): each width change is a learned map
  `M = (1/s) 1 1ᵀ + P_t D P_sᵀ`.
  - It keeps the stream mean and sends equal streams to equal streams.
  - `D` (6 numbers for 4↔3) acts on the zero-sum differences. It starts at the fixed map and is scaled back
    to spectral norm ≤ √(t/s), so the per-stream energy never grows.
  - The parameter is one FP32 vector (Adam, no weight decay). Its checkpoint key is
    `decoder.layers.<i>.stream_transition.weight`.
- `--init-seed` (RNGConfig): a weight-initialization seed. The data order stays on `--seed`, so the arm pairs
  with the original batch for batch. This is the seed-noise control.
- `ladder/DAHC/mhc_probe.py` + `blueprint.py`: an `EVAL_ONLY` validation pass records, per sublayer,
  - the gate means and spreads,
  - `E[H_res]` and its token spread,
  - and the stream Gram matrix of the input.

  `blueprint.py merge` turns the rank files into the blueprint JSON with diagnostics:
  - q and the dominant permutation;
  - the static vs dynamic part;
  - the difference energy and its spectrum.

  `blueprint.py report [--compare]` prints them, matching stream labels per width.
- ladder variables (`ladder/configs/hc.sh`, `train.sh`): `MHC_TRANSITIONS=learned`, `MHC_BLUEPRINT` +
  `MHC_BLUEPRINT_TAG` (+ `_PARTS`, `_T`, `_SHUFFLE`), `INIT_SEED`, and, for probes, `EVAL_ONLY=1 EVAL_STEP
  MHC_PROBE_OUT`. Chains: `dahc_arm.sh` (one arm to TPP20), `dahc_probe.sh`, `dahc_short_teacher.sh`.

**Arms** (`ladder/DAHC/submit_blueprint.sh`, Llama3-R2, stable 8800 + TPP20 branch 11000; each pairs with
`llama3_r2_muon_lr2e-3_<RESID>`):

| arm | run tag | question |
|---|---|---|
| a1 | `_da_front_bpdafront22k` | upper bound: blueprint of da_front at 22000 |
| a0s | `_da_front_is4321` | seed noise with the same data order |
| a4 | `_da_front_lt` | learned narrowing |
| a2 | `_da_front_bpdafront22k-gates` | gates only: is breaking the symmetry enough? |
| a1h | `_da_front_bpdafront22k-t0.5` | the same blueprint at temperature 0.5 (softer start) |
| a2r | `_da_front_bpdafront22k-res` | H_res only (predicted: no effect) |
| a3 | `_da_front_bpdafront22k-sh1` | depth-shuffled blueprint: does per-depth structure matter? |
| a1s | `_da_front_bpdafront2k` | blueprint of a 2200-iteration teacher (the cheap version) |
| m4, m3 | `_mhc4_bpmhc4-22k`, `_mhc3_bpmhc3-22k` | the same blueprint for the uniform arms (fair comparison) |
| s4 | `_da_spread_lt` | learned transitions with 10 width changes |

Decision rules:
- **a1 vs a0s at 3k.** If a1 shows no lead beyond the a0s noise at 3k, stop the blueprint line.
- **a1 at the TPP20 end.** A lead that is gone by the TPP20 end (11000) is a fixed head start; stop.
- **Only a lead that survives TPP20** justifies a2/a3/a1s/m4/m3 and the Qwen3 replication.
- **a4 is judged on its own,** with G = (L3 − L_DA)/(L3 − L4) against mhc3 / mhc4.

Use validation loss to decide. Gradient participation and its centroid are diagnostics only: in the compass
analysis they did not predict loss changes.

**Smoke results (2026-12-18, da_front, blueprint of da_front at 22000, 150 iterations, warmup 500).**
These ran before b8981ee15, with the mapping_proj param-gather bug, and the teacher was the buggy da_front
run (since archived). Read them as plumbing checks only. The teacher findings below must be re-probed on the
fixed reruns before they are used.
- **Data order.** A plain da_front arm on 8 GPUs reproduces the original 16-GPU run to 2e-4 at iterations 10–60.
- **Learned transition at init.** It gives the same losses as the fixed map.
- **The teacher.** The probe of da_front at 22000:
  - from layer 2 on, H_res is near-hard (q 0.9–0.99) with a small dynamic part;
  - the gates are close to one-hot;
  - layer 1's H_res is exactly uniform, because the streams are still identical there.
- **A zero-bias model after 60 iterations** still has identical streams in its late layers, uniform H_res and
  symmetric gates.
- **Losses (lm loss at 60 / 150):**
  - plain 6.521 / 5.642;
  - full blueprint T=1: 7.039 / 5.636;
  - T=0.5: 6.691 / 5.612;
  - gates only: 6.689 / 5.596;
  - H_res only: 6.520 / 5.639.

  H_res alone changes nothing at the start, as predicted. The gate-carrying variants are slower at first,
  then ahead by 150; T=1 is the slowest at first. One seed and early warmup, so these are only reasons to
  run the arms, not results.

**Runbook (Polaris).**

```bash
source /fast/users/zhuangxinlin/envs/megatron/bin/activate
DRY_RUN=1 bash ladder/DAHC/submit_blueprint.sh      # preview
bash ladder/DAHC/submit_blueprint.sh                # probes, short teacher and arms on polaris_idle
# Teachers and baselines are the fixed reruns (same run names). Arms whose teacher checkpoint does not exist
# yet are skipped, so submit in stages as the reruns reach stable iteration 22000:
PROBE_SETS=teach ARMS="m4 m3" bash ladder/DAHC/submit_blueprint.sh                     # mhc4 / mhc3 at 22000
PROBE_SETS="teach diag" ARMS="a1 a2 a1h a3 a2r" bash ladder/DAHC/submit_blueprint.sh   # da_front at 22000
python -m ladder.DAHC.blueprint report /fast/users/zhuangxinlin/ckpts/dahc_probe/da_front/main_22000/blueprint.json
python -m ladder.DAHC.blueprint report $ROOT/da_front/main_4400/blueprint.json --compare $ROOT/da_front/main_22000/blueprint.json
```

Probes run on one node with the native mHC path (a few minutes per checkpoint). They write only under
`$OUT_ROOT/dahc_probe/<name>/`, never into the probed run. To probe a trained arm, pass its variables, e.g.
`PROBES="a4/tpp20_11000:RESID=da_front,MHC_TRANSITIONS=learned,MODE=branch,TPP=20,EVAL_STEP=11000"`.
The probe also stores the learned transition matrices.

**Limits.**
- The HF exporter does not know `stream_transition.weight` and refuses such checkpoints, so learned-transition
  arms have no benchmark path yet. Blueprint arms export as before.
- One seed per arm, apart from a0s.
