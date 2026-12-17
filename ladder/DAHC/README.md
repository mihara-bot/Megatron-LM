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

Measured on 1 node with 4 H200 (GBS unchanged, so 8 / 16 micro-batches per step). Values are steady
ms/iter at iterations 30–40 and peak `max allocated`. Megatron's MFU excludes the mHC FLOPs, so compare
by ms/iter. Pre-Norm Llama3-R2 runs at MFU 44%.

| Llama3-R2, MBS 8 | native | fused, upstream | fused, this branch | memory (fused) |
|---|---|---|---|---|
| prenorm | 2488 (1.00) | | | 58 GB |
| mhc4 | 5648 (2.27) | 3735 (1.50) | 3517 (1.41) | 100 GB |
| mhc3 | 5190 (2.09) | fails (n=3) | 3278 (1.32) | 90 GB |
| da_middle | 5987 (2.41) | fails (n=3) | 3359 (1.35) | 93 GB |
| da_spread | 5479 (2.20, static compile) | fails (n=3) | 3461 (1.39) | 93 GB |
| mhc4 + `MHC_RECOMPUTE=1` | 6460 (2.60) | | | 59 GB (native) |

| Qwen3-R2 | ms/iter | memory |
|---|---|---|
| prenorm, MBS 8 / MBS 4 | 3299 / 3384 | 75 / 41 GB |
| mhc4 native, MBS 8 | 6427 (1.95) | 93 GB |
| mhc4 fused, MBS 8 | out of memory | |
| mhc4 fused, MBS 4 | 4630 (1.37 vs MBS 4) | 64 GB |
| da_middle fused, MBS 4 | 4452 (1.32) | 60 GB |

Hence `MHC_FUSED=1` is the default for mHC arms, and `ladder/chains/dahc_r2.sh` runs the Qwen3 arms at
MBS 4.

This branch changes four things relative to upstream's fused mHC:

- **Aggregate backward.** On GPUs without cuTile (Hopper), upstream's aggregate backward was eager
  PyTorch: a broadcast multiply plus a materialized `[s, b, n, C]` product, ~350 ms/iter. It is now
  compiled.
- **Non-power-of-two widths.** The Triton Sinkhorn and H_post BDA backward kernels used
  `tl.arange(0, n)` and `tl.arange(0, n²)`, so n=3 failed to compile. They now pad the stream dimension
  to the next power of two with masks, and n=3 is about 500 ms/iter faster than with a torch fallback.
- **Two widths under torch.compile.** With a non-uniform layout, torch.compile sees two widths and
  switches the mHC helpers to dynamic-shape kernels, about +600 ms/iter. They are now compiled once per
  width (`specialize_compiled_widths`).
- **Checkpoints.** DA-mHC layers are saved as non-homogeneous layers, because their mHC parameter shapes
  differ.

### Where the remaining mHC time goes, and the next kernel

Torch-profiler attribution of fused mHC-4, Llama3-R2, extra over Pre-Norm per iteration (before the
aggregate fix):

| part | ms/iter | what it is |
|---|---|---|
| mapping projection | ~555 | `fused_proj_rms_compute_h` has no Hopper kernel (its cuTile kernel needs sm_100). The torch fallback casts the n-stream input to FP32, runs FFMA GEMMs with 24 output columns, keeps the FP32 copy for backward (+26 GB at MBS 8: the reason Qwen3 needs MBS 4) |
| aggregate backward | ~350 → ~140 | compiled now; a Triton kernel would remove most of the rest |
| BroadcastTensorFused backward | ~200 | sums the three n-stream gradients (mapping, aggregate, residual) in a separate pass |
| H_post BDA fwd + bwd (Triton) | ~190 | close to the memory-bandwidth floor |
| Sinkhorn | ~30 | |

The bandwidth floor of a fused mHC read path is about 0.3–0.35 s/iter for this model: about 105 KB per
token per sublayer over 262k tokens × 40 sublayers. The plan is one Triton kernel pair for the whole read
step, modeled on compass-mcore's Triton iHC kernels (`fused_ihc_kernels.py`: `_ihc_map_fwd_kernel`,
`_ihc_map_bwd_rows_kernel`, `_ihc_map_bwd_cols_kernel`), with mHC's n²+2n outputs and Sinkhorn:
- **Forward**: one pass over the bf16 input computes the projection (TF32 dot with FP32 accumulation)
  and the sum of squares, the gates, Sinkhorn in registers, and the aggregate. No FP32 copy is kept.
- **Backward**: one pass computes dx = g_residual + h_pre ⊗ g_aggregate + projection backward. That
  replaces the three-way gradient sum. dW comes from split-K partials (deterministic, no atomics).

Expected result: mHC-4 at about 1.15–1.2× Pre-Norm instead of 1.41×, and the Qwen3 arms back at MBS 8.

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
- **Memory.** Pre-Norm Llama3-R2 peaks at about 57 GB at MBS 8. If an arm runs out of memory, set
  `MHC_RECOMPUTE=1` for it (or `MBS=4`; the global batch is unchanged).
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

## Reading the results

- **mHC-4 vs Pre-Norm** first: if mHC-4 does not beat Pre-Norm at this scale, the DA question is moot
  here.
- **mHC-3 vs mHC-4** bounds what the 4th stream is worth. The DA arms sit between them by budget, so
  "DA-x recovers mHC-4" means DA-x − mHC-4 is small compared with mHC-3 − mHC-4.
- **Position effect**: front / middle / back / spread at equal budget. Spread also has 5–7× more width
  changes, and the transitions are fixed maps, so a spread loss can come from the transitions rather
  than from the placement.
- **One seed, LR tuned for Pre-Norm only.** Do not interpret differences of a few 1e-3 without a seed
  rerun of the arms involved. mHC may also prefer a different LR.
