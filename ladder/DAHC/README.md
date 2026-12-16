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
- All widths use the native torch.compile path (`MHC_FUSED=0`).
- HC parameters are routed as upstream routes them: `mapping_proj.weight` (2-D) goes to Muon, while
  alphas and biases go to Adam without weight decay. compass-merge routes them the same way.

The mHC FLOPs are not in Megatron's TFLOP/s and MFU log figures; compare speed by ms/iter.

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
- **Data-order parity.** The `prenorm` smoke step must reproduce the baseline's first train losses (same
  init seed and data). Compare `lm loss` at iterations 10–60 with the first job log of
  `llama3_r2_muon_lr2e-3` / `qwen3_r2_muon_lr2e-3`. The Llama3 baseline read the data under
  `/fast/users/.../megatron_data`, and `job_env.sh` now points at `/fast/public/datasets`. A mismatch
  means the HC arms would not pair with the baseline.
- **Qwen3 baseline.** `qwen3_r2_muon_lr2e-3` (plain head) and its logs exist; the local logs only have
  1e-3 / 2.8e-3 / 4e-3.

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
