# Training with Identity Hyper-Connections (iHC)

Set `RESID=ihc4` in the same environment as a Ladder GPT run. The launcher accepts
`ihc2` through `ihc8`. The suffix selects the number of full-width residual streams.
For example, preview a Llama3 R2 run from the repository root with the standard
`TRAIN_DATA`, `VALID_DATA`, `TOKENIZER` and `OUT_ROOT` variables already set.

```bash
CONFIG=llama3_r2 OPT=muon LR=2e-3 RESID=ihc4 DRY_RUN=1 bash ladder/train.sh
```

Remove `DRY_RUN=1` in the training environment to launch. The default run directory
ends in `_ihc4`. Use the same `RESID` when resuming, evaluating or exporting through
`ladder/export/export_hf.sh`. Keep checkpoints for different variants and widths separate.
Existing mHC runs retain their parameter names and GPT mean contraction.

For direct `pretrain_gpt.py` runs, add these arguments to the normal training command.

```bash
--enable-mhc-connections --mhc-connection-variant ihc --mhc-num-residual-streams 4
```

- Ladder defaults to `MHC_FUSED=1` (`--use-fused-mhc`). The iHC path uses Triton on
  supported CUDA devices with a PyTorch fallback. Set `MHC_FUSED=0` for native PyTorch.
- `MHC_RECOMPUTE=1` adds `--recompute-granularity selective --recompute-modules mhc`.
- The projection and sigmoid gates use FP32. The RMS denominator uses
  `--layernorm-epsilon`. Both gates add `--mhc-epsilon` (default 1e-6) and the write
  sigmoid is scaled by `--hc-magnitude` (default 2). The default gate scale is 0.01.
- The residual update is `x_j + post_j * branch_output`. There is no learned residual
  mixing matrix or Sinkhorn projection. The learned exit gates contract all streams
  before the final norm. To isolate the effect of that head, use
  `--no-mhc-learned-output-contract` for mean contraction and a separate run name.
- DA-mHC layouts, mHC blueprints, H_res probes and the cuTile backend do not apply
  to this implementation. This is the uniform Hy4 variant. Block-iHC and lattice
  extensions are separate architectures.

The implementation follows the local compass-merge checkout at revision
`ebb25596b0780e85119cb573ee75d2f5d48914e0`. The GPT residual adapter carries the
residual alias and write gate between operations. The native and fused implementations
share the same checkpoint keys.

## Four-stream tuning on Hopper

For fused training with `MHC_RECOMPUTE=0`, `ladder/train.sh` exports the following
defaults on every node. Each row applies at the listed microbatch size (MBS)
and sequence length 4096. All unlisted switches are off.

| Config | MBS | Global batch | `RESID=ihc4` | `RESID=mhc4` |
|---|---:|---:|---|---|
| Llama3 and Qwen3 R1/R2 | 8 | 256 | P0 | P0 + P2 |
| Llama3 R3 | 12 | 384 | P0 + P1 + P4 | P0 + P1 + P4 |
| Qwen3 R3 | 4 | 384 | P0 | P0 + P2 |

On 4 H200s, Llama3 R3 ran out of memory with P0 alone. Both variants completed
25 steps with P0 + P1 + P4. Qwen3 R3 fit without reconstruction and ran faster
that way. P2 improved the Llama3 R2 mHC training run and the kernel benchmarks
for the other shapes. Its end-to-end benefit on the other rungs is unverified.

To preview a single Polaris idle job from the repository root, run

```bash
CONFIG=llama3_r3 RESID=ihc4 DRY_RUN=1 bash ladder/launch/hc4_idle.sh
CONFIG=qwen3_r2 RESID=mhc4 DRY_RUN=1 bash ladder/launch/hc4_idle.sh
```

Remove `DRY_RUN=1` to submit with the Megatron environment active. The launcher
requests four GPUs on one node and defaults to Muon, LR `2e-3`, seed 1234 and
`OUT_ROOT=$HOME/ckpts/hc4`. It keeps the full Ladder schedule and optimizer
checkpoints. Resubmit the same run to resume if it reaches the Slurm time limit.

Set individual switches in the environment to override the table. For a fused
baseline set all five to zero. Check the `HC4` line in the launch plan. Use a
distinct `RUN` for comparisons because the switches do not change the run name
or checkpoint keys. Direct Python launches use the defaults below.

| Switch | Python default | Effect |
|---|---|---|
| `HC4_P0` | 1 | Tune the BF16 column backward for the five shapes below. iHC uses IEEE FP32 dots. mHC keeps its existing projection precision. |
| `HC4_P1` | 0 | Fuse attention write-back with the MLP read projection inside a dense GPT layer. The MLP-to-next-layer boundary stays separate. |
| `HC4_P2` | 0 | Run two 4×4 Sinkhorn backward matrices per warp with a local normalization history. Requires FP32, 20 iterations and an even matrix count. |
| `HC4_P3` | 0 | Evaluate the eight iHC projection outputs with BF16 tensor-core dots, three weight parts and FP32 accumulation. |
| `HC4_P4` | 0 | Limit R3 partial-gradient workspace. With P1 enabled, reconstruct the post-attention residual in backward to save activation memory. |

The read and column kernels select BF16 SM90 inputs by actual local token count
and channel width. P2 uses the matrix conditions in the table independently.

| Model | Tokens per microbatch per rank | Channels | MBS at 4096 |
|---|---:|---:|---:|
| Llama3 R1 / Qwen3 R2 | 32768 | 1024 | 8 |
| Llama3 R2 | 32768 | 1280 | 8 |
| Llama3 R3 | 49152 | 1536 | 12 |
| Qwen3 R1 | 32768 | 768 | 8 |
| Qwen3 R3 | 16384 | 1536 | 4 |

P1 requires training with a uniform width, zero hidden dropout, no linear bias,
no residual replay, no CPU offload and no CUDA graphs. For mHC it also requires
the Triton fused read. P2–P4 are experimental. Different reduction orders may
change gradients. Compare step time, peak allocation and numerical parity
before enabling these options for a long run.
