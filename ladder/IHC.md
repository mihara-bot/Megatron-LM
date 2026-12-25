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

Set the environment variables before starting Python, on every rank. Use
`RESID=ihc4` or `RESID=mhc4` and `MHC_FUSED=1`. For a baseline set all five
switches to zero. The switches do not change checkpoint keys. Use distinct
run directories for comparisons because these flags do not change the Ladder run name.

| Switch | Default | Effect |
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

For a launch preview with the usual Ladder data and output environment, run

```bash
CONFIG=llama3_r2 RESID=ihc4 MHC_FUSED=1 MHC_RECOMPUTE=0 HC4_P1=1 HC4_P3=1 \
    RUN=llama3_r2_ihc4_p013 DRY_RUN=1 bash ladder/train.sh
```
