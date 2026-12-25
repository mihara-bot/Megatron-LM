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
