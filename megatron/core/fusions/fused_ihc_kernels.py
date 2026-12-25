# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://git.garena.com/shopee/llm/pretraining/compass-mcore.git
# revision ebb25596b0780e85119cb573ee75d2f5d48914e0 (BSD-3-Clause, see LICENSE).

"""Triton kernels for identity Hyper-Connections (iHC, Hy4).

Each iHC connection is memory bound: the dominant traffic is the n-stream tensor
(n*C activations per token). The kernels below keep the gate math in FP32 and touch the
streams as few times as possible:

* ``ihc_pre_fused``: one kernel reads the streams once for the RMS statistic and the
  2n gate projections (FP32 FMAs by default, optionally BF16 MMA with split weights)
  and writes the read-gated aggregate. Its backward computes the
  gate gradients per row and then, in a single column-blocked pass, the stream gradient
  (aggregate + projection + RMS terms, plus the identity-residual gradient) and
  deterministic per-split partial sums of the projection-weight gradient.
* ``ihc_mappings`` / ``ihc_aggregate``: the same pieces separately, for the mHC
  recompute path, which checkpoints only the aggregate.
* ``ihc_post``: identity-residual write-back ``x_j + post_j * (y + bias)`` in FP32, cast on
  store; its backward reuses the incoming gradient as the residual gradient.

No kernel synchronizes with the host, and launch shapes depend only on tensor shapes, so the
ops can be captured in CUDA graphs. Every op falls back to the torch reference in
``megatron.core.transformer.identity_hyper_connection`` when Triton is unavailable
or the input is not on a CUDA device.
"""

import functools
import logging
from typing import Optional, Tuple

import torch
from torch import Tensor

from megatron.core._rank_utils import log_single_rank
from megatron.core.fusions import hc_four
from megatron.core.fusions.fused_mhc_kernels import is_triton_available

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

_BACKEND_LOGGED = False

# Launch parameters. The projection keeps a [BLOCK_M, NOUT_P2, BLOCK_K] FP32 partial-sum
# accumulator in registers and reduces it once after the K loop (reducing every iteration
# was ~4.5x slower on B300), so BLOCK_M * BLOCK_K stays small.
_MAP_BLOCK_M = 8
_MAP_BLOCK_K = 64
_AGG_BLOCK_C = 256
# Column pass: tensor-core tiles need >= 16 rows/cols; 16 programs per SM over (K, M) splits.
_COLS_BLOCK_M = 32
_COLS_BLOCK_K = 128
_COLS_PROGRAMS_PER_SM = 16
_ELEM_BLOCK_M = 4
_ELEM_BLOCK_C = 256


@functools.lru_cache(maxsize=None)
def _device_supported(device_index: int) -> bool:
    # Generic column-pass GEMMs use 3xTF32 tensor-core dots (Ampere or newer).
    return torch.cuda.get_device_capability(device_index)[0] >= 8


def _use_triton(*tensors: Tensor) -> bool:
    return (
        _HAVE_TRITON
        and is_triton_available()
        and all(t.is_cuda for t in tensors)
        and tensors[0].numel() > 0
        and _device_supported(tensors[0].device.index)
    )


def require_ihc_triton(x: Tensor) -> None:
    """Reject an explicit Triton request on unsupported hosts instead of using PyTorch."""
    if not _use_triton(x):
        raise RuntimeError("iHC Triton requires Triton and a CUDA device with capability >= 8.0.")


def log_fused_ihc_backend_once() -> None:
    """Log the iHC kernel backend once per process."""
    global _BACKEND_LOGGED
    if _BACKEND_LOGGED:
        return
    _BACKEND_LOGGED = True
    backend = "triton" if (_HAVE_TRITON and is_triton_available()) else "native torch"
    log_single_rank(logger, logging.INFO, f"[iHC] fused backend selection: {backend}")


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


if _HAVE_TRITON:

    # Layout rule for these kernels (measured on B300): never reduce a 3-D tile over its
    # middle axis -- Triton then picks a layout that runs ~10x below memory bandwidth.
    # Cross-stream sums are unrolled over the n streams on 2-D [rows, channels] tiles;
    # reductions over the channel axis either run per tile on 2-D tiles or accumulate a
    # 3-D partial sum elementwise and reduce its last/first axis once after the loop.

    @triton.jit
    def _ihc_gate_epilogue(
        acc,
        ss,
        rows64,
        row_mask,
        cols,
        col_mask,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        mixes_ptr,
        r_ptr,
        rms_eps,
        hc_eps,
        magnitude,
        N: tl.constexpr,
        K: tl.constexpr,
    ):
        """Hy4 gates from the raw projection ``acc`` [BLOCK_M, NOUT_P2] and ``ss = sum(x**2)``.

        Stores mixes, r, pre and post; returns the gates (pre in columns < N).
        """
        NOUT: tl.constexpr = 2 * N
        r = tl.rsqrt(ss / K + rms_eps)
        mixes = acc * r[:, None]
        is_pre = cols < N
        scale_v = tl.where(is_pre, tl.load(scale_ptr), tl.load(scale_ptr + 1))
        base_v = tl.load(base_ptr + cols, mask=col_mask, other=0.0)
        sig = tl.sigmoid(mixes * scale_v[None, :] + base_v[None, :])
        mag_v = tl.where(is_pre, 1.0, magnitude)
        gate = mag_v[None, :] * sig + hc_eps

        tl.store(
            mixes_ptr + rows64[:, None] * NOUT + cols[None, :],
            mixes,
            mask=row_mask[:, None] & col_mask[None, :],
        )
        tl.store(r_ptr + rows64, r, mask=row_mask)
        tl.store(
            pre_ptr + rows64[:, None] * N + cols[None, :],
            gate,
            mask=row_mask[:, None] & is_pre[None, :],
        )
        tl.store(
            post_ptr + rows64[:, None] * N + (cols - N)[None, :],
            gate,
            mask=row_mask[:, None] & ((cols >= N) & col_mask)[None, :],
        )
        return gate

    @triton.jit
    def _ihc_map_fwd_kernel(
        x_ptr,
        fn_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        mixes_ptr,
        r_ptr,
        agg_ptr,
        M,
        rms_eps,
        hc_eps,
        magnitude,
        N: tl.constexpr,
        C: tl.constexpr,
        NOUT_P2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        WRITE_AGG: tl.constexpr,
        previous=None,
        write_gate=None,
        branch=None,
        w2=None,
        w3=None,
        WRITE: tl.constexpr = False,
        MMA: tl.constexpr = False,
    ):
        """Gates (and optionally the aggregate) for BLOCK_M rows of the [M, N*C] streams."""
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = 2 * N
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT

        ss2 = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
        if MMA:
            # Eight output columns padded to one MMA tile. Split FP32 weights
            # into three BF16 parts, as in the mHC projection.
            acc16 = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
        else:
            acc3 = tl.zeros([BLOCK_M, NOUT_P2, BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            offsets = rows64[:, None] * K + ks[None, :]
            mask = row_mask[:, None] & (ks < K)[None, :]
            if WRITE:
                tl.static_assert(C % BLOCK_K == 0)
                old = tl.load(previous + offsets, mask=mask, other=0.0).to(tl.float32)
                hp = tl.load(write_gate + rows64 * N + k0 // C, mask=row_mask, other=0.0)
                y = tl.load(branch + rows64[:, None] * C + (ks % C)[None, :], mask=mask, other=0.0)
                raw = (old + hp[:, None] * y.to(tl.float32)).to(tl.bfloat16)
                tl.store(x_ptr + offsets, raw, mask=mask)
            else:
                raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            x = raw.to(tl.float32)
            ss2 += x * x
            if MMA:
                out_idx = tl.arange(0, 16)
                wi = out_idx[None, :] * K + ks[:, None]
                valid = (ks < K)[:, None] & (out_idx < 8)[None, :]
                acc16 = tl.dot(raw, tl.load(fn_ptr + wi, mask=valid, other=0.0), acc16)
                acc16 = tl.dot(raw, tl.load(w2 + wi, mask=valid, other=0.0), acc16)
                acc16 = tl.dot(raw, tl.load(w3 + wi, mask=valid, other=0.0), acc16)
            else:
                w = tl.load(
                    fn_ptr + cols[:, None] * K + ks[None, :],
                    mask=col_mask[:, None] & (ks < K)[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc3 += x[:, None, :] * w[None, :, :]
        ss = tl.sum(ss2, axis=1)
        if MMA:
            acc, _ = tl.split(tl.permute(tl.reshape(acc16, (BLOCK_M, 2, 8)), (0, 2, 1)))
        else:
            acc = tl.sum(acc3, axis=2)
        if WRITE:
            # The aggregate below uses a different layout from the stores above.
            tl.debug_barrier()
        gate = _ihc_gate_epilogue(
            acc,
            ss,
            rows64,
            row_mask,
            cols,
            col_mask,
            scale_ptr,
            base_ptr,
            pre_ptr,
            post_ptr,
            mixes_ptr,
            r_ptr,
            rms_eps,
            hc_eps,
            magnitude,
            N,
            K,
        )

        if WRITE_AGG:
            # The row block was just streamed for the projection, so this re-read is
            # served from L2 for the small BLOCK_M used here.
            for c0 in range(0, C, BLOCK_C):
                cs = c0 + tl.arange(0, BLOCK_C)
                mask2 = row_mask[:, None] & (cs < C)[None, :]
                out = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
                for j in tl.static_range(N):
                    pre_j = tl.sum(tl.where(cols[None, :] == j, gate, 0.0), axis=1)
                    xj = tl.load(
                        x_ptr + rows64[:, None] * K + j * C + cs[None, :], mask=mask2, other=0.0
                    ).to(tl.float32)
                    out += pre_j[:, None] * xj
                tl.store(
                    agg_ptr + rows64[:, None] * C + cs[None, :],
                    out.to(agg_ptr.dtype.element_ty),
                    mask=mask2,
                )

    @triton.jit
    def _ihc_map_bwd_rows_kernel(
        x_ptr,
        g_agg_ptr,
        dpre_ptr,
        dpost_ptr,
        mixes_ptr,
        r_ptr,
        scale_ptr,
        base_ptr,
        dproj_ptr,
        coef_ptr,
        dl_ptr,
        M,
        magnitude,
        N: tl.constexpr,
        C: tl.constexpr,
        NOUT_P2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        COMPUTE_DPRE: tl.constexpr,
    ):
        """Per-row gate gradients -> projection / RMS coefficients for the column pass."""
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = 2 * N
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT
        is_pre = cols < N
        is_post = (cols >= N) & col_mask

        if COMPUTE_DPRE:
            # d pre_j = <grad_aggregate, x_j>
            dgate = tl.zeros([BLOCK_M, NOUT_P2], dtype=tl.float32)
            for c0 in range(0, C, BLOCK_C):
                cs = c0 + tl.arange(0, BLOCK_C)
                mask2 = row_mask[:, None] & (cs < C)[None, :]
                g = tl.load(
                    g_agg_ptr + rows64[:, None] * C + cs[None, :], mask=mask2, other=0.0
                ).to(tl.float32)
                for j in tl.static_range(N):
                    xj = tl.load(
                        x_ptr + rows64[:, None] * K + j * C + cs[None, :], mask=mask2, other=0.0
                    ).to(tl.float32)
                    part = tl.sum(g * xj, axis=1)
                    dgate += tl.where(cols[None, :] == j, part[:, None], 0.0)
        else:
            dgate = tl.load(
                dpre_ptr + rows64[:, None] * N + cols[None, :],
                mask=row_mask[:, None] & is_pre[None, :],
                other=0.0,
            )
        dgate += tl.load(
            dpost_ptr + rows64[:, None] * N + (cols - N)[None, :],
            mask=row_mask[:, None] & is_post[None, :],
            other=0.0,
        )

        mixes = tl.load(
            mixes_ptr + rows64[:, None] * NOUT + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        r = tl.load(r_ptr + rows64, mask=row_mask, other=1.0)
        scale_v = tl.where(is_pre, tl.load(scale_ptr), tl.load(scale_ptr + 1))
        base_v = tl.load(base_ptr + cols, mask=col_mask, other=0.0)
        sig = tl.sigmoid(mixes * scale_v[None, :] + base_v[None, :])
        mag_v = tl.where(is_pre, 1.0, magnitude)
        dl = dgate * mag_v[None, :] * sig * (1.0 - sig)
        dmix = dl * scale_v[None, :]
        dproj = dmix * r[:, None]
        # mixes = proj * r and r = (mean(x^2) + eps)^-1/2  =>  dr/dx = -r^3 x / K
        dr = tl.sum(dmix * mixes, axis=1) / r
        coef = -dr * r * r * r / K

        out_mask = row_mask[:, None] & col_mask[None, :]
        tl.store(dproj_ptr + rows64[:, None] * NOUT + cols[None, :], dproj, mask=out_mask)
        tl.store(dl_ptr + rows64[:, None] * NOUT + cols[None, :], dl, mask=out_mask)
        tl.store(coef_ptr + rows64, coef, mask=row_mask)

    @triton.jit
    def _ihc_map_bwd_cols_kernel(
        x_ptr,
        fn_ptr,
        dproj_ptr,
        coef_ptr,
        pre_ptr,
        g_agg_ptr,
        g_res_ptr,
        dx_ptr,
        ws_ptr,
        M,
        rows_per_split,
        N: tl.constexpr,
        C: tl.constexpr,
        NOUT_P2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_AGG: tl.constexpr,
        HAS_GRES: tl.constexpr,
        PRECISION: tl.constexpr = "tf32x3",
    ):
        """Stream gradient and per-split partial projection-weight gradient for a K block.

        Both projection terms are small GEMMs using 3xTF32 or IEEE FP32:
        dx += dproj [BLOCK_M, NOUT_P2] @ fn [NOUT_P2, BLOCK_K] and
        dfn += dproj^T @ x (split over M; the splits are summed on the host side).
        """
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = 2 * N
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = ks < K
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT
        stream_of_k = ks // C
        chan_of_k = ks % C
        w = tl.load(
            fn_ptr + cols[:, None] * K + ks[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dfn = tl.zeros([NOUT_P2, BLOCK_K], dtype=tl.float32)

        m_start = pid_s * rows_per_split
        m_end = tl.minimum(m_start + rows_per_split, M)
        for m0 in range(m_start, m_end, BLOCK_M):
            rows = m0 + tl.arange(0, BLOCK_M)
            row_mask = rows < m_end
            rows64 = rows.to(tl.int64)
            mask2 = row_mask[:, None] & k_mask[None, :]
            x = tl.load(x_ptr + rows64[:, None] * K + ks[None, :], mask=mask2, other=0.0).to(
                tl.float32
            )
            dproj = tl.load(
                dproj_ptr + rows64[:, None] * NOUT + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            coef = tl.load(coef_ptr + rows64, mask=row_mask, other=0.0)
            dx = coef[:, None] * x + tl.dot(dproj, w, input_precision=PRECISION)
            if HAS_AGG:
                pre = tl.load(
                    pre_ptr + rows64[:, None] * N + stream_of_k[None, :], mask=mask2, other=0.0
                )
                g = tl.load(
                    g_agg_ptr + rows64[:, None] * C + chan_of_k[None, :], mask=mask2, other=0.0
                ).to(tl.float32)
                dx += pre * g
            if HAS_GRES:
                dx += tl.load(
                    g_res_ptr + rows64[:, None] * K + ks[None, :], mask=mask2, other=0.0
                ).to(tl.float32)
            tl.store(
                dx_ptr + rows64[:, None] * K + ks[None, :],
                dx.to(dx_ptr.dtype.element_ty),
                mask=mask2,
            )
            dfn += tl.dot(tl.trans(dproj), x, input_precision=PRECISION)

        tl.store(
            ws_ptr + pid_s.to(tl.int64) * NOUT * K + cols[:, None] * K + ks[None, :],
            dfn,
            mask=col_mask[:, None] & k_mask[None, :],
        )

    @triton.jit
    def _ihc_agg_fwd_kernel(
        x_ptr,
        pre_ptr,
        out_ptr,
        M,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """out[m, c] = sum_j pre[m, j] * x[m, j, c], FP32 accumulation."""
        K: tl.constexpr = N * C
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        mask2 = row_mask[:, None] & (cs < C)[None, :]
        out = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        for j in tl.static_range(N):
            pre_j = tl.load(pre_ptr + rows64 * N + j, mask=row_mask, other=0.0)
            xj = tl.load(
                x_ptr + rows64[:, None] * K + j * C + cs[None, :], mask=mask2, other=0.0
            ).to(tl.float32)
            out += pre_j[:, None] * xj
        tl.store(
            out_ptr + rows64[:, None] * C + cs[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask2,
        )

    @triton.jit
    def _ihc_agg_bwd_kernel(
        x_ptr,
        pre_ptr,
        g_ptr,
        dx_ptr,
        dpre_ptr,
        M,
        N: tl.constexpr,
        N_P2: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """dx_j = pre_j * g and dpre_j = <g, x_j> (FP32)."""
        K: tl.constexpr = N * C
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        ncols = tl.arange(0, N_P2)
        dpre = tl.zeros([BLOCK_M, N_P2], dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cs = c0 + tl.arange(0, BLOCK_C)
            mask2 = row_mask[:, None] & (cs < C)[None, :]
            g = tl.load(g_ptr + rows64[:, None] * C + cs[None, :], mask=mask2, other=0.0).to(
                tl.float32
            )
            for j in tl.static_range(N):
                pre_j = tl.load(pre_ptr + rows64 * N + j, mask=row_mask, other=0.0)
                offs = rows64[:, None] * K + j * C + cs[None, :]
                xj = tl.load(x_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
                tl.store(
                    dx_ptr + offs, (pre_j[:, None] * g).to(dx_ptr.dtype.element_ty), mask=mask2
                )
                dpre += tl.where(ncols[None, :] == j, tl.sum(g * xj, axis=1)[:, None], 0.0)
        tl.store(
            dpre_ptr + rows64[:, None] * N + ncols[None, :],
            dpre,
            mask=row_mask[:, None] & (ncols < N)[None, :],
        )

    @triton.jit
    def _ihc_post_fwd_kernel(
        res_ptr,
        post_ptr,
        y_ptr,
        bias_ptr,
        out_ptr,
        M,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """out_j = res_j + post_j * (y + bias), computed in FP32, stored in out's dtype."""
        K: tl.constexpr = N * C
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        row_mask = rows < M
        c_mask = cs < C
        rows64 = rows.to(tl.int64)
        mask2 = row_mask[:, None] & c_mask[None, :]
        y = tl.load(y_ptr + rows64[:, None] * C + cs[None, :], mask=mask2, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y += tl.load(bias_ptr + cs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
        for j in tl.static_range(N):
            post_j = tl.load(post_ptr + rows64 * N + j, mask=row_mask, other=0.0)
            offs = rows64[:, None] * K + j * C + cs[None, :]
            res = tl.load(res_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
            tl.store(
                out_ptr + offs, (res + post_j[:, None] * y).to(out_ptr.dtype.element_ty), mask=mask2
            )

    @triton.jit
    def _ihc_post_bwd_kernel(
        go_ptr,
        post_ptr,
        y_ptr,
        bias_ptr,
        gy_ptr,
        gpost_ptr,
        M,
        N: tl.constexpr,
        N_P2: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """g_y = sum_j post_j * go_j and g_post_j = <go_j, y + bias> (FP32)."""
        K: tl.constexpr = N * C
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        ncols = tl.arange(0, N_P2)
        gpost = tl.zeros([BLOCK_M, N_P2], dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cs = c0 + tl.arange(0, BLOCK_C)
            c_mask = cs < C
            mask2 = row_mask[:, None] & c_mask[None, :]
            y = tl.load(y_ptr + rows64[:, None] * C + cs[None, :], mask=mask2, other=0.0).to(
                tl.float32
            )
            if HAS_BIAS:
                y += tl.load(bias_ptr + cs, mask=c_mask, other=0.0).to(tl.float32)[None, :]
            gy = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
            for j in tl.static_range(N):
                post_j = tl.load(post_ptr + rows64 * N + j, mask=row_mask, other=0.0)
                go = tl.load(
                    go_ptr + rows64[:, None] * K + j * C + cs[None, :], mask=mask2, other=0.0
                ).to(tl.float32)
                gy += post_j[:, None] * go
                gpost += tl.where(ncols[None, :] == j, tl.sum(go * y, axis=1)[:, None], 0.0)
            tl.store(
                gy_ptr + rows64[:, None] * C + cs[None, :],
                gy.to(gy_ptr.dtype.element_ty),
                mask=mask2,
            )
        tl.store(
            gpost_ptr + rows64[:, None] * N + ncols[None, :],
            gpost,
            mask=row_mask[:, None] & (ncols < N)[None, :],
        )


# ============================================================================
# Launch helpers
# ============================================================================


def _launch_map_fwd(x2d, fn, scale, base, n, rms_eps, hc_eps, magnitude, agg=None, write=()):
    M, K = x2d.shape
    C = K // n
    dev = x2d.device
    pre = torch.empty(M, n, device=dev, dtype=torch.float32)
    post = torch.empty(M, n, device=dev, dtype=torch.float32)
    mixes = torch.empty(M, 2 * n, device=dev, dtype=torch.float32)
    r = torch.empty(M, device=dev, dtype=torch.float32)
    mma = hc_four.IHC_PROJECTION and agg is not None and hc_four.supported(x2d, n)
    if mma:
        from megatron.core.fusions.fused_mhc_read import _bf16_parts

        w1, w2, w3 = _bf16_parts(fn.float())
    else:
        w1, w2, w3 = fn, None, None
    block_m = 32 if mma else _MAP_BLOCK_M
    grid = (triton.cdiv(M, block_m),)
    _ihc_map_fwd_kernel[grid](
        x2d,
        w1,
        scale,
        base,
        pre,
        post,
        mixes,
        r,
        agg if agg is not None else pre,
        M,
        float(rms_eps),
        float(hc_eps),
        float(magnitude),
        N=n,
        C=C,
        NOUT_P2=max(_next_pow2(2 * n), 2),
        BLOCK_M=block_m,
        BLOCK_K=_MAP_BLOCK_K,
        BLOCK_C=_AGG_BLOCK_C,
        WRITE_AGG=agg is not None,
        previous=write[0] if write else None,
        write_gate=write[1] if write else None,
        branch=write[2] if write else None,
        w2=w2,
        w3=w3,
        WRITE=bool(write),
        MMA=mma,
        num_warps=4,
    )
    return pre, post, mixes, r


def _launch_map_bwd(
    x2d,
    fn,
    scale,
    base,
    mixes,
    r,
    n,
    magnitude,
    dpost,
    *,
    dpre=None,
    g_agg=None,
    pre=None,
    g_res=None,
):
    """Return (dx, d_fn, d_scale, d_base). Pass ``dpre`` (mapping-only) or ``g_agg``/``pre``."""
    M, K = x2d.shape
    C = K // n
    dev = x2d.device
    nout_p2 = max(_next_pow2(2 * n), 2)
    dproj = torch.empty(M, 2 * n, device=dev, dtype=torch.float32)
    dl = torch.empty(M, 2 * n, device=dev, dtype=torch.float32)
    coef = torch.empty(M, device=dev, dtype=torch.float32)
    compute_dpre = g_agg is not None
    _ihc_map_bwd_rows_kernel[(triton.cdiv(M, _MAP_BLOCK_M),)](
        x2d,
        g_agg if compute_dpre else dpost,
        dpre if not compute_dpre else dpost,
        dpost,
        mixes,
        r,
        scale,
        base,
        dproj,
        coef,
        dl,
        M,
        float(magnitude),
        N=n,
        C=C,
        NOUT_P2=nout_p2,
        BLOCK_M=_MAP_BLOCK_M,
        BLOCK_C=_AGG_BLOCK_C,
        COMPUTE_DPRE=compute_dpre,
        num_warps=4,
    )

    tuned = (
        hc_four.TUNE_COLUMNS and compute_dpre and g_res is not None and hc_four.supported(x2d, n)
    )
    block_m = 16 if tuned else _COLS_BLOCK_M
    programs = 24 if tuned else _COLS_PROGRAMS_PER_SM
    if hc_four.LOW_MEMORY and C == 1536 and hc_four.supported(x2d, n):
        # Limit the temporary FP32 partial-weight buffer, retaining ordered reduction.
        programs = 8
    num_k_blocks = triton.cdiv(K, _COLS_BLOCK_K)
    num_m_blocks = triton.cdiv(M, block_m)
    split = max(1, min(num_m_blocks, triton.cdiv(programs * _num_sms(dev.index), num_k_blocks)))
    rows_per_split = triton.cdiv(num_m_blocks, split) * block_m
    split = triton.cdiv(M, rows_per_split)
    dx = torch.empty_like(x2d)
    ws = torch.empty(split, 2 * n, K, device=dev, dtype=torch.float32)
    _ihc_map_bwd_cols_kernel[(num_k_blocks, split)](
        x2d,
        fn,
        dproj,
        coef,
        pre if compute_dpre else dproj,
        g_agg if compute_dpre else dproj,
        g_res if g_res is not None else dproj,
        dx,
        ws,
        M,
        rows_per_split,
        N=n,
        C=C,
        NOUT_P2=max(nout_p2, 16),
        BLOCK_M=block_m,
        BLOCK_K=_COLS_BLOCK_K,
        HAS_AGG=compute_dpre,
        HAS_GRES=g_res is not None,
        PRECISION="ieee" if tuned else "tf32x3",
        num_warps=2 if tuned else 4,
    )
    d_fn = ws.sum(dim=0)
    d_base = dl.sum(dim=0)
    weighted = dl * mixes
    d_scale = torch.stack((weighted[:, :n].sum(), weighted[:, n:].sum()))
    return dx, d_fn, d_scale, d_base


def _check_ihc_inputs(x: Tensor, fn: Tensor, n: int) -> None:
    if x.shape[-1] % n != 0:
        raise ValueError(f"iHC streams width {x.shape[-1]} is not divisible by n={n}")
    if fn.shape != (2 * n, x.shape[-1]):
        raise ValueError(f"iHC fn shape {tuple(fn.shape)} != {(2 * n, x.shape[-1])}")


# ============================================================================
# Autograd functions
# ============================================================================


class _IHCMappings(torch.autograd.Function):
    """(pre, post) gates from [M, n*C] streams."""

    @staticmethod
    def forward(ctx, x2d, fn, scale, base, n, rms_eps, hc_eps, magnitude):
        _check_ihc_inputs(x2d, fn, n)
        x2d = x2d.contiguous()
        fn_c, scale_c, base_c = fn.contiguous(), scale.contiguous(), base.contiguous()
        pre, post, mixes, r = _launch_map_fwd(
            x2d, fn_c, scale_c, base_c, n, rms_eps, hc_eps, magnitude
        )
        ctx.save_for_backward(x2d, fn_c, scale_c, base_c, mixes, r)
        ctx.n, ctx.magnitude = n, magnitude
        ctx.param_dtypes = (fn.dtype, scale.dtype, base.dtype)
        return pre, post

    @staticmethod
    def backward(ctx, g_pre, g_post):
        x2d, fn, scale, base, mixes, r = ctx.saved_tensors
        n = ctx.n
        if g_pre is None:
            g_pre = torch.zeros_like(mixes[:, :n])
        if g_post is None:
            g_post = torch.zeros_like(mixes[:, :n])
        dx, d_fn, d_scale, d_base = _launch_map_bwd(
            x2d,
            fn,
            scale,
            base,
            mixes,
            r,
            n,
            ctx.magnitude,
            g_post.float().contiguous(),
            dpre=g_pre.float().contiguous(),
        )
        fn_dt, scale_dt, base_dt = ctx.param_dtypes
        return (
            dx,
            d_fn.to(fn_dt),
            d_scale.to(scale_dt),
            d_base.to(base_dt),
            None,
            None,
            None,
            None,
        )


class _IHCPreFused(torch.autograd.Function):
    """Gates + aggregate in one pass; also returns an alias of the streams for the residual."""

    @staticmethod
    def forward(ctx, x, fn, scale, base, n, rms_eps, hc_eps, magnitude, *write):
        _check_ihc_inputs(x, fn, n)
        lead = x.shape[:-1]
        K = x.shape[-1]
        C = K // n
        x2d = x.reshape(-1, K).contiguous()
        if write:
            post_in, y = write
            write = (x2d, post_in.contiguous(), y.contiguous())
            x2d = torch.empty_like(x2d)
        fn_c, scale_c, base_c = fn.contiguous(), scale.contiguous(), base.contiguous()
        agg = torch.empty(x2d.shape[0], C, device=x.device, dtype=x.dtype)
        pre, post, mixes, r = _launch_map_fwd(
            x2d, fn_c, scale_c, base_c, n, rms_eps, hc_eps, magnitude, agg=agg, write=write
        )
        ctx.replay_write = bool(write) and hc_four.LOW_MEMORY and C == 1536
        # For the identity write, dx aliases the residual gradient. Its input
        # is only needed if we elect to reconstruct the intermediate streams.
        saved_x = write[0] if ctx.replay_write else x2d
        ctx.save_for_backward(saved_x, fn_c, scale_c, base_c, mixes, r, pre, *write[1:])
        ctx.n, ctx.magnitude, ctx.lead = n, magnitude, lead
        ctx.param_dtypes = (fn.dtype, scale.dtype, base.dtype)
        return agg.view(*lead, C), post.view(*lead, n), x2d.view_as(x) if write else x.view_as(x)

    @staticmethod
    def backward(ctx, g_agg, g_post, g_res):
        x2d, fn, scale, base, mixes, r, pre, *write = ctx.saved_tensors
        n = ctx.n
        M, K = x2d.shape
        if ctx.replay_write:
            x2d = ihc_post(x2d.view(*ctx.lead, K), *write, None).view(M, K)
        if g_agg is None:
            g_agg = torch.zeros(M, K // n, device=x2d.device, dtype=x2d.dtype)
        if g_post is None:
            g_post = torch.zeros_like(pre)
        dx, d_fn, d_scale, d_base = _launch_map_bwd(
            x2d,
            fn,
            scale,
            base,
            mixes,
            r,
            n,
            ctx.magnitude,
            g_post.reshape(M, n).float().contiguous(),
            g_agg=g_agg.reshape(M, K // n).contiguous(),
            pre=pre,
            g_res=None if g_res is None else g_res.reshape(M, K).contiguous(),
        )
        fn_dt, scale_dt, base_dt = ctx.param_dtypes
        extra = ()
        if write:
            hp, y = write
            _, dhp, dy, _ = _post_grads(
                dx.view(*ctx.lead, K), hp.view(M, n), y.view(M, K // n), None, hp.dtype
            )
            extra = (dhp, dy)
        return (
            dx.view(*ctx.lead, K),
            d_fn.to(fn_dt),
            d_scale.to(scale_dt),
            d_base.to(base_dt),
            None,
            None,
            None,
            None,
            *extra,
        )


class _IHCAggregate(torch.autograd.Function):
    """sum_j pre_j * x_j for [s, b, n, C] streams."""

    @staticmethod
    def forward(ctx, x, pre):
        s, b, n, C = x.shape
        M = s * b
        x2d = x.reshape(M, n * C).contiguous()
        pre2d = pre.reshape(M, n).float().contiguous()
        result = torch.empty(s, b, C, device=x.device, dtype=x.dtype)
        _ihc_agg_fwd_kernel[(triton.cdiv(M, _ELEM_BLOCK_M), triton.cdiv(C, _ELEM_BLOCK_C))](
            x2d,
            pre2d,
            result,
            M,
            N=n,
            C=C,
            BLOCK_M=_ELEM_BLOCK_M,
            BLOCK_C=_ELEM_BLOCK_C,
            num_warps=4,
        )
        ctx.save_for_backward(x2d, pre2d)
        ctx.shape, ctx.pre_dtype = (s, b, n, C), pre.dtype
        return result

    @staticmethod
    def backward(ctx, g):
        x2d, pre2d = ctx.saved_tensors
        s, b, n, C = ctx.shape
        M = s * b
        dx = torch.empty_like(x2d)
        dpre = torch.empty(M, n, device=x2d.device, dtype=torch.float32)
        _ihc_agg_bwd_kernel[(triton.cdiv(M, _ELEM_BLOCK_M),)](
            x2d,
            pre2d,
            g.reshape(M, C).contiguous(),
            dx,
            dpre,
            M,
            N=n,
            N_P2=max(_next_pow2(n), 2),
            C=C,
            BLOCK_M=_ELEM_BLOCK_M,
            BLOCK_C=_ELEM_BLOCK_C,
            num_warps=4,
        )
        return dx.view(s, b, n, C), dpre.view(s, b, n).to(ctx.pre_dtype)


class _IHCPost(torch.autograd.Function):
    """Identity-residual write-back residual_j + post_j * (y + bias)."""

    @staticmethod
    def forward(ctx, residual, post, y, bias):
        s, b, K = residual.shape
        n = post.shape[-1]
        C = K // n
        M = s * b
        res2d = residual.reshape(M, K).contiguous()
        post2d = post.reshape(M, n).float().contiguous()
        y2d = y.reshape(M, C).contiguous()
        out = torch.empty(s, b, K, device=residual.device, dtype=residual.dtype)
        _ihc_post_fwd_kernel[(triton.cdiv(M, _ELEM_BLOCK_M), triton.cdiv(C, _ELEM_BLOCK_C))](
            res2d,
            post2d,
            y2d,
            bias if bias is not None else y2d,
            out,
            M,
            N=n,
            C=C,
            BLOCK_M=_ELEM_BLOCK_M,
            BLOCK_C=_ELEM_BLOCK_C,
            HAS_BIAS=bias is not None,
            num_warps=4,
        )
        ctx.save_for_backward(post2d, y2d, bias)
        ctx.post_dtype = post.dtype
        return out

    @staticmethod
    def backward(ctx, go):
        post2d, y2d, bias = ctx.saved_tensors
        return _post_grads(go, post2d, y2d, bias, ctx.post_dtype)


def _post_grads(go, post2d, y2d, bias, post_dtype):
    s, b, _ = go.shape
    n, C = post2d.shape[-1], y2d.shape[-1]
    M = s * b
    go2d = go.reshape(M, n * C).contiguous()
    gy = torch.empty_like(y2d)
    gpost = torch.empty(M, n, device=go.device, dtype=torch.float32)
    _ihc_post_bwd_kernel[(triton.cdiv(M, _ELEM_BLOCK_M),)](
        go2d,
        post2d,
        y2d,
        bias if bias is not None else y2d,
        gy,
        gpost,
        M,
        N=n,
        N_P2=max(_next_pow2(n), 2),
        C=C,
        BLOCK_M=_ELEM_BLOCK_M,
        BLOCK_C=_ELEM_BLOCK_C,
        HAS_BIAS=bias is not None,
        num_warps=4,
    )
    g_bias = None
    if bias is not None:
        g_bias = (go2d.view(M, n, C).float() * post2d.unsqueeze(-1)).sum(dim=(0, 1)).to(bias.dtype)
    return go, gpost.view(s, b, n).to(post_dtype), gy.view(s, b, C), g_bias


# ============================================================================
# Public API (falls back to the torch reference)
# ============================================================================


def ihc_mappings(
    x2d: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    n: int,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
) -> Tuple[Tensor, Tensor]:
    """FP32 gates ``(pre, post)`` ([M, n] each) from streams ``[M, n*C]``."""
    if _use_triton(x2d, fn):
        return _IHCMappings.apply(x2d, fn, scale, base, n, rms_eps, hc_eps, magnitude)
    from megatron.core.transformer.identity_hyper_connection import torch_ihc_mappings

    return torch_ihc_mappings(x2d, fn, scale, base, n, rms_eps, hc_eps, magnitude)


def ihc_pre_fused(
    x: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    n: int,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    *,
    previous_write=(),
) -> Tuple[Tensor, Tensor, Tensor]:
    """``(aggregate [.., C], post [.., n], residual alias)`` from streams ``[.., n*C]``."""
    if _use_triton(x, fn):
        if previous_write:
            hc_four.validate_write(x, n, previous_write, identity=True)
        return _IHCPreFused.apply(
            x, fn, scale, base, n, rms_eps, hc_eps, magnitude, *previous_write
        )
    if previous_write:
        raise RuntimeError("Combined iHC write/read requires Triton")
    from megatron.core.transformer.identity_hyper_connection import (
        torch_ihc_aggregate,
        torch_ihc_mappings,
    )

    pre, post = torch_ihc_mappings(x, fn, scale, base, n, rms_eps, hc_eps, magnitude)
    streams = x.view(*x.shape[:-1], n, x.shape[-1] // n)
    return torch_ihc_aggregate(streams, pre), post, x


def ihc_aggregate(x: Tensor, pre: Tensor) -> Tensor:
    """Read-gated sum of ``[s, b, n, C]`` streams, in the streams' dtype."""
    if _use_triton(x, pre):
        return _IHCAggregate.apply(x, pre)
    from megatron.core.transformer.identity_hyper_connection import torch_ihc_aggregate

    return torch_ihc_aggregate(x, pre)


def ihc_post(residual: Tensor, post: Tensor, y: Tensor, bias: Optional[Tensor]) -> Tensor:
    """Identity-residual write-back ``residual_j + post_j * (y + bias)``."""
    if _use_triton(residual, post, y):
        return _IHCPost.apply(residual, post, y, bias)
    from megatron.core.transformer.identity_hyper_connection import torch_ihc_post

    return torch_ihc_post(residual, post, y, bias)
