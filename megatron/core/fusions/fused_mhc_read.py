# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused Triton read path for mHC on GPUs without the cuTile projection (e.g. Hopper).

One mHC read maps the n-stream tensor ``x`` [M, n*C] to

* ``aggregated = sum_j h_pre_j * x_j``          [M, C]   (activation dtype)
* ``h_post = 2 * sigmoid(h[:, n:2n])``          [M, n]   (FP32)
* ``h_res_logits = h[:, 2n:]``                  [M, n*n] (FP32, Sinkhorn input)
* ``residual``: an alias of ``x``

where ``h = alpha * (x @ W^T) / (rms(x) + eps) + bias``, ``rms(x) = ||x|| / sqrt(n*C)`` and
``h_pre = sigmoid(h[:, :n]) + compute_h_eps``. This is the math of ``compute_mappings`` (fused
branch) followed by ``aggregate`` in ``HyperConnectionModule``.

Without this op the read on Hopper is a torch.compile projection on an FP32 copy of ``x``, a
separate aggregate, and a three-way sum of the stream gradients from the mapping, aggregate
and residual branches. Here:

* forward: one kernel streams ``x`` once for the projection and the sum of squares and applies
  the gates; a second, elementwise kernel writes the aggregate. No FP32 copy of ``x`` is kept:
  backward saves ``x`` itself.
* backward: a row kernel forms the gate gradients (``d h_pre_j = <g_agg, x_j>``) and the
  per-row projection / RMS coefficients; a column-blocked kernel writes the whole stream
  gradient in one pass (projection + RMS + aggregate + residual alias terms, summed in FP32)
  and deterministic per-split partial sums of the projection-weight gradient.

Precision. All dots accumulate in FP32 on tensor cores. FP32 activations use 3xTF32
throughout (FP32 accurate). 16-bit activations are exact in TF32/BF16, so cheaper splits keep
the same accuracy where it matters (measured on H200 for n=4, C=1280, against FP64):

* forward projection (BF16 ``x``): ``W`` is split on the host into three BF16 parts and
  multiplied with ``x`` as loaded (relative error ~2e-5; the maps are then rounded to the
  activation dtype). FP16 ``x`` keeps 3xTF32, as FP16 cannot hold the low parts of ``W``.
* backward, 16-bit ``x``: the stream-gradient projection term ``dproj @ W`` uses one TF32 dot
  (its error is below the 16-bit rounding of ``dx``) and the weight gradient ``dproj^T @ x``
  splits ``dproj`` into TF32 high and low parts (two dots, relative error ~3e-6).

The kernels follow ``fused_ihc_kernels.py`` (Hy4 identity hyper-connections); the mHC
version has n*n + 2n projection outputs, so the forward projection runs on tensor cores.
Launch shapes depend only on tensor shapes and nothing synchronizes with the host.
"""

import functools
import os
from typing import Optional, Tuple

import torch
from torch import Tensor

from megatron.core.fusions import hc_four

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

# Launch parameters, from sweeps on H200 (n=3/4, C=1024/1280, 32k rows); see
# ladder/DAHC/README.md. The projection is ~3.2 TB/s with BF16 parts, the row pass ~3.7 TB/s.
_PROJ_BLOCK_M = 128
_PROJ_BLOCK_K_BF16 = 64
_PROJ_BLOCK_K_TF32 = 32
_PROJ_STAGES = 4
_AGG_BLOCK_M = 2
_AGG_BLOCK_C = 1024
_ROWS_BLOCK_M = 8
_ROWS_BLOCK_C = 128
_ROWS_WARPS = 2
_COLS_BLOCK_M = 32
_COLS_BLOCK_K = 128
_COLS_PROGRAMS_PER_SM = 16
_COLS_STAGES = 3


def fused_mhc_read_enabled() -> bool:
    """Whether the fused read may be used (``MHC_FUSED_READ=0`` turns it off)."""
    return _HAVE_TRITON and os.getenv("MHC_FUSED_READ", "1").strip() != "0"


@functools.lru_cache(maxsize=None)
def _device_supported(device_index: int) -> bool:
    # TF32 tensor-core dots: Ampere or newer.
    return torch.cuda.get_device_capability(device_index)[0] >= 8


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def fused_mhc_read_supported(x: Tensor) -> bool:
    """Whether ``x`` can take the fused read (CUDA, non-empty, Ampere or newer)."""
    return (
        fused_mhc_read_enabled()
        and x.is_cuda
        and x.numel() > 0
        and _device_supported(x.device.index if x.device.index is not None else 0)
    )


if _HAVE_TRITON:

    # Layout rule from fused_ihc_kernels.py: cross-stream sums are unrolled over the n streams
    # on 2-D [rows, channels] tiles; no 3-D tile is reduced over its middle axis.

    @triton.jit
    def _mhc_gate_vectors(
        cols, ap_ptr, apo_ptr, ar_ptr, bias_ptr, N: tl.constexpr, NOUT: tl.constexpr
    ):
        is_pre = cols < N
        is_post = (cols >= N) & (cols < 2 * N)
        is_res = (cols >= 2 * N) & (cols < NOUT)
        alpha = tl.where(
            is_pre, tl.load(ap_ptr), tl.where(is_post, tl.load(apo_ptr), tl.load(ar_ptr))
        )
        bias = tl.load(bias_ptr + cols, mask=cols < NOUT, other=0.0)
        return is_pre, is_post, is_res, alpha, bias

    @triton.jit
    def _mhc_read_proj_kernel(
        x_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,
        ap_ptr,
        apo_ptr,
        ar_ptr,
        bias_ptr,
        proj_ptr,
        rms_ptr,
        pre_ptr,
        post_ptr,
        logits_ptr,
        M,
        eps,
        h_eps,
        N: tl.constexpr,
        C: tl.constexpr,
        NOUT_P2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        W_BF16_PARTS: tl.constexpr,
        previous=None,
        transport=None,
        write_gate=None,
        branch=None,
        WRITE: tl.constexpr = False,
    ):
        """Projection, RMS and gates for BLOCK_M rows of the [M, N*C] streams.

        W_BF16_PARTS: ``W = w1 + w2 + w3`` in BF16, multiplied with BF16 ``x`` as loaded;
        otherwise ``w1`` is the FP32 weight and the dot is 3xTF32.
        """
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = N * N + 2 * N
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT

        acc = tl.zeros([BLOCK_M, NOUT_P2], dtype=tl.float32)
        ss2 = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
        if WRITE:
            tl.static_assert(N == 4 and W_BF16_PARTS)
            tl.static_assert(C % BLOCK_K == 0)
            # All four output streams share the same four inputs and branch.
            for c0 in range(0, C, BLOCK_K):
                cs = c0 + tl.arange(0, BLOCK_K)
                offs = rows64[:, None] * K + cs[None, :]
                y = tl.load(
                    branch + rows64[:, None] * C + cs[None, :], mask=row_mask[:, None], other=0.0
                ).to(tl.float32)
                old = ()
                for j in tl.static_range(4):
                    old += (tl.load(previous + offs + j * C, mask=row_mask[:, None], other=0.0),)
                for dst in tl.static_range(4):
                    hp = tl.load(write_gate + rows64 * 4 + dst, mask=row_mask, other=0.0)
                    value = hp[:, None].to(tl.float32) * y
                    for src in tl.static_range(4):
                        hr = tl.load(
                            transport + rows64 * 16 + src * 4 + dst, mask=row_mask, other=0.0
                        )
                        value += hr[:, None].to(tl.float32) * old[src].to(tl.float32)
                    raw = value.to(tl.bfloat16)
                    tl.store(x_ptr + offs + dst * C, raw, mask=row_mask[:, None])
                    ss2 += raw.to(tl.float32) * raw.to(tl.float32)
                    wi = cols[None, :] * K + dst * C + cs[:, None]
                    acc = tl.dot(raw, tl.load(w1_ptr + wi, mask=col_mask[None, :], other=0.0), acc)
                    acc = tl.dot(raw, tl.load(w2_ptr + wi, mask=col_mask[None, :], other=0.0), acc)
                    acc = tl.dot(raw, tl.load(w3_ptr + wi, mask=col_mask[None, :], other=0.0), acc)
        else:
            for k0 in range(0, K, BLOCK_K):
                ks = k0 + tl.arange(0, BLOCK_K)
                k_mask = ks < K
                x_raw = tl.load(
                    x_ptr + rows64[:, None] * K + ks[None, :],
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                x = x_raw.to(tl.float32)
                ss2 += x * x
                w_off = cols[None, :] * K + ks[:, None]
                w_mask = k_mask[:, None] & col_mask[None, :]
                if W_BF16_PARTS:
                    acc = tl.dot(x_raw, tl.load(w1_ptr + w_off, mask=w_mask, other=0.0), acc)
                    acc = tl.dot(x_raw, tl.load(w2_ptr + w_off, mask=w_mask, other=0.0), acc)
                    acc = tl.dot(x_raw, tl.load(w3_ptr + w_off, mask=w_mask, other=0.0), acc)
                else:
                    wt = tl.load(w1_ptr + w_off, mask=w_mask, other=0.0)
                    acc = tl.dot(x, wt, acc, input_precision="tf32x3")
        rms = tl.sqrt(tl.sum(ss2, axis=1) / K)

        is_pre, is_post, is_res, alpha, bias = _mhc_gate_vectors(
            cols, ap_ptr, apo_ptr, ar_ptr, bias_ptr, N, NOUT
        )
        h = acc * alpha[None, :] / (rms[:, None] + eps) + bias[None, :]
        sig = tl.sigmoid(h)
        # The aggregate uses h_pre rounded to the activation dtype, like the unfused path,
        # which hands compute_mappings' outputs to aggregate in that dtype.
        pre = (sig + h_eps).to(x_ptr.dtype.element_ty).to(tl.float32)

        row2 = row_mask[:, None]
        tl.store(
            proj_ptr + rows64[:, None] * NOUT + cols[None, :], acc, mask=row2 & col_mask[None, :]
        )
        tl.store(rms_ptr + rows64, rms, mask=row_mask)
        tl.store(pre_ptr + rows64[:, None] * N + cols[None, :], pre, mask=row2 & is_pre[None, :])
        tl.store(
            post_ptr + rows64[:, None] * N + (cols - N)[None, :],
            2.0 * sig,
            mask=row2 & is_post[None, :],
        )
        tl.store(
            logits_ptr + rows64[:, None] * (N * N) + (cols - 2 * N)[None, :],
            h,
            mask=row2 & is_res[None, :],
        )

    @triton.jit
    def _mhc_read_agg_kernel(
        x_ptr,
        pre_ptr,
        agg_ptr,
        M,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """aggregated[m, c] = sum_j pre[m, j] * x[m, j*C + c] in FP32, cast on store."""
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        mask2 = row_mask[:, None] & (cs < C)[None, :]
        out = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
        for j in tl.static_range(N):
            pre_j = tl.load(pre_ptr + rows64 * N + j, mask=row_mask, other=0.0)
            xj = tl.load(
                x_ptr + rows64[:, None] * (N * C) + j * C + cs[None, :], mask=mask2, other=0.0
            )
            out += pre_j[:, None] * xj.to(tl.float32)
        tl.store(
            agg_ptr + rows64[:, None] * C + cs[None, :],
            out.to(agg_ptr.dtype.element_ty),
            mask=mask2,
        )

    @triton.jit
    def _mhc_read_bwd_rows_kernel(
        x_ptr,
        g_agg_ptr,
        g_post_ptr,
        g_logits_ptr,
        proj_ptr,
        rms_ptr,
        ap_ptr,
        apo_ptr,
        ar_ptr,
        bias_ptr,
        dproj_ptr,
        coef_ptr,
        part_ptr,
        M,
        eps,
        N: tl.constexpr,
        C: tl.constexpr,
        NOUT_P2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_AGG: tl.constexpr,
        HAS_POST: tl.constexpr,
        HAS_LOGITS: tl.constexpr,
    ):
        """Per-row gate gradients -> projection gradient and RMS coefficient.

        Also writes this program's partial sums of the bias gradient (columns [0, NOUT)) and of
        the three alpha gradients (columns NOUT..NOUT+2) to row ``program_id`` of ``part``.
        """
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = N * N + 2 * N
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        rows64 = rows.to(tl.int64)
        row2 = row_mask[:, None]
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT
        is_pre, is_post, is_res, alpha, bias = _mhc_gate_vectors(
            cols, ap_ptr, apo_ptr, ar_ptr, bias_ptr, N, NOUT
        )

        # Gradient w.r.t. the sigmoid outputs of the pre/post columns.
        dsig = tl.zeros([BLOCK_M, NOUT_P2], dtype=tl.float32)
        if HAS_AGG:
            # d h_pre_j = <g_agg, x_j>
            for c0 in range(0, C, BLOCK_C):
                cs = c0 + tl.arange(0, BLOCK_C)
                mask2 = row2 & (cs < C)[None, :]
                g = tl.load(
                    g_agg_ptr + rows64[:, None] * C + cs[None, :], mask=mask2, other=0.0
                ).to(tl.float32)
                for j in tl.static_range(N):
                    xj = tl.load(
                        x_ptr + rows64[:, None] * K + j * C + cs[None, :], mask=mask2, other=0.0
                    ).to(tl.float32)
                    part = tl.sum(g * xj, axis=1)
                    dsig += tl.where(cols[None, :] == j, part[:, None], 0.0)
        if HAS_POST:
            dsig += 2.0 * tl.load(
                g_post_ptr + rows64[:, None] * N + (cols - N)[None, :],
                mask=row2 & is_post[None, :],
                other=0.0,
            )

        acc = tl.load(
            proj_ptr + rows64[:, None] * NOUT + cols[None, :],
            mask=row2 & col_mask[None, :],
            other=0.0,
        )
        rms = tl.load(rms_ptr + rows64, mask=row_mask, other=1.0)
        inv = 1.0 / (rms + eps)
        sig = tl.sigmoid(acc * alpha[None, :] * inv[:, None] + bias[None, :])
        dh = dsig * sig * (1.0 - sig)
        if HAS_LOGITS:
            dh += tl.load(
                g_logits_ptr + rows64[:, None] * (N * N) + (cols - 2 * N)[None, :],
                mask=row2 & is_res[None, :],
                other=0.0,
            )
        dh = tl.where(col_mask[None, :], dh, 0.0)

        dproj = dh * alpha[None, :] * inv[:, None]
        # h = proj * alpha / (rms + eps) + bias and rms = ||x|| / sqrt(K):
        # dL/drms = -sum(dh * proj * alpha) / (rms + eps)^2, drms/dx = x / (K * rms).
        g_rms = -tl.sum(dh * acc * alpha[None, :], axis=1) * inv * inv
        coef = tl.where(rms > 0.0, g_rms / (K * tl.maximum(rms, 1e-30)), 0.0)

        out_mask = row2 & col_mask[None, :]
        tl.store(dproj_ptr + rows64[:, None] * NOUT + cols[None, :], dproj, mask=out_mask)
        tl.store(coef_ptr + rows64, coef, mask=row_mask)

        # Masked rows have dh = 0, so they add nothing to the partial sums.
        part = part_ptr + tl.program_id(0).to(tl.int64) * (NOUT + 3)
        tl.store(part + cols, tl.sum(dh, axis=0), mask=col_mask)
        d_alpha = tl.sum(dh * acc * inv[:, None], axis=0)
        tl.store(part + NOUT, tl.sum(tl.where(is_pre, d_alpha, 0.0), axis=0))
        tl.store(part + NOUT + 1, tl.sum(tl.where(is_post, d_alpha, 0.0), axis=0))
        tl.store(part + NOUT + 2, tl.sum(tl.where(is_res, d_alpha, 0.0), axis=0))

    @triton.jit
    def _mhc_read_bwd_cols_kernel(
        x_ptr,
        w_ptr,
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
        X_16BIT: tl.constexpr,
        BROADCAST_GATE: tl.constexpr = False,
    ):
        """Stream gradient and per-split partial projection-weight gradient for a K block.

        dx = coef * x + dproj @ W + h_pre (x) g_agg + g_res, and dW_split = dproj^T @ x, both
        projection terms on tensor cores. FP32 ``x``: 3xTF32. 16-bit ``x`` (exact in TF32):
        one TF32 dot for dx, and dproj split into TF32 high/low parts for dW.
        """
        K: tl.constexpr = N * C
        NOUT: tl.constexpr = N * N + 2 * N
        pid_k = tl.program_id(0)
        pid_s = tl.program_id(1)
        ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = ks < K
        cols = tl.arange(0, NOUT_P2)
        col_mask = cols < NOUT
        if BROADCAST_GATE:
            tl.static_assert(C % BLOCK_K == 0)
            stream = (pid_k * BLOCK_K) // C
            chan_of_k = (pid_k * BLOCK_K) % C + tl.arange(0, BLOCK_K)
        else:
            stream_of_k = ks // C
            chan_of_k = ks % C
        w = tl.load(
            w_ptr + cols[:, None] * K + ks[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        dw = tl.zeros([NOUT_P2, BLOCK_K], dtype=tl.float32)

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
            if X_16BIT:
                dx = coef[:, None] * x + tl.dot(dproj, w, input_precision="tf32")
            else:
                dx = coef[:, None] * x + tl.dot(dproj, w, input_precision="tf32x3")
            if HAS_AGG:
                if BROADCAST_GATE:
                    pre = tl.load(pre_ptr + rows64 * N + stream, mask=row_mask, other=0.0)[:, None]
                else:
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
            dproj_t = tl.trans(dproj)
            if X_16BIT:
                # Clear the low 13 mantissa bits: the TF32-exact high part.
                hi = (dproj_t.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
                dw += tl.dot(hi, x, input_precision="tf32")
                dw += tl.dot(dproj_t - hi, x, input_precision="tf32")
            else:
                dw += tl.dot(dproj_t, x, input_precision="tf32x3")

        tl.store(
            ws_ptr + pid_s.to(tl.int64) * NOUT * K + cols[:, None] * K + ks[None, :],
            dw,
            mask=col_mask[:, None] & k_mask[None, :],
        )


def _bf16_parts(w: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """FP32 ``w`` as the sum of three BF16 tensors (24 significant bits)."""
    p1 = w.to(torch.bfloat16)
    r = w - p1.float()
    p2 = r.to(torch.bfloat16)
    return p1, p2, (r - p2.float()).to(torch.bfloat16)


def _launch_fwd(x2d, w, alpha_pre, alpha_post, alpha_res, bias, n, eps, compute_h_eps, write=()):
    M, K = x2d.shape
    C = K // n
    nout = n * n + 2 * n
    dev = x2d.device
    f32 = dict(device=dev, dtype=torch.float32)
    proj = torch.empty(M, nout, **f32)
    rms = torch.empty(M, **f32)
    pre = torch.empty(M, n, **f32)
    post = torch.empty(M, n, **f32)
    logits = torch.empty(M, n * n, **f32)
    agg = torch.empty(M, C, device=dev, dtype=x2d.dtype)
    bf16_parts = x2d.dtype == torch.bfloat16
    ws = _bf16_parts(w) if bf16_parts else (w, w, w)
    block_m = 32 if write else _PROJ_BLOCK_M
    _mhc_read_proj_kernel[(triton.cdiv(M, block_m),)](
        x2d,
        *ws,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        proj,
        rms,
        pre,
        post,
        logits,
        M,
        float(eps),
        float(compute_h_eps),
        N=n,
        C=C,
        NOUT_P2=max(_next_pow2(nout), 16),
        BLOCK_M=block_m,
        previous=write[0] if write else None,
        transport=write[1] if write else None,
        write_gate=write[2] if write else None,
        branch=write[3] if write else None,
        WRITE=bool(write),
        BLOCK_K=_PROJ_BLOCK_K_BF16 if bf16_parts else _PROJ_BLOCK_K_TF32,
        W_BF16_PARTS=bf16_parts,
        num_warps=4,
        num_stages=2 if write else _PROJ_STAGES,
    )
    _mhc_read_agg_kernel[(triton.cdiv(M, _AGG_BLOCK_M), triton.cdiv(C, _AGG_BLOCK_C))](
        x2d, pre, agg, M, N=n, C=C, BLOCK_M=_AGG_BLOCK_M, BLOCK_C=_AGG_BLOCK_C, num_warps=4
    )
    return agg, post, logits, proj, rms, pre


def _launch_bwd(
    x2d,
    w,
    alpha_pre,
    alpha_post,
    alpha_res,
    bias,
    proj,
    rms,
    pre,
    n,
    eps,
    g_agg: Optional[Tensor],
    g_post: Optional[Tensor],
    g_logits: Optional[Tensor],
    g_res: Optional[Tensor],
):
    M, K = x2d.shape
    C = K // n
    nout = n * n + 2 * n
    nout_p2 = max(_next_pow2(nout), 16)
    dev = x2d.device
    dproj = torch.empty(M, nout, device=dev, dtype=torch.float32)
    coef = torch.empty(M, device=dev, dtype=torch.float32)
    num_row_blocks = triton.cdiv(M, _ROWS_BLOCK_M)
    part = torch.empty(num_row_blocks, nout + 3, device=dev, dtype=torch.float32)
    _mhc_read_bwd_rows_kernel[(num_row_blocks,)](
        x2d,
        g_agg if g_agg is not None else x2d,
        g_post if g_post is not None else proj,
        g_logits if g_logits is not None else proj,
        proj,
        rms,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias,
        dproj,
        coef,
        part,
        M,
        float(eps),
        N=n,
        C=C,
        NOUT_P2=nout_p2,
        BLOCK_M=_ROWS_BLOCK_M,
        BLOCK_C=_ROWS_BLOCK_C,
        HAS_AGG=g_agg is not None,
        HAS_POST=g_post is not None,
        HAS_LOGITS=g_logits is not None,
        num_warps=_ROWS_WARPS,
    )

    tuned = (
        hc_four.TUNE_COLUMNS
        and g_agg is not None
        and g_res is not None
        and hc_four.supported(x2d, n)
    )
    block_m = 16 if tuned else _COLS_BLOCK_M
    programs = 24 if tuned and C in (1024, 1280) else _COLS_PROGRAMS_PER_SM
    if hc_four.LOW_MEMORY and C == 1536 and hc_four.supported(x2d, n):
        # Limit the temporary FP32 partial-weight buffer, retaining ordered reduction.
        programs = 8
    num_k_blocks = triton.cdiv(K, _COLS_BLOCK_K)
    num_m_blocks = triton.cdiv(M, block_m)
    split = max(1, min(num_m_blocks, triton.cdiv(programs * _num_sms(dev.index), num_k_blocks)))
    rows_per_split = triton.cdiv(num_m_blocks, split) * block_m
    split = triton.cdiv(M, rows_per_split)
    dx = torch.empty_like(x2d)
    ws = torch.empty(split, nout, K, device=dev, dtype=torch.float32)
    _mhc_read_bwd_cols_kernel[(num_k_blocks, split)](
        x2d,
        w,
        dproj,
        coef,
        pre,
        g_agg if g_agg is not None else x2d,
        g_res if g_res is not None else x2d,
        dx,
        ws,
        M,
        rows_per_split,
        N=n,
        C=C,
        NOUT_P2=nout_p2,
        BLOCK_M=block_m,
        BLOCK_K=_COLS_BLOCK_K,
        HAS_AGG=g_agg is not None,
        HAS_GRES=g_res is not None,
        X_16BIT=x2d.dtype in (torch.bfloat16, torch.float16),
        BROADCAST_GATE=tuned and C in (1024, 1280),
        num_warps=2 if tuned else 4,
        num_stages=_COLS_STAGES,
    )
    d_w = ws.sum(dim=0)
    sums = part.sum(dim=0)
    d_bias, d_alpha = sums[:nout], (sums[nout], sums[nout + 1], sums[nout + 2])
    return dx, d_w, d_alpha, d_bias


def _contig(t: Optional[Tensor], dtype: Optional[torch.dtype] = None) -> Optional[Tensor]:
    if t is None:
        return None
    if dtype is not None:
        t = t.to(dtype)
    return t.contiguous()


class _FusedMHCRead(torch.autograd.Function):
    """(aggregated, h_post, h_res_logits, residual alias) from [M, n*C] streams."""

    @staticmethod
    def forward(
        ctx, x2d, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, compute_h_eps, *write
    ):
        M, K = x2d.shape
        nout = n * n + 2 * n
        if K % n != 0:
            raise ValueError(f"mHC stream width {K} is not divisible by n={n}")
        if weight.shape != (nout, K):
            raise ValueError(f"mHC mapping weight shape {tuple(weight.shape)} != {(nout, K)}")
        x_c = x2d.contiguous()
        w = weight.detach().to(torch.float32).contiguous()
        params = [
            p.detach().to(torch.float32).contiguous()
            for p in (alpha_pre, alpha_post, alpha_res, bias)
        ]
        if write:
            write = (x_c, *(v.contiguous() for v in write))
            x_c = torch.empty_like(x_c)
        agg, post, logits, proj, rms, pre = _launch_fwd(
            x_c, w, *params, n, eps, compute_h_eps, write
        )
        ctx.replay_write = bool(write) and hc_four.LOW_MEMORY and K == 4 * 1536
        ctx.save_for_backward(None if ctx.replay_write else x_c, w, *params, proj, rms, pre, *write)
        # Outputs without a gradient (e.g. the residual alias when the caller keeps its own
        # residual) skip their term instead of streaming zeros.
        ctx.set_materialize_grads(False)
        ctx.n, ctx.eps = n, eps
        ctx.param_dtypes = tuple(p.dtype for p in (weight, alpha_pre, alpha_post, alpha_res, bias))
        return agg, post, logits, x_c.view_as(x2d) if write else x2d.view_as(x2d)

    @staticmethod
    def backward(ctx, g_agg, g_post, g_logits, g_res):
        x2d, w, ap, apo, ar, bias, proj, rms, pre, *write = ctx.saved_tensors
        n = ctx.n
        if write:
            from megatron.core.fusions import fused_mhc_kernels as kernels

            original, hr, hp, y = write
            original4 = original.view(*y.shape[:2], n, y.shape[-1])
            if ctx.replay_write:
                x2d = kernels._triton_h_post_bda_fwd(hr, original4, hp, y, None).view_as(original)
        dx, d_w, d_alpha, d_bias = _launch_bwd(
            x2d,
            w,
            ap,
            apo,
            ar,
            bias,
            proj,
            rms,
            pre,
            n,
            ctx.eps,
            _contig(g_agg, x2d.dtype),
            _contig(g_post, torch.float32),
            _contig(g_logits, torch.float32),
            _contig(g_res, x2d.dtype),
        )
        extra = ()
        if write:
            dhr, dr, dhp, dy, _ = kernels._triton_h_post_bda_bwd(
                dx.view_as(original4), hr, original4, hp, y, None
            )
            dx = dr.view_as(original)
            extra = (dhr, dhp, dy)
        w_dt, ap_dt, apo_dt, ar_dt, b_dt = ctx.param_dtypes
        return (
            dx,
            d_w.to(w_dt),
            d_alpha[0].reshape(ap.shape).to(ap_dt),
            d_alpha[1].reshape(apo.shape).to(apo_dt),
            d_alpha[2].reshape(ar.shape).to(ar_dt),
            d_bias.to(b_dt),
            None,
            None,
            None,
            *extra,
        )


def fused_mhc_read(
    x2d: Tensor,
    weight: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    bias: Tensor,
    n: int,
    eps: float = 1e-6,
    compute_h_eps: float = 1e-6,
    *,
    previous_write=(),
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused mHC read: returns ``(aggregated, h_post, h_res_logits, residual)``.

    ``x2d`` is [M, n*C]; ``aggregated`` is [M, C] in ``x2d.dtype``; ``h_post`` [M, n] and
    ``h_res_logits`` [M, n*n] are FP32; ``residual`` is an alias of ``x2d`` whose gradient is
    folded into the stream gradient. Requires Triton and a CUDA device (see
    ``fused_mhc_read_supported``).
    """
    if not _HAVE_TRITON:
        raise RuntimeError("fused_mhc_read requires Triton")
    if previous_write:
        hc_four.validate_write(x2d, n, previous_write, identity=False)
    return _FusedMHCRead.apply(
        x2d, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, compute_h_eps, *previous_write
    )


class _ReplayMHCPost(torch.autograd.Function):
    """Do not retain the 4C attention result for the MLP write's backward."""

    @staticmethod
    def forward(ctx, residual, hr, hp, y, old, old_hr, old_hp, old_y):
        from megatron.core.fusions.fused_mhc_kernels import _triton_h_post_bda_fwd

        ctx.save_for_backward(hr, hp, y, old, old_hr, old_hp, old_y)
        streams = residual.unflatten(-1, (4, y.shape[-1]))
        return _triton_h_post_bda_fwd(hr, streams, hp, y, None).view_as(residual)

    @staticmethod
    def backward(ctx, grad):
        from megatron.core.fusions import fused_mhc_kernels as kernels

        hr, hp, y, old, old_hr, old_hp, old_y = ctx.saved_tensors
        original = old.unflatten(-1, (4, y.shape[-1]))
        streams = kernels._triton_h_post_bda_fwd(old_hr, original, old_hp, old_y, None)
        dhr, dr, dhp, dy, _ = kernels._triton_h_post_bda_bwd(
            grad.reshape_as(streams), hr, streams, hp, y, None
        )
        # The combined read already propagates dr into the preceding attention write.
        return dr.view_as(grad), dhr, dhp, dy, None, None, None, None


replay_mhc_post = _ReplayMHCPost.apply
