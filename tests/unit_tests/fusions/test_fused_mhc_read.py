# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused mHC read (Triton) vs a differentiable torch reference of the same math."""

import math

import pytest
import torch

from megatron.core.fusions.fused_mhc_read import _HAVE_TRITON, fused_mhc_read

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not _HAVE_TRITON, reason="needs Triton"),
]


def _reference(x2d, weight, ap, apo, ar, bias, n, eps, h_eps):
    """compute_mappings (fused branch) + aggregate, in FP32 from the activation-dtype input."""
    M, K = x2d.shape
    C = K // n
    xf = x2d.float()
    proj = xf @ weight.float().t()
    rms = xf.norm(dim=-1, keepdim=True) / math.sqrt(K)
    alpha = torch.cat([ap.expand(n), apo.expand(n), ar.expand(n * n)])
    h = proj * alpha / (rms + eps) + bias
    pre = h[:, :n].sigmoid() + h_eps
    # The aggregate sees h_pre in the activation dtype (straight-through for the gradient).
    pre_q = pre + (pre.to(x2d.dtype).float() - pre).detach()
    agg = (xf.view(M, n, C) * pre_q.unsqueeze(-1)).sum(dim=1).to(x2d.dtype)
    return agg, 2 * h[:, n : 2 * n].sigmoid(), h[:, 2 * n :], x2d


def _leaves(M, n, C, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0, dt=torch.float32):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dt)

    K = n * C
    x = rnd(M, K, dt=dtype)
    weight = rnd(n * n + 2 * n, K, scale=1.0 / math.sqrt(K))
    ap, apo, ar = (rnd(1, scale=0.5) + 1.0 for _ in range(3))
    bias = rnd(n * n + 2 * n, scale=0.5)
    return [x, weight, ap, apo, ar, bias]


def _run(fn, leaves, n, out_grads, eps=1e-6, h_eps=1e-6):
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    outs = fn(*leaves, n, eps, h_eps)
    loss = sum((o.float() * g).sum() for o, g in zip(outs, out_grads) if g is not None)
    loss.backward()
    return [o.detach().float() for o in outs], [t.grad for t in leaves]


def _rel_err(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("M,C", [(1, 128), (37, 160), (256, 1280)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_read_matches_reference(n, M, C, dtype):
    leaves = _leaves(M, n, C, dtype, seed=n * 1000 + M)
    gen = torch.Generator(device="cuda").manual_seed(7)
    out_grads = [
        torch.randn(M, C, device="cuda", generator=gen),
        torch.randn(M, n, device="cuda", generator=gen),
        torch.randn(M, n * n, device="cuda", generator=gen),
        torch.randn(M, n * C, device="cuda", generator=gen),
    ]
    ref_out, ref_grad = _run(_reference, leaves, n, out_grads)
    got_out, got_grad = _run(fused_mhc_read, leaves, n, out_grads)

    # FP32 activations: 3xTF32 dots are FP32 accurate. 16-bit: outputs and dx are rounded.
    tol = 1e-4 if dtype == torch.float32 else 1e-2
    names = ["agg", "h_post", "h_res_logits", "residual"]
    for name, got, ref in zip(names, got_out, ref_out):
        assert _rel_err(got, ref) < tol, name
    names = ["x", "weight", "alpha_pre", "alpha_post", "alpha_res", "bias"]
    for name, got, ref in zip(names, got_grad, ref_grad):
        assert got.dtype == ref.dtype and got.shape == ref.shape, name
        assert _rel_err(got, ref) < tol, f"d{name}: {_rel_err(got, ref):.2e}"


@pytest.mark.parametrize("used", [(0,), (1, 2), (0, 3), (2,)])
def test_fused_read_partial_gradients(used):
    """Outputs without a gradient are skipped (no materialized zeros) and give the same grads."""
    n, M, C = 4, 64, 256
    leaves = _leaves(M, n, C, torch.float32, seed=3)
    shapes = [(M, C), (M, n), (M, n * n), (M, n * C)]
    out_grads = [
        torch.randn(*shape, device="cuda") if i in used else None for i, shape in enumerate(shapes)
    ]
    _, ref_grad = _run(_reference, leaves, n, out_grads)
    _, got_grad = _run(fused_mhc_read, leaves, n, out_grads)
    for got, ref in zip(got_grad, ref_grad):
        if ref is None:
            assert got is None or got.abs().max() == 0
        else:
            assert _rel_err(got, ref) < 1e-4


def test_fused_read_zero_rows():
    """All-zero token rows (rms = 0) give finite outputs and gradients."""
    n, M, C = 4, 32, 128
    leaves = _leaves(M, n, C, torch.float32, seed=5)
    leaves[0][::3] = 0.0
    out_grads = [torch.randn(M, C, device="cuda"), None, torch.randn(M, n * n, device="cuda"), None]
    outs, grads = _run(fused_mhc_read, leaves, n, out_grads)
    _, ref_grad = _run(_reference, leaves, n, out_grads)
    assert all(torch.isfinite(o).all() for o in outs)
    assert all(torch.isfinite(g).all() for g in grads)
    assert _rel_err(grads[0], ref_grad[0]) < 1e-4


def test_fused_read_deterministic():
    n, M, C = 4, 512, 1024
    leaves = _leaves(M, n, C, torch.bfloat16, seed=11)
    out_grads = [torch.randn(M, C, device="cuda"), torch.randn(M, n, device="cuda"), None, None]
    first = _run(fused_mhc_read, leaves, n, out_grads)[1]
    second = _run(fused_mhc_read, leaves, n, out_grads)[1]
    for a, b in zip(first, second):
        assert torch.equal(a, b)
