# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hy4 gate math, gradients, identity carry and the learned exit head."""

import math

import pytest
import torch
from torch import nn

from megatron.core.transformer.hyper_connection import (
    HyperConnectionExecutionContext,
    HyperConnectionResidualConnection,
    build_hc_head_params,
    hc_head_contract,
)
from megatron.core.transformer.identity_hyper_connection import IdentityHyperConnectionModule
from megatron.core.transformer.transformer_config import TransformerConfig


def _config(**kwargs):
    return TransformerConfig(
        num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_connection_variant="ihc",
        **kwargs,
    )


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("fused", [False, True])
@torch.compiler.set_stance("force_eager")
def test_ihc_forward_backward(n, fused):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = _config(
        mhc_num_residual_streams=n,
        use_fused_mhc=fused,
        hc_magnitude=1.7,
        layernorm_epsilon=1e-4,
        mhc_epsilon=0.002,
        mhc_init_gating_factor=0.25,
    )
    owner = IdentityHyperConnectionModule(config, 1).to(device)
    assert set(owner.state_dict()) == {"ihc_fn", "ihc_scale", "ihc_base"}
    torch.testing.assert_close(owner.ihc_base[:n], owner.ihc_base.new_full((n,), -math.log(n - 1)))
    read = HyperConnectionResidualConnection(config, operation="read", use_input_residual=True)
    write = HyperConnectionResidualConnection(config, operation="write")
    context = HyperConnectionExecutionContext(owner)
    x = torch.randn(9, 2, n * 32, device=device, requires_grad=True)
    bias = torch.randn(32, device=device, requires_grad=True)
    y, state = read(x, execution_context=context)
    assert len(state) == 2
    result = write(
        (y.sin(), bias),
        state=state,
        dropout_probability=0.0,
        training=True,
        execution_context=context,
    )
    # Independent expression, normalizing before the projection.
    streams = x.unflatten(-1, (n, 32))
    normalized = x * (x.square().mean(-1, keepdim=True) + 1e-4).rsqrt()
    projected = normalized @ owner.ihc_fn.T
    gates = torch.sigmoid(projected * owner.ihc_scale.repeat_interleave(n) + owner.ihc_base)
    pre, post = gates.chunk(2, dim=-1)
    branch = torch.einsum("sbn,sbnc->sbc", pre + 0.002, streams)
    update = (1.7 * post + 0.002).unsqueeze(-1) * (branch.sin() + bias).unsqueeze(-2)
    expected = x + update.flatten(-2)
    torch.testing.assert_close(result, expected, atol=2e-5, rtol=2e-5)
    params = (x, bias, *owner.parameters())
    grad = torch.randn_like(x)
    actual_grads = torch.autograd.grad(result, params, grad)
    expected_grads = torch.autograd.grad(expected, params, grad)
    torch.testing.assert_close(actual_grads, expected_grads, atol=2e-4, rtol=2e-4)


@torch.compiler.set_stance("force_eager")
def test_ihc_exit_and_identity_carry():
    config = _config(mhc_epsilon=0.01, mhc_init_gating_factor=0.0)
    owner = IdentityHyperConnectionModule(config, 1)
    head = nn.Module()
    build_hc_head_params(head, config)
    x = torch.randn(3, 2, 128, requires_grad=True)
    branch, h_res, post, residual = owner(x, return_residual=True)
    assert h_res is None
    carry = owner.fused_h_res_h_post_bda(None, residual, post, (branch, None), 1.0, True, False)
    torch.testing.assert_close(carry, x, rtol=0, atol=0)
    expected = x.unflatten(-1, (4, 32)).sum(-2) * 0.26
    torch.testing.assert_close(branch, expected)
    torch.testing.assert_close(hc_head_contract(head, x, config), expected)
    assert all(getattr(p, "keep_in_fp32", False) for p in (*owner.parameters(), *head.parameters()))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mhc_num_residual_streams": 1},
        {"mhc_epsilon": -1.0},
        {"hc_magnitude": 0.0},
        {"mhc_depth_layout": "front"},
        {"mhc_blueprint_path": "unused.json"},
        {"use_fused_mhc": True, "mhc_fused_backend": "cutile"},
    ],
)
def test_ihc_rejects_incompatible_config(kwargs):
    with pytest.raises(ValueError, match="iHC"):
        _config(**kwargs)
