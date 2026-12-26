# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed, scalar-gated and trainable token-independent H_res for uniform mHC."""

import json
from pathlib import Path

import torch
from torch import nn

from megatron.core.transformer.module import mark_keep_in_fp32


def apply_ticket(layers, config):
    """Install after normal initialization, before DDP and optimizer construction.

    This preserves the baseline RNG stream, including the initialization of later
    layers. The removed projection rows never enter the optimizer (including Muon).
    """
    spec = json.loads(Path(config.mhc_ticket_path).read_text())
    n = config.mhc_num_residual_streams
    mode = spec["mode"]
    if (
        spec["format"] != "hres-ticket-v1"
        or mode not in ("fixed", "mean", "static", "dynamic", "learnable_static")
        or spec["width"] != n
        or spec["depth"] != config.num_layers
        or len(layers) != config.num_layers
    ):
        raise ValueError("Incompatible H_res ticket")
    matrices = _matrices(spec, n, len(layers))
    for i, layer in enumerate(layers):
        if layer.layer_number != i + 1:
            raise ValueError("Expected consecutive global layer numbers")
        for role, module in enumerate(
            (layer.self_attention_hyper_connection, layer.mlp_hyper_connection)
        ):
            if module is None or module.n != n or hasattr(module, "ticket_mode"):
                raise ValueError(f"Unexpected mHC module at layer {i + 1}, role {role}")
            _install(module, matrices[2 * i + role] if matrices is not None else None, mode)


def _matrices(spec, n, depth):
    if spec["mode"] == "learnable_static":
        if any(spec.get(key) is not None for key in ("matrices", "teacher", "calibration")):
            raise ValueError("learnable_static must start without a teacher or fixed matrices")
        return None
    matrices = torch.tensor(spec["matrices"], dtype=torch.float32, device="cpu")
    if (
        matrices.shape != (2 * depth, n, n)
        or not torch.isfinite(matrices).all()
        or (matrices < 0).any()
        or (matrices.sum(-2) - 1).abs().max() > 0.005
    ):
        raise ValueError("Expected finite source-by-destination mappings with unit column sums")
    if spec["mode"] != "mean" and (
        not matrices.eq(matrices.round()).all() or not matrices.sum(-1).eq(1).all()
    ):
        raise ValueError("Hard H_res tickets must be permutation matrices")

    return matrices


def _install(module, matrix, mode):
    n = module.n
    proj = module.mapping_proj
    rows = 2 * n + int(mode == "dynamic")
    weight = proj.weight.detach()[:rows].clone()
    if mode == "dynamic":
        # Both alpha arms start at 0.5; the dynamic arm can also use the normalized input.
        weight[-1].zero_()
    proj.out_features = rows
    proj.weight = mark_keep_in_fp32(nn.Parameter(weight))
    del module.alpha_res
    module.ticket_mode = mode
    if mode == "learnable_static":
        # Keep the original zero-initialized B_res in the FP32 bias vector. This
        # preserves its Adam group under Muon and does not introduce an RNG draw.
        return
    module.bias = mark_keep_in_fp32(nn.Parameter(module.bias.detach()[: 2 * n].clone()))
    if mode in ("static", "dynamic"):
        module.ticket_logit = mark_keep_in_fp32(nn.Parameter(weight.new_zeros(1)))
    module.register_buffer("ticket_matrix", mark_keep_in_fp32(matrix.to(weight).clone()))


def ticket_mappings(module, proj, r, dtype):
    """Keep the original sigmoid read and write gates for every transport."""
    n = module.n
    scale = torch.cat((module.alpha_pre.expand(n), module.alpha_post.expand(n)))
    gates = (r * proj[..., : 2 * n] * scale + module.bias[: 2 * n]).sigmoid()
    pre = gates[..., :n] + module.compute_h_eps
    post = 2 * gates[..., n:]
    if module.ticket_mode == "learnable_static":
        # One projection per site per forward. Expand only after Sinkhorn so
        # backward sums the token gradients before differentiating the projection.
        logits = module.bias[2 * n :].view(n, n)
        h = module._sinkhorn_op(logits, module.sinkhorn_iterations, module.sinkhorn_eps)
    else:
        h = module.ticket_matrix
    if module.ticket_mode in ("static", "dynamic"):
        logit = module.ticket_logit
        if module.ticket_mode == "dynamic":
            logit = logit + proj[..., -1:] * r * module.config.mhc_init_gating_factor
        alpha = logit.sigmoid().unsqueeze(-1)
        h = 1.0 / n + alpha * (h - 1.0 / n)
    h = h.to(dtype).expand(*proj.shape[:-1], n, n)
    return pre.to(dtype), post.to(dtype), h
