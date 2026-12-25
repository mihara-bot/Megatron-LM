# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed H_res and scalar mixtures for uniform mHC training."""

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
        or mode not in ("fixed", "mean", "static", "dynamic")
        or spec["width"] != n
        or spec["depth"] != config.num_layers
        or len(layers) != config.num_layers
    ):
        raise ValueError("Incompatible H_res ticket")
    matrices = torch.tensor(spec["matrices"], dtype=torch.float32, device="cpu")
    if (
        matrices.shape != (2 * len(layers), n, n)
        or not torch.isfinite(matrices).all()
        or (matrices < 0).any()
        or (matrices.sum(-2) - 1).abs().max() > 0.005
    ):
        raise ValueError("Expected finite source-by-destination mappings with unit column sums")
    if mode != "mean" and (
        not matrices.eq(matrices.round()).all() or not matrices.sum(-1).eq(1).all()
    ):
        raise ValueError("Hard H_res tickets must be permutation matrices")

    for i, layer in enumerate(layers):
        if layer.layer_number != i + 1:
            raise ValueError("Expected consecutive global layer numbers")
        for role, module in enumerate(
            (layer.self_attention_hyper_connection, layer.mlp_hyper_connection)
        ):
            if module is None or module.n != n or hasattr(module, "ticket_matrix"):
                raise ValueError(f"Unexpected mHC module at layer {i + 1}, role {role}")
            _install(module, matrices[2 * i + role], mode)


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
    module.bias = mark_keep_in_fp32(nn.Parameter(module.bias.detach()[: 2 * n].clone()))
    del module.alpha_res
    if mode in ("static", "dynamic"):
        module.ticket_logit = mark_keep_in_fp32(nn.Parameter(weight.new_zeros(1)))
    module.ticket_mode = mode
    module.register_buffer("ticket_matrix", mark_keep_in_fp32(matrix.to(weight).clone()))


def ticket_mappings(module, proj, r, dtype):
    """Keep the original sigmoid read and write gates. No residual logits or Sinkhorn."""
    n = module.n
    scale = torch.cat((module.alpha_pre.expand(n), module.alpha_post.expand(n)))
    gates = (r * proj[..., : 2 * n] * scale + module.bias).sigmoid()
    pre = gates[..., :n] + module.compute_h_eps
    post = 2 * gates[..., n:]
    h = module.ticket_matrix
    if module.ticket_mode in ("static", "dynamic"):
        logit = module.ticket_logit
        if module.ticket_mode == "dynamic":
            logit = logit + proj[..., -1:] * r * module.config.mhc_init_gating_factor
        alpha = logit.sigmoid().unsqueeze(-1)
        h = 1.0 / n + alpha * (h - 1.0 / n)
    h = h.to(dtype).expand(*proj.shape[:-1], n, n)
    return pre.to(dtype), post.to(dtype), h
