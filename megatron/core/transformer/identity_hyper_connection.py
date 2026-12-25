# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://git.garena.com/shopee/llm/pretraining/compass-mcore.git
# revision ebb25596b0780e85119cb573ee75d2f5d48914e0 (BSD-3-Clause, see LICENSE).

"""Identity Hyper-Connections (iHC), the residual pathway of Tencent Hunyuan Hy4.

iHC keeps mHC's n residual streams and its per-stream sigmoid read / write gates, but fixes
the residual mixing to the identity: there is no learnable H_res and no Sinkhorn projection.
Per sublayer, with streams x = [x_1 .. x_n] (each C wide) and x̃ their concatenation::

    r     = rsqrt(mean(x̃²) + rms_eps)
    mixes = (x̃ @ fn^T) * r                                   # fn: [2n, n*C], FP32
    pre   = sigmoid(mixes[:n] * scale[0] + base[:n]) + hc_eps
    post  = magnitude * sigmoid(mixes[n:] * scale[1] + base[n:]) + hc_eps
    y     = F(norm(sum_j pre_j * x_j))
    x_j  <- x_j + post_j * y

The owner returns ``(aggregated, None, h_post)`` plus an optional residual alias.
The residual adapter carries only the alias and the write gates between read and write.
Reference: HF transformers ``models/hy_v4/modeling_hy_v4.py``
(``HYV4HyperConnection``, ``HYV4HyperHead``, ``HYV4DecoderLayer``).
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
from megatron.core.transformer.hyper_connection import (
    BroadcastTensorFused,
    HyperConnectionModule,
    _resolve_mhc_checkpoint,
    native_fused_add_3,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import nvtx_decorator


@torch.compile
def torch_ihc_mappings(
    x: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    n: int,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
) -> Tuple[Tensor, Tensor]:
    """FP32 read / write gates ``(pre, post)``, each ``[..., n]``, from streams ``[..., n*C]``."""
    x = x.float()
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    mixes = F.linear(x, fn.float()) * r
    pre_logits, post_logits = mixes.split(n, dim=-1)
    base = base.float()
    pre = torch.sigmoid(pre_logits * scale[0].float() + base[:n]) + hc_eps
    post = magnitude * torch.sigmoid(post_logits * scale[1].float() + base[n:]) + hc_eps
    return pre, post


@torch.compile
def torch_ihc_aggregate(x: Tensor, pre: Tensor) -> Tensor:
    """``sum_j pre_j * x_j`` for streams ``[s, b, n, C]``, reduced in FP32, in ``x.dtype``."""
    return (x.float() * pre.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)


@torch.compile
def torch_ihc_post(residual: Tensor, post: Tensor, y: Tensor, bias: Optional[Tensor]) -> Tensor:
    """Identity-residual write-back ``x_j + post_j * (y [+ bias])`` in FP32.

    Args:
        residual: [s, b, n*C] streams; the output keeps their dtype.
        post: [s, b, n] write gate.
        y: [s, b, C] sublayer output.
        bias: [C] or None.
    """
    s, b, nC = residual.shape
    n = post.shape[-1]
    y = y.float()
    if bias is not None:
        y = y + bias.float()
    out = residual.view(s, b, n, nC // n).float() + post.float().unsqueeze(-1) * y.unsqueeze(2)
    return out.view(s, b, nC).to(residual.dtype)


def _torch_ihc_post_dropout(
    residual: Tensor, post: Tensor, y: Tensor, bias: Optional[Tensor], p: float, training: bool
) -> Tensor:
    """Write-back with dropout on the injected branch (the residual is added unscaled)."""
    s, b, nC = residual.shape
    n = post.shape[-1]
    y = y.float()
    if bias is not None:
        y = y + bias.float()
    delta = F.dropout(post.float().unsqueeze(-1) * y.unsqueeze(2), p=p, training=training)
    out = residual.view(s, b, n, nC // n).float() + delta
    return out.view(s, b, nC).to(residual.dtype)


# ============================================================================
# IdentityHyperConnectionModule
# ============================================================================


class IdentityHyperConnectionModule(MegatronModule):
    """iHC connection around one sublayer (attention / mixer or MLP / MoE).

    Parameters (FP32, replicated across TP; ``sequence_parallel``-marked under SP):
        ihc_fn [2n, n*C], ihc_scale [2] (pre, post), ihc_base [2n].

    """

    identity_residual = True

    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.n = config.mhc_num_residual_streams
        self.hidden_size = config.hidden_size
        self.rms_eps = config.layernorm_epsilon
        self.hc_eps = config.mhc_epsilon
        self.magnitude = config.hc_magnitude

        n, nC = self.n, self.n * self.hidden_size
        self.ihc_fn = mark_keep_in_fp32(nn.Parameter(torch.empty(2 * n, nC)))
        self.ihc_scale = mark_keep_in_fp32(nn.Parameter(torch.empty(2)))
        self.ihc_base = mark_keep_in_fp32(nn.Parameter(torch.empty(2 * n)))
        self._init_weights()

        if config.use_fused_mhc and config.mhc_fused_backend != "native":
            from megatron.core.fusions.fused_ihc_kernels import (
                ihc_aggregate,
                ihc_mappings,
                ihc_post,
                ihc_pre_fused,
                log_fused_ihc_backend_once,
            )

            log_fused_ihc_backend_once()
            self._mappings_op = ihc_mappings
            self._aggregate_op = ihc_aggregate
            self._post_op = ihc_post
            self._pre_fused_op = ihc_pre_fused
        else:
            self._mappings_op = torch_ihc_mappings
            self._aggregate_op = torch_ihc_aggregate
            self._post_op = torch_ihc_post
            self._pre_fused_op = None

    def _init_weights(self) -> None:
        """Hy4 initialization: uniform 1/n read gates and unit write gates at start."""
        nn.init.normal_(self.ihc_fn, mean=0.0, std=self.config.init_method_std)
        nn.init.constant_(self.ihc_scale, self.config.mhc_init_gating_factor)
        with torch.no_grad():
            self.ihc_base.zero_()
            self.ihc_base[: self.n].fill_(-math.log(max(self.n - 1, 1)))
        if self.config.sequence_parallel:
            for param in (self.ihc_fn, self.ihc_scale, self.ihc_base):
                setattr(param, 'sequence_parallel', True)

    def compute_mappings(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """FP32 gates ``(pre, post)``, each ``[s, b, n]``, from streams ``[s, b, n*C]``."""
        s, b, nC = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            pre, post = self._mappings_op(
                x.reshape(s * b, nC),
                self.ihc_fn,
                self.ihc_scale,
                self.ihc_base,
                self.n,
                self.rms_eps,
                self.hc_eps,
                self.magnitude,
            )
        return pre.view(s, b, self.n), post.view(s, b, self.n)

    def aggregate(self, x: Tensor, pre: Tensor) -> Tensor:
        """Reduce n streams to the sublayer width."""
        return self._aggregate_op(x.unflatten(-1, (self.n, self.hidden_size)), pre)

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: Optional[CheckpointWithoutOutputManager] = None,
        return_residual: bool = False,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
        previous_write=(),
    ) -> tuple[Tensor, None, Tensor] | tuple[Tensor, None, Tensor, Tensor]:
        """Return the read, absent transport, write gate and optional residual alias."""
        if self.config.mhc_fused_backend == "triton":
            from megatron.core.fusions.fused_ihc_kernels import require_ihc_triton

            require_ihc_triton(hidden_states)
        if (
            mhc_recompute_manager is None
            and checkpoint_fn is None
            and self._pre_fused_op is not None
        ):
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                aggregated, post, residual = self._pre_fused_op(
                    hidden_states,
                    self.ihc_fn,
                    self.ihc_scale,
                    self.ihc_base,
                    self.n,
                    self.rms_eps,
                    self.hc_eps,
                    self.magnitude,
                    previous_write=previous_write,
                )
        else:
            if previous_write:
                raise ValueError("Combined iHC write/read requires an eager fused read")
            gates, streams, residual = BroadcastTensorFused.apply(hidden_states, native_fused_add_3)
            pre, post = self.compute_mappings(gates)
            if mhc_recompute_manager is not None or checkpoint_fn is not None:
                replay = _resolve_mhc_checkpoint(mhc_recompute_manager, checkpoint_fn)
                aggregated = replay(self.aggregate, streams, pre)
            else:
                aggregated = self.aggregate(streams, pre)
        result = (aggregated, None, post)
        return (*result, residual) if return_residual else result

    @nvtx_decorator(message="IdentityHyperConnection::fused_h_res_h_post_bda")
    def fused_h_res_h_post_bda(
        self,
        h_res: Optional[Tensor],
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Optional[CheckpointWithoutOutputManager] = None,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
    ) -> Tensor:
        """Write-back ``x_j + post_j * (y + bias)`` (identity residual), in the streams' dtype.

        Signature-compatible with ``HyperConnectionModule.fused_h_res_h_post_bda``; ``h_res``
        must be None.
        """
        del fused  # the write-back has its own kernels
        if h_res is not None:
            raise TypeError("IdentityHyperConnectionModule write-back takes no h_res")
        y, bias = layer_output_with_bias

        if dropout_prob == 0.0 or not training:
            post_op = self._post_op

            def write_back(residual, post, y, *optional_bias):
                return post_op(residual, post, y, optional_bias[0] if optional_bias else None)

        else:

            def write_back(residual, post, y, *optional_bias):
                b_arg = optional_bias[0] if optional_bias else None
                return _torch_ihc_post_dropout(residual, post, y, b_arg, dropout_prob, training)

        # Checkpoint arguments must all be tensors: an optional bias is passed only if present.
        args = (original_residual, h_post, y) + ((bias,) if bias is not None else ())

        if manager is not None or checkpoint_fn is not None:
            return _resolve_mhc_checkpoint(manager, checkpoint_fn)(write_back, *args)
        return write_back(*args)


def resolve_hyper_connection_spec(spec, config: TransformerConfig):
    """Select the owner for standard GPT and Hybrid specs, preserving custom modules."""
    if config.mhc_connection_variant == "ihc":
        if spec is HyperConnectionModule:
            return IdentityHyperConnectionModule
        if isinstance(spec, ModuleSpec) and spec.module is HyperConnectionModule:
            return dataclasses.replace(spec, module=IdentityHyperConnectionModule)
    return spec
