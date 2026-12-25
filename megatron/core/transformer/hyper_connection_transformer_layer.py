# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Transformer layer specialization for manifold-constrained hyper-connections."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Optional

from torch import Tensor

from megatron.core.fusions import hc_four
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.hyper_connection import (
    HyperConnectionExecutionContext,
    HyperConnectionResidualConnection,
)
from megatron.core.transformer.identity_hyper_connection import resolve_hyper_connection_spec
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from megatron.core.transformer.mhc_depth import (
    MHCStreamTransition,
    compiled_resize_streams,
    mhc_stream_width,
    resize_streams,
)
from megatron.core.transformer.residual_connection import (
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import ResidualStreamRecomputeContext
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.transformer_layer_mixins import (
    TECudaGraphHyperConnectionTransformerLayerMixin,
)
from megatron.core.typed_torch import apply_module


class HyperConnectionTransformerLayer(
    TECudaGraphHyperConnectionTransformerLayerMixin, TransformerLayer
):
    """A transformer layer with Manifold-Constrained Hyper-Connections (mHC).

    Extends TransformerLayer by adding hyper connection modules around each active
    self-attention or MLP branch. The n-stream hidden states are aggregated before each
    branch and expanded back afterwards using learned mappings (H_pre, H_post, H_res).

    Replay uses the shared residual-stream recompute contract, accepting
    ``ResidualStreamRecomputeContext`` via ``residual_stream_recompute_context``.
    The deprecated ``mhc_recompute_manager`` keyword is still converted to a context.

    Cross-attention hyper connection is not supported.
    """

    supports_mhc_connections: bool = True

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        vp_stage: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            name=name,
        )

        if submodules.cross_attention_hyper_connection is not IdentityOp:
            raise ValueError(
                "HyperConnectionTransformerLayer does not support cross-attention "
                "hyper connections. Use IdentityOp for cross_attention_hyper_connection."
            )

        has_attention, has_mlp = self._validate_residual_branch_layout()
        if not has_attention and not has_mlp:
            raise ValueError("HyperConnectionTransformerLayer requires an attention or MLP branch.")

        for active, owner_spec, stage in (
            (has_attention, submodules.self_attention_hyper_connection, "self-attention"),
            (has_mlp, submodules.mlp_hyper_connection, "MLP"),
        ):
            if active and owner_spec is IdentityOp:
                raise ValueError(f"The active {stage} branch requires a hyper connection module.")
            if not active and owner_spec is not IdentityOp:
                raise ValueError(
                    f"The inactive {stage} branch requires an identity hyper connection."
                )

        unsupported_moe_cuda_graph_modules = {
            CudaGraphModule.moe,
            CudaGraphModule.moe_router,
            CudaGraphModule.moe_preprocess,
        }
        if self.is_moe_layer and unsupported_moe_cuda_graph_modules.intersection(
            self.config.cuda_graph_modules
        ):
            raise NotImplementedError(
                "HyperConnectionTransformerLayer does not support MoE CUDA graph "
                "scopes. Disable the moe, moe_router, and moe_preprocess CUDA graph modules "
                "when combining mHC with a MoE MLP submodule."
            )

        # GraphableMegatronModule calls create_mcore_cudagraph_manager before the MLP is
        # built, so repeat the local-graph decision now that self.is_moe_layer is authoritative.
        if self.config.cuda_graph_impl == "local":
            self.create_mcore_cudagraph_manager(self.config)

        # Residual stream widths (DA-mHC, mhc_depth_layout): this layer's own width, and the
        # width it receives from the previous layer. Both equal mhc_num_residual_streams for
        # the uniform layout. The config allows a non-uniform layout only on a single pipeline
        # stage, so self.layer_number is the global 1-based decoder layer number.
        self.num_residual_streams = mhc_stream_width(self.config, self.layer_number)
        self.input_residual_streams = (
            mhc_stream_width(self.config, self.layer_number - 1)
            if self.layer_number > 1
            else self.num_residual_streams
        )
        if self.input_residual_streams != self.num_residual_streams and not has_attention:
            raise NotImplementedError(
                "DA-mHC changes the residual width at the attention entry; layer "
                f"{self.layer_number} has no attention branch."
            )
        width = self.num_residual_streams
        # mhc_learned_transitions: this layer owns the learned map from the previous width.
        self.stream_transition = None
        if self.input_residual_streams != width and self.config.mhc_learned_transitions:
            self.stream_transition = MHCStreamTransition(
                self.config, self.input_residual_streams, width
            )

        self.self_attention_hyper_connection = None
        self.residual_read_self_attn = None
        self.residual_write_self_attn = None
        if has_attention:
            self.self_attention_hyper_connection = build_module(
                resolve_hyper_connection_spec(
                    submodules.self_attention_hyper_connection, self.config
                ),
                config=self.config,
                layer_number=self.layer_number,
            )
            self.residual_read_self_attn = HyperConnectionResidualConnection(
                self.config, operation="read", use_input_residual=True, num_residual_streams=width
            )
            self.residual_write_self_attn = HyperConnectionResidualConnection(
                self.config, operation="write", num_residual_streams=width
            )

        self.mlp_hyper_connection = None
        self.residual_read_mlp = None
        self.residual_write_mlp = None
        if has_mlp:
            self.mlp_hyper_connection = build_module(
                resolve_hyper_connection_spec(submodules.mlp_hyper_connection, self.config),
                config=self.config,
                layer_number=self.layer_number,
            )
            self.residual_read_mlp = HyperConnectionResidualConnection(
                self.config, operation="read", use_input_residual=True, num_residual_streams=width
            )
            self.residual_write_mlp = HyperConnectionResidualConnection(
                self.config, operation="write", num_residual_streams=width
            )

        # mHC has always bypassed this legacy hook, which cannot carry residual state.
        self._legacy_forward_post_mlp = None

        # Replay state for the current public call only (set and cleared in __call__). Deferred
        # local CUDA-graph capture bypasses __call__ after the block was finalized, so it sees
        # None and runs mHC eagerly, like TE capture.
        self._mhc_recompute_context: ResidualStreamRecomputeContext | None = None
        self._hc4_read = self._hc4_replay = None

    def __call__(self, *args, **kwargs):
        # Remove the context from kwargs because CUDA graphs cannot accept its live manager.
        # The residual and norm hooks read it from the layer while this call runs.
        context = kwargs.pop("residual_stream_recompute_context", None)
        legacy_manager = kwargs.pop("mhc_recompute_manager", None)
        if legacy_manager is not None:
            # Deprecated entry point: snapshot the manager's mutable block-end flag.
            if context is not None:
                raise ValueError(
                    "Pass residual_stream_recompute_context or the deprecated "
                    "mhc_recompute_manager, not both."
                )
            warnings.warn(
                "HyperConnectionTransformerLayer's mhc_recompute_manager keyword is deprecated "
                "and will be removed in a future release. Pass "
                "residual_stream_recompute_context=ResidualStreamRecomputeContext(manager, "
                "is_block_end) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            context = ResidualStreamRecomputeContext(
                legacy_manager, is_block_end=legacy_manager.is_last_layer_in_recompute_block
            )
        self._mhc_recompute_context = context
        self._hc4_read = self._hc4_replay = None
        try:
            return super().__call__(*args, **kwargs)
        finally:
            self._mhc_recompute_context = None
            self._hc4_read = self._hc4_replay = None

    def _forward_attention(self, hidden_states, /, *args, **kwargs):
        """Change the residual width once, before this layer's first read (DA-mHC)."""
        if self.stream_transition is not None:
            hidden_states = self.stream_transition(hidden_states)
        elif self.input_residual_streams != self.num_residual_streams:
            resize = compiled_resize_streams if hidden_states.is_cuda else resize_streams
            hidden_states = resize(
                hidden_states, self.input_residual_streams, self.num_residual_streams
            )
        return super()._forward_attention(hidden_states, *args, **kwargs)

    def _residual_recompute_context(
        self, *, is_mlp: bool = False
    ) -> ResidualStreamRecomputeContext | None:
        """Only the last configured residual write preserves the layer's block-end flag."""
        context = self._mhc_recompute_context
        if context is None or self._is_last_residual_write(is_mlp=is_mlp):
            return context
        return ResidualStreamRecomputeContext(context.manager, is_block_end=False)

    def supports_two_stage_attention(self) -> bool:
        """mHC layers run only through ``__call__``, where their replay state enters.

        The split two-stage entry points bypass it, so attention-only mHC layers must not
        advertise them (for example, to Shortcut MoE grouping).
        """
        return False

    def create_mcore_cudagraph_manager(self, config):
        """Create only CUDA graph managers compatible with this mHC layer."""
        # The first call comes from GraphableMegatronModule before TransformerLayer has
        # constructed self.mlp and set self.is_moe_layer.
        if not hasattr(self, "mlp"):
            return

        if self.is_moe_layer:
            # Whole-layer and MLP-scope graphs would capture dynamic MoE dispatch. Mixed
            # models may still request MLP graphs globally, so leave only this MoE layer eager.
            # An MLP-only MoE layer has no attention branch for an attn scope to graph, and
            # the base MLP branch would reject it.
            if (
                not config.cuda_graph_modules
                or (
                    CudaGraphModule.mlp in config.cuda_graph_modules
                    and CudaGraphModule.attn not in config.cuda_graph_modules
                )
                or isinstance(self.self_attention, IdentityOp)
            ):
                return

        super().create_mcore_cudagraph_manager(config)

    def _read_residual_connection(
        self,
        connection: ResidualConnection,
        hidden_states: Tensor,
        *,
        is_mlp: bool,
        recompute_context: ResidualStreamRecomputeContext | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Read through the current owner, preserving its activation dtype."""
        if recompute_context is not None:
            raise ValueError(
                "Pass the mHC recompute context through the layer call, not the base schedule."
            )
        owner = self.mlp_hyper_connection if is_mlp else self.self_attention_hyper_connection
        if is_mlp and hc_four.WRITE_READ and self._hc4_read is not None:
            value, state = self._hc4_read
            self._hc4_read = None
            if hidden_states is state[0]:
                return value, state
            # An intervening hook replaced the stream. Respect the replacement.
            self._hc4_replay = None
        # Pass replay state to the adapter while preserving the shared schedule's
        # existing mHC norm and offload behavior.
        return apply_module(connection)(
            hidden_states,
            execution_context=HyperConnectionExecutionContext(owner),
            recompute_context=self._residual_recompute_context(is_mlp=is_mlp),
        )

    def _write_residual_connection(
        self,
        connection: ResidualConnection,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        *,
        is_mlp: bool,
        recompute_context: ResidualStreamRecomputeContext | None,
    ) -> Tensor:
        """Write through the current owner within the base BDA gradient scope."""
        if recompute_context is not None:
            raise ValueError(
                "Pass the mHC recompute context through the layer call, not the base schedule."
            )
        owner = self.mlp_hyper_connection if is_mlp else self.self_attention_hyper_connection
        if hc_four.WRITE_READ and self._mhc_recompute_context is None:
            y, bias = branch_output if isinstance(branch_output, tuple) else (branch_output, None)
            if not is_mlp and bias is None and self._can_combine_hc4(state, y):
                # Invoke the MLP owner normally so parameter-gather hooks still run.
                value, hr, hp, residual = apply_module(self.mlp_hyper_connection)(
                    state[0], return_residual=True, previous_write=(*state[1:], y)
                )
                next_state = (residual, hp) if hr is None else (residual, hr, hp)
                self._hc4_read = value, next_state
                if hr is not None and hc_four.LOW_MEMORY and y.shape[-1] == 1536:
                    self._hc4_replay = (*state, y)
                return residual
            if is_mlp and self._hc4_replay is not None and bias is None:
                from megatron.core.fusions.fused_mhc_read import replay_mhc_post

                return replay_mhc_post(*state, y, *self._hc4_replay)
        return apply_module(connection)(
            branch_output,
            state=state,
            dropout_probability=self.hidden_dropout,
            training=self.training,
            execution_context=HyperConnectionExecutionContext(
                owner, self.config.bias_dropout_fusion
            ),
            recompute_context=self._residual_recompute_context(is_mlp=is_mlp),
        )

    def _can_combine_hc4(self, state, y):
        """Only the dense, bias-free, attention-to-MLP boundary within this call."""
        owner = self.mlp_hyper_connection
        if not (
            owner is not None
            and self.training
            and not self.is_moe_layer
            and self.config.use_fused_mhc
            and self.hidden_dropout == 0
            and not self.config.add_bias_linear
            and self.config.cuda_graph_impl == "none"
            and not self.config.cpu_offloading
            and not getattr(self.config, "fine_grained_activation_offloading", False)
            and self.config.mhc_depth_layout == "uniform"
            and isinstance(self.cross_attention, IdentityOp)
            and isinstance(self.cross_attn_bda, IdentityFuncOp)
            and hc_four.supported(state[0], self.num_residual_streams)
            and y.dtype == state[0].dtype
            and y.shape == (*state[0].shape[:2], self.config.hidden_size)
        ):
            return False
        if getattr(owner, "identity_residual", False):
            return owner._pre_fused_op is not None
        return owner.fuses_read_residual(state[0])

    def _run_input_layernorm(self, hidden_states):
        """Use the shared attention schedule with the call's mHC norm manager."""
        context = self._mhc_recompute_context
        return super()._run_input_layernorm(
            hidden_states, mhc_recompute_manager=context.manager if context is not None else None
        )

    def _pre_mlp_layernorm_and_residual(self, hidden_states):
        """Use the shared MLP schedule with the call's mHC norm manager."""
        context = self._mhc_recompute_context
        return super()._pre_mlp_layernorm_and_residual(
            hidden_states, mhc_recompute_manager=context.manager if context is not None else None
        )


def with_hyper_connections(spec):
    """Return a copy of a standard GPT layer spec (or decoder block spec) with mHC layers.

    Swaps TransformerLayer for HyperConnectionTransformerLayer and puts an mHC module around
    self-attention and the MLP, the wiring the experimental-attention builder uses. The
    standard GPT specs do not do this themselves, so ``enable_mhc_connections`` needs it.
    """
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

    if isinstance(spec, TransformerBlockSubmodules):
        return dataclasses.replace(
            spec, layer_specs=[with_hyper_connections(s) for s in spec.layer_specs]
        )
    if not isinstance(spec, ModuleSpec) or spec.module not in (
        TransformerLayer,
        HyperConnectionTransformerLayer,
    ):
        raise ValueError(f"enable_mhc_connections cannot wrap the layer spec {spec!r}")
    submodules = dataclasses.replace(
        spec.submodules,
        self_attention_hyper_connection=HyperConnectionModule,
        mlp_hyper_connection=HyperConnectionModule,
    )
    return dataclasses.replace(spec, module=HyperConnectionTransformerLayer, submodules=submodules)
