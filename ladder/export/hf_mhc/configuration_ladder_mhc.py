"""Hugging Face config of a ladder mHC / DA-mHC model (remote code written next to the export).

A Llama (or, with qk_layernorm, Qwen3) decoder whose residual is n streams mixed by manifold-constrained hyper
connections (mHC), as Megatron's HyperConnectionModule computes them. ladder/export/export_hf.py copies this file and
modeling_ladder_mhc.py into the export directory and points config.json's auto_map at them, so transformers
(trust_remote_code=True) and vLLM (model_impl="transformers") load the model without a package of their own.
"""

from huggingface_hub.dataclasses import strict
from transformers import LlamaConfig


@strict
class LadderMHCConfig(LlamaConfig):
    r"""LlamaConfig plus the hyper-connection settings.

    mhc_layer_widths: residual streams of each layer (n; DA-mHC varies it per layer). The block expands the
        embedding to the first layer's width, a layer whose width differs from the previous one resizes the
        residual at its attention entry, and the block contracts the last width by the stream mean.
    mhc_connection_variant: ihc uses identity transport, hc_magnitude for writes and mhc_epsilon
        for gates. ihc_learned_exit selects its gated output contraction.
    mhc_sinkhorn_iterations / mhc_sinkhorn_eps: Sinkhorn-Knopp projection of H_res.
    mhc_norm_eps: h = alpha * (x W^T) / (rms(x) + eps) + bias.
    mhc_compute_h_eps: h_pre = sigmoid(h_pre) + eps.
    mhc_maps_in_fp32: keep h_pre / h_post / H_res in FP32 (Megatron's mhc_keep_mappings_in_fp32); otherwise they
        are rounded to the activation dtype, as Megatron hands them on.
    qk_layernorm: per-head RMSNorm of q and k (Qwen3 attention).
    """

    model_type = "ladder_mhc"

    mhc_layer_widths: list[int] | None = None
    mhc_connection_variant: str = "mhc"
    hc_magnitude: float = 2.0
    mhc_epsilon: float = 1e-6
    ihc_learned_exit: bool = False
    mhc_sinkhorn_iterations: int = 20
    mhc_sinkhorn_eps: float = 1e-6
    mhc_norm_eps: float = 1e-6
    mhc_compute_h_eps: float = 1e-6
    mhc_maps_in_fp32: bool = False
    qk_layernorm: bool = False
    # Read by Qwen3Attention (no sliding window in ladder models).
    layer_types: list[str] | None = None
    sliding_window: int | None = None

    def __post_init__(self, **kwargs):
        if self.mhc_layer_widths is None:
            self.mhc_layer_widths = [4] * self.num_hidden_layers
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        if len(self.mhc_layer_widths) != self.num_hidden_layers:
            raise ValueError(
                f"mhc_layer_widths has {len(self.mhc_layer_widths)} entries for {self.num_hidden_layers} layers"
            )
        for prev, cur in zip(self.mhc_layer_widths, self.mhc_layer_widths[1:]):
            if abs(prev - cur) > 1:
                raise ValueError(f"mhc_layer_widths changes by more than one stream: {self.mhc_layer_widths}")


__all__ = ["LadderMHCConfig"]
