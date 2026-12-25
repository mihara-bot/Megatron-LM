"""Hugging Face model of a ladder mHC / DA-mHC checkpoint (remote code written next to the export).

For iHC, each branch adds its gated output directly to every stream. A learned read
combines the streams at the decoder exit by default.

The mHC math is that of Megatron's HyperConnectionModule (megatron/core/transformer/hyper_connection.py) and
HyperConnectionTransformerLayer, for one layer of width n and streams x = [x_1, ..., x_n] (hidden size C each):

    read   proj = x W^T (FP32), rms = ||x|| / sqrt(nC), h = alpha * proj / (rms + eps) + bias
           h_pre = sigmoid(h[:n]) + eps_h, h_post = 2 sigmoid(h[n:2n]), H_res = Sinkhorn(h[2n:] as n x n)
           branch input = sum_j h_pre_j x_j
    write  x'_j = sum_i H_res[i, j] x_i + h_post_j * branch output

Each layer is read -> input norm -> attention -> write -> read -> post-attention norm -> MLP -> write. The block
replicates the embedding to the first layer's width; a layer whose width differs from the previous one (DA-mHC)
resizes the residual at its attention entry (megatron/core/transformer/mhc_depth.py resize_streams); the block
contracts the last width by the stream mean, then applies the final norm. Attention, MLP and norms are transformers'
Llama (or Qwen3, qk_layernorm) modules, so vLLM's Transformers backend runs the model with its own attention
(model_impl="transformers"). The hyper-connection parameters stay in FP32 (_keep_in_fp32_modules_strict), as in
Megatron (keep_in_fp32).
"""

import math

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from .configuration_ladder_mhc import LadderMHCConfig


def sinkhorn(logits: torch.Tensor, num_iterations: int, eps: float) -> torch.Tensor:
    """Megatron's _sinkhorn_iterations: softmax over rows, then alternate column / row normalizations."""
    m = logits.softmax(dim=-1) + eps
    m = m / (m.sum(dim=-2, keepdim=True) + eps)
    for _ in range(num_iterations - 1):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m


def resize_streams(x: torch.Tensor, source: int, target: int, hidden_size: int) -> torch.Tensor:
    """mhc_depth.resize_streams: widen by appending the stream mean; narrow by lerp(x_i, x_last, 1/source)."""
    if source == target:
        return x
    streams = x.unflatten(-1, (source, hidden_size))
    if target == source + 1:
        mean = streams.float().mean(dim=-2, keepdim=True).to(x.dtype)
        return torch.cat((streams, mean), dim=-2).flatten(-2)
    if target == source - 1:
        return torch.lerp(streams[..., :target, :], streams[..., target:, :], 1.0 / source).flatten(-2)
    raise ValueError(f"unsupported DA-mHC transition {source} -> {target}")


class LadderHyperConnection(nn.Module):
    """One mHC connection (Megatron HyperConnectionModule) of width n."""

    def __init__(self, config: LadderMHCConfig, n: int):
        super().__init__()
        self.n = n
        self.hidden_size = config.hidden_size
        nout = n * n + 2 * n
        self.mapping_weight = nn.Parameter(torch.zeros(nout, n * config.hidden_size))
        self.alpha_pre = nn.Parameter(torch.zeros(1))
        self.alpha_post = nn.Parameter(torch.zeros(1))
        self.alpha_res = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(nout))
        self.norm_eps = config.mhc_norm_eps
        self.compute_h_eps = config.mhc_compute_h_eps
        self.sinkhorn_iterations = config.mhc_sinkhorn_iterations
        self.sinkhorn_eps = config.mhc_sinkhorn_eps
        self.maps_in_fp32 = config.mhc_maps_in_fp32

    def read(self, x: torch.Tensor):
        """(branch input [..., C], maps for write) from the streams x [..., n*C]."""
        n = self.n
        xf = x.float()
        proj = xf @ self.mapping_weight.float().t()
        rms = xf.norm(dim=-1, keepdim=True) / math.sqrt(xf.shape[-1])
        alpha = torch.cat(
            [
                self.alpha_pre.float().expand(n),
                self.alpha_post.float().expand(n),
                self.alpha_res.float().expand(n * n),
            ]
        )
        h = proj * alpha / (rms + self.norm_eps) + self.bias.float()
        h_pre = torch.sigmoid(h[..., :n]) + self.compute_h_eps
        h_post = 2.0 * torch.sigmoid(h[..., n : 2 * n])
        h_res = sinkhorn(h[..., 2 * n :].unflatten(-1, (n, n)), self.sinkhorn_iterations, self.sinkhorn_eps)
        if not self.maps_in_fp32:
            h_pre, h_post, h_res = (t.to(x.dtype) for t in (h_pre, h_post, h_res))
        # Optional observers for ladder/DAHC/dense. Never part of the state dict.
        if getattr(self, "_probe_read", None) is not None:
            self._probe_read(h_pre, h_post, h_res)
        streams = x.unflatten(-1, (n, self.hidden_size)).float()
        branch_input = (streams * h_pre.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)
        return branch_input, (h_post, h_res)

    def write(self, residual: torch.Tensor, branch_output: torch.Tensor, maps) -> torch.Tensor:
        """H_res^T applied to the streams plus h_post times the branch output (no bias: ladder linears have none)."""
        h_post, h_res = maps
        streams = residual.unflatten(-1, (self.n, self.hidden_size)).float()
        mixed = torch.einsum("...ij,...ic->...jc", h_res.float(), streams)
        out = mixed + h_post.float().unsqueeze(-1) * branch_output.float().unsqueeze(-2)
        result = out.flatten(-2).to(residual.dtype)
        if getattr(self, "_probe_write", None) is not None:
            return self._probe_write(result)
        return result

    def forward(self, x: torch.Tensor):
        return self.read(x)


class LadderIdentityHyperConnection(nn.Module):
    """Hy4 read and write gates with identity residual transport."""

    def __init__(self, config, n):
        super().__init__()
        self.n = n
        self.ihc_fn = nn.Parameter(torch.zeros(2 * n, n * config.hidden_size))
        self.ihc_base = nn.Parameter(torch.zeros(2 * n))
        self.ihc_scale = nn.Parameter(torch.zeros(2))
        self.rms_eps = config.rms_norm_eps
        self.eps = config.mhc_epsilon
        self.magnitude = config.hc_magnitude

    def read(self, x):
        xf = x.float()
        norm = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.rms_eps)
        pre, post = ((xf @ self.ihc_fn.float().T) * norm).chunk(2, dim=-1)
        pre = torch.sigmoid(pre * self.ihc_scale[0] + self.ihc_base[:self.n]) + self.eps
        post = self.magnitude * torch.sigmoid(post * self.ihc_scale[1] + self.ihc_base[self.n:]) + self.eps
        return (xf.unflatten(-1, (self.n, -1)) * pre.unsqueeze(-1)).sum(-2).to(x.dtype), post

    def write(self, residual, branch_output, post):
        delta = post.unsqueeze(-1) * branch_output.float().unsqueeze(-2)
        return (residual.float() + delta.flatten(-2)).to(residual.dtype)


class LadderIdentityExit(nn.Module):
    """Learned stream contraction before the final norm."""

    def __init__(self, config):
        super().__init__()
        self.n = config.mhc_layer_widths[-1]
        self.fn = nn.Parameter(torch.zeros(self.n, self.n * config.hidden_size))
        self.base = nn.Parameter(torch.zeros(self.n))
        self.scale = nn.Parameter(torch.zeros(1))
        self.rms_eps = config.rms_norm_eps
        self.eps = config.mhc_epsilon

    def forward(self, x):
        xf = x.float()
        norm = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.rms_eps)
        gates = torch.sigmoid((xf @ self.fn.float().T) * norm * self.scale + self.base) + self.eps
        return (xf.unflatten(-1, (self.n, -1)) * gates.unsqueeze(-1)).sum(-2).to(x.dtype)


class LadderMHCDecoderLayer(nn.Module):
    def __init__(self, config: LadderMHCConfig, layer_idx: int):
        super().__init__()
        widths = config.mhc_layer_widths
        self.hidden_size = config.hidden_size
        self.num_streams = widths[layer_idx]
        self.input_streams = widths[layer_idx - 1] if layer_idx > 0 else widths[0]
        attention_cls = Qwen3Attention if config.qk_layernorm else LlamaAttention
        self.self_attn = attention_cls(config=config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        connection = LadderIdentityHyperConnection if config.mhc_connection_variant == "ihc" else LadderHyperConnection
        self.attn_hyper_connection = connection(config, self.num_streams)
        self.mlp_hyper_connection = connection(config, self.num_streams)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = resize_streams(hidden_states, self.input_streams, self.num_streams, self.hidden_size)
        x, maps = self.attn_hyper_connection.read(hidden_states)
        x, _ = self.self_attn(
            hidden_states=self.input_layernorm(x),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.attn_hyper_connection.write(hidden_states, x, maps)
        x, maps = self.mlp_hyper_connection.read(hidden_states)
        x = self.mlp(self.post_attention_layernorm(x))
        return self.mlp_hyper_connection.write(hidden_states, x, maps)


class LadderMHCPreTrainedModel(PreTrainedModel):
    config_class = LadderMHCConfig
    config: LadderMHCConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = ["LadderMHCDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _keep_in_fp32_modules_strict = ["hyper_connection"]


class LadderMHCModel(LadderMHCPreTrainedModel):
    def __init__(self, config: LadderMHCConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LadderMHCDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.exit_hyper_connection = LadderIdentityExit(config) if config.ihc_learned_exit else None
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        return_dict = kwargs.pop("return_dict", True)
        for unused in ("output_attentions", "output_hidden_states", "cache_position"):
            kwargs.pop(unused, None)
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if position_ids is None:
            past = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past).unsqueeze(0)
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids=position_ids)

        widths = self.config.mhc_layer_widths
        # Block entry: replicate the embedding into the first layer's streams.
        hidden_states = inputs_embeds.unsqueeze(-2).expand(*inputs_embeds.shape[:-1], widths[0], -1).flatten(-2)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        if self.exit_hyper_connection is not None:
            hidden_states = self.exit_hyper_connection(hidden_states)
        else:
            streams = hidden_states.unflatten(-1, (widths[-1], self.config.hidden_size))
            hidden_states = streams.float().mean(dim=-2).to(hidden_states.dtype)
        hidden_states = self.norm(hidden_states)
        if not return_dict:
            return (hidden_states,)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class LadderMHCForCausalLM(LadderMHCPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: LadderMHCConfig):
        super().__init__(config)
        self.model = LadderMHCModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        kwargs.pop("return_dict", None)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = out.last_hidden_state
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, keep, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out.past_key_values)


__all__ = ["LadderMHCForCausalLM", "LadderMHCModel", "LadderMHCPreTrainedModel"]
