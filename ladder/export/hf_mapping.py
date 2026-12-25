"""Megatron GPTModel state dict -> Hugging Face Llama / Qwen3 state dict and config (dense only).

Pure torch + stdlib so the layout code is testable without Megatron (ladder/tests/test_hf_export.py).
ladder/export/export_hf.py builds the Megatron model, loads the checkpoint and calls this.

Megatron layouts (TP = 1, as loaded by export_hf.py):
  linear_qkv.weight  [ng * (np/ng + 2) * hn, D]: per query group, its np/ng query heads, then k, then v
  linear_fc1.weight  [2 F, D] with SwiGLU: [gate; up] (the activation applies to the first half)
  norms              fused into the next linear by Transformer Engine (linear_qkv.layer_norm_weight,
                     linear_fc1.layer_norm_weight) or separate modules with the local spec
A SphereFace-R head (lm_head_feature_norm) is folded into lm_head.weight, so the HF model is a plain
LlamaForCausalLM / Qwen3ForCausalLM that transformers and vLLM load without remote code.
mHC / DA-mHC models (DenseSpec.mhc_widths) have no Hugging Face architecture: they export as LadderMHCForCausalLM,
whose code (ladder/export/hf_mhc) is written next to the weights (write_remote_code) and named in config.json's
auto_map. Their hyper-connection parameters map one to one (mapping_proj.weight -> mapping_weight) and stay FP32.
Tied embeddings (no --untie-embeddings-and-output-weights): the output layer has no weight of its own,
so there is no lm_head.weight; config.json says tie_word_embeddings and HF / vLLM tie lm_head to
model.embed_tokens themselves.
"""

import json
import math
import os
import shutil
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch

SKIP_SUFFIXES = ("_extra_state",)
SKIP_PREFIXES = ("rotary_pos_emb.",)


@dataclass(frozen=True)
class DenseSpec:
    """What the exporter needs from the Megatron config (TransformerConfig + args)."""

    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_query_groups: int
    head_dim: int
    ffn_hidden_size: int
    vocab_size: int                  # rows of the (padded) embedding
    norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    qk_layernorm: bool               # Qwen3 (per-head RMSNorm on q and k) vs Llama
    head_mode: Optional[str] = None  # lm_head_feature_norm: None | nfn | hfn | sfn
    head_scale: Optional[float] = None
    tie_word_embeddings: bool = False  # lm_head is the input embedding (share_embeddings_and_output_weights)
    mhc_widths: Optional[Tuple[int, ...]] = None  # residual streams per layer (mHC / DA-mHC); None = plain residual
    mhc_sinkhorn_iterations: int = 20
    mhc_maps_in_fp32: bool = False   # mhc_keep_mappings_in_fp32
    mhc_connection_variant: str = "mhc"
    hc_magnitude: float = 2.0
    mhc_epsilon: float = 1e-6
    ihc_learned_exit: bool = False


# Megatron hyper-connection module of a layer -> its name in modeling_ladder_mhc.LadderMHCDecoderLayer.
HC_MODULES = (("self_attention_hyper_connection", "attn_hyper_connection"),
              ("mlp_hyper_connection", "mlp_hyper_connection"))
HC_PARAMS = (("mapping_proj.weight", "mapping_weight"), ("alpha_pre", "alpha_pre"), ("alpha_post", "alpha_post"),
             ("alpha_res", "alpha_res"), ("bias", "bias"))
REMOTE_CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_mhc")
REMOTE_CODE_FILES = ("configuration_ladder_mhc.py", "modeling_ladder_mhc.py")


def split_qkv(weight: torch.Tensor, spec: DenseSpec):
    """Megatron fused QKV weight -> (q [np*hn, D], k [ng*hn, D], v [ng*hn, D])."""
    ng, hn = spec.num_query_groups, spec.head_dim
    per_group = spec.num_attention_heads // ng
    expected = (ng * (per_group + 2) * hn, spec.hidden_size)
    if tuple(weight.shape) != expected:
        raise ValueError(f"linear_qkv.weight has shape {tuple(weight.shape)}, expected {expected}")
    w = weight.reshape(ng, (per_group + 2) * hn, spec.hidden_size)
    q, k, v = torch.split(w, [per_group * hn, hn, hn], dim=1)
    return (
        q.reshape(ng * per_group * hn, spec.hidden_size),
        k.reshape(ng * hn, spec.hidden_size),
        v.reshape(ng * hn, spec.hidden_size),
    )


def merge_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, spec: DenseSpec) -> torch.Tensor:
    """Inverse of split_qkv (for tests and HF -> Megatron)."""
    ng, hn = spec.num_query_groups, spec.head_dim
    per_group = spec.num_attention_heads // ng
    parts = (
        q.reshape(ng, per_group * hn, -1),
        k.reshape(ng, hn, -1),
        v.reshape(ng, hn, -1),
    )
    return torch.cat(parts, dim=1).reshape(-1, q.shape[-1])


def _pop_one(sd: Dict[str, torch.Tensor], *names: str) -> torch.Tensor:
    """Pop the first present key of ``names`` (Transformer Engine and local-spec names)."""
    for name in names:
        if name in sd:
            return sd.pop(name)
    raise KeyError(f"none of {names} in the Megatron state dict")


def megatron_to_hf(sd: Dict[str, torch.Tensor], spec: DenseSpec) -> Dict[str, torch.Tensor]:
    """Map a Megatron GPTModel state dict (TP = PP = 1) to Hugging Face Llama / Qwen3 names.

    The head is folded (feature-norm heads become plain rows); a tied head is left to HF to tie. Every
    Megatron tensor must be consumed: unexpected parameters (biases, MoE, MTP, ...) raise instead of
    being dropped.
    """
    if spec.tie_word_embeddings and spec.head_mode is not None:
        raise ValueError("a feature-norm head needs untied embeddings (GPTModel refuses tied ones)")
    sd = {
        k: v
        for k, v in sd.items()
        if not k.endswith(SKIP_SUFFIXES) and not k.startswith(SKIP_PREFIXES) and v is not None
    }
    out = {"model.embed_tokens.weight": sd.pop("embedding.word_embeddings.weight")}
    for i in range(spec.num_layers):
        m = f"decoder.layers.{i}."
        h = f"model.layers.{i}."
        out[h + "input_layernorm.weight"] = _pop_one(
            sd, m + "self_attention.linear_qkv.layer_norm_weight", m + "input_layernorm.weight"
        )
        q, k, v = split_qkv(sd.pop(m + "self_attention.linear_qkv.weight"), spec)
        out[h + "self_attn.q_proj.weight"] = q
        out[h + "self_attn.k_proj.weight"] = k
        out[h + "self_attn.v_proj.weight"] = v
        out[h + "self_attn.o_proj.weight"] = sd.pop(m + "self_attention.linear_proj.weight")
        if spec.qk_layernorm:
            out[h + "self_attn.q_norm.weight"] = sd.pop(m + "self_attention.q_layernorm.weight")
            out[h + "self_attn.k_norm.weight"] = sd.pop(m + "self_attention.k_layernorm.weight")
        out[h + "post_attention_layernorm.weight"] = _pop_one(
            sd, m + "mlp.linear_fc1.layer_norm_weight", m + "pre_mlp_layernorm.weight"
        )
        fc1 = sd.pop(m + "mlp.linear_fc1.weight")
        if tuple(fc1.shape) != (2 * spec.ffn_hidden_size, spec.hidden_size):
            raise ValueError(f"{m}mlp.linear_fc1.weight has shape {tuple(fc1.shape)}, expected SwiGLU")
        gate, up = torch.chunk(fc1, 2, dim=0)
        out[h + "mlp.gate_proj.weight"] = gate
        out[h + "mlp.up_proj.weight"] = up
        out[h + "mlp.down_proj.weight"] = sd.pop(m + "mlp.linear_fc2.weight")
        if spec.mhc_widths is not None:
            n = spec.mhc_widths[i]
            shapes = {"mapping_weight": (n * n + 2 * n, n * spec.hidden_size), "alpha_pre": (1,), "alpha_post": (1,),
                      "alpha_res": (1,), "bias": (n * n + 2 * n,)}
            params = HC_PARAMS
            if spec.mhc_connection_variant == "ihc":
                shapes = {"ihc_fn": (2 * n, n * spec.hidden_size), "ihc_scale": (2,), "ihc_base": (2 * n,)}
                params = tuple((key, key) for key in shapes)
            for src, dst in HC_MODULES:
                for p_src, p_dst in params:
                    t = sd.pop(f"{m}{src}.{p_src}")
                    if tuple(t.shape) != shapes[p_dst]:
                        raise ValueError(f"{m}{src}.{p_src} has shape {tuple(t.shape)}, expected {shapes[p_dst]} "
                                         f"for {n} streams")
                    out[f"{h}{dst}.{p_dst}"] = t
    if spec.ihc_learned_exit:
        for suffix in ("fn", "base", "scale"):
            out[f"model.exit_hyper_connection.{suffix}"] = sd.pop(f"decoder.hc_head_{suffix}")
    final_norm = sd.pop("decoder.final_layernorm.weight")
    out["model.norm.weight"] = final_norm
    if spec.tie_word_embeddings:
        # At TP = PP = 1 the tied output layer allocates no weight; a copy that shows up anyway must be
        # the embedding itself, or the checkpoint was not trained tied.
        lm_head = sd.pop("output_layer.weight", None)
        if lm_head is not None and not torch.equal(lm_head, out["model.embed_tokens.weight"]):
            raise ValueError("tied embeddings, but output_layer.weight differs from the input embedding")
    else:
        lm_head = sd.pop("output_layer.weight")
        if spec.head_mode is not None:
            lm_head = fold_head(lm_head, final_norm, spec)
        out["lm_head.weight"] = lm_head
    if sd:
        raise ValueError(f"Megatron tensors with no Hugging Face counterpart: {sorted(sd)}")
    if out["model.embed_tokens.weight"].shape[0] != spec.vocab_size:
        raise ValueError("embedding rows differ from spec.vocab_size")
    return out


def fold_head(weight: torch.Tensor, final_norm: torch.Tensor, spec: DenseSpec) -> torch.Tensor:
    """Plain lm_head rows with the logits of the feature-norm head (see token_margin.py).

    nfn / sfn: W_i / ||W_i|| (exact). hfn: (s / sqrt(D)) W_i / ||W_i||, exact up to the RMSNorm
    epsilon because ||h|| = sqrt(D) when the final norm weight is 1, which GPTModel enforces
    under hfn by freezing it; a weight that moved means the checkpoint was not trained that way.
    """
    rows = weight.float()
    rows = rows / torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1.0e-6)
    if spec.head_mode == "hfn":
        drift = (final_norm.float() - 1.0).abs().max().item()
        if drift != 0.0:
            raise ValueError(
                f"hfn export needs the final norm weight at exactly 1 (max |w - 1| = {drift:g}); "
                "this checkpoint did not freeze it, so the head does not fold into a plain layer."
            )
        rows = rows * (spec.head_scale / math.sqrt(spec.hidden_size))
    elif spec.head_mode not in ("nfn", "sfn"):
        raise ValueError(f"unknown head mode {spec.head_mode!r}")
    return rows.to(weight.dtype)


def hf_config(spec: DenseSpec, *, bos_token_id, eos_token_id, dtype: str = "bfloat16") -> dict:
    """config.json for LlamaForCausalLM / Qwen3ForCausalLM.

    Written as a plain dict so it does not depend on the local transformers version. The RoPE base
    is given both as rope_theta (transformers < 5, vLLM) and rope_parameters (transformers >= 5).
    """
    cfg = {
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.hidden_size,
        "intermediate_size": spec.ffn_hidden_size,
        "num_hidden_layers": spec.num_layers,
        "num_attention_heads": spec.num_attention_heads,
        "num_key_value_heads": spec.num_query_groups,
        "head_dim": spec.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": spec.max_position_embeddings,
        "rms_norm_eps": spec.norm_eps,
        "rope_theta": spec.rope_theta,
        "rope_scaling": None,
        "rope_parameters": {"rope_type": "default", "rope_theta": spec.rope_theta},
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": spec.tie_word_embeddings,
        "initializer_range": 0.02,
        "use_cache": True,
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
        "torch_dtype": dtype,
    }
    if spec.mhc_widths is not None:
        names = [f.rsplit(".", 1)[0] for f in REMOTE_CODE_FILES]
        cfg.update(
            architectures=["LadderMHCForCausalLM"],
            model_type="ladder_mhc",
            auto_map={
                "AutoConfig": f"{names[0]}.LadderMHCConfig",
                "AutoModel": f"{names[1]}.LadderMHCModel",
                "AutoModelForCausalLM": f"{names[1]}.LadderMHCForCausalLM",
            },
            mhc_layer_widths=list(spec.mhc_widths),
            mhc_connection_variant=spec.mhc_connection_variant,
            hc_magnitude=spec.hc_magnitude,
            mhc_epsilon=spec.mhc_epsilon,
            ihc_learned_exit=spec.ihc_learned_exit,
            mhc_sinkhorn_iterations=spec.mhc_sinkhorn_iterations,
            mhc_sinkhorn_eps=1e-6,       # hyper_connection._MHC_SINKHORN_EPS
            mhc_norm_eps=1e-6,           # the mapping norm epsilon without mhc_norm_eps_inside_sqrt
            mhc_compute_h_eps=1e-6,      # hyper_connection._MHC_COMPUTE_H_EPS
            mhc_maps_in_fp32=spec.mhc_maps_in_fp32,
            qk_layernorm=spec.qk_layernorm,
            mlp_bias=False,
            pretraining_tp=1,
            layer_types=["full_attention"] * spec.num_layers,
            sliding_window=None,
        )
    elif spec.qk_layernorm:
        cfg.update(
            architectures=["Qwen3ForCausalLM"],
            model_type="qwen3",
            use_sliding_window=False,
            sliding_window=None,
            max_window_layers=spec.num_layers,
        )
    else:
        cfg.update(
            architectures=["LlamaForCausalLM"], model_type="llama", mlp_bias=False, pretraining_tp=1
        )
    return cfg


def is_hyper_connection(name: str) -> bool:
    """Hugging Face names of the hyper-connection parameters, which are exported in FP32."""
    return "_hyper_connection." in name


def write_remote_code(out_dir: str) -> list:
    """Copy the LadderMHC model code (config.json's auto_map) into an export directory."""
    os.makedirs(out_dir, exist_ok=True)
    for f in REMOTE_CODE_FILES:
        shutil.copy2(os.path.join(REMOTE_CODE_DIR, f), os.path.join(out_dir, f))
    return list(REMOTE_CODE_FILES)


def save_safetensors(tensors: Dict[str, torch.Tensor], out_dir: str, max_shard_bytes: int) -> None:
    """Write tensors as (sharded) safetensors with the index file transformers expects."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    shards, current, size = [], {}, 0
    for name in sorted(tensors):
        t = tensors[name].contiguous()
        nbytes = t.numel() * t.element_size()
        if current and size + nbytes > max_shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name] = t
        size += nbytes
    shards.append(current)
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    if len(shards) == 1:
        save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    weight_map = {}
    for i, shard in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, fname), metadata={"format": "pt"})
        weight_map.update({name: fname for name in shard})
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)


def spec_dict(spec: DenseSpec) -> dict:
    return asdict(spec)
