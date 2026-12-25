"""mHC / DA-mHC checkpoints export to Hugging Face (ladder/export: hf_mapping.py + hf_mhc remote code).

    python -m torch.distributed.run --nproc-per-node 1 -m pytest tests/unit_tests/models/test_hf_export_mhc.py

One GPU; needs transformers + safetensors. A small GPTModel with hyper connections (uniform n = 4, uniform n = 3,
DA-mHC widths 3/4; Llama and Qwen3 attention) gets random hyper-connection parameters, so the maps are far from
their near-identity initialization; its state dict is mapped with megatron_to_hf, loaded into
LadderMHCForCausalLM, and the logits must equal Megatron's in FP32. The directory written the way export_hf.py
writes it (safetensors, config.json with auto_map, the remote code) must load with
AutoModelForCausalLM.from_pretrained(trust_remote_code=True) and give the same logits.
"""

import json
import os
import sys

import pytest
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EXPORT_DIR = os.path.join(REPO, "ladder", "export")
if EXPORT_DIR not in sys.path:
    sys.path.insert(0, EXPORT_DIR)   # hf_mapping and the hf_mhc remote code
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
VOCAB, SEQ, BATCH, LAYERS = 96, 16, 2, 4


@pytest.fixture
def model_parallel():
    from tests.unit_tests.test_utilities import Utils

    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def _build(n, layout, qk_layernorm, variant):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.hyper_connection_transformer_layer import with_hyper_connections
    from megatron.core.transformer.transformer_config import TransformerConfig

    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=LAYERS,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=16,
        ffn_hidden_size=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        qk_layernorm=qk_layernorm,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_num_residual_streams=n,
        mhc_depth_layout=layout,
        mhc_connection_variant=variant,
        mhc_sinkhorn_iterations=7,
    )
    spec = with_hyper_connections(get_gpt_layer_with_transformer_engine_spec(qk_layernorm=qk_layernorm))
    model = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        position_embedding_type="rope",
        rotary_base=10000,
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(11)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "_hyper_connection." not in name and "layernorm" not in name and "layer_norm_weight" not in name:
                continue
            if name.endswith("mapping_proj.weight"):
                p.copy_(torch.randn(p.shape, device="cuda", generator=gen) * p.shape[1] ** -0.5)
            elif name.split(".")[-1].startswith("alpha"):
                p.copy_(torch.rand(p.shape, device="cuda", generator=gen) + 0.5)
            elif "_hyper_connection." in name:   # bias
                p.copy_(torch.randn(p.shape, device="cuda", generator=gen))
            else:   # norm weights, so a swapped norm would show
                p.copy_(torch.rand(p.shape, device="cuda", generator=gen) + 0.5)
    return model.eval()


def _spec(model, qk_layernorm):
    from hf_mapping import DenseSpec

    widths = tuple(layer.num_residual_streams for layer in model.decoder.layers)
    return DenseSpec(
        num_layers=LAYERS, hidden_size=64, num_attention_heads=4, num_query_groups=2, head_dim=16,
        ffn_hidden_size=128, vocab_size=VOCAB, norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=SEQ,
        qk_layernorm=qk_layernorm, mhc_widths=widths, mhc_sinkhorn_iterations=7,
        mhc_connection_variant=model.config.mhc_connection_variant,
        ihc_learned_exit=model.config.mhc_connection_variant == "ihc",
    )


@needs_cuda
@pytest.mark.parametrize("n,layout,widths,variant", [
    (4, "uniform", (4, 4, 4, 4), "mhc"), (3, "uniform", (3, 3, 3, 3), "mhc"),
    (4, "middle", (3, 3, 4, 3), "mhc"), (4, "front", (4, 3, 3, 3), "mhc"),
    (4, "uniform", (4, 4, 4, 4), "ihc"),
])
@pytest.mark.parametrize("qk_layernorm", [False, True])
def test_mhc_export_matches_megatron(model_parallel, tmp_path, n, layout, widths, qk_layernorm, variant):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from hf_mapping import hf_config, is_hyper_connection, megatron_to_hf, save_safetensors, write_remote_code

    model = _build(n, layout, qk_layernorm, variant)
    spec = _spec(model, qk_layernorm)
    assert spec.mhc_widths == widths
    gen = torch.Generator(device="cuda").manual_seed(7)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ), device="cuda", generator=gen)
    position_ids = torch.arange(SEQ, device="cuda").expand(BATCH, SEQ)
    with torch.no_grad():
        meg = model(tokens, position_ids, None).float()

    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if torch.is_tensor(v)}
    hf_sd = megatron_to_hf(state, spec)
    assert sum(is_hyper_connection(k) for k in hf_sd) == (LAYERS * 2 * 3 + 3 if variant == "ihc" else LAYERS * 2 * 5)
    cfg = hf_config(spec, bos_token_id=None, eos_token_id=None, dtype="float32")
    assert cfg["architectures"] == ["LadderMHCForCausalLM"] and cfg["mhc_layer_widths"] == list(widths)

    # 1. the classes themselves, eager attention
    from hf_mhc.configuration_ladder_mhc import LadderMHCConfig
    from hf_mhc.modeling_ladder_mhc import LadderMHCForCausalLM

    kwargs = {k: v for k, v in cfg.items() if k not in ("architectures", "model_type", "auto_map", "torch_dtype")}
    hf_cfg = LadderMHCConfig(**kwargs)
    hf_cfg._attn_implementation = "eager"
    hf = LadderMHCForCausalLM(hf_cfg).float()
    missing, unexpected = hf.load_state_dict(hf_sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    hf = hf.cuda().eval()
    with torch.no_grad():
        ref = hf(input_ids=tokens).logits.float()
    torch.testing.assert_close(ref, meg, rtol=2e-3, atol=2e-3)

    # 2. the export directory, loaded as a user would (remote code, auto_map)
    out = tmp_path / "hf"
    save_safetensors({k: v.float() for k, v in hf_sd.items()}, str(out), 2**30)
    (out / "config.json").write_text(json.dumps(cfg))
    write_remote_code(str(out))
    loaded = transformers.AutoModelForCausalLM.from_pretrained(
        str(out), trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="eager"
    ).cuda().eval()
    assert type(loaded).__name__ == "LadderMHCForCausalLM"
    with torch.no_grad():
        got = loaded(input_ids=tokens).logits.float()
    torch.testing.assert_close(got, meg, rtol=2e-3, atol=2e-3)
    # bf16 load keeps the hyper-connection parameters in FP32 (as Megatron does)
    bf16 = transformers.AutoModelForCausalLM.from_pretrained(
        str(out), trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    dtypes = {n: p.dtype for n, p in bf16.named_parameters()}
    assert all(d == torch.float32 for n, d in dtypes.items() if is_hyper_connection(n))
    assert dtypes["model.embed_tokens.weight"] == torch.bfloat16


def test_mhc_mapping_rejects_wrong_widths():
    from hf_mapping import DenseSpec, megatron_to_hf

    spec = DenseSpec(num_layers=1, hidden_size=8, num_attention_heads=2, num_query_groups=1, head_dim=4,
                     ffn_hidden_size=16, vocab_size=10, norm_eps=1e-5, rope_theta=1e4, max_position_embeddings=8,
                     qk_layernorm=False, mhc_widths=(4,))
    m = "decoder.layers.0."
    sd = {"embedding.word_embeddings.weight": torch.zeros(10, 8),
          m + "self_attention.linear_qkv.layer_norm_weight": torch.ones(8),
          m + "self_attention.linear_qkv.weight": torch.zeros(16, 8),
          m + "self_attention.linear_proj.weight": torch.zeros(8, 8),
          m + "mlp.linear_fc1.layer_norm_weight": torch.ones(8),
          m + "mlp.linear_fc1.weight": torch.zeros(32, 8),
          m + "mlp.linear_fc2.weight": torch.zeros(8, 16),
          "decoder.final_layernorm.weight": torch.ones(8), "output_layer.weight": torch.zeros(10, 8)}
    for hc in ("self_attention_hyper_connection", "mlp_hyper_connection"):   # a 3-stream checkpoint
        sd.update({f"{m}{hc}.mapping_proj.weight": torch.zeros(15, 24), f"{m}{hc}.alpha_pre": torch.zeros(1),
                   f"{m}{hc}.alpha_post": torch.zeros(1), f"{m}{hc}.alpha_res": torch.zeros(1),
                   f"{m}{hc}.bias": torch.zeros(15)})
    with pytest.raises(ValueError, match="expected .* for 4 streams"):
        megatron_to_hf(dict(sd), spec)
    out = megatron_to_hf(dict(sd), DenseSpec(**{**spec.__dict__, "mhc_widths": (3,)}))
    assert out["model.layers.0.attn_hyper_connection.mapping_weight"].shape == (15, 24)
