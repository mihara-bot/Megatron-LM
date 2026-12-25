"""Export a dense ladder checkpoint (Llama3 / Qwen3 shapes) to a Hugging Face model directory.

Launch through ladder/export/export_hf.sh (one GPU, TP = PP = 1). Steps:
  1. build the GPTModel from the Megatron arguments and load the checkpoint (torch_dist reshards);
     load_checkpoint refuses an LM-head setting that differs from the checkpoint's
  2. map the weights to Llama / Qwen3 names, folding a SphereFace-R head (lm_head_feature_norm)
     into a plain lm_head (ladder/export/hf_mapping.py); tied embeddings export as
     tie_word_embeddings (no lm_head.weight)
  3. write safetensors, config.json, generation_config.json, the tokenizer and export_meta.json
  4. reload the directory with transformers and compare its logits with the Megatron model's on
     random token sequences (KL, top-1 agreement up to near-ties, max |logit diff|); fail above the
     thresholds. The comparison runs in bf16 on two different kernel stacks (TE vs PyTorch), so it
     catches mapping and argument errors; exactness of the mapping is tests/unit_tests/models/
     test_gpt_token_margin.py::test_hf_export_matches_megatron (fp32)
The result loads in transformers / vLLM as a plain model, no remote code. mHC / DA-mHC checkpoints
(--enable-mhc-connections, ladder/configs/hc.sh) export as LadderMHCForCausalLM with its code next to
the weights (ladder/export/hf_mhc): transformers loads it with trust_remote_code=True and vLLM with
model_impl="transformers"; tests/unit_tests/models/test_hf_export_mhc.py checks it against Megatron.
"""

import importlib.metadata
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F

from hf_mapping import (
    DenseSpec,
    hf_config,
    is_hyper_connection,
    megatron_to_hf,
    save_safetensors,
    spec_dict,
    write_remote_code,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import unwrap_model
from megatron.inference.utils import get_model_builder, inference_config_from_args
from megatron.training import get_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.initialize import initialize_megatron


def add_export_args(parser):
    group = parser.add_argument_group(title="HF export")
    group.add_argument("--hf-export-dir", type=str, required=True, help="Output directory.")
    group.add_argument("--hf-validate-seqs", type=int, default=4,
                       help="Random sequences for the Megatron vs HF logits check (0 skips it).")
    group.add_argument("--hf-validate-len", type=int, default=512, help="Their length in tokens.")
    group.add_argument("--hf-max-mean-kl", type=float, default=1e-2,
                       help="Fail if the mean per-token KL(Megatron || HF) exceeds this.")
    group.add_argument("--hf-min-top1", type=float, default=0.99,
                       help="Fail if the top-1 agreement up to near-ties (--hf-top1-tol) is below this.")
    group.add_argument("--hf-top1-tol", type=float, default=0.5,
                       help="A position agrees when HF's top token is within this many logits of Megatron's "
                            "top logit (under Megatron's logits): bf16 noise between the two kernel stacks "
                            "flips the first place among near-equal logits, which random tokens make common.")
    group.add_argument("--hf-max-shard-gb", type=float, default=5.0, help="Safetensors shard size.")
    return parser


def dense_spec(model, args) -> DenseSpec:
    """Read the shape from the built model and refuse anything this exporter does not map."""
    c = model.config
    problems = []
    if c.normalization != "RMSNorm":
        problems.append(f"normalization={c.normalization}")
    if c.layernorm_zero_centered_gamma:
        problems.append("apply_layernorm_1p")
    if not c.gated_linear_unit or c.activation_func is not F.silu:
        problems.append("MLP is not SwiGLU")
    if c.add_bias_linear or c.add_qkv_bias:
        problems.append("linear biases")
    if c.num_moe_experts or c.multi_latent_attention or c.mtp_num_layers:
        problems.append("MoE / MLA / MTP (use Megatron-Bridge)")
    if getattr(c, "attention_output_gate", False) or getattr(c, "qk_l2_norm", False):
        problems.append("gated attention / qk_l2_norm")
    if c.softmax_scale is not None or c.rotary_interleaved:
        problems.append("custom softmax_scale / interleaved RoPE")
    if args.position_embedding_type != "rope" or args.rotary_percent != 1.0:
        problems.append(f"position embedding {args.position_embedding_type} x {args.rotary_percent}")
    if getattr(args, "use_rope_scaling", False):
        problems.append("Llama-3.1 RoPE scaling")
    mhc_widths = None
    if c.enable_mhc_connections:
        if c.mhc_norm_eps_inside_sqrt:
            problems.append("mhc_norm_eps_inside_sqrt")
        mhc_widths = tuple(layer.num_residual_streams for layer in model.decoder.layers)
        block = model.decoder
        if (block.mhc_input_residual_streams, block.mhc_output_residual_streams) != (mhc_widths[0], mhc_widths[-1]):
            problems.append("mHC block entry / exit widths differ from the first / last layer's")
    if problems:
        raise SystemExit("export_hf.py maps dense Llama / Qwen3 (with or without mHC) only: " + ", ".join(problems))
    return DenseSpec(
        num_layers=c.num_layers,
        hidden_size=c.hidden_size,
        num_attention_heads=c.num_attention_heads,
        num_query_groups=c.num_query_groups or c.num_attention_heads,
        head_dim=c.kv_channels,
        ffn_hidden_size=c.ffn_hidden_size,
        vocab_size=model.embedding.word_embeddings.weight.shape[0],
        norm_eps=c.layernorm_epsilon,
        rope_theta=float(args.rotary_base),
        max_position_embeddings=args.max_position_embeddings,
        qk_layernorm=c.qk_layernorm,
        head_mode=c.lm_head_feature_norm,
        head_scale=c.lm_head_feature_norm_scale if c.lm_head_feature_norm == "hfn" else None,
        tie_word_embeddings=bool(model.share_embeddings_and_output_weights),
        mhc_widths=mhc_widths,
        mhc_sinkhorn_iterations=c.mhc_sinkhorn_iterations,
        mhc_maps_in_fp32=bool(c.mhc_keep_mappings_in_fp32),
        mhc_connection_variant=c.mhc_connection_variant,
        hc_magnitude=c.hc_magnitude,
        mhc_epsilon=c.mhc_epsilon,
        ihc_learned_exit=c.mhc_connection_variant == "ihc" and c.mhc_learned_output_contract,
    )


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
                   "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja", "chat_template.json")


def copy_tokenizer(src, out_dir, tokenizer) -> list:
    """Copy the tokenizer files training used, unchanged, into the export.

    tokenizer.save_pretrained would rewrite them in this environment's transformers format; transformers 5
    writes tokenizer_class TokenizersBackend, which transformers 4.x cannot load. The vLLM eval environment now has
    this environment's transformers (ladder/env/setup_vllm_env.sh), but the copy keeps exports loadable anywhere.
    A hub id instead of a directory falls back to save_pretrained.
    """
    if not os.path.isdir(src):
        tokenizer.save_pretrained(out_dir)
        return ["save_pretrained"]
    files = [f for f in TOKENIZER_FILES if os.path.isfile(os.path.join(src, f))]
    if "tokenizer.json" not in files and "tokenizer.model" not in files:
        raise SystemExit(f"{src} has neither tokenizer.json nor tokenizer.model")
    for f in files:
        shutil.copy2(os.path.join(src, f), os.path.join(out_dir, f))
    return files


@torch.no_grad()
def compare_logits(megatron_model, out_dir, vocab, args, remote_code=False) -> dict:
    """Megatron (with its own head) vs the exported HF model on the same random tokens."""
    from transformers import AutoModelForCausalLM

    gen = torch.Generator().manual_seed(1234)
    tokens = torch.randint(0, vocab, (args.hf_validate_seqs, args.hf_validate_len), generator=gen)
    tokens = tokens.cuda()
    position_ids = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
    meg = torch.cat([megatron_model(t[None], p[None], None).float() for t, p in zip(tokens, position_ids)])

    hf = AutoModelForCausalLM.from_pretrained(
        out_dir, torch_dtype=torch.bfloat16, trust_remote_code=remote_code
    ).cuda().eval()
    ref = torch.cat([hf(input_ids=t[None]).logits.float() for t in tokens])
    del hf
    ref = ref[..., : meg.shape[-1]]
    lp_m, lp_h = meg.log_softmax(-1), ref.log_softmax(-1)
    kl = (lp_m.exp() * (lp_m - lp_h)).sum(-1)
    # How far below Megatron's top logit Megatron puts the token HF ranks first: ~0 for a flip between
    # near-equal logits (bf16 noise), several logits for a mapping error.
    top_gap = meg.max(-1).values - meg.gather(-1, ref.argmax(-1, keepdim=True)).squeeze(-1)
    check = {
        "sequences": args.hf_validate_seqs,
        "length": args.hf_validate_len,
        "mean_kl": kl.mean().item(),
        "max_kl": kl.max().item(),
        "top1_agreement": (meg.argmax(-1) == ref.argmax(-1)).float().mean().item(),
        "top1_agreement_within_tol": (top_gap <= args.hf_top1_tol).float().mean().item(),
        "top1_gap_max": top_gap.max().item(),
        "max_abs_logit_diff": (meg - ref).abs().max().item(),
        "mean_abs_logit": meg.abs().mean().item(),
        "thresholds": {"max_mean_kl": args.hf_max_mean_kl, "min_top1_within_tol": args.hf_min_top1,
                       "top1_tol": args.hf_top1_tol},
    }
    check["passed"] = bool(check["mean_kl"] <= args.hf_max_mean_kl
                           and check["top1_agreement_within_tol"] >= args.hf_min_top1)
    return check


def main():
    args = parse_and_validate_args(
        extra_args_provider=add_export_args,
        args_defaults={"no_load_rng": True, "no_load_optim": True, "exit_on_missing_checkpoint": True},
    )
    cfg = inference_config_from_args(args)
    set_run_config(cfg)
    initialize_megatron()
    args = get_args()
    if torch.distributed.get_world_size() != 1:
        raise SystemExit("run export_hf.py on one GPU (TP = PP = 1); torch_dist reshards on load")

    builder = get_model_builder(args, cfg.tokenizer, provider="gpt")
    model = builder.build_distributed_models(
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(), wrap_with_ddp=False
    )
    checkpoint = get_run_config().checkpoint
    checkpoint.exit_on_missing_checkpoint = True
    iteration, _ = load_checkpoint(model, None, None, strict=True)
    wrapped = model[0]
    wrapped.eval()
    gpt = unwrap_model(model)[0]
    spec = dense_spec(gpt, args)
    print(f"> loaded {checkpoint.load} iteration {iteration}: {spec}", flush=True)

    state = {k: v.detach().to("cpu", copy=True) for k, v in gpt.state_dict().items() if torch.is_tensor(v)}
    # Hyper-connection parameters stay FP32, as Megatron keeps them (keep_in_fp32).
    tensors = {
        k: v.to(torch.float32 if is_hyper_connection(k) else torch.bfloat16)
        for k, v in megatron_to_hf(state, spec).items()
    }

    from transformers import AutoTokenizer

    out = args.hf_export_dir
    os.makedirs(out, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)
    if len(tokenizer) > spec.vocab_size:
        raise SystemExit(f"tokenizer has {len(tokenizer)} tokens, the embedding {spec.vocab_size}")
    save_safetensors(tensors, out, int(args.hf_max_shard_gb * 2**30))
    config = hf_config(spec, bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id}, f, indent=2)
    tokenizer_files = copy_tokenizer(args.tokenizer_model, out, tokenizer)
    remote_code = write_remote_code(out) if spec.mhc_widths is not None else []

    meta = {
        "source_checkpoint": checkpoint.load,
        "iteration": iteration,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "architecture": config["architectures"][0],
        "spec": spec_dict(spec),
        "lm_head": {
            "lm_head_feature_norm": args.lm_head_feature_norm,
            "lm_head_feature_norm_scale": args.lm_head_feature_norm_scale,
            "token_margin": args.token_margin,
            "token_margin_reverse": args.token_margin_reverse,
            "soft_feature_norm_weight": args.soft_feature_norm_weight,
            "fold": {
                None: "tied to model.embed_tokens (tie_word_embeddings)" if spec.tie_word_embeddings
                else "plain head, copied",
                "nfn": "lm_head = W / ||W|| (exact)",
                "sfn": "lm_head = W / ||W|| (exact)",
                "hfn": f"lm_head = (s / sqrt(D)) W / ||W|| = {spec.head_scale or 0:g} / "
                       f"{math.sqrt(spec.hidden_size):g} W / ||W|| (final norm weight frozen at 1)",
            }[args.lm_head_feature_norm],
            "note": "token_margin / soft_feature_norm_weight are the export call's settings; the "
                    "training run's are in its cmd_*.sh. The margin is training-only.",
        },
        "tokenizer_files": tokenizer_files,
        # mHC / DA-mHC: LadderMHCForCausalLM, loaded with trust_remote_code=True (vLLM: model_impl="transformers").
        "remote_code": remote_code,
        "tokenizer_source": args.tokenizer_model,
        # ladder/sft/eval/eval_vllm.py compares these with the vLLM environment's (setup_vllm_env.sh pins them to
        # this environment's), so SFT data, export and eval tokenize with the same library versions.
        "hf_versions": {pkg: importlib.metadata.version(pkg) for pkg in ("transformers", "tokenizers")},
        "tokenizer_note": "ladder data is tokenized EOS-only (no BOS); the HF tokenizer may add BOS "
                          "by default. Evaluate every run with the same convention.",
    }
    if args.hf_validate_seqs > 0:
        check = compare_logits(wrapped, out, spec.vocab_size, args, remote_code=bool(remote_code))
        meta["validation"] = check
        print(f"> Megatron vs HF logits: {json.dumps(check)}", flush=True)
    with open(os.path.join(out, "export_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if args.hf_validate_seqs > 0:
        check = meta["validation"]
        if not check["passed"]:
            raise SystemExit(f"logits check failed (see {out}/export_meta.json): {check}")
    print(f"> exported to {out}", flush=True)


if __name__ == "__main__":
    main()
