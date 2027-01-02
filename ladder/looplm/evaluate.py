"""Evaluate every complete LoopLM prefix in one validation pass, without a KV cache."""

import torch


def prefix_losses(model, gpt, batch):
    """Return per-token losses. The final prefix uses GPT's regular output path."""
    decoder = gpt.decoder
    labels = batch["labels"]
    end = gpt.config.looplm_eval_loops
    if model.training or end < 1 or gpt.share_embeddings_and_output_weights:
        raise ValueError("Expected an eval-mode LoopLM with an untied plain Qwen R head")
    if gpt.config.lm_head_feature_norm or batch.get("cu_seqlens") is not None:
        raise ValueError("Use the plain head and the standard packed GPT dataset")

    # Every prefix is independent of the eventual horizon for scalar history.
    # Read the output before the next injection. Retain losses only, never logits.
    losses = []
    passes = 0

    def read_prefix(module, args, output):
        nonlocal passes
        passes += 1
        if passes < end:
            state, _ = output
            logits, _ = gpt.output_layer(decoder.final_layernorm(state))
            losses.append(gpt.compute_language_model_loss(labels, gpt._scale_logits(logits)))

    with decoder.layers[-1].register_forward_hook(read_prefix):
        final = model(
            batch["tokens"],
            batch["position_ids"],
            batch["attention_mask"],
            labels=labels,
            loss_mask=batch["loss_mask"],
        )
    if passes != end:
        raise RuntimeError("Did not observe the requested number of shared decoder passes")
    return losses + [final]


def forward_step(data_iterator, model):
    """Use Megatron's normal [sum, count] validation reduction across data-parallel ranks."""
    from pretrain_gpt import BATCH_KEYS, get_batch, loss_func

    from megatron.core.utils import unwrap_model

    gpt = unwrap_model(model)
    values = get_batch(data_iterator, gpt.vp_stage, pg_collection=gpt.pg_collection)
    if len(values) != len(BATCH_KEYS):
        raise ValueError("Expected the standard GPT validation batch")
    batch = dict(zip(BATCH_KEYS, values))
    losses = prefix_losses(model, gpt, batch)
    mask = batch["loss_mask"].float()

    def reduce_prefixes(output):
        loss, count, report = loss_func(mask, output, model=model)
        for r, values in enumerate(losses, start=1):
            report[f"looplm_r{r}"] = torch.stack(((values.float() * mask).sum(), count.float()))
        return loss, count, report

    return losses[-1], reduce_prefixes


if __name__ == "__main__":
    from pretrain_gpt import main

    main(step=forward_step)
