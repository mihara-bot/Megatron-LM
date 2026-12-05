"""Benchmark bits per byte of a Hugging Face causal LM: the gold answers of lm-eval tasks, 0-shot.

    python data_mixing/bench_bpb.py --model HF_DIR --items ITEMS.jsonl --out bench.json [--batch-tokens 32768]

ITEMS.jsonl (data_mixing/bench_items.py) has one line per benchmark document: its task, and the context and
continuation of the request lm-eval scores for the right answer. Each pair is scored as lm-eval's Hugging Face
backend scores it under the ladder token convention ("eos" in ladder/eval/lm_eval_util.py):
  - no BOS; an empty context is the EOS token (lm-eval's prefix token), as before every document in training
  - trailing spaces of the context move to the continuation; context + continuation is encoded whole and split at
    the length of the context encoded alone
  - a pair longer than --max-length + 1 tokens keeps its last tokens
An item whose continuation encodes to no token, or to more than --max-length, is left out and listed under "skipped";
that depends only on the tokenizer, so every model of one family leaves out the same items.
Per task: bpb = (continuation NLL in nats) / ln 2 / (UTF-8 bytes of the scored continuation), both summed over the
task's items. "bench" = the mean of the tasks' bpb: every task counts the same, as every topic group does in the
"group" validation objective (objective.py). Lower is better.

Needs torch and transformers (the Megatron environment). Runs on a GPU when one is visible, else on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

Encode = Callable[[str], List[int]]


def encode_pair(encode: Encode, context: str, continuation: str, prefix_id: int) -> Tuple[List[int], List[int], str]:
    """(context ids, continuation ids, the text the continuation ids cover), as lm-eval's loglikelihood encodes them."""
    if context == "":
        cont = encode(continuation)
        if cont and cont[0] == prefix_id:   # lm-eval: a continuation that already starts with the prefix token
            return cont[:1], cont[1:], continuation
        return [prefix_id], cont, continuation
    n = len(context) - len(context.rstrip())
    if n:
        context, continuation = context[:-n], context[-n:] + continuation
    whole, ctx = encode(context + continuation), encode(context)
    return ctx, whole[len(ctx):], continuation


def window(ctx: Sequence[int], cont: Sequence[int], max_length: int) -> Tuple[List[int], List[int]]:
    """(model input, targets): the input is the pair without its last token, cut to its last max_length tokens; the
    last len(cont) input positions predict the continuation."""
    if not cont:
        raise ValueError("empty continuation")
    if len(cont) > max_length:
        raise ValueError(f"continuation of {len(cont)} tokens is longer than --max-length {max_length}")
    seq = (list(ctx) + list(cont))[-(max_length + 1):]
    return seq[:-1], list(cont)


def batches(lengths: Sequence[int], batch_tokens: int) -> List[List[int]]:
    """Item indices in batches, longest first; a batch pads to its first (longest) item: count * that <= batch_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out: List[List[int]] = []
    for i in order:
        if out and (len(out[-1]) + 1) * lengths[out[-1][0]] <= batch_tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def aggregate(items: Sequence[Dict[str, Any]], nll: Sequence[float], nbytes: Sequence[int],
              ntokens: Sequence[int]) -> Dict[str, Any]:
    """{"tasks": {task: docs, nll, bytes, tokens, bpb}, "bench": mean bpb over the tasks}."""
    tasks: Dict[str, Dict[str, Any]] = {}
    for it, l, b, t in zip(items, nll, nbytes, ntokens):
        d = tasks.setdefault(it["task"], {"docs": 0, "nll": 0.0, "bytes": 0, "tokens": 0})
        d["docs"] += 1
        d["nll"] += l
        d["bytes"] += b
        d["tokens"] += t
    for d in tasks.values():
        d["bpb"] = d["nll"] / math.log(2) / d["bytes"]
    tasks = dict(sorted(tasks.items()))
    return {"tasks": tasks, "bench": sum(d["bpb"] for d in tasks.values()) / len(tasks)}


def read_items(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for it in items:
        if not {"task", "context", "continuation"} <= set(it):
            raise SystemExit(f"{path}: an item without task / context / continuation: {it}")
    return items


def prefix_token(model_dir: str) -> int:
    """config.json's EOS id, the token before every document in ladder training data (export_hf.py writes it)."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        eos = json.load(f).get("eos_token_id")
    if isinstance(eos, list) and len(eos) == 1:
        eos = eos[0]
    if not isinstance(eos, int):
        raise SystemExit(f"{model_dir}/config.json: eos_token_id is {eos!r}; pass --prefix-token-id")
    return eos


def score(model, pairs: Sequence[Tuple[List[int], List[int]]], batch_tokens: int, pad_id: int) -> List[float]:
    """Continuation NLL (nats) of every (input, targets) pair; right padding, so no attention mask is needed."""
    import torch

    device = next(model.parameters()).device
    nll = [0.0] * len(pairs)
    with torch.inference_mode():
        for idx in batches([len(pairs[i][0]) for i in range(len(pairs))], batch_tokens):
            width = len(pairs[idx[0]][0])
            ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            for row, i in enumerate(idx):
                ids[row, : len(pairs[i][0])] = torch.tensor(pairs[i][0])
            logits = model(input_ids=ids.to(device)).logits
            for row, i in enumerate(idx):
                inp, tgt = pairs[i]
                n = len(tgt)
                lp = logits[row, len(inp) - n: len(inp)].float().log_softmax(-1)
                nll[i] = -lp.gather(-1, torch.tensor(tgt, device=device)[:, None]).sum().item()
    return nll


def run(model_dir: str, items: List[Dict[str, Any]], batch_tokens: int = 32768, max_length: int = 0,
        dtype: str = "float32", prefix_id: int = -1, model=None) -> Dict[str, Any]:
    """Score every item with the model in model_dir; the result of aggregate() plus per-item NLL ("nll")."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    prefix_id = prefix_token(model_dir) if prefix_id < 0 else prefix_id
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype))
        model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    max_length = max_length or model.config.max_position_embeddings

    def encode(s: str) -> List[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    kept, pairs, nbytes, ntokens, skipped = [], [], [], [], []
    for k, it in enumerate(items):
        ctx, cont, text = encode_pair(encode, it["context"], it["continuation"], prefix_id)
        try:
            pairs.append(window(ctx, cont, max_length))
        except ValueError as e:   # depends only on the tokenizer: every model of a family skips the same items
            skipped.append({"item": k, "task": it["task"], "reason": str(e)})
            continue
        kept.append(it)
        nbytes.append(len(text.encode("utf-8")))
        ntokens.append(len(cont))
    nll = score(model, pairs, batch_tokens, prefix_id)
    return {**aggregate(kept, nll, nbytes, ntokens), "nll": nll, "skipped": skipped, "prefix_token_id": prefix_id,
            "max_length": max_length}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model directory (ladder/export/export_hf.sh)")
    p.add_argument("--items", required=True, help="data_mixing/bench_items.py output")
    p.add_argument("--out", required=True, help="JSON result")
    p.add_argument("--batch-tokens", type=int, default=32768, help="padded tokens per forward pass")
    p.add_argument("--max-length", type=int, default=0, help="default: the model's max_position_embeddings")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--prefix-token-id", type=int, default=-1, help="default: config.json's eos_token_id")
    args = p.parse_args(argv)

    t0 = time.time()
    items = read_items(args.items)
    with open(args.items, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    res = run(args.model, items, args.batch_tokens, args.max_length, args.dtype, args.prefix_token_id)
    res.pop("nll")
    out = {"model": os.path.abspath(args.model), "items": os.path.abspath(args.items), "items_sha256": sha,
           "dtype": args.dtype, **res, "seconds": round(time.time() - t0, 1)}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.out)
    print(f"[bench] {len(items) - len(out['skipped'])} items ({len(out['skipped'])} skipped), {len(out['tasks'])} tasks, "
          f"bench bpb {out['bench']:.4f} ({out['seconds']:.0f}s) -> {args.out}", flush=True)
    for t, d in out["tasks"].items():
        print(f"  {t:20} {d['docs']:6d} docs  bpb {d['bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
