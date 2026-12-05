"""Benchmark scores of a Hugging Face causal LM on lm-eval tasks, 0-shot: bits per byte of the gold answers, and
the gold answer's share of the choices.

    python data_mixing/bench_bpb.py --model HF_DIR --items ITEMS.jsonl --out bench.json [--batch-tokens 32768]

ITEMS.jsonl (data_mixing/bench_items.py) has one line per benchmark document: its task, the context and continuation
of the request lm-eval scores for the right answer, and the requests of all its choices ("choices", "gold"). Every
choice's pair is scored as lm-eval's Hugging Face backend scores it under the ladder token convention ("eos" in
ladder/eval/lm_eval_util.py):
  - no BOS; an empty context is the EOS token (lm-eval's prefix token), as before every document in training
  - trailing spaces of the context move to the continuation; context + continuation is encoded whole and split at
    the length of the context encoded alone
  - a pair longer than --max-length + 1 tokens keeps its last tokens
An item with a choice whose continuation encodes to no token, or to more than --max-length, is left out and listed
under "skipped"; that depends only on the tokenizer, so every model of one family leaves out the same items.

Per task (lower is better, except acc):
  bpb         (gold continuation NLL in nats) / ln 2 / (UTF-8 bytes of the scored gold continuation), both summed over
              the task's items
  choice_nll  mean over the items of -log(the gold choice's share of the choices), a choice weighing exp(its
              continuation's log-likelihood per UTF-8 byte); log(number of choices) = chance. Per byte, because the
              choices differ in length: with whole log-likelihoods the shortest choice takes nearly all the share
              (hellaswag ~37 nats against a chance of 1.4 for a regmix2 run) and long answers decide the mean
  acc         the gold choice has the highest log-likelihood (lm-eval's acc); acc_byte: the highest log-likelihood per
              UTF-8 byte of the scored continuation (lm-eval's acc_norm divides by the choice's characters instead)
  label       the task's choices are the same labels in every document (boolq " yes" / " no", commonsense_qa " A" ..
              " E"): a label is one token, so its bpb is mostly the model's prior for that label, not knowledge of the
              answer, and it varies between mixtures many times more than the other tasks' bpb
Summary: "bench" = the mean bpb over the tasks that are not label tasks (every task counts the same, as every topic
group does in the "group" validation objective, objective.py); "bench_all" = the mean over every task; "choice" and
"acc" = the means of choice_nll and acc over every task with choices (label tasks included: the share of the choices
does not depend on the label prior). Items without "choices" have only bpb.

Needs torch and transformers (the Megatron environment). Runs on a GPU when one is visible, else on the CPU.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

Encode = Callable[[str], List[int]]
VERSION = 2   # of bench.json: 1 = "bench" is the mean bpb over every task, no choice metrics
CHOICE_METRICS = ("choice_nll", "acc", "acc_byte", "chance")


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


def first_max(xs: Sequence[float]) -> int:
    """Index of the largest value, the first one on a tie (numpy's argmax, as lm-eval uses it)."""
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


def choice_metrics(logp: Sequence[float], nbytes: Sequence[int], gold: int) -> Dict[str, float]:
    """One item's choice_nll, acc, acc_byte and chance (log of the number of choices) from its choices'
    log-likelihoods and the UTF-8 bytes of their scored continuations."""
    per_byte = [x / b for x, b in zip(logp, nbytes)]
    m = max(per_byte)
    lse = m + math.log(sum(math.exp(x - m) for x in per_byte))
    return {"choice_nll": lse - per_byte[gold], "acc": float(first_max(logp) == gold),
            "acc_byte": float(first_max(per_byte) == gold), "chance": math.log(len(logp))}


def mean(xs: Sequence[float]) -> Any:
    return sum(xs) / len(xs) if xs else None


def aggregate(items: Sequence[Dict[str, Any]], recs: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """The per-task scores and the summary (module docstring) from one record per item: the gold continuation's
    "nll", "bytes" and "tokens", and choice_metrics() when the item has two or more choices."""
    tasks: Dict[str, Dict[str, Any]] = {}
    labels: Dict[str, set] = {}
    for it, r in zip(items, recs):
        d = tasks.setdefault(it["task"], {"docs": 0, "nll": 0.0, "bytes": 0, "tokens": 0, "with_choices": 0,
                                          **dict.fromkeys(CHOICE_METRICS, 0.0)})
        d["docs"] += 1
        for k in ("nll", "bytes", "tokens"):
            d[k] += r[k]
        if "choice_nll" in r:
            d["with_choices"] += 1
            for k in CHOICE_METRICS:
                d[k] += r[k]
        if "choices" in it:
            labels.setdefault(it["task"], set()).add(tuple(c for _, c in it["choices"]))
    for t, d in tasks.items():
        d["bpb"] = d["nll"] / math.log(2) / d["bytes"]
        n = d.pop("with_choices")
        for k in CHOICE_METRICS:   # only for a task whose every item has choices
            if n == d["docs"]:
                d[k] /= n
            else:
                del d[k]
        d["label"] = "choice_nll" in d and d["docs"] >= 2 and len(labels[t]) == 1   # the same continuations
    tasks = dict(sorted(tasks.items()))
    choice = [t for t, d in tasks.items() if "choice_nll" in d]
    return {"tasks": tasks, "bench": mean([d["bpb"] for d in tasks.values() if not d["label"]]),
            "bench_all": mean([d["bpb"] for d in tasks.values()]),
            "choice": mean([tasks[t]["choice_nll"] for t in choice]), "acc": mean([tasks[t]["acc"] for t in choice]),
            "label_tasks": [t for t, d in tasks.items() if d["label"]]}


def read_items(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for it in items:
        if not {"task", "context", "continuation"} <= set(it):
            raise SystemExit(f"{path}: an item without task / context / continuation: {it}")
        if "choices" in it and (not 0 <= it.get("gold", -1) < len(it["choices"])
                                or list(it["choices"][it["gold"]]) != [it["context"], it["continuation"]]):
            raise SystemExit(f"{path}: an item whose choices[gold] is not its context and continuation: {it}")
    return items


@functools.lru_cache(maxsize=None)
def items_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def is_current(out: str, items: str) -> bool:
    """out is a bench.json of this version, scored on this items file."""
    try:
        with open(out, encoding="utf-8") as f:
            b = json.load(f)
    except (OSError, ValueError):
        return False
    return b.get("version") == VERSION and b.get("items_sha256") == items_sha256(items)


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
    """Score every choice of every item with the model in model_dir; the result of aggregate() plus the gold
    continuation's NLL per item that was kept ("nll")."""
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

    kept, pairs, spans, skipped = [], [], [], []   # spans: per kept item (first pair, gold, bytes and tokens per choice)
    for k, it in enumerate(items):
        choices, gold = (it["choices"], it["gold"]) if "choices" in it else ([[it["context"], it["continuation"]]], 0)
        enc = []
        try:
            for c, x in choices:
                ctx, cont, text = encode_pair(encode, c, x, prefix_id)
                enc.append((window(ctx, cont, max_length), len(text.encode("utf-8")), len(cont)))
        except ValueError as e:   # depends only on the tokenizer: every model of a family skips the same items
            skipped.append({"item": k, "task": it["task"], "choice": len(enc), "reason": str(e)})
            continue
        kept.append(it)
        spans.append((len(pairs), gold, [b for _, b, _ in enc], [t for _, _, t in enc]))
        pairs += [w for w, _, _ in enc]
    nll = score(model, pairs, batch_tokens, prefix_id)
    recs = []
    for start, gold, nbytes, ntokens in spans:
        x = nll[start: start + len(nbytes)]
        r = {"nll": x[gold], "bytes": nbytes[gold], "tokens": ntokens[gold]}
        if len(x) > 1:
            r.update(choice_metrics([-v for v in x], nbytes, gold))
        recs.append(r)
    return {**aggregate(kept, recs), "nll": [r["nll"] for r in recs], "pairs": len(pairs), "skipped": skipped,
            "prefix_token_id": prefix_id, "max_length": max_length}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model directory (ladder/export/export_hf.sh)")
    p.add_argument("--items", required=True, help="data_mixing/bench_items.py output")
    p.add_argument("--out", required=True, help="JSON result")
    p.add_argument("--batch-tokens", type=int, default=32768, help="padded tokens per forward pass")
    p.add_argument("--max-length", type=int, default=0, help="default: the model's max_position_embeddings")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--prefix-token-id", type=int, default=-1, help="default: config.json's eos_token_id")
    p.add_argument("--skip-current", action="store_true",
                   help="do nothing if --out is already a bench.json of this version scored on these items")
    args = p.parse_args(argv)

    if args.skip_current and is_current(args.out, args.items):
        print(f"[bench] {args.out} is current; not scored again", flush=True)
        return
    t0 = time.time()
    items = read_items(args.items)
    sha = items_sha256(args.items)
    res = run(args.model, items, args.batch_tokens, args.max_length, args.dtype, args.prefix_token_id)
    res.pop("nll")
    out = {"version": VERSION, "model": os.path.abspath(args.model), "items": os.path.abspath(args.items),
           "items_sha256": sha, "dtype": args.dtype, **res, "seconds": round(time.time() - t0, 1)}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.out)
    f4 = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    print(f"[bench] {len(items) - len(out['skipped'])} items ({len(out['skipped'])} skipped, {out['pairs']} choices "
          f"scored), {len(out['tasks'])} tasks: bench {f4(out['bench'])} (all tasks {f4(out['bench_all'])}), choice "
          f"{f4(out['choice'])}, acc {f4(out['acc'])} ({out['seconds']:.0f}s) -> {args.out}", flush=True)
    for t, d in out["tasks"].items():
        extra = (f"  choice_nll {d['choice_nll']:.4f} (chance {d['chance']:.4f})  acc {d['acc']:.3f}  acc_byte "
                 f"{d['acc_byte']:.3f}" if "choice_nll" in d else "")
        print(f"  {t:20} {d['docs']:6d} docs  bpb {d['bpb']:.4f}{' (label)' if d['label'] else ''}{extra}", flush=True)


if __name__ == "__main__":
    main()
