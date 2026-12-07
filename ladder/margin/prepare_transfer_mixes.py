"""Build three SFT parquets from the original R2 packed-data preparation, with matched budgets."""

import argparse
import json
import random
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from ladder.margin.prepare_transfer_sources import file_hash, normalize, read_jsonl
from ladder.sft import prepare_sft_data as sft


def base_epoch(path, stats):
    rows = [None] * stats["examples"]
    order = sft.epoch_order(len(rows), stats["seed"], 0)
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row["epoch"] != 0:
                break
            idx = row["sample_id"]
            if count >= len(order) or order[count] != idx:
                raise ValueError(
                    "Baseline parquet does not have the expected R2 sample IDs and order"
                )
            rows[idx] = (row["prompt"], row["response"])
            count += 1
        if count == len(rows):
            return rows
    raise ValueError("Incomplete first epoch of baseline parquet")


def lengths(rows, tokenize, seq_len):
    full, reasons, prompt = sft.encode(
        [r[0] for r in rows], [r[1] for r in rows], tokenize, seq_len
    )
    return [(n, p) if reason == "" else None for n, p, reason in zip(full, prompt, reasons)]


def additions(docs, tokenize, seq_len, repeat):
    rows = [(sft.render_template(sft.PROMPT_TEMPLATE, d), d["generated_solution"]) for d in docs]
    pairs = defaultdict(list)
    for doc, row, size in zip(docs, rows, lengths(rows, tokenize, seq_len)):
        if size is not None:
            pairs[doc["id"]].append((row, size))
    # Keep full pairs so length filtering cannot turn a two-solution question into a single target.
    return [item for group in pairs.values() if len(group) == 2 for item in group] * repeat


def nearest(keys, value):
    i = bisect_left(keys, value)
    choices = keys[max(0, i - 1) : i + 1]
    return min(choices, key=lambda k: abs(k - value))


def replacement_slots(base_sizes, omi_count, pools, seed):
    """Disjoint slots shared across arms, proportional OMI/Countdown counts and balanced response tokens."""
    by_source = [defaultdict(list), defaultdict(list)]
    for idx, (total, prompt) in enumerate(base_sizes):
        by_source[int(idx >= omi_count)][total - prompt].append(idx)
    rng = random.Random(seed)
    keys = [sorted(buckets) for buckets in by_source]
    for buckets in by_source:
        for values in buckets.values():
            rng.shuffle(values)
    replacements = {}
    for task, items in pools.items():
        if not items or len(items) > sum(len(v) for b in by_source for v in b.values()):
            raise ValueError(f"Missing examples or insufficient baseline slots for {task}")
        items = list(items)
        rng.shuffle(items)
        n_cd = round(len(items) * (len(base_sizes) - omi_count) / len(base_sizes))
        # Give Countdown the demonstrations closest to the length range of its answers.
        if n_cd:
            items.sort(
                key=lambda item: abs(
                    nearest(keys[1], item[1][0] - item[1][1]) - (item[1][0] - item[1][1])
                )
            )
        delta = 0
        slots = {}
        for j, (row, size) in enumerate(items):
            source = int(j < n_cd)
            if not keys[source]:
                raise ValueError(f"Exhausted baseline source {source} while placing {task}")
            target = size[0] - size[1]
            selected = nearest(keys[source], target + delta)
            ids = by_source[source][selected]
            idx = ids.pop()
            if not ids:
                keys[source].pop(bisect_left(keys[source], selected))
            slots[idx] = (row, size)
            delta += target - selected
        replacements[task] = slots
    return replacements


def write_mix(dest, base, original, rows, sizes, slots, baseline_budget):
    prompts, responses = map(list, zip(*rows))
    full, prefix = map(list, zip(*sizes))
    for idx, ((prompt, response), (n, p)) in slots.items():
        prompts[idx], responses[idx], full[idx], prefix[idx] = prompt, response, n, p
    opts = dict(
        epochs=original["epochs"],
        seed=original["seed"],
        seq_len=original["seq_len"],
        dp_sizes=[4, 8, 16, 32],
    )
    orders, stats = sft.plan(full, [""] * len(full), prefix, **opts)
    budget = run_budget(stats, orders[-1], full, prefix)
    if abs(budget - baseline_budget) > 0.001 * baseline_budget:
        raise ValueError(f"{dest.name}: supervised-token budget differs by more than 0.1%")
    dest.mkdir()
    # The baseline rows are indexed by contiguous sample_id and write_parquet's default ID is the index.
    sft.write_parquet(str(dest / "train.parquet"), [{}] * len(full), prompts, responses, orders)
    stats.update({k: original[k] for k in ("tokenizer", "eos_token_id", "prompt_template")})
    stats.update(supervised_tokens_in_run=budget, baseline_supervised_tokens_in_run=baseline_budget)
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    for name in ("valid.parquet", "valid_stats.json"):
        (dest / name).symlink_to((base / name).resolve(strict=True))
    return budget


def run_budget(stats, last_order, full, prefix):
    unused = stats["rows_out"] % 312
    tail = last_order[-unused:] if unused else []
    return stats["epochs"] * stats["supervised_tokens_per_epoch"] - sum(
        full[i] - prefix[i] for i in tail
    )


def build(base, bundle, held, output, tokenize):
    inputs = json.loads((bundle / "manifest.json").read_text())
    for root, hashes in ((bundle, inputs["files"]), (held, inputs["held_out"])):
        for name, expected in hashes.items():
            if file_hash(root / name) != expected:
                raise ValueError(f"Frozen data changed: {root / name}")
    original = json.loads((base / "stats.json").read_text())
    manifest = json.loads((base / "mix_manifest.json").read_text())["train"]
    provenance = dict(
        baseline=str(base.resolve()),
        baseline_stats=file_hash(base / "stats.json"),
        bundle=file_hash(bundle / "manifest.json"),
        harp_repeats=4,
    )
    if output.exists():
        done = json.loads((output / "manifest.json").read_text())
        if done["inputs"] != provenance:
            raise ValueError(f"Different inputs already materialized at {output}")
        return
    if original["epochs"] != 3 or original["examples"] != manifest["omi2"] + manifest["countdown"]:
        raise ValueError("Unexpected original R2 mixture")
    rows = base_epoch(base / "train.parquet", original)
    sizes = lengths(rows, tokenize, original["seq_len"])
    if None in sizes or sum(n - p for n, p in sizes) != original["supervised_tokens_per_epoch"]:
        raise ValueError("Tokenizer/sequence length does not reproduce the original supervision")
    full, prefix = zip(*sizes)
    budget = run_budget(original, sft.epoch_order(len(rows), original["seed"], 2), full, prefix)
    harp = read_jsonl(bundle / "harp.jsonl")
    held_harp = [
        d for split in ("pilot", "test") for d in read_jsonl(held / split / "harp_multi.jsonl")
    ]
    harp_prompts = {
        normalize(sft.render_template(sft.PROMPT_TEMPLATE, d)): d["id"] for d in harp + held_harp
    }
    seen_in_base = {
        pid for prompt, _ in rows if (pid := harp_prompts.get(normalize(prompt))) is not None
    }
    pools = {
        "grid": additions(read_jsonl(bundle / "grid.jsonl"), tokenize, original["seq_len"], 1),
        "harp": additions(
            [d for d in harp if d["id"] not in seen_in_base],
            tokenize,
            original["seq_len"],
            provenance["harp_repeats"],
        ),
    }
    slots = replacement_slots(sizes, manifest["omi2"], pools, original["seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "mixes"
        root.mkdir()
        info = dict(
            inputs=provenance,
            train_steps=original["rows_out"] // 312,
            base_tokens=budget,
            held_harp_ids_seen_in_baseline=sorted(seen_in_base & {d["id"] for d in held_harp}),
            excluded_harp_train_ids=sorted(seen_in_base & {d["id"] for d in harp}),
            mixes={},
        )
        for arm, tasks in (("grid", ["grid"]), ("harp", ["harp"]), ("both", ["grid", "harp"])):
            chosen = {i: v for t in tasks for i, v in slots[t].items()}
            used = write_mix(root / arm, base, original, rows, sizes, chosen, budget)
            info["mixes"][arm] = dict(
                added_rows={t: len(slots[t]) for t in tasks},
                removed_omi2=sum(i < manifest["omi2"] for i in chosen),
                removed_countdown=sum(i >= manifest["omi2"] for i in chosen),
                added_supervised_tokens_per_epoch={
                    t: sum(n - p for _, (n, p) in slots[t].values()) for t in tasks
                },
                supervised_tokens_in_run=used,
            )
        (root / "manifest.json").write_text(json.dumps(info, indent=2))
        root.rename(output)
    print(json.dumps(info, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "bundle", "held-out", "output", "tokenizer"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def tokenize(texts):
        return tokenizer(
            texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )["input_ids"]

    build(args.base, args.bundle, args.held_out, args.output, tokenize)


if __name__ == "__main__":
    main()
