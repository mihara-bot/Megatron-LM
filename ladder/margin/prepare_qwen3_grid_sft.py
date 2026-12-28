"""Retokenize the frozen Llama grid arm and materialize its held-out test inputs for Qwen3."""

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder.margin.prepare_transfer_mixes import base_epoch
from ladder.margin.prepare_transfer_sources import file_hash, read_jsonl, write_jsonl
from ladder.polaris_archive import map_path
from ladder.sft import prepare_sft_data as sft


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_split(source, dest, split, tokenizer, grid_pairs, order_seed=None):
    stat_file = "stats.json" if split == "train" else "valid_stats.json"
    original = json.loads((source / stat_file).read_text())
    rows = base_epoch(source / (split + ".parquet"), original)
    prompts, responses = zip(*rows)

    def tokenize(texts):
        return tokenizer(texts, add_special_tokens=False, return_attention_mask=False,
                         return_token_type_ids=False, verbose=False)["input_ids"]

    lengths, reasons, prefixes = sft.encode(prompts, responses, tokenize, original["seq_len"])
    seed = original["seed"] if order_seed is None else order_seed
    orders, stats = sft.plan(lengths, reasons, prefixes, epochs=original["epochs"],
                             seq_len=original["seq_len"], seed=seed, dp_sizes=[4])
    if split == "train":
        found = Counter(row for row, reason in zip(rows, reasons) if row in grid_pairs and not reason)
        if found != grid_pairs:
            raise ValueError("Frozen grid demonstrations differ after Qwen tokenization")
    indices = orders[0][:200]
    sft.megatron_check(tokenizer.name_or_path, [rows[i] for i in indices],
                       [prefixes[i] for i in indices], tokenizer.eos_token_id)
    output = dest / (split + ".parquet")
    if stats["examples"] == len(rows) and seed == original["seed"]:
        # Parquets contain raw text. Keep every epoch, ID and position byte-for-byte identical.
        try:
            os.link((source / output.name).resolve(), output)
        except OSError:
            shutil.copyfile(source / output.name, output)
    else:
        sft.write_parquet(str(output), [{}] * len(rows), prompts, responses, orders)
    stats.update(tokenizer=tokenizer.name_or_path, eos_token_id=tokenizer.eos_token_id,
                 prompt_template=original["prompt_template"], source=str(source / output.name))
    (dest / stat_file).write_text(json.dumps(stats, indent=2) + "\n")


def main():
    from transformers import AutoTokenizer

    source = Path(os.environ["SOURCE_MIX"])
    bundle = Path(os.environ["SOURCE_BUNDLE"])
    held = Path(os.environ["HELD_OUT"])
    output = Path(os.environ["SFT_DATA_DIR"])
    tok = AutoTokenizer.from_pretrained(os.environ["TOKENIZER"], local_files_only=True)
    if (len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (151669, None, 151645, 151643):
        raise ValueError("Unexpected Qwen3 tokenizer")
    manifest = json.loads((source / "manifest.json").read_text())
    frozen = json.loads((bundle / "manifest.json").read_text())
    if manifest["inputs"]["bundle"] != file_hash(bundle / "manifest.json"):
        raise ValueError("Frozen SFT mix and grid bundle differ")
    for name in ("grid.jsonl", "fresh/grid_shortest_multi.jsonl"):
        if file_hash(bundle / name) != frozen["files"][name]:
            raise ValueError(f"Changed {name}")
    for name in ("test/harp_multi.jsonl", "test/grid_shortest_multi.jsonl"):
        if file_hash(held / name) != frozen["held_out"][name]:
            raise ValueError(f"Changed {name}")
    grid = read_jsonl(bundle / "grid.jsonl")
    pairs = Counter((sft.render_template(sft.PROMPT_TEMPLATE, d), d["generated_solution"]) for d in grid)
    if len(pairs) != 8192 or set(pairs.values()) != {1} or len({d["id"] for d in grid}) != 4096:
        raise ValueError("Expected 4,096 training boards with two distinct targets each")
    docs = read_jsonl(held / "test/harp_multi.jsonl")
    removed = set(manifest["held_harp_ids_seen_in_baseline"])
    clean = [d for d in docs if d["id"] not in removed]
    if len({d["id"] for d in clean}) != 154 or len(docs) != 160 or len(clean) != 154:
        raise ValueError("Expected the same 154-question HARP split as the Llama study")
    source = source / "grid"
    provenance = dict(source=str(source), tokenizer=tok.name_or_path,
                      tokenizer_sha256=checksum(Path(tok.name_or_path) / "tokenizer.json"),
                      source_sha256={f: checksum(source / f) for f in
                                     ("train.parquet", "valid.parquet", "stats.json", "valid_stats.json")},
                      bundle_sha256=file_hash(bundle / "manifest.json"), excluded_harp_ids=sorted(removed))
    train_seed = os.environ.get("SFT_SHUFFLE_SEED")
    if train_seed is not None:
        train_seed = int(train_seed)
        provenance["train_shuffle_seed"] = train_seed
    if output.exists():
        recorded = json.loads((output / "manifest.json").read_text())
        # Preserve every input digest when comparing pre-publication tokenizer paths.
        if recorded != provenance:
            recorded["tokenizer"] = map_path(recorded["tokenizer"])
        if recorded != provenance:
            raise ValueError(f"Different inputs already materialized in {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "data"
        dest.mkdir()
        for split in ("train", "valid"):
            prepare_split(source, dest, split, tok, pairs, train_seed if split == "train" else None)
        (dest / "test").mkdir()
        write_jsonl(dest / "test/harp_multi.jsonl", clean)
        shutil.copyfile(held / "test/grid_shortest_multi.jsonl", dest / "test/grid_shortest_multi.jsonl")
        (dest / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
        dest.rename(output)


if __name__ == "__main__":
    main()
