"""Materialize one seed's nested pure OMI2 subsets from the frozen 500k split."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder.margin.run_omi2_scaling import GBS, SIZES, tag
from ladder.polaris_archive import map_path
from ladder.sft import prepare_sft_data as sft

SEQ = 4096


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_split(path, rows, seed, sizes, tokenizer, *, valid=False):
    prompts = [sft.render_template(sft.PROMPT_TEMPLATE, row) for row in rows]
    responses = [row["generated_solution"] for row in rows]

    def tokenize(texts):
        return tokenizer(texts, add_special_tokens=False, return_attention_mask=False,
                         return_token_type_ids=False, verbose=False)["input_ids"]

    lengths, reasons, prefixes = sft.encode(prompts, responses, tokenize, SEQ)
    if len(rows) != max(sizes) or any(reasons):
        raise ValueError(f"Expected {max(sizes)} valid examples, got {len(rows)} with {sum(map(bool, reasons))} drops")
    order = sft.epoch_order(len(rows), seed, 0)
    check = order[:200]
    sft.megatron_check(tokenizer.name_or_path, [(prompts[i], responses[i]) for i in check],
                       [prefixes[i] for i in check], tokenizer.eos_token_id)
    for n in sizes:
        for epochs in ((1, 10) if n == 50000 and not valid else (1,)):
            chosen = order[:n]
            orders = [chosen] + [[chosen[i] for i in sft.epoch_order(n, seed, e)] for e in range(1, epochs)]
            if not valid and n % GBS:
                raise ValueError(f"{n} is not divisible by {GBS}")
            dest = path if valid else path / tag(n, epochs)
            dest.mkdir(exist_ok=True)
            split = "valid" if valid else "train"
            sft.write_parquet(str(dest / (split + ".parquet")), [{}] * len(rows), prompts, responses, orders)
            supervised = sum(lengths[i] - prefixes[i] for i in chosen)
            stats = dict(examples=n, rows_out=n * epochs, seed=seed, epochs=epochs, seq_len=SEQ,
                         tokenizer=tokenizer.name_or_path, eos_token_id=tokenizer.eos_token_id,
                         prompt_template=sft.PROMPT_TEMPLATE, tokens_per_epoch=sum(lengths[i] for i in chosen),
                         supervised_tokens_per_epoch=supervised, supervised_tokens=supervised * epochs,
                         pipeline=dict(examples_per_step=GBS))
            stat_name = "valid_stats.json" if valid else "stats.json"
            (dest / stat_name).write_text(json.dumps(stats, indent=2) + "\n")
            if not valid:
                for f in ("valid.parquet", "valid_stats.json"):
                    os.link(path / f, dest / f)


def main():
    from transformers import AutoTokenizer

    seed = int(os.environ["SEED"])
    source = Path(os.environ["DATA_ROOT"]) / "sft/openmathinstruct2_500k"
    output = Path(os.environ["OMI_ROOT"]) / str(seed)
    tok = Path(os.environ["TOKENIZER"])
    inputs = [source / split / (split + ".jsonl") for split in ("validation", "train")]
    manifest = dict(seed=seed, sizes=list(SIZES), batch=GBS, seq_len=SEQ,
                    sha256={str(p): digest(p) for p in [*inputs, tok / "tokenizer.json"]})
    if output.exists():
        recorded = json.loads((output / "manifest.json").read_text())
        hashes = recorded["sha256"]
        current = str(tok / "tokenizer.json")
        if current not in hashes:
            for path in list(hashes):
                if map_path(path) == current:
                    hashes[current] = hashes.pop(path)
                    break
        if recorded != manifest:
            raise ValueError(f"Input mismatch at {output}")
        return
    tokenizer = AutoTokenizer.from_pretrained(str(tok), local_files_only=True)
    if (len(tokenizer), tokenizer.eos_token_id) != (151669, 151645):
        raise ValueError("Unexpected Qwen3 tokenizer")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "prepared"
        for file, valid in zip(inputs, (True, False)):
            rows = sft.read_rows(str(file), ("problem", "generated_solution"))
            write_split(dest, rows, 42 if valid else seed, (2000,) if valid else SIZES, tokenizer, valid=valid)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(output)


if __name__ == "__main__":
    main()
