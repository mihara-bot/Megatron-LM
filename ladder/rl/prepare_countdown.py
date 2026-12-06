"""Build disjoint Countdown GRPO prompt pools from the local TinyZero train range."""

import argparse
import json
import os
import random
import tempfile
from itertools import islice
from pathlib import Path

from ladder.sft.countdown.make_countdown_sft import TINYZERO_TRAIN_END, key
from ladder.sft.eval.prepare_countdown_eval import parquet_files


def parquet_rows(path):
    import pyarrow.parquet as pq

    for file in parquet_files(str(path)):
        for batch in pq.ParquetFile(file).iter_batches(columns=["nums", "target"]):
            yield from batch.to_pylist()


def build_splits(rows, exclusions, validation_size, seed, train_end=TINYZERO_TRAIN_END):
    if validation_size < 1:
        raise ValueError("validation_size must be positive")
    seen = set()
    for path in exclusions:
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                seen.add(key(row["nums"], row["target"]))
    pool = []
    scanned = 0
    for i, row in enumerate(islice(rows, train_end)):
        scanned += 1
        problem = key(row["nums"], row["target"])
        if problem not in seen:
            seen.add(problem)
            pool.append({"id": i, "nums": row["nums"], "target": row["target"]})
    if scanned != train_end:
        raise ValueError(f"expected {train_end} source rows, got {scanned}")
    if len(pool) <= validation_size:
        raise ValueError(f"only {len(pool)} eligible problems for {validation_size} validation rows")
    random.Random(seed).shuffle(pool)
    return {"train": pool[validation_size:], "validation": pool[:validation_size]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/fast/users/zhuangxinlin/data"))
    p.add_argument("--sft-dir", required=True, type=Path,
                   help="raw Countdown SFT variant directory containing train/ and validation/")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validation-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    exclusions = [args.sft_dir / split / f"{split}.jsonl" for split in ("train", "validation")]
    exclusions.extend(args.data_root / "countdown" / name
                      for name in ("test_tinyzero_1024.jsonl", "test_multi_1024.jsonl"))
    splits = build_splits(parquet_rows(args.data_root / "Countdown-Tasks-3to4"),
                          exclusions, args.validation_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp_dir:
        tmp = Path(tmp_dir) / "questions.json"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(splits, f, separators=(",", ":"))
        os.replace(tmp, args.output)
    print(f"{args.output}: {len(splits['train'])} training, {len(splits['validation'])} validation")


if __name__ == "__main__":
    main()
