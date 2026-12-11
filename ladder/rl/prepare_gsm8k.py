"""Build the GSM8K GRPO prompt pool: the shuffled train split, and the test split for online validation."""

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

from ladder.sft.eval.math_grader import gsm8k_gold

TRAIN = "gsm8k/main/train-00000-of-00001.parquet"
TEST = "gsm8k/main/test-00000-of-00001.parquet"
SIZES = {"train": 7473, "test": 1319}


def parquet_rows(path):
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=["question", "answer"]).to_pylist()


def normalized(question):
    return " ".join(question.lower().split())


def build_splits(train_rows, test_rows, seed):
    """Train rows (minus any test question) in a seeded order, test rows in file order.

    The agent serves training prompts in this order and validates on the first test rows, so every run on
    the file sees the same sequence. "id" is the row in the source parquet, "answer" the number after ####.
    """
    for name, rows in (("train", train_rows), ("test", test_rows)):
        if len(rows) != SIZES[name]:
            raise ValueError(f"GSM8K {name} has {len(rows)} rows, expected {SIZES[name]}")
    test_questions = {normalized(r["question"]) for r in test_rows}
    train = [{"id": i, "question": r["question"], "answer": gsm8k_gold(r["answer"])}
             for i, r in enumerate(train_rows) if normalized(r["question"]) not in test_questions]
    random.Random(seed).shuffle(train)
    validation = [{"id": f"test{i}", "question": r["question"], "answer": gsm8k_gold(r["answer"])}
                  for i, r in enumerate(test_rows)]
    return {"train": train, "validation": validation}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/fast/users/zhuangxinlin/data"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    splits = build_splits(parquet_rows(args.data_root / TRAIN), parquet_rows(args.data_root / TEST), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp_dir:
        tmp = Path(tmp_dir) / "questions.json"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(splits, f, separators=(",", ":"))
        os.replace(tmp, args.output)
    dropped = SIZES["train"] - len(splits["train"])
    print(f"{args.output}: {len(splits['train'])} training ({dropped} also in test dropped), "
          f"{len(splits['validation'])} validation")


if __name__ == "__main__":
    main()
