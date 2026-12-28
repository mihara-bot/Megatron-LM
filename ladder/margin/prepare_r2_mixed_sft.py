"""Prepare the shared R2 mix from OMI2 500k and Countdown half50k/multi."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def puzzle(row):
    return tuple(sorted(row["nums"])), row["target"]


def same_qwen3_tokenizer(previous, current):
    # These older stats only record a path. Pin the published tokenizer without reading the old home.
    if (previous != Path("/fast/users/zhuangxinlin") / "tokenizers/qwen3"
            or current != Path("/fast/public/tokenizers/qwen3")):
        return False
    digest = hashlib.sha256((current / "tokenizer.json").read_bytes()).hexdigest()
    return digest == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-tokenizer-drops", action="store_true",
                        help="record overlong and prompt-boundary exclusions for a different tokenizer")
    args = parser.parse_args()
    data = Path(os.environ["DATA_ROOT"])
    output = Path(os.environ["SFT_DATA_DIR"])
    prep = Path(__file__).resolve().parents[1] / "sft" / "prepare_sft_data.py"
    omi = data / "sft/openmathinstruct2_500k"
    cd = data / "sft/countdown_half50k_k4/multi"
    output.parent.mkdir(parents=True, exist_ok=True)
    if (output / "mix_manifest.json").is_file():
        for name in ("stats.json", "valid_stats.json"):
            stats = json.loads((output / name).read_text())
            previous = Path(stats["tokenizer"]).resolve()
            current = Path(os.environ["TOKENIZER"]).resolve()
            if previous != current and not same_qwen3_tokenizer(previous, current):
                raise ValueError(f"{output} was prepared with {stats['tokenizer']}")
        print(f"Using completed mix at {output}")
        return
    held_out = {puzzle(row) for row in records(cd / "validation/validation.jsonl")}
    tests = {puzzle(row) for name in ("test_tinyzero_1024", "test_multi_1024")
             for row in records(data / "countdown" / (name + ".jsonl"))}
    manifest = {}
    with TemporaryDirectory(dir=output.parent, prefix=".omi2-cd-") as tmp:
        prepared = Path(tmp) / "prepared"
        for split, name, repeats, epochs in [("train", "train", 2, 3), ("validation", "valid", 1, 1)]:
            counts = Counter()
            mixed = Path(tmp) / f"{split}.jsonl"
            with mixed.open("w") as stream:
                for source, root in [("omi2", omi), ("countdown", cd)]:
                    for row in records(root / split / f"{split}.jsonl"):
                        if source == "countdown":
                            key = puzzle(row)
                            if key in tests:
                                raise ValueError(f"{split} contains Countdown test puzzle {key}")
                            if split == "train" and key in held_out:
                                counts["discarded_countdown_rows"] += 1
                                continue
                        example = {k: row[k] for k in ("problem", "generated_solution")}
                        for _ in range(repeats if source == "countdown" else 1):
                            example["sample_id"] = counts["omi2"] + counts["countdown"]
                            stream.write(json.dumps(example, ensure_ascii=False) + "\n")
                            counts[source] += 1
            subprocess.run([sys.executable, str(prep), "--input", str(mixed), "--output-dir", str(prepared),
                            "--tokenizer", os.environ["TOKENIZER"], "--seed", "42", "--epochs", str(epochs),
                            "--output-name", name], check=True)
            stats = json.loads((prepared / ("stats.json" if name == "train" else "valid_stats.json")).read_text())
            allowed_drops = stats["dropped_overlong"] + stats["dropped_boundary"] if args.allow_tokenizer_drops else 0
            if not stats["examples"] or stats["examples"] + allowed_drops != counts["omi2"] + counts["countdown"]:
                raise ValueError(f"Unexpected dropped rows in {split}: {stats}")
            manifest[split] = {**counts, "epochs": epochs, "prepared_examples": stats["examples"],
                               "dropped_overlong": stats["dropped_overlong"], "dropped_boundary": stats["dropped_boundary"],
                               "supervised_tokens_per_epoch": stats["supervised_tokens_per_epoch"]}
        (prepared / "mix_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        prepared.rename(output)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
