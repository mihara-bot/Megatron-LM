"""Blind HARP strategy review for a single split and sampling temperature.

prepare --data <harp_multi.jsonl> --out <new directory> <eval dir> <eval dir> ...
Give reviewers review.jsonl. Within a problem, use one label for the same mathematical
method across answers, new labels for new valid methods, and INVALID for unsound reasoning.
Keep the response IDs when annotating. The model mapping stays in key.json.
score <review directory> reports the chance that two valid responses use different methods.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def prepare(args):
    if args.per_model < 2 or len(args.results) < 2:
        raise ValueError("Need at least two responses per model and two models")
    docs = {r["id"]: r for r in load_rows(args.data)}
    settings = set()
    answers = {}
    for directory in args.results:
        summary = json.loads((directory / "summary.json").read_text())
        settings.add(tuple(summary[k] for k in ("temperature", "top_p", "num_samples", "seed")))
        model = summary["model"]
        if model in answers:
            raise ValueError(f"Duplicate model {model}")
        answers[model] = defaultdict(list)
        seen = defaultdict(set)
        for r in load_rows(directory / "harp_multi.jsonl"):
            if r["sample"] < 0:
                continue
            pid = r["problem_id"]
            if pid not in docs or r["sample"] in seen[pid]:
                raise ValueError(f"Wrong split or duplicate sample in {directory}")
            seen[pid].add(r["sample"])
            if r["correct"]:
                answers[model][pid].append(r["text"])
        expected = set(range(summary["num_samples"]))
        if seen.keys() != docs.keys() or any(v != expected for v in seen.values()):
            raise ValueError(f"Incomplete HARP generations in {directory}")
    if len(settings) != 1:
        raise ValueError("Use the same sampling settings for every model")
    blind, key = [], {}
    rng = random.Random(1234)
    for pid, doc in docs.items():
        if min(len(group[pid]) for group in answers.values()) < args.per_model:
            continue
        responses = []
        for model, group in answers.items():
            for text in rng.sample(group[pid], args.per_model):
                rid = UUID(int=rng.getrandbits(128)).hex
                key[rid] = [pid, model]
                responses.append({"id": rid, "text": text, "strategy": ""})
        rng.shuffle(responses)
        blind.append({"problem_id": pid, "problem": doc["problem"], "answer": doc["answer"],
                      "reference_solutions": doc["reference_solutions"], "responses": responses})
    if args.out.exists():
        raise ValueError("Choose a new review directory to preserve existing annotations")
    if not blind:
        raise ValueError("No jointly eligible problems at the requested correct-sample count")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "review"
        folder.mkdir()
        (folder / "key.json").write_text(json.dumps(key))
        with (folder / "review.jsonl").open("w", encoding="utf-8") as stream:
            for row in blind:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        folder.rename(args.out)
    print(f"{len(blind)}/{len(docs)} problems eligible; {len(key)} responses for blinded review")


def score(folder):
    key = json.loads((folder / "key.json").read_text())
    expected = len({pid for pid, _ in key.values()})
    groups = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for row in load_rows(folder / "review.jsonl"):
        for r in row["responses"]:
            rid, label = r["id"], r["strategy"].strip()
            pid, model = key[rid]
            if pid != row["problem_id"] or rid in seen or not label:
                raise ValueError(f"Missing label, repeated response, or mismatched problem for {rid}")
            seen.add(rid)
            groups[pid][model][label] += 1
    if seen != key.keys():
        raise ValueError("Incomplete blinded review")
    by_model = defaultdict(list)
    for by_problem in groups.values():
        for counts in by_problem.values():
            counts.pop("INVALID", None)
        if min(sum(c.values()) for c in by_problem.values()) < 2:
            continue
        for model, counts in by_problem.items():
            n = sum(counts.values())
            same = sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))
            by_model[model].append(1 - same)
    if not by_model:
        raise ValueError("No problems with two valid reviewed solutions for every model")
    for model, probs in by_model.items():
        print(f"{model}\t{len(probs)}/{expected} reviewed problems\t{sum(probs) / len(probs):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--data", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--per-model", type=int, default=4)
    build.add_argument("results", type=Path, nargs="+")
    commands.add_parser("score").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        score(args.folder)
