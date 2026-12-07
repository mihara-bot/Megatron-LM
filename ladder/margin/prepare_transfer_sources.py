"""Freeze HARP/grid supervision and a fresh grid test alongside the existing v2 splits."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder.sft.eval.math_grader import extract_boxed, normalize_final_answer
from ladder.sft.eval.prepare_margin_transfer import MOVES, grid_problem, harp_groups, shortest_paths


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", text).casefold())


def harp_examples(archive, candidates, held):
    held_sources = {tuple(map(str, d["source"])) for d in held}
    held_text = [normalize(d["problem"]) for d in held]
    rows = []
    for group in harp_groups(archive, candidates).values():
        for doc in group:
            source = tuple(map(str, doc["source"]))
            text = normalize(doc["problem"])
            if source in held_sources or text in held_text:
                continue
            # Some AMC 10/12 editions share a problem under different source IDs.
            match = SequenceMatcher(None, "", text, autojunk=False)
            duplicate = False
            for other in held_text:
                match.set_seq1(other)
                if (
                    match.real_quick_ratio() >= 0.9
                    and match.quick_ratio() >= 0.9
                    and match.ratio() >= 0.9
                ):
                    duplicate = True
                    break
            if duplicate:
                continue
            gold = normalize_final_answer(doc["answer"])
            refs = list(
                dict.fromkeys(
                    r.strip()
                    for r in doc["reference_solutions"]
                    if (answer := extract_boxed(r)) and normalize_final_answer(answer) == gold
                )
            )
            if len(refs) < 2:
                continue
            for response in random.Random(doc["id"]).sample(refs, 2):
                rows.append(
                    dict(
                        id=doc["id"],
                        source=doc["source"],
                        problem=doc["problem"],
                        generated_solution=response,
                    )
                )
            held_sources.add(source)
    return rows


def grid_rows(count, seed, excluded):
    """Balance the four solution-count strata used by the frozen v2 grid benchmark."""
    if count <= 0 or count % 4:
        raise ValueError("Grid counts must be positive multiples of four")
    rng = random.Random(seed)
    strata = Counter()
    rows = []
    while len(rows) < count:
        h, w = rng.randint(5, 8), rng.randint(5, 8)
        cells = ["X" if rng.random() < 0.22 else "O" for _ in range(h * w)]
        start, goal = rng.sample(range(h * w), 2)
        cells[start], cells[goal] = "*", "#"
        grid = ["".join(cells[i : i + w]) for i in range(0, h * w, w)]
        key = "\n".join(grid)
        if key in excluded:
            continue
        paths = shortest_paths(grid)
        if not 4 <= len(paths) <= 32:
            continue
        group = next(bound for bound in (7, 15, 23, 32) if len(paths) <= bound)
        if strata[group] == count // 4:
            continue
        strata[group] += 1
        excluded.add(key)
        rows.append(
            dict(
                id=hashlib.sha256(key.encode()).hexdigest(),
                grid=grid,
                shortest_paths=paths,
                problem=grid_problem(key),
            )
        )
    return rows


def grid_examples(docs):
    directions = {letter: (di, dj) for letter, di, dj in MOVES}
    for doc in docs:
        grid = doc["grid"]
        start = next((i, row.index("*")) for i, row in enumerate(grid) if "*" in row)
        for path in random.Random(doc["id"]).sample(doc["shortest_paths"], 2):
            i, j = start
            cells = [f"({i+1},{j+1})"]
            for letter in path:
                di, dj = directions[letter]
                i, j = i + di, j + dj
                cells.append(f"({i+1},{j+1})")
            response = (
                "In (row,column) coordinates starting at (1,1), a shortest route is "
                + " -> ".join(cells)
                + f". The {len(path)} moves are \\boxed{{{path}}}."
            )
            yield dict(id=doc["id"], problem=doc["problem"], generated_solution=response)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harp-zip", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument(
        "--held-out", type=Path, required=True, help="r2_margin_transfer_v2 with pilot/ and test/"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-grids", type=int, default=4096)
    p.add_argument("--fresh-grids", type=int, default=160)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists; use the frozen bundle or choose a new directory")
    splits = {
        f"{split}/{task}.jsonl": args.held_out / split / (task + ".jsonl")
        for split in ("pilot", "test")
        for task in ("harp_multi", "grid_shortest_multi")
    }
    held = [r for name, path in splits.items() if "harp" in name for r in read_jsonl(path)]
    harp = harp_examples(args.harp_zip, args.candidates, held)
    if not harp:
        raise ValueError("No eligible HARP training questions")
    excluded = {
        "\n".join(r["grid"])
        for name, path in splits.items()
        if "grid" in name
        for r in read_jsonl(path)
    }
    fresh = grid_rows(args.fresh_grids, 20261208, excluded)
    train = grid_rows(args.train_grids, 20261209, excluded)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "bundle"
        (root / "fresh").mkdir(parents=True)
        write_jsonl(root / "fresh/grid_shortest_multi.jsonl", fresh)
        write_jsonl(root / "grid.jsonl", grid_examples(train))
        write_jsonl(root / "harp.jsonl", harp)
        manifest = dict(
            held_out={k: file_hash(v) for k, v in splits.items()},
            files={str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.jsonl"))},
            harp_questions=len(harp) // 2,
            train_grids=len(train),
            fresh_grids=len(fresh),
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(args.output)
    print(
        f"Frozen {len(harp)//2} HARP and {len(train)} grid training questions, {len(fresh)} fresh grids"
    )


if __name__ == "__main__":
    main()
