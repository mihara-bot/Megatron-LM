"""Freeze disjoint HARP and Reasoning Gym splits for evaluation of existing R2 checkpoints.

Preparation uses the official HARP.jsonl.zip, the audited HARP candidate CSV and
reasoning-gym==0.1.25. Only the resulting JSONL files are needed for inference.
DATA_ROOT should point to the pilot or test subdirectory when calling ladder/sft/eval.sh.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict, deque
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SUBJECTS = ("prealgebra", "algebra", "number_theory", "counting_and_probability")
MOVES = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))
PILOT_PER_GROUP = 8
TEST_PER_GROUP = 40


def harp_groups(archive, candidates):
    with candidates.open() as stream:
        allowed = {row["problem_sha256_nfkc_no_whitespace"] for row in csv.DictReader(stream)}
    groups = defaultdict(list)
    with ZipFile(archive) as zf, zf.open("HARP.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", row["problem"]))
            key = hashlib.sha256(text.encode()).hexdigest()
            if key not in allowed or row["subject"] not in SUBJECTS or row["num_solutions"] < 2:
                continue
            allowed.remove(key)
            groups[row["subject"]].append({
                "id": key, "problem": row["problem"], "answer": row["answer"].strip("$"),
                "subject": row["subject"], "level": row["level"],
                "source": [row["year"], row["contest"], row["number"]],
                "reference_solutions": [v for k, v in row.items() if re.fullmatch(r"solution_\d+", k) and v],
            })
    return groups


def shortest_paths(grid):
    """Walk the BFS distance gradient; at most 33 paths are needed for the 4–32 filter."""
    cells = {(i, j): cell for i, row in enumerate(grid) for j, cell in enumerate(row) if cell != "X"}
    start, goal = (next(pos for pos, cell in cells.items() if cell == tag) for tag in ("*", "#"))
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        i, j = queue.popleft()
        for _, di, dj in MOVES:
            pos = (i + di, j + dj)
            if pos in cells and pos not in distance:
                distance[pos] = distance[i, j] + 1
                queue.append(pos)

    def walk(pos, path):
        if pos == goal:
            yield path
            return
        for move, di, dj in MOVES:
            step = (pos[0] + di, pos[1] + dj)
            if distance.get(step) == distance[pos] - 1:
                yield from walk(step, path + move)

    return list(islice(walk(start, ""), 33)) if start in distance else []


def grid_groups(seed):
    from reasoning_gym.graphs.shortest_path import ShortestPathConfig, ShortestPathDataset

    source = ShortestPathDataset(ShortestPathConfig(seed=seed, size=100000, p_blocked=0.22))
    groups = {bound: [] for bound in (7, 15, 23, 32)}
    seen = set()
    for index, item in enumerate(source):
        grid = ["".join(row) for row in item["metadata"]["matrix"]]
        key = "\n".join(grid)
        if key in seen:
            continue
        seen.add(key)
        paths = shortest_paths(grid)
        if not 4 <= len(paths) <= 32:
            continue
        group = groups[next(b for b in groups if len(paths) <= b)]
        if len(group) < PILOT_PER_GROUP + TEST_PER_GROUP:
            group.append({
                "id": f"rg-{seed}-{index}", "grid": grid, "shortest_paths": paths,
                "problem": ("Find one shortest path from * to # in the grid. X is blocked and O is open. "
                            "Move one cell up (U), down (D), left (L), or right (R) at a time. "
                            "Write the final path as one sequence of these letters inside \\boxed{}, "
                            "for example \\boxed{URD}.\n\n" + key),
            })
        if all(len(g) == PILOT_PER_GROUP + TEST_PER_GROUP for g in groups.values()):
            return groups
    raise ValueError("Insufficient eligible grids in the configured source")


def write_splits(groups, name, root, seed):
    splits = {"pilot": [], "test": []}
    for group, rows in sorted(groups.items()):
        if len(rows) < PILOT_PER_GROUP + TEST_PER_GROUP:
            raise ValueError(f"Too few {name} rows in {group}")
        random.Random(f"{seed}-{name}-{group}").shuffle(rows)
        splits["pilot"].extend(rows[:PILOT_PER_GROUP])
        splits["test"].extend(rows[PILOT_PER_GROUP:PILOT_PER_GROUP + TEST_PER_GROUP])
    for split, rows in splits.items():
        random.Random(f"{seed}-{split}-{name}").shuffle(rows)
        path = root / split / (name + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harp-zip", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory for a new frozen dataset")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "data"
        root.mkdir()
        write_splits(harp_groups(args.harp_zip, args.candidates), "harp_multi", root, args.seed)
        write_splits(grid_groups(args.seed), "grid_shortest_multi", root, args.seed)
        root.rename(args.output)


if __name__ == "__main__":
    main()
