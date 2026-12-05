#!/usr/bin/env python3
"""Countdown SFT data with one or several solutions per problem, and a multi-solution Countdown eval set.

The real-scale version of ladder/toy's cond / canon contrast: does an SFT reverse margin keep more of the solutions
when the data shows several per problem? Two SFT variants over the same problems, the same number of rows:

  multi   per problem K rows: K different solutions drawn uniformly from all of its solutions (canonical classes,
          countdown_solver.py); a problem with c < K solutions has all c, then draws among them for the rest
  single  per problem K rows: the same canonical solution (the smallest canonical form) K times

Problems come from Jiayi-Pan/Countdown-Tasks-3to4 rows [0, 327680), TinyZero's train range, drawn at random; most
have a single solution (~96% of the 3-number and ~87% of the 4-number problems), so the variants differ on the
rest. --multi-fraction F instead fixes the mix: a share F of the problems (in both splits) with at least
--multi-min-solutions solutions and the rest with exactly one, taken in the same seeded random order. Problems equal (same numbers, same target) to a problem of either eval set are skipped. Solutions are the
integer ones (non-negative whole-number steps), written out step by step (countdown_solver.solution_text); the
problem text is the eval task countdown_sft's (math_passk.yaml), so SFT prompts and eval prompts are identical.

The eval set ``countdown_multi`` (--eval-output, optional): --eval-problems problems with at least
--eval-min-solutions integer solutions from rows [328704, end), which TinyZero uses for neither training nor testing.
Its records add ``num_solutions`` (integer) and ``num_solutions_full`` (any rational steps: the coverage denominator).
Without --eval-output no eval set is written; pass the existing one to --exclude.

A half multi-solution, half single-solution version, excluding both existing eval sets:

    python ladder/sft/countdown/make_countdown_sft.py \
        --input /fast/users/zhuangxinlin/data/Countdown-Tasks-3to4 \
        --output /fast/users/zhuangxinlin/data/sft/countdown_half50k_k4 --multi-fraction 0.5 \
        --exclude /fast/users/zhuangxinlin/data/countdown/test_tinyzero_1024.jsonl \
                  /fast/users/zhuangxinlin/data/countdown/test_multi_1024.jsonl

    python ladder/sft/countdown/make_countdown_sft.py \\
        --input /fast/users/zhuangxinlin/data/Countdown-Tasks-3to4 \\
        --output /fast/users/zhuangxinlin/data/sft/countdown_mix50k_k4 \\
        --eval-output /fast/users/zhuangxinlin/data/countdown/test_multi_1024.jsonl \\
        --exclude /fast/users/zhuangxinlin/data/countdown/test_tinyzero_1024.jsonl

Output: <output>/{multi,single}/{train/train.jsonl,validation/validation.jsonl} (fields problem,
generated_solution, sample_id for ladder/sft/prepare_sft_data.py, plus source_row, nums, target, solution,
num_solutions), <output>/manifest.json (settings, counts, solution-count histograms), and the eval jsonl.
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
SFT_DIR = os.path.dirname(HERE)
for p in (HERE, SFT_DIR, os.path.join(SFT_DIR, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)
import countdown_solver as cs  # noqa: E402
from prepare_sft_data import render_template  # noqa: E402

TINYZERO_TRAIN_END = 327680
TINYZERO_TEST_END = 327680 + 1024
CONFIG = os.path.join(SFT_DIR, "eval", "math_passk.yaml")
VARIANTS = ("multi", "single")


def problem_template(config: str = CONFIG, task: str = "countdown_sft") -> str:
    """The eval task's problem template (yaml), so SFT and eval prompts cannot drift apart."""
    import yaml

    with open(config) as f:
        return str(yaml.safe_load(f)["tasks"][task]["problem_template"])


def key(nums: Sequence[int], target: int) -> Tuple[Tuple[int, ...], int]:
    return tuple(sorted(int(n) for n in nums)), int(target)


def pick_solutions(classes: Mapping[str, tuple], k: int, variant: str, seed: str) -> List[str]:
    """The k canonical classes of one problem's k rows."""
    names = sorted(classes)
    if variant == "single":
        return [names[0]] * k
    rng = random.Random(seed)
    if len(names) >= k:
        return rng.sample(names, k)
    return names + [rng.choice(names) for _ in range(k - len(names))]


def problem_rows(row_id: int, nums: Sequence[int], target: int, classes: Mapping[str, tuple], k: int,
                 variant: str, seed: int, template: str) -> List[Dict]:
    problem = render_template(template, {"nums": [int(n) for n in nums], "target": int(target)})
    out = []
    for j, name in enumerate(pick_solutions(classes, k, variant, f"{seed}:{row_id}")):
        out.append({"sample_id": row_id * 16 + j, "problem": problem,
                    "generated_solution": cs.solution_text(nums, target, classes[name]),
                    "source_row": row_id, "nums": [int(n) for n in nums], "target": int(target),
                    "solution": name, "num_solutions": len(classes)})
    return out


def _solve_int(args) -> Tuple[int, Dict[str, tuple]]:
    i, nums, target = args
    return i, cs.solve(nums, target)


def _count_full(args) -> int:
    nums, target = args
    return len(cs.solve(nums, target, integer=False))


def select_sft_problems(rows: Sequence[Mapping], start: int, end: int, n: Optional[int], seed: int,
                        excluded: Iterable[Tuple[Tuple[int, ...], int]]) -> Tuple[List[int], int]:
    """n row ids from [start, end) in a seeded random order, skipping excluded problems; also the number skipped.
    n=None: every row id that is not excluded, in that order."""
    excluded = set(excluded)
    order = list(range(start, min(end, len(rows))))
    random.Random(f"countdown-sft:{seed}").shuffle(order)
    picked, skipped = [], 0
    for i in order:
        if key(rows[i]["nums"], rows[i]["target"]) in excluded:
            skipped += 1
            continue
        picked.append(i)
        if len(picked) == n:
            break
    if n is not None and len(picked) < n:
        raise ValueError(f"only {len(picked)} problems in rows [{start}, {end}), {n} wanted")
    return picked, skipped


def split_by_composition(candidates: Iterable[Tuple[int, int]], n_valid: int, n_train: int, fraction: float,
                         min_multi: int) -> Tuple[Dict[str, List[int]], Dict[str, int]]:
    """Fill the validation, then the train split, each with round(fraction * size) problems that have at least
    min_multi solutions and the rest with exactly one, from (row id, number of solutions) in candidate order.
    Returns the row ids per split (in candidate order) and counts of the candidates seen and passed over."""
    quota = {("validation", "multi"): round(fraction * n_valid), ("train", "multi"): round(fraction * n_train)}
    quota[("validation", "single")] = n_valid - quota[("validation", "multi")]
    quota[("train", "single")] = n_train - quota[("train", "multi")]
    splits: Dict[str, List[int]] = {"validation": [], "train": []}
    seen = {"candidates": 0, "unused_full": 0, "unused_between": 0}
    left = sum(quota.values())
    for i, n in candidates:
        seen["candidates"] += 1
        kind = "multi" if n >= min_multi else ("single" if n == 1 else None)
        if kind is None:                      # 2 .. min_multi-1 solutions, or none: in neither group
            seen["unused_between"] += 1
            continue
        for split in ("validation", "train"):
            if quota[(split, kind)]:
                quota[(split, kind)] -= 1
                splits[split].append(i)
                left -= 1
                break
        else:
            seen["unused_full"] += 1
        if not left:
            return splits, seen
    raise ValueError(f"candidates ran out with {left} problems still wanted ({quota})")


def write_jsonl(path: str, records: Iterable[Mapping]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
            n += 1
    os.replace(path + ".tmp", path)
    return n


def histogram(counts: Iterable[int], cap: int = 10) -> Dict[str, int]:
    c = Counter(min(int(x), cap) for x in counts)
    return {(f"{k}+" if k == cap else str(k)): c[k] for k in sorted(c)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="Countdown-Tasks-3to4 download (directory or parquet file)")
    p.add_argument("--output", required=True, help="SFT data directory")
    p.add_argument("--eval-output", default=None, help="write the countdown_multi eval jsonl here")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="other eval jsonl files (nums, target) whose problems the SFT data must not contain")
    p.add_argument("--train-problems", type=int, default=50000)
    p.add_argument("--valid-problems", type=int, default=1000)
    p.add_argument("--k", type=int, default=4, help="rows (solutions) per problem")
    p.add_argument("--multi-fraction", type=float, default=None,
                   help="share of problems with several solutions (default: as drawn, ~9%%)")
    p.add_argument("--multi-min-solutions", type=int, default=2,
                   help="with --multi-fraction: solutions a problem needs to count as multi-solution")
    p.add_argument("--eval-problems", type=int, default=1024)
    p.add_argument("--eval-min-solutions", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)

    import pyarrow as pa
    import pyarrow.parquet as pq

    files = [args.input] if os.path.isfile(args.input) else sorted(
        glob.glob(os.path.join(args.input, "**", "*.parquet"), recursive=True))
    rows = pa.concat_tables([pq.read_table(f, columns=["target", "nums"]) for f in files]).to_pylist()
    template = problem_template()

    eval_records: List[Dict] = []
    composition = None
    with Pool(args.workers) as pool:
        if args.eval_output:
            # countdown_multi eval set: rows TinyZero does not use, with enough integer solutions
            tail = list(range(TINYZERO_TEST_END, len(rows)))
            random.Random(f"countdown-multi-eval:{args.seed}").shuffle(tail)
            eval_ids: List[int] = []
            for i, classes in pool.imap(_solve_int, ((i, rows[i]["nums"], rows[i]["target"]) for i in tail),
                                        chunksize=256):
                if len(classes) >= args.eval_min_solutions:
                    eval_ids.append(i)
                    if len(eval_ids) == args.eval_problems:
                        break
            if len(eval_ids) < args.eval_problems:
                raise SystemExit(f"only {len(eval_ids)} eval problems with >= {args.eval_min_solutions} solutions")
            eval_ids.sort()
            full = pool.map(_count_full, [(rows[i]["nums"], rows[i]["target"]) for i in eval_ids])
            integer = [len(cs.solve(rows[i]["nums"], rows[i]["target"])) for i in eval_ids]
            eval_records = [{"id": i, "nums": [int(n) for n in rows[i]["nums"]], "target": int(rows[i]["target"]),
                             "num_solutions": ni, "num_solutions_full": nf}
                            for i, ni, nf in zip(eval_ids, integer, full)]
            write_jsonl(args.eval_output, eval_records)

        excluded = {key(r["nums"], r["target"]) for r in eval_records}
        for path in args.exclude:
            with open(path, encoding="utf-8") as f:
                excluded |= {key(r["nums"], r["target"]) for r in map(json.loads, filter(str.strip, f))}

        if args.multi_fraction is None:
            # SFT problems: validation first, then train, from one seeded order of TinyZero's train range
            picked, skipped = select_sft_problems(rows, 0, TINYZERO_TRAIN_END,
                                                  args.valid_problems + args.train_problems, args.seed, excluded)
            solved = dict(pool.imap(_solve_int, ((i, rows[i]["nums"], rows[i]["target"]) for i in picked),
                                    chunksize=256))
            splits = {"validation": picked[:args.valid_problems], "train": picked[args.valid_problems:]}
        else:
            # the same seeded order, every candidate solved, taken by kind until both splits have their mix
            order, skipped = select_sft_problems(rows, 0, TINYZERO_TRAIN_END, None, args.seed, excluded)
            solved = {}

            def candidates():
                for i, classes in pool.imap(_solve_int, ((i, rows[i]["nums"], rows[i]["target"]) for i in order),
                                            chunksize=256):
                    solved[i] = classes
                    yield i, len(classes)

            splits, composition = split_by_composition(candidates(), args.valid_problems, args.train_problems,
                                                       args.multi_fraction, args.multi_min_solutions)
            picked = splits["validation"] + splits["train"]
    unsolvable = [i for i in picked if not solved[i]]
    if unsolvable:
        raise SystemExit(f"{len(unsolvable)} problems have no integer solution, e.g. row {unsolvable[0]}")

    counts: Dict[str, Dict[str, int]] = {}
    for variant in VARIANTS:
        for split, ids in splits.items():
            out = os.path.join(args.output, variant, split, f"{split}.jsonl")
            counts[f"{variant}/{split}"] = write_jsonl(out, (
                r for i in ids for r in problem_rows(i, rows[i]["nums"], rows[i]["target"], solved[i], args.k,
                                                     variant, args.seed, template)))
    train_ids = splits["train"]
    differ = sum(1 for i in train_ids if len(solved[i]) > 1)
    rows_differ = {split: sum(a != b for i in ids
                              for a, b in zip(pick_solutions(solved[i], args.k, "multi", f"{args.seed}:{i}"),
                                              pick_solutions(solved[i], args.k, "single", f"{args.seed}:{i}")))
                   for split, ids in splits.items()}
    manifest = {
        "args": vars(args), "source_files": files, "source_rows": len(rows),
        "rows": counts, "k": args.k,
        "train_problems": len(train_ids), "valid_problems": len(splits["validation"]),
        "train_problems_with_several_solutions": differ,
        "train_solutions_histogram": histogram(len(solved[i]) for i in train_ids),
        "valid_solutions_histogram": histogram(len(solved[i]) for i in splits["validation"]),
        "rows_differing_between_variants": rows_differ,
        "sft_candidates_skipped_as_eval_problems": skipped,
        "composition": composition,
    }
    if eval_records:
        manifest["eval"] = {"path": args.eval_output, "problems": len(eval_records),
                            "rows": [TINYZERO_TEST_END, len(rows)], "min_solutions": args.eval_min_solutions,
                            "solutions_histogram": histogram(r["num_solutions"] for r in eval_records),
                            "full_solutions_histogram": histogram(r["num_solutions_full"] for r in eval_records)}
    with open(os.path.join(args.output, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("rows", "train_problems_with_several_solutions",
                                                "train_solutions_histogram", "rows_differing_between_variants",
                                                "sft_candidates_skipped_as_eval_problems", "composition")}))
    if eval_records:
        print(f"eval {args.eval_output}: {len(eval_records)} problems, "
              f"solutions {manifest['eval']['solutions_histogram']}")


if __name__ == "__main__":
    main()
