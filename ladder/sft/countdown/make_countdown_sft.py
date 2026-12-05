#!/usr/bin/env python3
"""Countdown SFT data with one or several solutions per problem, and a multi-solution Countdown eval set.

The real-scale version of ladder/toy's cond / canon contrast: does an SFT reverse margin keep more of the solutions
when the data shows several per problem? Two SFT variants over the same problems, the same number of rows:

  multi   per problem K rows: K different solutions drawn uniformly from all of its solutions (canonical classes,
          countdown_solver.py); a problem with c < K solutions has all c, then draws among them for the rest
  single  per problem K rows: the same canonical solution (the smallest canonical form) K times

Problems come from Jiayi-Pan/Countdown-Tasks-3to4 rows [0, 327680), TinyZero's train range, drawn at random; most
have a single solution (~96% of the 3-number and ~87% of the 4-number problems), so the variants differ on the
rest. Problems equal (same numbers, same target) to a problem of either eval set are skipped. Solutions are the
integer ones (non-negative whole-number steps), written out step by step (countdown_solver.solution_text); the
problem text is the eval task countdown_sft's (math_passk.yaml), so SFT prompts and eval prompts are identical.

The eval set ``countdown_multi`` (--eval-output): --eval-problems problems with at least --eval-min-solutions
integer solutions from rows [328704, end), which TinyZero uses for neither training nor testing. Its records add
``num_solutions`` (integer) and ``num_solutions_full`` (any rational steps: the coverage denominator).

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
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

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


def select_sft_problems(rows: Sequence[Mapping], start: int, end: int, n: int, seed: int,
                        excluded: Iterable[Tuple[Tuple[int, ...], int]]) -> Tuple[List[int], int]:
    """n row ids from [start, end) in a seeded random order, skipping excluded problems; also the number skipped."""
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
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} problems in rows [{start}, {end}), {n} wanted")
    return picked, skipped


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
    p.add_argument("--eval-output", required=True, help="the countdown_multi eval jsonl")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="other eval jsonl files (nums, target) whose problems the SFT data must not contain")
    p.add_argument("--train-problems", type=int, default=50000)
    p.add_argument("--valid-problems", type=int, default=1000)
    p.add_argument("--k", type=int, default=4, help="rows (solutions) per problem")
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

    # countdown_multi eval set: rows TinyZero does not use, with enough integer solutions
    tail = list(range(TINYZERO_TEST_END, len(rows)))
    random.Random(f"countdown-multi-eval:{args.seed}").shuffle(tail)
    eval_ids: List[int] = []
    with Pool(args.workers) as pool:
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

        # SFT problems: validation first, then train, from one seeded order of TinyZero's train range
        picked, skipped = select_sft_problems(rows, 0, TINYZERO_TRAIN_END,
                                              args.valid_problems + args.train_problems, args.seed, excluded)
        solved = dict(pool.imap(_solve_int, ((i, rows[i]["nums"], rows[i]["target"]) for i in picked),
                                chunksize=256))
    unsolvable = [i for i in picked if not solved[i]]
    if unsolvable:
        raise SystemExit(f"{len(unsolvable)} problems have no integer solution, e.g. row {unsolvable[0]}")
    splits = {"validation": picked[:args.valid_problems], "train": picked[args.valid_problems:]}

    counts: Dict[str, Dict[str, int]] = {}
    for variant in VARIANTS:
        for split, ids in splits.items():
            out = os.path.join(args.output, variant, split, f"{split}.jsonl")
            counts[f"{variant}/{split}"] = write_jsonl(out, (
                r for i in ids for r in problem_rows(i, rows[i]["nums"], rows[i]["target"], solved[i], args.k,
                                                     variant, args.seed, template)))
    train_ids = splits["train"]
    differ = sum(1 for i in train_ids if len(solved[i]) > 1)
    manifest = {
        "args": vars(args), "source_files": files, "source_rows": len(rows),
        "rows": counts, "k": args.k,
        "train_problems": len(train_ids), "valid_problems": len(splits["validation"]),
        "train_problems_with_several_solutions": differ,
        "train_solutions_histogram": histogram(len(solved[i]) for i in train_ids),
        "sft_candidates_skipped_as_eval_problems": skipped,
        "eval": {"path": args.eval_output, "problems": len(eval_records), "rows": [TINYZERO_TEST_END, len(rows)],
                 "min_solutions": args.eval_min_solutions,
                 "solutions_histogram": histogram(r["num_solutions"] for r in eval_records),
                 "full_solutions_histogram": histogram(r["num_solutions_full"] for r in eval_records)},
    }
    with open(os.path.join(args.output, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("rows", "train_problems_with_several_solutions",
                                                "train_solutions_histogram", "sft_candidates_skipped_as_eval_problems")}))
    print(f"eval {args.eval_output}: {len(eval_records)} problems, solutions {manifest['eval']['solutions_histogram']}")


if __name__ == "__main__":
    main()
