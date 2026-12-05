#!/usr/bin/env python3
"""Write the full MATH test set (Hendrycks et al., 5000 problems) as the jsonl of the ``math`` eval task.

    python ladder/sft/eval/prepare_math_eval.py \\
        --input /fast/users/zhuangxinlin/data/hendrycks_math \\
        --output /fast/users/zhuangxinlin/data/MATH/test.jsonl \\
        --math500 /fast/users/zhuangxinlin/data/MATH-500/test.jsonl

``--input`` is the download of HF EleutherAI/hendrycks_math (ladder/sft/download_data.sh): one directory per subject
with ``test-*.parquet`` (problem, level, type, solution). The gold answer is the last ``\\boxed{}`` of the reference
solution, the way MATH-500 (HuggingFaceH4/MATH-500, a 500-problem subset of this test set) defines its ``answer``.
With ``--math500`` every MATH-500 problem must appear here with the same answer (after the grader's normalization),
and each record gets ``in_math500``, so results on the subset can be read off a full-MATH eval.

Output: one record per problem, subjects in sorted order and rows in file order: ``id`` (``<subject>/<row>``),
``subject``, ``level`` (1-5), ``problem``, ``solution``, ``answer`` and, with ``--math500``, ``in_math500``.
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Mapping, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from math_grader import last_boxed_only_string, normalize_final_answer, remove_boxed  # noqa: E402

EXPECTED_SIZE = 5000


def problem_key(problem: str) -> str:
    return re.sub(r"\s+", " ", problem).strip()


def math_records(rows_by_subject: Mapping[str, Iterable[Mapping]]) -> List[Dict]:
    """One record per row, subjects sorted; the answer is the last boxed expression of the solution."""
    out = []
    for subject in sorted(rows_by_subject):
        for i, row in enumerate(rows_by_subject[subject]):
            boxed = last_boxed_only_string(row["solution"])
            if boxed is None:
                raise ValueError(f"{subject} row {i}: no \\boxed{{}} in the solution")
            level = re.fullmatch(r"Level (\d)", str(row["level"]).strip())
            out.append({"id": f"{subject}/{i}", "subject": subject, "level": int(level.group(1)) if level else None,
                        "problem": row["problem"], "solution": row["solution"], "answer": remove_boxed(boxed)})
    return out


def mark_math500(records: List[Dict], math500: Iterable[Mapping]) -> int:
    """Set ``in_math500``; every MATH-500 problem must be found, with the same normalized answer."""
    by_problem = {problem_key(r["problem"]): r for r in records}
    for r in records:
        r["in_math500"] = False
    found = 0
    for m in math500:
        r: Optional[Dict] = by_problem.get(problem_key(m["problem"]))
        if r is None:
            raise ValueError(f"MATH-500 problem not in the MATH test set: {m['problem'][:80]!r}")
        if normalize_final_answer(r["answer"]) != normalize_final_answer(m["answer"]):
            raise ValueError(f"answer differs for {r['id']}: {r['answer']!r} here, {m['answer']!r} in MATH-500")
        r["in_math500"] = True
        found += 1
    return found


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="EleutherAI/hendrycks_math download (one directory per subject)")
    p.add_argument("--output", required=True)
    p.add_argument("--math500", default=None, help="MATH-500 test.jsonl: check it is a subset, mark in_math500")
    args = p.parse_args(argv)

    import pyarrow.parquet as pq

    rows_by_subject = {}
    for d in sorted(glob.glob(os.path.join(args.input, "*", ""))):
        files = sorted(glob.glob(os.path.join(d, "test-*.parquet")))
        if files:
            rows_by_subject[os.path.basename(d.rstrip("/"))] = [r for f in files for r in pq.read_table(f).to_pylist()]
    records = math_records(rows_by_subject)
    if len(records) != EXPECTED_SIZE:
        raise SystemExit(f"{args.input}: {len(records)} test problems, expected {EXPECTED_SIZE}")
    if args.math500:
        with open(args.math500, encoding="utf-8") as f:
            found = mark_math500(records, [json.loads(line) for line in f if line.strip()])
        print(f"MATH-500: all {found} problems found, answers agree")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.output)
    levels = {}
    for r in records:
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    print(f"wrote {len(records)} problems ({len(rows_by_subject)} subjects; levels {dict(sorted(levels.items()))}) "
          f"to {args.output}")


if __name__ == "__main__":
    main()
