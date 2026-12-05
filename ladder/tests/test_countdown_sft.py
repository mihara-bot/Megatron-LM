"""CPU tests for the Countdown SFT data (ladder/sft/countdown/): solver, canonical form, data rows, launcher plan.

    python -m pytest ladder/tests/test_countdown_sft.py -p no:cacheprovider -o addopts=""

Stdlib only, except the prompt check (pyyaml) and the end-to-end data test (pyarrow); the Megatron environment has
both.
"""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for p in ("ladder/sft/countdown", "ladder/sft", "ladder/sft/eval"):
    sys.path.insert(0, str(REPO / p))

import countdown_solver as cs  # noqa: E402
import make_countdown_sft as mk  # noqa: E402
import math_grader  # noqa: E402

CASES = [([3, 5, 7], 22), ([8, 3, 6, 2], 30), ([25, 4, 3], 97), ([6, 6, 6, 6], 24), ([1, 2, 3, 4], 10)]


def canon(expr):
    return cs.canonical(cs.parse(expr))


def valid(expr, nums, target):
    return math_grader._countdown_valid(expr, {"nums": nums, "target": target})


# ---- solver -------------------------------------------------------------------------------------------------
def test_canonical_form():
    assert canon("3 * 5 + 7") == canon("7 + 5 * 3") == canon("(5 * 3) + 7")
    assert canon("10 - (4 - 2)") == canon("10 - 4 + 2") == canon("2 + 10 - 4")
    assert canon("(8 + 2) * (6 - 3)") == canon("(6 - 3) * (2 + 8)")
    assert canon("8 / (2 / 3)") == canon("8 * 3 / 2") == canon("3 / 2 * 8")
    assert canon("8 - 2") != canon("2 - 8") and canon("8 / 2") != canon("2 / 8")
    assert canon("2 * (3 + 4)") != canon("2 * 3 + 2 * 4")          # distributivity is a different solution
    assert canon("-(3 - 5)") == canon("5 - 3")


@pytest.mark.parametrize("nums,target", CASES)
def test_solve_integer_solutions_are_valid_and_whole(nums, target):
    sols = cs.solve(nums, target)
    full = cs.solve(nums, target, integer=False)
    assert sols and set(sols) <= set(full)
    for name, tree in sols.items():
        expr = cs.render(tree)
        assert valid(expr, nums, target), expr
        assert cs.canonical(cs.parse(expr)) == name                   # render keeps the solution
        assert sorted(cs.leaves(tree)) == sorted(nums)
        for a, op, b, r in cs.steps(tree):                            # whole, non-negative worked steps
            assert r == cs.value((op, ("n", a), ("n", b))) and r >= 0 and r.denominator == 1
    for name, tree in full.items():
        assert valid(cs.render(tree), nums, target)


def test_solve_known_solutions():
    sols = cs.solve([8, 3, 6, 2], 30)
    assert canon("(8 + 2) * (6 - 3)") in sols and canon("3 * (8 * 2 - 6)") in sols
    assert set(cs.solve([3, 5, 7], 22)) == {canon("3 * 5 + 7")}
    # a rational step is a solution only without the integer restriction
    assert canon("6 / (1 - 3 / 4)") in cs.solve([6, 1, 3, 4], 24, integer=False)
    assert canon("6 / (1 - 3 / 4)") not in cs.solve([6, 1, 3, 4], 24)


def test_render_parentheses():
    assert cs.render(cs.parse("((8 + 2)) * (6 - 3)")) == "(8 + 2) * (6 - 3)"
    assert cs.render(cs.parse("8 - (2 + 3)")) == "8 - (2 + 3)"
    assert cs.render(cs.parse("8 - (2 - 3)")) == "8 - (2 - 3)"
    assert cs.render(cs.parse("(8 - 2) - 3")) == "8 - 2 - 3"
    assert cs.render(cs.parse("8 / (2 * 2)")) == "8 / (2 * 2)"
    assert cs.render(cs.parse("8 * 3 + 2")) == "8 * 3 + 2"


def test_solution_text_is_graded_correct():
    for nums, target in CASES:
        for tree in cs.solve(nums, target).values():
            text = cs.solution_text(nums, target, tree)
            g = math_grader.grade_countdown(text, math_grader.countdown_gold(nums, target))
            assert g["correct"] and not g["fallback"], text
    text = cs.solution_text([8, 3, 6, 2], 30, cs.parse("(8 + 2) * (6 - 3)"))
    assert text == ("We need to combine 8, 3, 6 and 2, each exactly once, to get 30.\n8 + 2 = 10.\n6 - 3 = 3.\n"
                    "10 * 3 = 30.\nSo (8 + 2) * (6 - 3) = 30, and every number is used once.\n\n"
                    "The final equation is \\boxed{(8 + 2) * (6 - 3)}.")


# ---- data rows ------------------------------------------------------------------------------------------------
def test_pick_solutions():
    classes = {c: None for c in "abcdef"}
    multi = mk.pick_solutions(classes, 4, "multi", "0:7")
    assert len(set(multi)) == 4 and multi == mk.pick_solutions(classes, 4, "multi", "0:7")   # distinct, seeded
    assert mk.pick_solutions(classes, 4, "single", "0:7") == ["a"] * 4                     # smallest canonical
    few = mk.pick_solutions({"b": None, "a": None}, 4, "multi", "x")
    assert len(few) == 4 and set(few) == {"a", "b"} and few[:2] == ["a", "b"]           # all of them, then draws
    assert mk.pick_solutions({"a": None}, 4, "multi", "x") == ["a"] * 4                   # one solution: = single


def test_problem_rows_and_prompt_match_eval():
    yaml = pytest.importorskip("yaml")  # noqa: F841
    import eval_vllm
    import prepare_sft_data as prep

    template = mk.problem_template()
    nums, target = [8, 3, 6, 2], 30
    classes = cs.solve(nums, target)
    rows = {v: mk.problem_rows(123, nums, target, classes, 4, v, 0, template) for v in mk.VARIANTS}
    assert len({r["sample_id"] for r in rows["multi"]}) == 4
    assert [r["sample_id"] for r in rows["multi"]] == [r["sample_id"] for r in rows["single"]]
    assert len({r["solution"] for r in rows["multi"]}) == min(4, len(classes))
    assert len({r["generated_solution"] for r in rows["single"]}) == 1
    # SFT prompt == eval prompt of countdown_sft and countdown_multi
    cfg = eval_vllm.load_config(str(REPO / "ladder/sft/eval/math_passk.yaml"), "/data")
    for task in (t for t in cfg["tasks"] if t.name in ("countdown_sft", "countdown_multi")):
        task = dataclasses.replace(task, expected_size=0)            # one problem instead of the 1024
        (p,) = eval_vllm.problems_from_docs(task, [{"nums": nums, "target": target}], cfg["prompt_template"], 0)
        assert p.prompt == prep.render_template(prep.PROMPT_TEMPLATE, rows["multi"][0])


def test_select_sft_problems():
    rows = [{"nums": [i % 7 + 1, 2, 3], "target": 10 + i % 5} for i in range(200)]
    excluded = {mk.key([3, 2, 1], 10)}                                 # rows with nums {1,2,3}, target 10
    picked, skipped = mk.select_sft_problems(rows, 0, 150, 50, seed=0, excluded=excluded)
    assert len(picked) == 50 == len(set(picked)) and all(0 <= i < 150 for i in picked)
    assert all(mk.key(rows[i]["nums"], rows[i]["target"]) not in excluded for i in picked)
    assert picked == mk.select_sft_problems(rows, 0, 150, 50, seed=0, excluded=excluded)[0]
    assert picked != mk.select_sft_problems(rows, 0, 150, 50, seed=1, excluded=excluded)[0]
    with pytest.raises(ValueError):
        mk.select_sft_problems(rows, 0, 10, 50, seed=0, excluded=())


def test_split_by_composition():
    # (row, number of solutions): every 3rd candidate has several, every 7th has 2 (between at min 3)
    cands = [(i, 5 if i % 3 == 0 else (2 if i % 7 == 0 else 1)) for i in range(1000)]
    splits, seen = mk.split_by_composition(iter(cands), 10, 40, 0.5, 3)
    n = dict(cands)
    assert [n[i] >= 3 for i in splits["validation"]].count(True) == 5 and len(splits["validation"]) == 10
    assert [n[i] >= 3 for i in splits["train"]].count(True) == 20 and len(splits["train"]) == 40
    assert all(n[i] in (1, 5) for i in splits["validation"] + splits["train"])           # 2 is neither group
    assert not set(splits["validation"]) & set(splits["train"])
    assert seen["unused_between"] > 0 and seen["candidates"] < 1000                       # stops when full
    ordered = [i for i, _ in cands if i in set(splits["validation"]) | set(splits["train"])]
    assert sorted(splits["validation"] + splits["train"]) == ordered                     # candidate order kept
    with pytest.raises(ValueError):
        mk.split_by_composition(iter(cands[:20]), 10, 40, 0.5, 3)


def make_source(tmp_path):
    """A synthetic Countdown-Tasks-3to4 parquet (328704 + 3000 rows): mostly random problems with a reachable
    target, every 50th row a many-solution one ([1, 2, 3, 4] -> 10)."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import random
    rng = random.Random(0)
    n = 328704 + 3000
    nums = [[1, 2, 3, 4] if i % 50 == 0 else [rng.randint(1, 30) for _ in range(rng.choice((3, 4)))] for i in range(n)]
    target = [10 if i % 50 == 0 else None for i in range(n)]
    for i in range(n):
        if target[i] is None:   # the value of a random left-to-right expression
            v = nums[i][0]
            for x in nums[i][1:]:
                v = v + x if rng.random() < 0.6 or v <= x else v - x
            target[i] = v
    src = tmp_path / "src.parquet"
    pq.write_table(pa.table({"target": target, "nums": nums}), str(src))
    return src, nums, target


def test_make_countdown_sft_multi_fraction(tmp_path):
    pytest.importorskip("yaml")
    src, nums, target = make_source(tmp_path)
    tiny = tmp_path / "tiny.jsonl"
    tiny.write_text(json.dumps({"nums": nums[5], "target": target[5]}) + "\n")
    out = tmp_path / "half"
    mk.main(["--input", str(src), "--output", str(out), "--exclude", str(tiny), "--multi-fraction", "0.5",
             "--train-problems", "200", "--valid-problems", "20", "--workers", "2"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert "eval" not in manifest and manifest["train_problems_with_several_solutions"] == 100
    for split, total in (("train", 200), ("validation", 20)):
        rows = [json.loads(l) for l in (out / f"multi/{split}/{split}.jsonl").read_text().splitlines()]
        per = {r["source_row"]: r["num_solutions"] for r in rows}
        assert len(per) == total and sum(c > 1 for c in per.values()) == total // 2
    assert manifest["rows_differing_between_variants"]["train"] > 0


def test_make_countdown_sft_end_to_end(tmp_path):
    pytest.importorskip("yaml")
    src, nums, target = make_source(tmp_path)
    tiny = tmp_path / "tiny.jsonl"
    tiny.write_text(json.dumps({"nums": nums[5], "target": target[5]}) + "\n")
    out, ev = tmp_path / "out", tmp_path / "multi.jsonl"
    mk.main(["--input", str(src), "--output", str(out), "--eval-output", str(ev), "--exclude", str(tiny),
             "--train-problems", "300", "--valid-problems", "20", "--eval-problems", "16", "--workers", "2"])
    evals = [json.loads(l) for l in ev.read_text().splitlines()]
    assert len(evals) == 16 and all(r["id"] >= 328704 and r["num_solutions"] >= 4 for r in evals)
    assert all(r["num_solutions_full"] >= r["num_solutions"] for r in evals)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["rows"] == {"multi/validation": 80, "multi/train": 1200, "single/validation": 80,
                                "single/train": 1200}
    multi = [json.loads(l) for l in (out / "multi/train/train.jsonl").read_text().splitlines()]
    single = [json.loads(l) for l in (out / "single/train/train.jsonl").read_text().splitlines()]
    assert [r["source_row"] for r in multi] == [r["source_row"] for r in single]
    assert all(r["source_row"] < 327680 for r in multi)
    eval_keys = {mk.key(r["nums"], r["target"]) for r in evals} | {mk.key(nums[5], target[5])}
    assert not any(mk.key(r["nums"], r["target"]) in eval_keys for r in multi)
    valid_rows = {json.loads(l)["source_row"] for l in (out / "multi/validation/validation.jsonl").read_text().splitlines()}
    assert not valid_rows & {r["source_row"] for r in multi}
    for r in multi + single:
        assert math_grader.grade_countdown(r["generated_solution"],
                                           math_grader.countdown_gold(r["nums"], r["target"]))["correct"]


# ---- launcher ---------------------------------------------------------------------------------------------------
def test_run_countdown_sft_plan(tmp_path):
    env = dict(os.environ, DRY_RUN="1", OUT_ROOT=str(tmp_path))
    out = subprocess.run(["bash", "ladder/sft/countdown/run_countdown_sft.sh"], cwd=REPO, env=env, check=True,
                         capture_output=True, text=True).stdout
    chains = [line.split(" -> ")[1].split(" ")[0] for line in out.splitlines() if line.startswith("== ")]
    names = [os.path.basename(c) for c in chains]
    assert len(names) == 8 == len(set(names))
    for v in ("multi", "single"):
        for b in ("", "_B_rev_d0.02"):
            assert f"llama3_r1_muon_lr2.8e-3_tpp50_sft_cd50k_{v}_ep3{b}" in names
            assert f"llama3_r1_muon_lr2.8e-3_sfn_d0.02_tpp50_sft_cd50k_{v}_ep3{b}" in names
    pre = [("pre dry" in line) for line in out.splitlines() if line.startswith("   train")]
    assert pre == [True, True] + [False] * 6                         # one pre-SFT reference per start
    assert all("sweep dry" in line for line in out.splitlines() if line.startswith("   train"))
    env["DATA_TAG"] = "half50k"
    out = subprocess.run(["bash", "ladder/sft/countdown/run_countdown_sft.sh"], cwd=REPO, env=env, check=True,
                         capture_output=True, text=True).stdout
    names = [os.path.basename(line.split(" -> ")[1].split(" ")[0]) for line in out.splitlines() if line.startswith("== ")]
    assert len(set(names)) == 8 and all("_sft_cdhalf50k_" in n for n in names)
