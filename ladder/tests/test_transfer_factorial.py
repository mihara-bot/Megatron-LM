"""CPU regressions for data/solution isolation and matched R2 training budgets."""

import json
from collections import Counter

import pytest

from ladder.margin.prepare_transfer_sources import file_hash, grid_examples, grid_rows, write_jsonl
from ladder.sft import prepare_sft_data as sft
from ladder.sft.eval.prepare_margin_transfer import shortest_paths


def test_frozen_grid_splits_and_targets():
    used = set()
    fresh = grid_rows(16, 1234, used)
    train = grid_rows(32, 1235, used)
    assert len(used) == len(fresh) + len(train)
    assert fresh == grid_rows(16, 1234, set())
    strata = Counter(
        next(n for n in (7, 15, 23, 32) if len(d["shortest_paths"]) <= n) for d in train
    )
    assert set(strata.values()) == {8}
    targets = list(grid_examples(train))
    for i, doc in enumerate(train):
        a, b = targets[2 * i : 2 * i + 2]
        paths = [r["generated_solution"].split(r"\boxed{")[-1][:-2] for r in (a, b)]
        assert a["id"] == b["id"] == doc["id"] and paths[0] != paths[1]
        assert set(paths).issubset(shortest_paths(doc["grid"]))


def test_packed_mixes_share_slots_order_and_consumed_budget(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from ladder.margin.prepare_transfer_mixes import build

    base, bundle, held, out = [tmp_path / k for k in ("base", "sources", "held", "out")]
    base.mkdir()
    bundle.mkdir()
    held.mkdir()
    for split in ("test", "pilot"):
        (held / split).mkdir()
        write_jsonl(held / split / "harp_multi.jsonl", [dict(id=split, problem="held " + split)])
    n = 1250  # three epochs leave a partial last global batch
    answers = ["x" * (32 + i % 40) for i in range(n)]
    full = [len(r) + 2 for r in answers]
    orders, stats = sft.plan(full, [""] * n, [1] * n, epochs=3, seed=42, seq_len=4096, dp_sizes=[4])
    sft.write_parquet(str(base / "train.parquet"), [{}] * n, ["?"] * n, answers, orders)
    stats.update(prompt_template=sft.PROMPT_TEMPLATE, tokenizer="fixture", eos_token_id=0)
    (base / "stats.json").write_text(json.dumps(stats))
    (base / "mix_manifest.json").write_text(json.dumps({"train": {"omi2": 750, "countdown": 500}}))
    for f in ("valid.parquet", "valid_stats.json"):
        (base / f).touch()
    for task in ("grid", "harp"):
        docs = [
            dict(id=i, problem=f"{task} {i}", generated_solution=label * length)
            for i in range(4)
            for label, length in (("a", 35 + i), ("b", 45 + i))
        ]
        write_jsonl(bundle / (task + ".jsonl"), docs)
    manifest = {"held_out": {}, "files": {p.name: file_hash(p) for p in bundle.glob("*.jsonl")}}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    tokenize = lambda texts: [list(t) for t in texts]
    build(base, bundle, held, out, tokenize)
    build(base, bundle, held, out, tokenize)
    original = pq.read_table(base / "train.parquet").to_pylist()
    masks = {}
    for arm in ("grid", "harp", "both"):
        result = pq.read_table(out / arm / "train.parquet").to_pylist()
        assert len(original) == len(result) == 3 * n
        changed = {}
        for old, new in zip(original, result):
            assert (old["sample_id"], old["epoch"]) == (new["sample_id"], new["epoch"])
            if old != new:
                changed[(new["sample_id"], new["epoch"])] = (new["prompt"], new["response"])
        masks[arm] = changed
        used = 312 * (len(result) // 312)
        actual = sum(len(row["response"]) + 1 for row in result[:used])
        meta = json.loads((out / arm / "stats.json").read_text())
        assert actual == meta["supervised_tokens_in_run"]
        assert actual == pytest.approx(
            sum(len(r["response"]) + 1 for r in original[:used]), rel=0.001
        )
    assert len(masks["grid"]) == 3 * 8 and len(masks["harp"]) == 3 * 8 * 4
    assert masks["grid"].keys().isdisjoint(masks["harp"])
    assert masks["both"] == {**masks["grid"], **masks["harp"]}
    with (bundle / "harp.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Frozen data changed"):
        build(base, bundle, held, out, tokenize)
