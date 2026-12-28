"""Qwen replication must preserve SFN controls, target identities and the Llama grid examples."""

import json
import subprocess
from collections import Counter

import pyarrow.parquet as pq
import pytest

from ladder.margin import prepare_qwen3_grid_sft as data
from ladder.margin import run_qwen3_r2_margin_matrix as matrix
from ladder.margin.report_qwen3_r2_margin_matrix import read_scores
from ladder.sft import prepare_sft_data as sft


def test_factorial_graph_and_shell_model_names():
    graph = list(matrix.jobs())
    seen = {}
    for key, parents, env, options in graph:
        assert key not in seen and set(parents) <= seen.keys()
        seen[key] = (parents, env, options)
    env = matrix.environment()
    assert env["CONFIG"] == "qwen3_r2" and env["HEAD"] == "sfn" and env["SFN_WEIGHT"] == "1e-3"
    root = "/fast/public/datasets/megatron_data/qwen3/climbmix_v1_m1"
    assert env["TRAIN_DATA"] == root + "/train_merged"
    assert env["VALID_DATA"] == root + "/val_all/val"
    assert env["TOKENIZER"] == "/fast/public/tokenizers/qwen3"
    assert len(graph) == 121 and len(list(matrix.jobs(True))) == 14
    assert len(seen["plot"][0]) == 56
    names = set()
    for pre in matrix.STAGES:
        for fin in matrix.STAGES:
            pair = pre[0] + "-" + fin[0]
            parents, settings, _ = seen["sft-" + pair]
            assert set(parents) == {"tpp50-" + pre[0], "data"}
            assert seen["eval-" + pair][0] == ["sft-" + pair]
            assert settings["MARGIN_D"] == pre[1] and settings["MARGIN_REVERSE"] == pre[2]
            assert settings["SFT_MARGIN_D"] == fin[1] and settings["SFT_MARGIN_REVERSE"] == fin[2]
            command = 'source ladder/sft/common.sh; echo "$SFT_NAME $SFT_PROTOCOL"'
            actual = subprocess.check_output(["bash", "-ec", command], cwd=matrix.REPO,
                                             env={**env, **settings}, text=True).strip()
            name = matrix.model_name(pre, fin)
            assert actual == name + " B"
            names.add(name)
    assert len(names) == 49


def test_retokenize_same_grid_rows(tmp_path, monkeypatch):
    src, dest = tmp_path / "old", tmp_path / "new"
    src.mkdir()
    dest.mkdir()
    rows = [("prefix1","path1"), ("prefix1","path2"), ("prefix2","countdown")]
    prompts, responses = zip(*rows)
    orders, stats = sft.plan([9,9,15], [""]*3, [3]*3, epochs=3, seed=42, seq_len=64, dp_sizes=[4])
    stats["prompt_template"] = sft.PROMPT_TEMPLATE
    (src/"stats.json").write_text(json.dumps(stats))
    sft.write_parquet(str(src/"train.parquet"), [{}]*3, prompts, responses, orders)

    class Tokenizer:
        name_or_path = "toy-qwen"
        eos_token_id = 25

        def __call__(self, batch, **kwargs):
            return {"input_ids":[list(x.encode()) for x in batch]}

    monkeypatch.setattr(sft, "megatron_check", lambda *args: None)
    data.prepare_split(src, dest, "train", Tokenizer(), Counter(rows[:2]))
    assert pq.read_table(src/"train.parquet").equals(pq.read_table(dest/"train.parquet"))
    new = json.loads((dest/"stats.json").read_text())
    assert new["rows_out"] == 9 and new["tokenizer"] == "toy-qwen"
    assert new["supervised_tokens_per_epoch"] == sum(len(txt)+1 for txt in responses)
    shuffled = tmp_path / "new-seed"
    shuffled.mkdir()
    data.prepare_split(src, shuffled, "train", Tokenizer(), Counter(rows[:2]), order_seed=2345)
    table = pq.read_table(shuffled / "train.parquet").to_pylist()
    assert [(r["sample_id"], r["epoch"]) for r in table] == [
        (i, epoch) for epoch in range(3) for i in sft.epoch_order(len(rows), 2345, epoch)
    ]
    assert [(r["prompt"], r["response"]) for r in table] == [rows[r["sample_id"]] for r in table]
    assert json.loads((shuffled / "stats.json").read_text())["seed"] == 2345
    with pytest.raises(ValueError, match="grid demonstrations"):
        data.prepare_split(src, dest, "train", Tokenizer(), Counter([("missing","path")]))


def test_reject_scores_from_another_model(tmp_path):
    folder = tmp_path/"run"/"iter_9_countdown_multi_T0.6"
    folder.mkdir(parents=True)
    r = dict(tasks=["countdown_multi"], num_samples=64, seed=1234, max_problems=0, top_p=0.95,
             temperature=0.6, greedy=True, model="/unrelated/hf/iter_9")
    (folder/"summary.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="checkpoint"):
        read_scores(tmp_path, "run", "iter_9", r["tasks"], "0.6")
