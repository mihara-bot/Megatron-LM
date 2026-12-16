"""CPU checks for the paired multiply-add diagnostic."""

import json

import pytest

from ladder.rl import run_zero_countdown_diagnostic as launch
from ladder.rl.zero_countdown import SAMPLES, diagnostic
from ladder.rl.zero_countdown.metrics import read_samples
from ladder.sft.countdown.countdown_solver import solve
from ladder.sft.eval.math_grader import countdown_gold


def test_generated_blocks_and_target_only_policies():
    excluded = {(2, 4, 6)}
    docs = diagnostic.balanced_problems(excluded, blocks=3, max_number=16, max_target=64)
    assert len(docs) == 12
    triples = {tuple(sorted(d["nums"])) for d in docs}
    assert len(triples) == 6 and triples.isdisjoint(excluded)
    for doc in docs:
        assert doc["classes"] == sorted(solve(doc["nums"], doc["target"], integer=False))
        assert len(doc["classes"]) == 1

    for threshold in range(2, 98):
        rows = []
        for doc in docs:
            a, b, c = doc["nums"]
            correct = a * b + c == doc["target"]
            use = doc["target"] >= threshold
            rows.append(
                dict(
                    hits=SAMPLES * int(use and correct),
                    swap_hits=SAMPLES * int(use and not correct),
                    greedy=int(use and correct),
                    greedy_swap=int(use and not correct),
                )
            )
        scores = diagnostic.block_scores(docs, rows)
        assert all(s["balanced"] == s["greedy_balanced"] == 0 for s in scores)
    with pytest.raises(ValueError, match="balanced blocks"):
        diagnostic.balanced_problems(set(), blocks=3, max_number=3)


def test_high_target_shortcut_and_exact_selection(tmp_path):
    # The same formula hits 81 for the first triple and 75 for the second.
    docs = [
        dict(block=0, nums=nums, target=t, num_solutions=1, classes=sorted(solve(nums, t)))
        for nums in ([2, 29, 23], [3, 12, 39])
        for t in (75, 81)
    ]
    path = tmp_path / "samples.jsonl"

    def score(policy):
        with path.open("w") as f:
            for i, d in enumerate(docs):
                a, b, c = d["nums"]
                answer = (
                    rf"\boxed{{{b} * {a} + {c}}}"
                    if policy(a * b + c, d["target"])
                    else r"\boxed{1}"
                )
                for j in range(-1, SAMPLES):
                    obj = dict(
                        task="countdown_test",
                        index=i,
                        sample=j,
                        text=answer,
                        finish_reason="stop",
                        gold=countdown_gold(d["nums"], d["target"]),
                        token_stats=dict(n=10, nll=5),
                    )
                    f.write(json.dumps(obj) + "\n")
        samples = read_samples(path, docs, "countdown_test", True)
        return diagnostic.block_scores(docs, [r.metrics for r in samples], decompose=True)

    shortcut = score(lambda _, t: t == 81)
    exact = score(lambda result, t: result == t)
    assert shortcut[0]["larger_on_target"] == shortcut[0]["smaller_off_target"] == 1
    assert shortcut[0]["smaller_on_target"] == shortcut[0]["larger_off_target"] == 0
    assert shortcut[0]["larger"] == 1 and shortcut[0]["smaller"] == -1
    assert shortcut[0]["balanced"] == 0
    assert exact[0]["balanced"] == exact[0]["greedy_balanced"] == 1
    assert exact[0]["pass1"] == 0.5
    blind = score(lambda result, t: True)[0]
    assert blind["pass1"] == blind["formula_frequency_part"] == 0.5
    assert blind["formula_selection_part"] == blind["other_pass1_part"] == 0
    assert exact[0]["formula_frequency_part"] == exact[0]["formula_selection_part"] == 0.25
    assert exact[0]["other_pass1_part"] == 0
    table = diagnostic.summarize({"d0": (shortcut, shortcut), "f005": (shortcut, exact)})
    (diff,) = [x for x in table if x["metric"] == "balanced" and x["comparison"] == "change_vs"]
    assert diff["control"] == "d0" and diff["estimate_pp"] == 100
    assert diff["lo_pp"] is None
    with pytest.raises(ValueError, match="single-solution"):
        diagnostic.block_scores([dict(docs[0], num_solutions=2), *docs[1:]], [{}] * 4)


def test_preview_and_reject_wrong_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "LOGS", tmp_path / "logs")
    launch.main(["--out-root", str(tmp_path)])
    assert not (tmp_path / "logs").exists()
    model = tmp_path / "rlvr/zero_countdown/contrastive-500/d0/hf/iter_500"
    model.mkdir(parents=True)
    (model / "export_meta.json").write_text(json.dumps({"iteration": 250}))

    def unexpected(*args, **kwargs):
        pytest.fail("Cannot submit with a mismatched iteration")

    monkeypatch.setattr(launch, "submit_jobs", unexpected)
    with pytest.raises(SystemExit) as err:
        launch.main(["--submit", "--out-root", str(tmp_path), "--arms", "d0"])
    assert err.value.code == 2 and not (tmp_path / "logs").exists()


def test_reject_other_question_sets(tmp_path):
    (tmp_path / "test.jsonl").write_text("{}\n" * 512)
    with pytest.raises(ValueError, match="frozen"):
        diagnostic.load_test(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        diagnostic.prepare(tmp_path, [])
    assert (tmp_path / "test.jsonl").read_text() == "{}\n" * 512


def test_reject_changed_sampling_configuration(tmp_path, capsys):
    settings = launch.study_settings(["d0"], tmp_path, tmp_path, tmp_path)
    settings["samples"] = SAMPLES // 2
    (tmp_path / "study.json").write_text(json.dumps(settings))
    with pytest.raises(SystemExit):
        diagnostic.main(["report", "--study", str(tmp_path)])
    assert f"samples={SAMPLES}" in capsys.readouterr().err


def test_reject_changed_generator_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "exclude_triples", lambda paths, paired_splits: set())
    monkeypatch.setattr(diagnostic, "balanced_problems", lambda exclusions: [{}] * 512)
    with pytest.raises(ValueError, match="frozen"):
        diagnostic.prepare(tmp_path, [])
    assert not list(tmp_path.iterdir())
