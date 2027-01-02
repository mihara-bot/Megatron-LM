"""Offline tests for the shared-QoS Qwen3 base evaluation launcher."""

import hashlib
import json
import subprocess

import pytest

from ladder.margin import run_pretrain_data_eval as base


@pytest.fixture(autouse=True)
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "ROOT", tmp_path)
    monkeypatch.setattr(base, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(base, "INDEX", tmp_path / "index.json")
    monkeypatch.chdir(base.REPO)


def test_backfill_submission_and_resume(tmp_path, monkeypatch):
    graph = list(base.jobs())
    commands = {}

    def scheduler(cmd, **kwargs):
        if cmd[0] == "squeue":
            return ""
        if cmd[0] == "sacct":
            return "".join(f"{job}|PENDING\n" for job, _ in commands.values())
        assert cmd[0] == "sbatch"
        name = cmd[cmd.index("-J") + 1]
        assert name not in commands
        job = str(1000 + len(commands))
        commands[name] = job, cmd
        return job

    monkeypatch.setattr(subprocess, "check_output", scheduler)
    for _ in range(2):
        base.submit_jobs(graph, base.environment(), tmp_path, "mdv1-base-", retry_failed=True)
    assert len(commands) == 22
    for name, (_, cmd) in commands.items():
        assert "--qos=polaris_std_shared_scaling_ladder" in cmd
        assert "--kill-on-invalid-dep=yes" in cmd
        if "restore-" in name:
            assert not any("gpus" in opt for opt in cmd)
        else:
            assert "--gpus-per-node=1" in cmd
    for arm in "0FR":
        restore = commands[f"mdv1-base-restore-clean-{arm}"][0]
        assert f"--dependency=afterok:{restore}" in commands[f"mdv1-base-clean-{arm}"][1]
        assert not any("dependency" in opt for opt in commands[f"mdv1-base-clean-{arm}-tpp50"][1])
    assert len({env["MODEL"] for _, _, env, _ in graph if env}) == 19
    assert {k for k, *_ in graph if k.startswith("noise10")} == {"noise10-F"}


def test_pinned_export_and_sanitized_eval(monkeypatch):
    for key in ("TASKS", "TASK_SET", "LIMIT", "NUM_FEWSHOT", "EVAL_DIR", "FORCE", "TOKENIZER"):
        monkeypatch.setenv(key, "stale")
    t = base.Target("rep10", "R", "main")
    env = {**base.environment(), **t.environment(), "DRY_RUN": "1"}
    assert env["TASK_SET"] == "main"
    assert not {"TASKS", "LIMIT", "NUM_FEWSHOT", "EVAL_DIR", "FORCE"}.intersection(env)
    assert len(base.task_names()) == 18
    output = subprocess.check_output(["bash", "ladder/eval/export.sh"], env=env, text=True)
    assert "ITER=22000" in output and "MARGIN_D=0.02 MARGIN_REVERSE=1" in output
    assert "TOKENIZER=/fast/public/tokenizers/qwen3" in output
    assert "qwen3_r2_muon_lr2e-3_sfn_rev_d0.02_rep10/hf/main_iter22000" in output
    assert "tpp50" not in output


def test_clean_main_uses_only_verified_main_archive(monkeypatch):
    t = base.Target("clean", "F", "main")
    root = "ckpts/runs/qwen3_r2_muon_lr2e-3_sfn_d0.02/ckpt"
    files = {f"iter_0022000/__{i}_0.distcp": b"data" for i in range(16)}
    files.update({"iter_0022000/.metadata": b"meta", "latest_checkpointed_iteration.txt": b"22000"})
    records = [
        dict(
            path=f"{root}/main/{k}",
            bytes=len(v),
            sha256=hashlib.sha256(v).hexdigest(),
            mode=0o600,
            mtime_ns=1,
        )
        for k, v in files.items()
    ]
    payload = json.dumps(dict(roots=[root], files=records, directories=[])).encode()
    monkeypatch.setattr(base.omi, "INDEX_B", hashlib.sha256(payload).hexdigest())
    base.INDEX.write_bytes(payload)

    def get(key, dest, *flags, archive):
        if key == "index.json":
            return dest.write_bytes(payload)
        assert archive.endswith("/20261219-B") and key == f"{root}/main/"
        for path, content in files.items():
            (dest / path).parent.mkdir(exist_ok=True)
            (dest / path).write_bytes(content)

    monkeypatch.setattr(base.polaris_archive, "_get", get)
    base.check_archive(t)
    base.restore("F")
    assert t.checkpoint.is_dir()
    assert not (base.ROOT / root).exists()
    assert "restore-clean-F" not in {k for k, *_ in base.jobs()}
    (t.checkpoint / "iter_0022000/__3_0.distcp").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        base.check_checkpoint(t)


def test_clean_tpp50_reuses_export_and_rejects_wrong_result(monkeypatch):
    t = base.Target("clean", "R", "tpp50")
    assert str(t.model).endswith(
        "/ckpts/runs/qwen3_r2_muon_lr2e-3_sfn_rev_d0.02/hf/tpp50_iter27500"
    )
    t.model.mkdir(parents=True)
    (t.model / "model.safetensors").write_bytes(b"model")
    meta = dict(
        source_checkpoint=str(t.checkpoint),
        iteration=27500,
        architecture="Qwen3ForCausalLM",
        lm_head=dict(lm_head_feature_norm="sfn", token_margin=0.02, token_margin_reverse=True),
        validation=dict(passed=True),
    )
    (t.model / "export_meta.json").write_text(json.dumps(meta))
    tasks = base.task_names()
    data = {
        "config": {
            "model": "vllm",
            "model_args": dict(
                pretrained=str(t.model), seed=1234, prefix_token_id=151645, add_bos_token=False
            ),
        },
        "results": {task: {"acc,none": 0.5} for task in tasks},
        "n-shot": {task: 0 for task in tasks},
        "n-samples": {task: dict(original=5, effective=5) for task in tasks},
    }

    def run(cmd, *, check, env):
        assert cmd == ["bash", "ladder/eval/lm_eval.sh"] and check
        assert env["MODEL"] == str(t.model)
        t.result.parent.mkdir(parents=True)
        t.result.write_text(json.dumps(data))

    monkeypatch.setattr(subprocess, "run", run)
    base.evaluate(t, tasks)
    assert t.key not in {k for k, *_ in base.jobs()}
    data["results"].pop("piqa")
    t.result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="piqa"):
        base.evaluate(t, tasks)


@pytest.mark.parametrize("condition", ["rep2", "randdoc5", "randdoc10", "randdoc20", "randdoc30"])
def test_all_ready_never_uses_intermediate_steps(condition):
    t = base.Target(condition, "R", "main")
    t.checkpoint.mkdir(parents=True)
    marker = t.checkpoint / "latest_checkpointed_iteration.txt"
    marker.write_text("19800")
    assert t.key not in {k for k, *_ in base.jobs(all_ready=True)}
    assert not list(base.jobs(random_docs=True))
    marker.write_text("22000")
    assert t.key in {k for k, *_ in base.jobs(all_ready=True)}
    assert t.key not in {k for k, *_ in base.jobs()}
    expected = [] if condition == "rep2" else [t.key]
    assert [k for k, *_ in base.jobs(random_docs=True)] == expected
