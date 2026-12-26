"""CPU checks of frozen interventions, teacher selection and training transport."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ladder.DAHC.dense import probe, run
from ladder.DAHC.ticket import experiment as exp
from ladder.DAHC.ticket import p1_mean, pretrain, report, submit
from ladder.DAHC.ticket.probe import evaluate, measure


def test_fallback_and_orientation():
    # Destination 0 reads source 2. Both tokens have a non-bijective argmax
    # in the second site, so use the nearest permutation of its mean.
    h = np.eye(3)[:, [2, 0, 1]]
    data = dict(
        mean=[h, h],
        counts=[[0] * 27 for _ in range(2)],
        sharp_counts=[[0] * 27 for _ in range(2)],
        tokens=2,
    )
    data["counts"][0][11] = 2
    data["counts"][1][0] = 2
    plan = exp.calibrate(data)
    assert [r["permutation"] for r in plan["stats"]] == ["201", "-"]
    np.testing.assert_equal(plan["matrices"]["matched"], [h, h])
    assert exp.cases("p0", plan["stats"])["permutation.identity"] == ("identity", [0])


@pytest.mark.parametrize("qwen,n", [(False, 4), (True, 3)])
def test_probe(tmp_path, qwen, n, monkeypatch):
    pytest.importorskip("transformers")
    from ladder.export.hf_mhc.modeling_ladder_mhc import LadderMHCConfig, LadderMHCForCausalLM

    torch.manual_seed(12)
    cfg = LadderMHCConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mhc_layer_widths=[n] * 2,
        qk_layernorm=qwen,
    )
    model = LadderMHCForCausalLM(cfg).eval().requires_grad_(False)
    for hc in probe.connections(model):
        hc.bias.normal_()
        hc.mapping_weight.normal_(std=0.05)
        hc.alpha_res.fill_(0.8)
    blocks = torch.randint(64, (4, 10))
    base = run.score(model, blocks, 2)
    perm = torch.eye(n).roll(1, 0).repeat(4, 1, 1)
    assert evaluate(model, blocks, 2, perm, [0]) == pytest.approx(base.tolist(), abs=2e-5)
    # A zero mapping at the last site erases the incoming residual.
    assert not np.allclose(evaluate(model, blocks, 2, 0 * perm, [3]), base)
    assert not any(hasattr(h, "_probe_read") for h in probe.connections(model))
    root = tmp_path
    tag = exp.key("qwen3" if qwen else "llama3", n, 1234)
    tmp_path = root / "probe" / tag
    tmp_path.mkdir(parents=True)
    meta = dict(width=n, seed=1234)
    p0 = measure(model, "p0", blocks[:2], blocks[2:], 2, tmp_path, meta)
    p1 = measure(model, "p1", blocks[:2], blocks[2:], 2, tmp_path, meta)
    assert len(p0) == 37 and len(p1) == 5
    assert p0["original"] == p1["original"]
    assert p1["s03"]["sites"] == [3]
    assert p1["s00"]["delta"] == pytest.approx(0, abs=2e-5)
    assert p1 == measure(model, "p1", blocks[:2], blocks[2:], 2, tmp_path, meta)
    before = {p: exp.digest(p) for p in tmp_path.rglob("*.json")}
    calls = []

    def record(model, blocks, batch, matrices, sites):
        calls.append(sites)
        return evaluate(model, blocks, batch, matrices, sites)

    monkeypatch.setattr(p1_mean.probe, "evaluate", record)
    results = p1_mean.measure(model, blocks[2:], 2, tmp_path)
    assert calls == [[], [0], [1], [2], [3]]
    assert all(exp.digest(k) == v for k, v in before.items())
    means = json.loads((tmp_path / "calibration.json").read_text())["matrices"]["mean"]
    for i in range(4):
        name = f"s{i:02d}"
        row = results[name]
        soft = evaluate(model, blocks[2:], 2, torch.tensor(means), [i])
        hard = json.loads((tmp_path / "p1" / f"{name}.json").read_text())["nll"]
        assert row["mean_nll"] == pytest.approx(np.mean(soft))
        assert row["matched_minus_original"] == p1[name]["delta"]
        assert row["mean_minus_original"] + row["matched_minus_mean"] == pytest.approx(
            p1[name]["delta"]
        )
        diff = np.array(hard) - soft
        # For two validation blocks, the 95% bootstrap interval spans both observed differences.
        assert row["matched_minus_mean_lo"] == pytest.approx(diff.min())
        assert row["matched_minus_mean_hi"] == pytest.approx(diff.max())
    calls.clear()
    (tmp_path / "p1-mean/results.json").unlink()
    (tmp_path / "p1-mean/s02.json").unlink()
    assert p1_mean.measure(model, blocks[2:], 2, tmp_path) == results
    assert calls == [[], [2]]
    with pytest.raises(ValueError, match="Original NLL"):
        p1_mean.measure(model, blocks[2:].flip(0), 2, tmp_path)
    assert torch.equal(base, run.score(model, blocks, 2))
    for phase, size in (("p0", 37), ("p1", 4), ("p1-mean", 4)):
        rows = list(report.frozen(root, phase))
        assert len(rows) == size
        report.write_csv(root / f"{phase}.csv", rows)
        if not qwen:
            pytest.importorskip("matplotlib")
            report.plot(phase, tag, rows, root / f"{phase}.png")
    if not qwen:
        monkeypatch.setattr(sys, "argv", ["report", "p1-mean", "--root", str(root)])
        report.main()
        assert (root / "reports/p1-mean_overview.png").stat().st_size > 0
    old = tmp_path / "p1/s01.json"
    data = json.loads(old.read_text())
    data["nll"][0] += 1.0
    run.save(old, data)
    with pytest.raises(ValueError, match="Changed P1 losses"):
        p1_mean.measure(model, blocks[2:], 2, tmp_path)
    with pytest.raises(ValueError, match="Changed"):
        measure(model, "p1", blocks[:2], blocks[2:], 2, tmp_path, dict(meta, seed=42))


def test_teacher_selection(tmp_path, monkeypatch):
    teachers = {}
    for i, seed in enumerate(exp.SEEDS, start=1):
        tag = exp.key("llama3", 4, seed)
        d = tmp_path / "probe" / tag
        (d / "p0").mkdir(parents=True)
        run.save(
            d / "manifest.json",
            dict(tag=tag, seed=seed, family="llama3", width=4, stage_size="full", iteration=55000),
        )
        perm = np.roll(np.arange(4), i)
        teachers[seed] = np.tile(np.eye(4)[:, perm], (40, 1, 1))
        counts = np.zeros((40, 4**4), dtype=int)
        counts[:, sum(int(src) * 4**j for j, src in enumerate(perm))] = 2
        cal = exp.calibrate(dict(mean=teachers[seed], counts=counts, sharp_counts=counts, tokens=2))
        run.save(d / "calibration.json", cal)
        run.save(
            d / "p0/results.json",
            dict(
                manifest=exp.digest(d / "manifest.json"),
                calibration=exp.digest(d / "calibration.json"),
                results={name: {} for name in exp.cases("p0", cal["stats"])},
            ),
        )
    for seed in exp.SEEDS:
        for arm in ("matched", "cross", "static", "dynamic"):
            spec = exp.training_spec(tmp_path, "llama3", 4, seed, arm)
            source = seed if arm != "cross" else sum(exp.SEEDS) - seed
            assert spec["teacher"] == exp.key("llama3", 4, source)
            np.testing.assert_array_equal(spec["matrices"], teachers[source])
    calls = []

    def fake_slurm(cmd, text, env=None):
        if cmd[0] == "squeue":
            return "ht-llama3_n4_is5678-cross-20\n"
        assert cmd[0] == "sbatch" and env["CHAIN"] == "ladder/DAHC/ticket/train.sh"
        assert "DRY_RUN" not in env
        name = cmd[cmd.index("-J") + 1]
        ticket = tmp_path / "train" / name / "ticket.json"
        assert env["TICKET_SHA256"] == exp.digest(ticket)
        calls.append(name)
        return "99\n"

    other = tmp_path / "train/ht-llama3_n4_is5678-cross-20"
    other.mkdir(parents=True)
    run.save(other / "ticket.json", exp.training_spec(tmp_path, "llama3", 4, 5678, "cross"))
    monkeypatch.setattr(submit.subprocess, "check_output", fake_slurm)
    monkeypatch.setenv("USER", "test")
    monkeypatch.setenv("DRY_RUN", "1")
    monkeypatch.setattr(
        sys, "argv", ["submit", "p2", "--root", str(tmp_path), "--arm", "cross", "--submit"]
    )
    monkeypatch.chdir(tmp_path)
    submit.main()
    assert calls == ["ht-llama3_n4_is1234-cross-20"]
    (tmp_path / "train" / calls[0] / "done").touch()
    submit.main()
    assert len(calls) == 1
    done = json.loads((d / "p0/results.json").read_text())
    del done["results"]["all.mean"]
    run.save(d / "p0/results.json", done)
    with pytest.raises(ValueError, match="Incomplete P0"):
        exp.training_spec(tmp_path, "llama3", 4, 5678, "matched")
    run.save(d / "calibration.json", {})
    with pytest.raises(ValueError, match="Modified"):
        exp.training_spec(tmp_path, "llama3", 4, 5678, "matched")


def test_teacher_free_check(tmp_path, monkeypatch, capsys):
    spec = exp.training_spec(tmp_path, "llama3", 4, 5678, "learnable_static")
    assert spec["mode"] == "learnable_static"
    assert spec["teacher"] is spec["matrices"] is spec["calibration"] is None
    monkeypatch.setattr(
        sys,
        "argv",
        ["submit", "p3", "--arm", "learnable_static", "--root", str(tmp_path), "--check"],
    )
    monkeypatch.setattr(submit.subprocess, "check_output", lambda *a, **kw: pytest.fail("Slurm"))
    submit.main()
    assert "Checked 2 jobs" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "arm,budget,exits",
    [
        ("original", "20", [8800, 11000]),
        ("mean", "50", [22000, 27500]),
        ("dynamic", "100", [None]),
        ("learnable_static", "smoke", [10, 20]),
    ],
)
def test_train_chain(tmp_path, arm, budget, exits):
    env = dict(os.environ, CHAIN="ladder/DAHC/ticket/train.sh", DRY_RUN="1", NNODES="2")
    for name in list(env):
        if name.startswith("SLURM_"):
            del env[name]
    out = subprocess.check_output(
        ["bash", "ladder/launch/chain.sbatch", "llama3", "4", "5678", arm, budget, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        text=True,
    )
    cmds = [
        shlex.split(s) for s in out.splitlines() if s.startswith("-m ladder.DAHC.ticket.pretrain ")
    ]
    assert len(cmds) == len(exits)
    for i, (cmd, stop) in enumerate(zip(cmds, exits)):
        for flag, expected in [
            ("--seed", "1234"),
            ("--init-seed", "5678"),
            ("--optimizer", "muon"),
            ("--mhc-num-residual-streams", "4"),
            ("--global-batch-size", "256"),
        ]:
            assert cmd[cmd.index(flag) + 1] == expected
        assert "--use-fused-mhc" not in cmd
        assert ("--mhc-ticket-path" in cmd) == (arm != "original")
        assert ("--exit-on-missing-checkpoint" in cmd) == (i == 1)
        if stop is not None:
            assert cmd[cmd.index("--exit-interval") + 1] == str(stop)
        else:
            assert "--exit-interval" not in cmd
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("mode", ["fixed", "mean", "static", "dynamic", "learnable_static"])
def test_train_transport(tmp_path, mode, n):
    try:
        from megatron.core.transformer.hyper_connection import (
            HyperConnectionModule,
            native_h_post_bda,
        )
        from megatron.core.transformer.mhc_ticket import apply_ticket
        from megatron.core.transformer.transformer_config import TransformerConfig

        path = tmp_path / "ticket.json"
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            enable_mhc_connections=True,
            mhc_num_residual_streams=n,
            mhc_ticket_path=str(path),
            use_fused_mhc=False,
        )
    except ModuleNotFoundError as error:
        if error.name == "triton":
            pytest.skip("Megatron imports GPU-only MoE and SSM modules")
        raise
    matrix = torch.eye(n).roll(1, 0)
    if mode == "mean":
        matrix = 0.6 * matrix + 0.4 / n
    doc = dict(format="hres-ticket-v1", depth=1, width=n, mode=mode, matrices=[matrix.tolist()] * 2)
    if mode == "learnable_static":
        doc["matrices"] = None
    run.save(path, doc)
    hc = HyperConnectionModule(cfg, 1)
    layer = SimpleNamespace(
        layer_number=1,
        self_attention_hyper_connection=hc,
        mlp_hyper_connection=HyperConnectionModule(cfg, 1),
    )
    x = torch.randn(5, 2, n * 8, requires_grad=True)
    proj, r = hc._projection_and_get_norm(x)
    old_pre, old_post, _ = hc._compute_h(proj, r)
    state = torch.get_rng_state()
    apply_ticket([layer], cfg)
    assert torch.equal(state, torch.get_rng_state())
    assert "alpha_res" not in dict(hc.named_parameters())
    assert hc.mapping_proj.weight.shape == (2 * n + int(mode == "dynamic"), n * 8)
    pre, post, h = hc.compute_mappings(x)
    torch.testing.assert_close(pre, old_pre)
    torch.testing.assert_close(post, old_post)
    target = matrix if mode in ("fixed", "mean") else 0.5 * matrix + 0.5 / n
    if mode == "learnable_static":
        target = torch.full_like(matrix, 1 / n)
    torch.testing.assert_close(h, target.expand_as(h))
    assert h.requires_grad == (mode in ("static", "dynamic", "learnable_static"))
    streams = x.view(5, 2, n, 8)
    branch = torch.randn_like(streams[:, :, 0, :])
    y = native_h_post_bda(h, streams, post, branch, None)
    expected = torch.einsum("ij,sbic->sbjc", target, streams) + post.unsqueeze(
        -1
    ) * branch.unsqueeze(2)
    torch.testing.assert_close(y, expected)
    loss = pre.sum() + y.square().sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in hc.parameters())
    if mode in ("static", "dynamic"):
        assert hc.ticket_logit.grad.abs().item() > 0
    if mode == "dynamic":
        assert hc.mapping_proj.weight.grad[-1].norm() > 0
        with torch.no_grad():
            hc.mapping_proj.weight[-1].fill_(1)
        assert hc.compute_mappings(x)[2][..., 0, 0].std() > 0
    if mode == "learnable_static":
        assert "ticket_matrix" not in hc.state_dict()
        assert hc.bias[2 * n :].count_nonzero() == 0
        assert hc.bias.grad[2 * n :].norm() > 0
        torch.optim.AdamW(hc.parameters(), lr=1e-2).step()
        updated = hc.compute_mappings(x)[2]
        assert not torch.allclose(h, updated)
        torch.testing.assert_close(updated, updated[0, 0].expand_as(updated))
        for axis in (-1, -2):
            torch.testing.assert_close(updated.sum(axis), torch.ones_like(pre))
    else:
        assert torch.equal(hc.ticket_matrix, matrix)
        assert "ticket_matrix" in hc.state_dict()
    restored = HyperConnectionModule(cfg, 1)
    layer.self_attention_hyper_connection = restored
    layer.mlp_hyper_connection = HyperConnectionModule(cfg, 1)
    apply_ticket([layer], cfg)
    restored.load_state_dict(hc.state_dict(), strict=True)
    torch.testing.assert_close(restored.compute_mappings(x), hc.compute_mappings(x))
    model = torch.nn.Module()
    model.self_attention_hyper_connection = restored
    model.mlp_hyper_connection = layer.mlp_hyper_connection
    path = tmp_path / "diagnostics/main/train_0000000.json"
    state = torch.get_rng_state()
    outputs = pretrain.snapshot(model, lambda: [m(x) for m in model.children()], path, 0)
    assert torch.equal(state, torch.get_rng_state())
    assert not any(m._forward_hooks for m in model.children())
    assert outputs[0][0].requires_grad
    attn, mlp = json.loads(path.read_text())["sites"]
    assert 0 < attn["difference_energy"] < 1
    np.testing.assert_allclose(attn["mean"], outputs[0][1].detach().mean((0, 1)), atol=1e-6)
    if mode in ("static", "dynamic"):
        assert mlp["alpha_mean"] == pytest.approx(0.5)
        assert mlp["alpha_std"] == pytest.approx(0, abs=1e-6)
        if mode == "dynamic":
            assert attn["alpha_std"] > 0
    else:
        assert "alpha_mean" not in attn
    cfg.use_fused_mhc = True
    with pytest.raises(ValueError, match="native uniform"):
        cfg.__post_init__()


def test_endpoints(tmp_path):
    for arm, loss in [
        ("matched", 2.5),
        ("cross", 2.55),
        ("mean", 2.51),
        ("learnable_static", 2.49),
    ]:
        d = tmp_path / f"train/ht-llama3_n4_is1234-{arm}-20"
        d.mkdir(parents=True)
        (d / "done").write_text("56 tpp20 11000")
        run.save(d / "ticket.json", dict(family="llama3", width=4, seed=1234, arm=arm))
        (d / "test-tpp20-56.1.out").write_text(
            "== llama3_r2 + muon_mhc4: N_eff 586927360, 1048576 tokens/iter, warmup 500, LR 2e-3\n"
            "== run /abc, mode branch (tpp20), target iteration 11000\n"
            " iteration 10500/ 55000 | elapsed time per iteration (ms): 500.0 |"
            " learning rate: 1e-3 | lm loss: 3.3 | grad norm: 0.7 |\n"
            " validation loss at iteration 10500 | lm loss value: 3.1\n"
            f" validation-all loss at iteration 11000 | lm loss value: {loss}\n"
            " validation-science loss at iteration 11000 | lm loss value: 2.2\n"
        )
    rows = {r["arm"]: r for r in report.training(tmp_path, 20)}
    assert rows["cross"]["vs_matched"] == pytest.approx(0.05)
    assert rows["matched"]["vs_original"] is None
    assert rows["learnable_static"]["vs_mean"] == pytest.approx(-0.02)
    series = list(report.curves(tmp_path, 20))
    assert len(series) == 8
    assert series[0]["grad_norm"] == 0.7 and series[0]["tokens_per_s"] == 2097152
    assert series[0]["train_loss"] == 3.3 and series[0]["valid_loss"] == 3.1
    assert series[1]["valid_loss"] == 2.55
    path = d / "diagnostics/main/valid_0000500.json"
    path.parent.mkdir(parents=True)
    sample = dict(tokens=128, sharpness=0.4, token_rms=0, difference_energy=0.1)
    run.save(path, dict(iteration=500, sites=[sample, sample]))
    attn, mlp = list(report.diagnostics(tmp_path, 20))
    assert attn["step"] == 500 and attn["split"] == "valid"
    assert mlp["site"] == 1 and mlp["alpha_mean"] is None
    assert list(report.training(tmp_path, 50)) == []


@pytest.mark.parametrize(
    "phase,num_jobs", [("p0", 6), ("p1", 6), ("p1-mean", 6), ("p2", 14), ("p3", 6)]
)
def test_default_plan(tmp_path, phase, num_jobs):
    args = SimpleNamespace(
        stage=phase,
        root=tmp_path,
        smoke=False,
        budget=20,
        family=None,
        width=None,
        seed=None,
        arm=None,
    )
    jobs = list(submit.plan(args))
    assert len({j[0] for j in jobs}) == len(jobs) == num_jobs
    for name, target, cmd, *_ in jobs:
        if phase in ("p0", "p1", "p1-mean"):
            assert target.parent.name == phase
            assert "--qos=polaris_idle" in cmd and "--gpus-per-node=1" in cmd
            assert target.name == "results.json"
        else:
            assert "--qos=polaris_std_zhuangxinlin" in cmd and "-N2" in cmd
            assert target == tmp_path / "train" / name / "done"


def test_mean_prior_required(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    args = SimpleNamespace(
        stage="p1-mean",
        root=tmp_path,
        smoke=True,
        budget=20,
        family=["llama3"],
        width=[4],
        seed=[1234],
        arm=None,
    )
    (job,) = submit.plan(args)
    hf = tmp_path / "ckpts/runs" / exp.export_dir("llama3", 4, 1234)
    hf.mkdir(parents=True)
    (hf / "model.safetensors").touch()
    assert (
        job[1].relative_to(tmp_path).as_posix()
        == "smoke/probe/llama3_n4_is1234/p1-mean/results.json"
    )
    with pytest.raises(ValueError, match="Complete P1 first"):
        submit.prepare(args, job)
    prior = job[1].parents[1] / "p1/results.json"
    prior.parent.mkdir(parents=True)
    prior.touch()
    submit.prepare(args, job)


def test_mean_relocated_checkout(tmp_path):
    # Distinguish both probe.py files even with a new checkout prefix.
    repo = tmp_path / "new"
    hf = tmp_path / "hf"
    hf.mkdir()
    hashes = {}
    for name in ("config.json", "model.safetensors", "export_meta.json"):
        (hf / name).write_text(name)
        hashes[str(hf / name)] = exp.digest(hf / name)
    for path in (
        "DAHC/dense/run.py",
        "DAHC/dense/probe.py",
        "DAHC/dense/hres.py",
        "DAHC/dense/hres_report.py",
        "DAHC/ticket/probe.py",
        "DAHC/ticket/experiment.py",
        "export/hf_mhc/configuration_ladder_mhc.py",
        "export/hf_mhc/modeling_ladder_mhc.py",
    ):
        file = repo / "ladder" / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(path)
        hashes[f"/old/ladder/{path}"] = exp.digest(file)
    p1_mean.check_hashes(hashes, repo, hf)
    (repo / "ladder/DAHC/ticket/probe.py").write_text("changed")
    with pytest.raises(ValueError, match="probe code changed"):
        p1_mean.check_hashes(hashes, repo, hf)
