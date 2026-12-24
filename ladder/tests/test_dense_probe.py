"""CPU tests of the dense DA-mHC probe, including real tiny ladder HF exports."""

import struct

import pytest

torch = pytest.importorskip("torch")
from ladder.DAHC.dense.probe import (
    Calibration,
    allocate,
    compress,
    connections,
    future_gram,
    instrument,
    intervention,
    projectors,
    schedules,
)
from ladder.DAHC.dense.report import collect
from ladder.DAHC.dense.run import inputs, load_model, run, score


@pytest.mark.parametrize("n", [3, 4])
def test_contrast_drop(n):
    m = torch.diag(torch.arange(1, n + 1, dtype=torch.double))
    p, e = projectors(m)
    assert torch.linalg.matrix_rank(p) == n - 1
    torch.testing.assert_close(p @ p, p)
    # The discarded energy is the least contrast eigenvalue.
    torch.testing.assert_close(((torch.eye(n) - p) * m).sum(), e[0])
    x = torch.randn(2, 5, 8 * n)
    y = compress(x, p.float())
    torch.testing.assert_close(x.view(2, 5, n, 8).mean(2), y.view(2, 5, n, 8).mean(2))
    torch.testing.assert_close(compress(y, p.float()), y)


def test_reader_uses_next_write_and_transport_orientation():
    h = torch.eye(3, dtype=torch.double).repeat(3, 1, 1)
    h[1] = h[1][[1, 2, 0]]
    r = torch.eye(3, dtype=torch.double)
    u = torch.full((3, 3), 1 / 9, dtype=torch.double)
    obs = future_gram(r, h)
    torch.testing.assert_close(obs[-1], u)
    torch.testing.assert_close(obs[1], u + torch.outer(r[2], r[2]))
    torch.testing.assert_close(obs[0], u + 2 * torch.outer(r[1], r[1]))


@pytest.mark.parametrize("depth", [20, 28])
def test_budget_and_sites(depth):
    plan = schedules(depth, 4, ["point", "layer", "window", "layout"])
    assert plan["layer.2"] == (4, 5)
    assert plan["window.1"] == tuple(range(2, 2 + depth // 2))
    for layout in ("front", "middle", "back", "spread"):
        assert len(plan["layout." + layout]) == 3 * depth // 2
    assert [j for j in range(depth) if 2 * j not in plan["layout.spread"]] == list(
        range(1, depth, 4)
    )
    assert plan["layout.back"] == tuple(range(3 * depth // 2))
    assert plan["layout.middle"] == tuple(range(depth)) + tuple(range(3 * depth // 2, depth * 2))


def test_data(tmp_path):
    import numpy as np

    train, valid = tmp_path / "train", tmp_path / "valid"
    for j, p in enumerate((train, valid)):
        p.with_suffix(".idx").write_bytes(struct.pack("<9sQB", b"MMIDIDX\0\0", 1, 4))
        (np.arange(200, dtype="<i4") + 500 * j).tofile(p.with_suffix(".bin"))
    cal, test, m = inputs(train, valid, 3, 7, 8, 123)
    assert cal.max() < 500 <= test.min() and test.shape == (7, 9)
    assert len(set(m["heldout"]["offsets"])) == 7
    assert inputs(train, valid, 3, 7, 8, 123)[2] == m
    with pytest.raises(ValueError, match="distinct"):
        inputs(train, train, 3, 7, 8, 123)


@pytest.mark.parametrize("qwen,n", [(True, 4), (False, 3)])
def test_tiny_export(tmp_path, qwen, n):
    pytest.importorskip("transformers")
    from ladder.export.hf_mhc.modeling_ladder_mhc import LadderMHCConfig, LadderMHCForCausalLM

    torch.manual_seed(123)
    config = LadderMHCConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mhc_layer_widths=[n] * 4,
        qk_layernorm=qwen,
    )
    ref = LadderMHCForCausalLM(config).eval().requires_grad_(False)
    for hc in connections(ref):
        hc.bias.normal_(std=0.9)
        hc.mapping_weight.normal_(std=0.05)
        for param in (hc.alpha_pre, hc.alpha_post, hc.alpha_res):
            param.fill_(0.5)
    ref.save_pretrained(tmp_path / "hf")
    model = load_model(tmp_path / "hf", "cpu")
    cal, test = torch.randint(64, (3, 9)), torch.randint(64, (3, 9))
    logits = ref(input_ids=test[:, :-1], use_cache=False).logits
    original = (
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), test[:, 1:].flatten(), reduction="none"
        )
        .view(3, 8)
        .mean(1)
    )
    torch.testing.assert_close(score(model, test, 2, 5).float(), original)
    observer = Calibration(4, n)
    with instrument(model, observer.read, observer.write):
        model(input_ids=cal[:, :-1])
    stats, mat = observer.fit(24)
    assert len(stats) == 8 and all(1 <= r["effective_rank"] <= n for r in stats)
    assert stats[-1]["visible_energy"] < 1e-12
    with intervention(model, [7], mat["pca"].float()):
        torch.testing.assert_close(score(model, test, 2).float(), original)
    with intervention(model, [2, 3], mat["pca"].float()):
        assert not torch.equal(score(model, test, 2).float(), original)
    with pytest.raises(RuntimeError):
        with instrument(model, writes=observer.write):
            raise RuntimeError("test cleanup")
    assert not any(hasattr(m, "_probe_write") for m in connections(model))
    folder = tmp_path / "run" / "tag"
    folder.mkdir(parents=True)
    meta = dict(
        family="qwen3" if qwen else "llama3",
        init_seed=1234,
        tpp=100,
        length=8,
        seed=123,
        blocks={"heldout": {"offsets": [0, 9, 18]}},
    )

    def evaluate():
        return run(
            model,
            cal,
            test,
            2,
            ["layer", "layout"],
            1,
            folder,
            meta,
            penalty=0.01 if n == 4 else None,
        )

    results = evaluate()
    assert len(results) == (21 if n == 4 else 19) and results["baseline"]["delta"] == 0
    (folder / "layout.front.read.json").unlink()
    assert results == evaluate()
    meta["seed"] = 124
    with pytest.raises(ValueError, match="identity"):
        evaluate()
    summary = tmp_path / "summary.csv"
    with summary.open("w") as f:
        f.write("family,init_seed,tpp,model,val_loss\n")
        for i, k in enumerate(["Front", "Middle", "Back", "Spread"]):
            f.write(f"Qwen3,1234,100,DA-{k},{i+1}\n")
    tables = collect(tmp_path, summary)
    assert len(tables["pairs"]) == 12 and len(tables["sites"]) == 8
    assert len(tables["guided"]) == (8 if n == 4 else 0)
    assert len(tables["ranking"]) == (2 if n == 4 else 0)


def test_layout_budget_and_transition_penalty():
    costs = [5.0, 3.0, -1.0, 4.0, 0.0, 0.0, 0.0, 0.0]
    assert allocate(costs, 2, 0.0) == (0, 3)
    assert allocate(costs, 2, 1.0) == (0, 1)
    assert len(allocate([-1.0] * 20, 5, 0.02)) == 5
    with pytest.raises(ValueError):
        allocate(costs, 9, 0.0)
