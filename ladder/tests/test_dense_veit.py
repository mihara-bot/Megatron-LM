"""CPU checks for the dense Veit backward decomposition."""

import itertools
import json
import math
from collections import defaultdict

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from ladder.DAHC.dense.probe import connections
from ladder.DAHC.dense.report import collect_veit
from ladder.DAHC.dense.run import save
from ladder.DAHC.dense.veit import digest, head_vjp, measure, path_stats, routes, summarize
from ladder.export.hf_mhc.modeling_ladder_mhc import LadderMHCConfig, LadderMHCForCausalLM


def tiny(qwen):
    torch.manual_seed(21)
    cfg = LadderMHCConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        mhc_layer_widths=[4 if qwen else 3] * 2,
        qk_layernorm=qwen,
    )
    model = LadderMHCForCausalLM(cfg).eval().requires_grad_(False)
    for hc in connections(model):
        hc.mapping_weight.normal_(std=0.1)
        hc.bias.normal_()
        for p in (hc.alpha_pre, hc.alpha_res, hc.alpha_post):
            p.fill_(0.7)
    return model


@pytest.mark.parametrize("qwen", [False, True])
def test_decomposition(qwen):
    model = tiny(qwen)
    tokens = torch.randint(32, (1, 8))
    x = model.model.embed_tokens(tokens[:, :-1]).detach().requires_grad_(True)
    hidden = model.model(inputs_embeds=x, use_cache=False).last_hidden_state
    expected = torch.nn.functional.cross_entropy(model.lm_head(hidden)[0], tokens[0, 1:])
    ref = torch.autograd.grad(expected, x)[0]

    with routes(model) as modes:
        h = model.model(inputs_embeds=x, use_cache=False).last_hidden_state
        torch.testing.assert_close(h, hidden, atol=0, rtol=0)
        nll, upstream = head_vjp(model, h, tokens[:, 1:], chunk=3)
        torch.testing.assert_close(nll.float(), expected)

        def grad(mask):
            modes[:] = mask
            return torch.autograd.grad(h, x, upstream, retain_graph=True)[0]

        torch.testing.assert_close(grad(["full"] * 4), ref)
        # Exhaust all 16 paths at fixed activations and compare with ordinary backprop.
        paths = {mask: grad(mask) for mask in itertools.product(("branch", "skip"), repeat=4)}
        torch.testing.assert_close(sum(paths.values()), ref)
        for i in range(4):
            mask = ["full"] * 4
            mask[i] = "skip"
            via_branch = sum(g for k, g in paths.items() if k[i] == "branch")
            torch.testing.assert_close(ref - grad(mask), via_branch)
    assert not any("write" in vars(hc) for hc in connections(model))
    assert all(p.grad is None for p in model.parameters())


def test_skip_freezes_transport_only_on_direct_edge():
    model = tiny(True)
    hc = connections(model)[0]
    x = torch.randn(1, 4, 4 * 16, requires_grad=True)
    v = torch.randn_like(x)
    with routes(model) as modes:
        branch, maps = hc.read(x)
        y = hc.write(x, branch, maps)
        modes[0] = "skip"
        g = torch.autograd.grad(y, x, v)[0]
        ref = maps[1].detach() @ v.view(1, 4, 4, 16)
        torch.testing.assert_close(g, ref.view_as(g))


def test_measure_and_pair(tmp_path):
    model = tiny(False)
    tokens = torch.randint(32, (8,))
    row = measure(model, tokens, 1, 5)
    assert row == measure(model, tokens, 1, 5)
    assert not measure(model, tokens, 0, 5)["paths"]
    assert len(row["paths"][0]) == 5
    base = row["nll"]
    plan = {"baseline": base, "layer.0.pca": base + 1, "layer.1.pca": base - 1}
    for name, val in plan.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(dict(name=name, nll=[val, 999])))
    result = summarize([row], tmp_path, plan)
    assert result["all"]["repeat"] == 0
    assert result["max_abs_baseline_difference"] == 0
    assert result["forward"]["pca"]["layer_delta"] == pytest.approx([1, -1])
    assert result["all"]["length"] == pytest.approx(sum(result["layer_share"]))
    assert result["all"]["energy"] == pytest.approx(
        result["first"]["energy"] + result["rest"]["energy"]
    )
    assert math.isclose(sum(result["paths"]["mass"]), 1)
    assert path_stats([[1, 1, 1], [1, 1, 1]])["mass"] == [0.25, 0.5, 0.25]
    assert path_stats([]) is None
    save(tmp_path / "manifest.json", {"family": "llama3"})
    out = tmp_path / "veit"
    out.mkdir()
    save(out / "results.json", result)
    save(
        out / "manifest.json",
        dict(blocks=1, draws=1, seed=5, forward_manifest=digest(tmp_path / "manifest.json")),
    )
    tables = defaultdict(list)
    collect_veit(tmp_path, dict(length=7, blocks=2), tables)
    assert len(tables["veit_paths"]) == 5 and len(tables["veit_sites"]) == 12
    assert tables["veit_layers"][0]["pca_delta"] == pytest.approx(1)
    assert tables["veit"][0]["blocks"] == 1
    assert tables["veit"][1]["rho_pca"] is None
    save(tmp_path / "manifest.json", {"family": "qwen3"})
    with pytest.raises(ValueError, match="Unpaired"):
        collect_veit(tmp_path, {}, tables)
    with pytest.raises(RuntimeError):
        with routes(model):
            with routes(model):
                pass
    assert not any("write" in vars(hc) for hc in connections(model))
