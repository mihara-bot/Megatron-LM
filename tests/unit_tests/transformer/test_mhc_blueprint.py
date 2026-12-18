# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mHC blueprint initialization (mhc_blueprint_path) and learned DA-mHC width transitions."""

import json

import pytest
import torch

from megatron.core.transformer.mhc_blueprint import (
    BLUEPRINT_FORMAT,
    blueprint_bias,
    cyclic_shuffle,
    load_blueprint,
)
from megatron.core.transformer.mhc_depth import (
    MHCStreamTransition,
    difference_basis,
    fixed_transition_matrix,
    mhc_depth_widths,
    mix_streams,
    resize_streams,
)
from tests.unit_tests.test_utilities import Utils

TRANSITIONS = [(3, 4), (4, 3), (2, 3), (5, 4)]


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs = dict(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=20,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _sinkhorn(logits, iterations=20):
    from megatron.core.transformer.hyper_connection import _sinkhorn_iterations

    return _sinkhorn_iterations(logits, iterations, 1e-6)


def _random_entry(n, seed):
    g = torch.Generator().manual_seed(seed)
    # Entries well above the 0.01 floor, so the blueprint reproduces M exactly.
    res = _sinkhorn(0.5 * torch.randn(n, n, generator=g, dtype=torch.float64), 200)
    return {
        "n": n,
        "h_pre": (0.1 + 0.8 * torch.rand(n, generator=g, dtype=torch.float64)).tolist(),
        "h_post": (0.7 + 0.6 * torch.rand(n, generator=g, dtype=torch.float64)).tolist(),   # < 2 after rescaling
        "h_res": res.tolist(),
    }


class TestTransitionMaps:
    @pytest.mark.parametrize("source,target", TRANSITIONS)
    def test_fixed_matrix_is_resize_streams(self, source, target):
        x = torch.randn(3, 2, source * 5, dtype=torch.float64)
        m = fixed_transition_matrix(source, target)
        torch.testing.assert_close(mix_streams(x, m), resize_streams(x, source, target))

    @pytest.mark.parametrize("n", [2, 3, 4, 5])
    def test_difference_basis(self, n):
        p = difference_basis(n)
        torch.testing.assert_close(p.T @ p, torch.eye(n - 1, dtype=torch.float64))
        torch.testing.assert_close(p.sum(0), torch.zeros(n - 1, dtype=torch.float64))

    @pytest.mark.parametrize("source,target", TRANSITIONS)
    def test_starts_at_the_fixed_map(self, source, target):
        t = MHCStreamTransition(_config(), source, target)
        assert t.weight.shape == ((source - 1) * (target - 1),) and t.weight.dtype == torch.float32
        torch.testing.assert_close(
            t.matrix().double(), fixed_transition_matrix(source, target), atol=1e-6, rtol=0
        )
        x = torch.randn(4, 2, source * 8)
        torch.testing.assert_close(t(x), resize_streams(x, source, target), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("source,target", TRANSITIONS)
    def test_any_parameters_keep_mean_and_bound_energy(self, source, target):
        """Mean preserved, equal streams stay equal, per-stream mean energy never grows."""
        torch.manual_seed(0)
        t = MHCStreamTransition(_config(), source, target)
        for scale in (0.1, 1.0, 10.0):
            with torch.no_grad():
                t.weight.copy_(scale * torch.randn_like(t.weight))
            m = t.matrix().double()
            torch.testing.assert_close(m.sum(1), torch.ones(target, dtype=torch.float64))
            torch.testing.assert_close(m.sum(0), torch.full((source,), target / source, dtype=torch.float64))
            assert torch.linalg.matrix_norm(t.difference_map(), ord=2) <= t.max_gain * (1 + 1e-5)
            x = torch.randn(64, source, 7, dtype=torch.float64)
            y = torch.einsum("ts,bsc->btc", m, x)
            torch.testing.assert_close(y.mean(1), x.mean(1))
            assert (y.square().mean(1).sum(-1) <= x.square().mean(1).sum(-1) * (1 + 1e-5) + 1e-9).all()

    def test_gradients_reach_the_parameters(self):
        t = MHCStreamTransition(_config(), 4, 3)
        x = torch.randn(4, 2, 4 * 8, requires_grad=True)
        t(x).square().sum().backward()
        assert t.weight.grad is not None and t.weight.grad.abs().sum() > 0
        assert x.grad is not None

    def test_rejects_unsupported(self):
        with pytest.raises(ValueError):
            MHCStreamTransition(_config(), 4, 2)


class TestBlueprintBias:
    @pytest.mark.parametrize("n", [3, 4])
    def test_reproduces_the_means(self, n):
        from megatron.core.transformer.hyper_connection import _MHC_COMPUTE_H_EPS

        entry = _random_entry(n, n)
        bias = blueprint_bias(entry, "all", 1.0, _MHC_COMPUTE_H_EPS)
        pre = torch.sigmoid(bias[:n]) + _MHC_COMPUTE_H_EPS
        post = 2 * torch.sigmoid(bias[n : 2 * n])
        res = _sinkhorn(bias[2 * n :].view(n, n))
        torch.testing.assert_close(pre, torch.tensor(entry["h_pre"], dtype=torch.float64))
        target_post = torch.tensor(entry["h_post"], dtype=torch.float64)
        # Same spread over the streams, mean write weight 1 (the zero-bias value).
        torch.testing.assert_close(post, target_post / target_post.mean())
        torch.testing.assert_close(res, torch.tensor(entry["h_res"], dtype=torch.float64), atol=1e-5, rtol=0)

    def test_parts_and_temperature(self):
        n = 4
        entry = _random_entry(n, 7)
        full = blueprint_bias(entry, "all")
        gates = blueprint_bias(entry, "gates")
        res = blueprint_bias(entry, "res", temperature=0.5)
        torch.testing.assert_close(gates[: 2 * n], full[: 2 * n])
        assert torch.equal(gates[2 * n :], torch.zeros(n * n, dtype=torch.float64))
        assert torch.equal(res[: 2 * n], torch.zeros(2 * n, dtype=torch.float64))
        torch.testing.assert_close(res[2 * n :], 0.5 * full[2 * n :])
        with pytest.raises(ValueError):
            blueprint_bias(entry, "everything")

    def test_saturated_entries_stay_trainable(self):
        """Saturated teacher gates and transports give logits within +-logit(0.99)."""
        n = 3
        entry = {"n": n, "h_pre": [1.0, 0.0, 0.0], "h_post": [2.0, 0.0, 0.0],
                 "h_res": torch.eye(n, dtype=torch.float64).tolist()}
        bias = blueprint_bias(entry)
        bound = torch.log(torch.tensor(99.0, dtype=torch.float64)).item()
        assert bias[: 2 * n].abs().max() <= bound + 1e-9
        res = _sinkhorn(bias[2 * n :].view(n, n))
        assert res.diagonal().min() > 0.9 and torch.isfinite(bias).all()

    def test_cyclic_shuffle(self):
        groups = {("attn", 4): ["1.attn", "2.attn", "3.attn"], ("mlp", 4): ["1.mlp", "2.mlp"],
                  ("attn", 3): ["4.attn"]}
        a = cyclic_shuffle(groups, 1)
        assert a == cyclic_shuffle(groups, 1)
        assert a["4.attn"] == "4.attn"   # alone in its group
        for keys in (groups[("attn", 4)], groups[("mlp", 4)]):
            assert sorted(a[k] for k in keys) == sorted(keys)
            assert all(a[k] != k for k in keys)

    def test_load_checks_widths(self, tmp_path):
        bad = {"format": BLUEPRINT_FORMAT, "num_layers": 1,
               "sublayers": {"1.attn": dict(_random_entry(4, 0), n=3)}}
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="width"):
            load_blueprint(str(path))


class TestConfig:
    def test_learned_transitions_need_a_layout(self):
        with pytest.raises(ValueError, match="non-uniform"):
            _config(mhc_learned_transitions=True)

    def test_shuffle_needs_a_blueprint(self):
        with pytest.raises(ValueError, match="mhc_blueprint_path"):
            _config(mhc_blueprint_shuffle_seed=1)

    def test_temperature(self):
        with pytest.raises(ValueError, match="temperature"):
            _config(mhc_blueprint_path="x.json", mhc_blueprint_temperature=0.0)


def _write_blueprint(path, num_layers, layout, peak=4, seed=0):
    widths = mhc_depth_widths(layout, num_layers, peak)
    sublayers = {}
    for layer, n in enumerate(widths, start=1):
        for k, kind in enumerate(("attn", "mlp")):
            sublayers[f"{layer}.{kind}"] = _random_entry(n, seed + 10 * layer + k)
    path.write_text(json.dumps({"format": BLUEPRINT_FORMAT, "num_layers": num_layers, "layout": layout,
                                "sublayers": sublayers}))
    return sublayers


def _hc_spec():
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.hyper_connection_transformer_layer import with_hyper_connections

    return with_hyper_connections(get_gpt_layer_local_spec())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestBlock:
    def setup_method(self, method):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _block(self, **overrides):
        from megatron.core.transformer.transformer_block import TransformerBlock

        return TransformerBlock(_config(**overrides), _hc_spec(), pre_process=True, post_process=True).cuda()

    def _modules(self, block):
        for layer in block.layers:
            yield f"{layer.layer_number}.attn", layer.self_attention_hyper_connection
            yield f"{layer.layer_number}.mlp", layer.mlp_hyper_connection

    @pytest.mark.parametrize("parts", ["all", "gates", "res"])
    def test_sets_every_bias(self, tmp_path, parts):
        from megatron.core.transformer.hyper_connection import _MHC_COMPUTE_H_EPS

        path = tmp_path / f"bp_{parts}.json"
        entries = _write_blueprint(path, 8, "front")
        block = self._block(num_layers=8, mhc_depth_layout="front", mhc_blueprint_path=str(path),
                            mhc_blueprint_parts=parts)
        for key, module in self._modules(block):
            expect = blueprint_bias(entries[key], parts, 1.0, _MHC_COMPUTE_H_EPS).float()
            torch.testing.assert_close(module.bias.detach().cpu(), expect)

    def test_shuffle_moves_entries_within_kind_and_width(self, tmp_path):
        path = tmp_path / "bp_shuffle.json"
        entries = _write_blueprint(path, 8, "front", seed=3)
        block = self._block(num_layers=8, mhc_depth_layout="front", mhc_blueprint_path=str(path),
                            mhc_blueprint_shuffle_seed=5)
        by_bias = {tuple(blueprint_bias(e).float().tolist()): k for k, e in entries.items()}
        moved = 0
        for key, module in self._modules(block):
            source = by_bias[tuple(module.bias.detach().cpu().tolist())]
            assert source.split(".")[1] == key.split(".")[1]
            assert entries[source]["n"] == module.n
            moved += source != key
        assert moved == 16

    def test_rejects_mismatches(self, tmp_path):
        path = tmp_path / "bp_back.json"
        _write_blueprint(path, 8, "back")
        with pytest.raises(ValueError, match="width"):
            self._block(num_layers=8, mhc_depth_layout="front", mhc_blueprint_path=str(path))
        path12 = tmp_path / "bp_12.json"
        _write_blueprint(path12, 12, "front")
        with pytest.raises(ValueError, match="layers"):
            self._block(num_layers=8, mhc_depth_layout="front", mhc_blueprint_path=str(path12))

    @pytest.mark.parametrize("layout", ["front", "spread"])
    def test_learned_transitions_start_at_the_fixed_block(self, layout):
        """Same outputs as the fixed-transition block at init; gradients reach the transitions;
        the checkpoint has one key per transition."""
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        s, b = 8, 2
        torch.manual_seed(0)
        x0 = torch.randn(s, b, 64, device="cuda")
        mask = torch.ones((1, 1, s, s), dtype=torch.bool, device="cuda")
        outs = []
        for learned in (False, True):
            torch.manual_seed(123)
            model_parallel_cuda_manual_seed(123)
            block = self._block(num_layers=8, mhc_depth_layout=layout, mhc_learned_transitions=learned)
            block.train()
            x = x0.clone().requires_grad_()
            out = block(hidden_states=x, attention_mask=mask)
            out.square().mean().backward()
            outs.append(out.detach())
        torch.testing.assert_close(outs[1], outs[0], rtol=1e-4, atol=1e-4)
        widths = [layer.num_residual_streams for layer in block.layers]
        changes = [i for i in range(1, 8) if widths[i] != widths[i - 1]]
        owners = [i for i, layer in enumerate(block.layers) if layer.stream_transition is not None]
        assert owners == changes
        for i in owners:
            assert block.layers[i].stream_transition.weight.grad is not None
        sd = block.sharded_state_dict(prefix="decoder.")
        keys = sorted(v.key for k, v in sd.items() if k.endswith("stream_transition.weight"))
        assert keys == [f"decoder.layers.{i}.stream_transition.weight" for i in owners]
