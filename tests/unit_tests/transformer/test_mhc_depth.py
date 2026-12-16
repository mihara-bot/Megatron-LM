# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Depth-aware mHC (mhc_depth_layout): width schedules, transitions and block wiring."""

import dataclasses

import pytest
import torch

from megatron.core.transformer.mhc_depth import mhc_depth_widths, mhc_stream_width, resize_streams
from tests.unit_tests.test_utilities import Utils


def _wide(layout, num_layers, peak=4):
    return [i for i, w in enumerate(mhc_depth_widths(layout, num_layers, peak)) if w == peak]


class TestWidths:
    def test_uniform(self):
        assert mhc_depth_widths("uniform", 7, 4) == (4,) * 7

    @pytest.mark.parametrize(
        "layout,wide",
        [
            ("front", range(0, 8)),
            ("middle", range(16, 24)),
            ("back", range(24, 32)),
            ("spread", [2, 3, 10, 11, 18, 19, 26, 27]),
        ],
    )
    def test_32_layers(self, layout, wide):
        # Same layer sets as the 8B DA-mHC ladder that motivated the layouts.
        assert _wide(layout, 32) == list(wide)

    @pytest.mark.parametrize(
        "num_layers,layout,wide",
        [
            (20, "front", [0, 1, 2, 3, 4]),
            (20, "middle", [10, 11, 12, 13, 14]),
            (20, "back", [15, 16, 17, 18, 19]),
            (20, "spread", [1, 5, 9, 13, 17]),
            (28, "middle", [14, 15, 16, 17, 18, 19, 20]),
            (28, "spread", [1, 5, 9, 13, 17, 21, 25]),
        ],
    )
    def test_ladder_depths(self, num_layers, layout, wide):
        assert _wide(layout, num_layers) == wide

    @pytest.mark.parametrize("num_layers", [4, 8, 16, 20, 28, 32, 48])
    @pytest.mark.parametrize("layout", ["front", "middle", "back", "spread"])
    def test_equal_budget(self, num_layers, layout):
        widths = mhc_depth_widths(layout, num_layers, 4)
        assert set(widths) == {3, 4}
        assert widths.count(4) == num_layers // 4

    def test_errors(self):
        with pytest.raises(ValueError, match="multiple of 4"):
            mhc_depth_widths("front", 30, 4)
        with pytest.raises(ValueError, match="Unknown"):
            mhc_depth_widths("sideways", 32, 4)
        with pytest.raises(ValueError, match="at least 2"):
            mhc_depth_widths("back", 32, 1)

    def test_stream_width_lookup(self):
        class Cfg:
            mhc_depth_layout = "back"
            num_layers = 8
            mhc_num_residual_streams = 4

        assert [mhc_stream_width(Cfg, k) for k in range(1, 9)] == [3] * 6 + [4] * 2
        assert mhc_stream_width(Cfg) == 4
        with pytest.raises(ValueError):
            mhc_stream_width(Cfg, 9)
        Cfg.mhc_depth_layout = "uniform"
        assert mhc_stream_width(Cfg, 123) == 4


class TestResize:
    @pytest.mark.parametrize("source,target", [(3, 4), (4, 3), (2, 3), (5, 4)])
    def test_mean_preserved_energy_not_raised(self, source, target):
        torch.manual_seed(0)
        C = 6
        x = torch.randn(5, 2, source * C, dtype=torch.float64)
        y = resize_streams(x, source, target)
        xs, ys = x.unflatten(-1, (source, C)), y.unflatten(-1, (target, C))
        assert y.shape[-1] == target * C
        torch.testing.assert_close(ys.mean(-2), xs.mean(-2))
        assert (ys.square().mean(-2) <= xs.square().mean(-2) + 1e-12).all()

    def test_explicit_3_4_maps(self):
        C = 3
        x = torch.randn(2, 4 * C, dtype=torch.float64)
        xs = x.unflatten(-1, (4, C))
        narrowed = resize_streams(x, 4, 3).unflatten(-1, (3, C))
        torch.testing.assert_close(narrowed, 0.75 * xs[:, :3] + 0.25 * xs[:, 3:])
        x3 = torch.randn(2, 3 * C, dtype=torch.float64)
        widened = resize_streams(x3, 3, 4).unflatten(-1, (4, C))
        assert torch.equal(widened[:, :3], x3.unflatten(-1, (3, C)))
        torch.testing.assert_close(widened[:, 3], x3.unflatten(-1, (3, C)).mean(1))

    def test_identity_and_errors(self):
        x = torch.randn(2, 12)
        assert resize_streams(x, 4, 4) is x
        with pytest.raises(ValueError):
            resize_streams(x, 4, 2)
        with pytest.raises(ValueError):
            resize_streams(torch.randn(2, 10), 4, 3)


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs = dict(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        use_cpu_initialization=True,
        enable_mhc_connections=True,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=5,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


class TestConfig:
    def test_requires_mhc(self):
        with pytest.raises(ValueError, match="enable_mhc_connections"):
            _config(enable_mhc_connections=False, mhc_depth_layout="back")

    def test_layer_count(self):
        with pytest.raises(ValueError, match="multiple of 4"):
            _config(num_layers=6, mhc_depth_layout="front")

    def test_no_mtp(self):
        with pytest.raises(NotImplementedError, match="MTP"):
            _config(mhc_depth_layout="front", mtp_num_layers=1)


def _hc_spec():
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.hyper_connection_transformer_layer import (
        HyperConnectionTransformerLayer,
    )

    spec = get_gpt_layer_local_spec()
    submodules = dataclasses.replace(
        spec.submodules,
        self_attention_hyper_connection=HyperConnectionModule,
        mlp_hyper_connection=HyperConnectionModule,
    )
    return dataclasses.replace(spec, module=HyperConnectionTransformerLayer, submodules=submodules)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestDepthAwareBlock:
    def setup_method(self, method):
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _block(self, **overrides):
        from megatron.core.transformer.transformer_block import TransformerBlock

        config = _config(**overrides)
        return TransformerBlock(config, _hc_spec(), pre_process=True, post_process=True).cuda()

    @pytest.mark.parametrize(
        "layout,widths",
        [
            ("front", [4, 3, 3, 3, 3, 3, 3, 3]),
            ("middle", [3, 3, 3, 3, 4, 4, 3, 3]),
            ("back", [3, 3, 3, 3, 3, 3, 4, 4]),
            ("spread", [3, 4, 3, 3, 3, 4, 3, 3]),
        ],
    )
    def test_module_widths(self, layout, widths):
        block = self._block(num_layers=8, mhc_depth_layout=layout)
        got = []
        for layer in block.layers:
            n = layer.num_residual_streams
            for hc in (layer.self_attention_hyper_connection, layer.mlp_hyper_connection):
                assert hc.n == n
                assert hc.mapping_proj.weight.shape == (n * n + 2 * n, n * 64)
            assert layer.residual_read_self_attn.residual_stream_hidden_size == n * 64
            assert layer.residual_write_mlp.residual_stream_hidden_size == n * 64
            got.append(n)
        assert got == widths
        assert block.mhc_input_residual_streams == widths[0]
        assert block.mhc_output_residual_streams == widths[-1]

    @pytest.mark.parametrize("layout", ["middle", "spread", "back"])
    @pytest.mark.parametrize("recompute", [False, True])
    def test_forward_matches_manual_reference(self, layout, recompute):
        """The block equals expand -> (resize, layer)* -> mean contract -> final norm."""
        from megatron.core.transformer.hyper_connection import HyperConnectionModule

        extra = {}
        if recompute:
            extra = dict(recompute_granularity="selective", recompute_modules=["mhc"])
        block = self._block(num_layers=8, mhc_depth_layout=layout, **extra)
        block.train()
        s, b = 8, 2
        x = torch.randn(s, b, 64, device="cuda", requires_grad=True)
        mask = torch.ones((1, 1, s, s), dtype=torch.bool, device="cuda")
        out = block(hidden_states=x, attention_mask=mask)
        out.sum().backward()
        assert out.shape == x.shape
        assert torch.isfinite(x.grad).all()
        for p in block.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

        with torch.no_grad():
            widths = [layer.num_residual_streams for layer in block.layers]
            h = HyperConnectionModule.input_expand(x.detach(), widths[0])
            prev = widths[0]
            for layer, w in zip(block.layers, widths):
                h = resize_streams(h, prev, w)
                # Call the base forward path with the already resized input.
                layer.input_residual_streams = w
                h, _ = layer(h, attention_mask=mask)
                prev = w
            ref = block.final_layernorm(HyperConnectionModule.output_contract(h, widths[-1]))
            torch.testing.assert_close(out.detach(), ref, rtol=1e-4, atol=1e-4)

    def test_uniform_layout_unchanged(self):
        block = self._block(num_layers=4, mhc_num_residual_streams=3)
        assert [layer.num_residual_streams for layer in block.layers] == [3] * 4
        assert all(
            layer.input_residual_streams == layer.num_residual_streams for layer in block.layers
        )
