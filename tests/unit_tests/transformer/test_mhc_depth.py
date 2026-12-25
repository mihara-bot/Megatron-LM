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
            ("spread0", [0, 1, 8, 9, 16, 17, 24, 25]),
            ("spread4", [2, 3, 10, 11, 18, 19, 26, 27]),
            ("spread8", [4, 5, 12, 13, 20, 21, 28, 29]),
            ("spread12", [6, 7, 14, 15, 22, 23, 30, 31]),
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
            (20, "spread0", [0, 1, 5, 10, 15]),
            (20, "spread4", [1, 2, 6, 11, 16]),
            (20, "spread8", [2, 3, 7, 12, 17]),
            (20, "spread12", [3, 4, 9, 14, 19]),
            (28, "middle", [14, 15, 16, 17, 18, 19, 20]),
            (28, "spread", [1, 5, 9, 13, 17, 21, 25]),
            (28, "spread0", [0, 1, 7, 8, 14, 15, 21]),
            (28, "spread4", [2, 3, 9, 10, 16, 17, 23]),
            (28, "spread8", [4, 5, 11, 12, 18, 19, 25]),
            (28, "spread12", [5, 6, 12, 13, 19, 20, 27]),
        ],
    )
    def test_ladder_depths(self, num_layers, layout, wide):
        assert _wide(layout, num_layers) == wide

    @pytest.mark.parametrize("num_layers", [4, 8, 16, 20, 24, 28, 32, 48])
    @pytest.mark.parametrize(
        "layout", ["front", "middle", "back", "spread", "spread0", "spread4", "spread8", "spread12"]
    )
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

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("source,target", [(3, 4), (4, 3)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_compiled_matches_eager(self, source, target, dtype):
        """The compiled resize used on GPU gives the eager values and gradients."""
        from megatron.core.transformer.mhc_depth import compiled_resize_streams

        torch.manual_seed(0)
        x = torch.randn(16, 2, source * 96, device="cuda", dtype=dtype)
        g = torch.randn(16, 2, target * 96, device="cuda", dtype=dtype)
        results = []
        for fn in (resize_streams, compiled_resize_streams):
            xi = x.clone().requires_grad_()
            y = fn(xi, source, target)
            y.backward(g)
            results.append((y.detach().float(), xi.grad.float()))
        tol = dict(rtol=1e-5, atol=1e-6) if dtype == torch.float32 else dict(rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(results[1][0], results[0][0], **tol)
        torch.testing.assert_close(results[1][1], results[0][1], **tol)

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
    from megatron.core.transformer.hyper_connection_transformer_layer import (
        with_hyper_connections,
    )

    return with_hyper_connections(get_gpt_layer_local_spec())


def test_with_hyper_connections_wires_standard_specs():
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.hyper_connection_transformer_layer import (
        HyperConnectionTransformerLayer,
        with_hyper_connections,
    )
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
    from megatron.core.transformer.transformer_layer import TransformerLayer

    plain = get_gpt_layer_local_spec()
    wrapped = with_hyper_connections(plain)
    assert wrapped.module is HyperConnectionTransformerLayer
    assert wrapped.submodules.self_attention_hyper_connection is HyperConnectionModule
    assert wrapped.submodules.mlp_hyper_connection is HyperConnectionModule
    assert wrapped.submodules.self_attention is plain.submodules.self_attention
    # The input spec is not modified (specs can be shared).
    assert plain.module is TransformerLayer
    assert plain.submodules.mlp_hyper_connection is IdentityOp
    block = with_hyper_connections(TransformerBlockSubmodules(layer_specs=[plain, plain]))
    assert [s.module for s in block.layer_specs] == [HyperConnectionTransformerLayer] * 2
    with pytest.raises(ValueError):
        with_hyper_connections(dataclasses.replace(plain, module=torch.nn.Linear))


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
            ("front", [4, 4, 3, 3, 3, 3, 3, 3]),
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

    def test_ihc_sharded_state_dict(self):
        block = self._block(num_layers=2, mhc_connection_variant="ihc")
        sd = block.sharded_state_dict(prefix="decoder.")
        for key, shape in (("fn", (4, 256)), ("base", (4,)), ("scale", (1,))):
            assert sd[f"decoder.hc_head_{key}"].global_shape == shape
        gates = sd["decoder.layers.0.self_attention_hyper_connection.ihc_fn"]
        assert gates.global_shape == (2, 8, 256)
        assert not any("mapping_proj" in key or "alpha_res" in key for key in sd)

    @pytest.mark.parametrize("layout", ["uniform", "back"])
    def test_sharded_state_dict(self, layout):
        """DA-mHC layers have their own keys; uniform mHC keeps the stacked layout."""
        block = self._block(num_layers=4, mhc_depth_layout=layout)
        sd = block.sharded_state_dict(prefix="decoder.")
        bias = {
            k: v for k, v in sd.items() if k.endswith("self_attention_hyper_connection.bias")
        }
        if layout == "uniform":
            assert {v.key for v in bias.values()} == {
                "decoder.layers.self_attention_hyper_connection.bias"
            }
            assert {v.global_shape for v in bias.values()} == {(4, 24)}
        else:
            assert sorted((v.key, v.global_shape) for v in bias.values()) == [
                (f"decoder.layers.{i}.self_attention_hyper_connection.bias", (w * w + 2 * w,))
                for i, w in enumerate([3, 3, 3, 4])
            ]

    @pytest.mark.parametrize("fused_read", ["1", "0"])
    def test_fused_block_matches_native(self, fused_read, monkeypatch):
        """A DA-mHC block (widths 3 and 4) gives the same loss and grads with use_fused_mhc,
        with the Triton fused read (Hopper default) and with the separate fused ops."""
        from megatron.core.fusions import fused_mhc_kernels as fk

        if not fk.is_triton_available():
            pytest.skip("needs Triton")
        monkeypatch.setenv("MHC_FUSED_READ", fused_read)
        s, b = 8, 2
        torch.manual_seed(0)
        x0 = torch.randn(s, b, 64, device="cuda")
        mask = torch.ones((1, 1, s, s), dtype=torch.bool, device="cuda")
        results = []
        for fused in (False, True):
            from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

            torch.manual_seed(123)   # CPU init (use_cpu_initialization): same weights both times
            model_parallel_cuda_manual_seed(123)
            block = self._block(num_layers=4, mhc_depth_layout="middle", use_fused_mhc=fused)
            if fused:
                expect = fused_read == "1" and not fk.is_cutile_available()
                assert all(
                    (hc._read_fused_op is not None) == expect
                    for layer in block.layers
                    for hc in (layer.self_attention_hyper_connection, layer.mlp_hyper_connection)
                )
            block.train()
            x = x0.clone().requires_grad_()
            out = block(hidden_states=x, attention_mask=mask)
            out.square().mean().backward()
            results.append((out.detach(), x.grad.detach()))
        torch.testing.assert_close(results[1][0], results[0][0], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(results[1][1], results[0][1], rtol=1e-2, atol=1e-3)

    def test_uniform_layout_unchanged(self):
        block = self._block(num_layers=4, mhc_num_residual_streams=3)
        assert [layer.num_residual_streams for layer in block.layers] == [3] * 4
        assert all(
            layer.input_residual_streams == layer.num_residual_streams for layer in block.layers
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n", [3, 4])
def test_fused_ops_match_native_for_any_width(n):
    """The fused (Triton) path must run, and agree with native, for non-power-of-two widths."""
    from megatron.core.fusions import fused_mhc_kernels as fk
    from megatron.core.transformer.hyper_connection import (
        native_h_aggregate,
        native_h_post_bda,
        native_sinkhorn,
    )

    if not fk.is_triton_available():
        pytest.skip("needs Triton")
    torch.manual_seed(n)
    s, b, C = 16, 2, 96
    dev = "cuda"

    def leaf(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=dev, dtype=dtype).requires_grad_()

    def grads(fn, args):
        args = [a.detach().clone().requires_grad_() for a in args]
        out = fn(*args)
        out.float().square().sum().backward()
        return out.detach().float(), [a.grad.float() for a in args]

    # Sinkhorn (fp32 logits, as mHC computes them).
    logits = leaf(s, b, n, n, dtype=torch.float32)
    ref = grads(lambda t: native_sinkhorn(t, 20, 1e-6), [logits])
    got = grads(lambda t: fk.fused_sinkhorn(t, 20, 1e-6, backend="triton"), [logits])
    torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(got[1][0], ref[1][0], rtol=1e-3, atol=1e-4)

    # Aggregate.
    x, h_pre = leaf(s, b, n, C), leaf(s, b, n)
    ref = grads(native_h_aggregate, [x, h_pre])
    got = grads(lambda a, h: fk.fused_h_aggregate(a, h, backend="triton"), [x, h_pre])
    torch.testing.assert_close(got[0], ref[0], rtol=2e-2, atol=2e-2)
    for g, r in zip(got[1], ref[1]):
        _assert_rel_close(g, r)

    # H_res^T residual + H_post (x + bias).
    h_res, res, h_post, y = leaf(s, b, n, n), leaf(s, b, n, C), leaf(s, b, n), leaf(s, b, C)
    ref = grads(lambda *a: native_h_post_bda(*a, None), [h_res, res, h_post, y])
    got = grads(
        lambda *a: fk.fused_h_post_bda(*a, None, backend="triton"), [h_res, res, h_post, y]
    )
    torch.testing.assert_close(got[0], ref[0], rtol=2e-2, atol=2e-2)
    for g, r in zip(got[1], ref[1]):
        _assert_rel_close(g, r)


def _assert_rel_close(got, ref, tol=1e-2):
    """Norm-relative check: the bf16 references round sums over C to bf16 themselves."""
    err = (got - ref).norm() / ref.norm().clamp_min(1e-12)
    assert err < tol, f"relative error {err:.3e} >= {tol}"
