# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Depth-aware mHC (DA-mHC): per-layer residual stream widths with fixed transitions.

A non-uniform ``mhc_depth_layout`` gives one quarter of the decoder layers ``n`` streams
(``mhc_num_residual_streams``, the peak width) and the other layers ``n - 1``. Attention and
MLP of one layer share its width. Where two consecutive layers differ, the residual changes
width once, before the next layer's attention read, through a fixed parameter-free map that
preserves the stream mean (see ``resize_streams``). Inside each sublayer the square H_res is
the ordinary doubly stochastic mHC matrix of that layer's width.

Layouts, for L layers (quarter q = L / 4), 0-based layer indices:

* ``front``  : layers [0, q) wide
* ``middle`` : layers [2q, 3q) wide (the third quarter; for L = 32, layers 17-24 1-based)
* ``back``   : layers [3q, L) wide
* ``spread`` : depth is cut into G equal segments and the second quarter of every segment is
  wide. G = 4 when L is a multiple of 16 (for L = 32: layers 2-3, 10-11, 18-19, 26-27),
  otherwise G = q, so each 4-layer segment widens its layer 1 (L = 20: 1, 5, 9, 13, 17).

Every layout widens exactly q layers, so all of them carry the same residual budget,
L * (n - 1) + q stream-layers. They differ in where the extra stream sits and in how many
width transitions they have (front / back 1, middle 2, spread 2G or 2G - 1).
"""

from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

MHC_DEPTH_LAYOUTS = ("uniform", "front", "middle", "back", "spread")


@lru_cache(maxsize=64)
def mhc_depth_widths(layout: str, num_layers: int, peak: int) -> tuple[int, ...]:
    """Return the residual stream width of every decoder layer (0-based tuple)."""
    if layout not in MHC_DEPTH_LAYOUTS:
        raise ValueError(
            f"Unknown mhc_depth_layout {layout!r}; expected one of {MHC_DEPTH_LAYOUTS}"
        )
    if layout == "uniform":
        return (peak,) * num_layers
    if peak < 2:
        raise ValueError(f"DA-mHC needs a peak width of at least 2 streams, got {peak}")
    if num_layers <= 0 or num_layers % 4:
        raise ValueError(f"DA-mHC needs a positive multiple of 4 layers, got {num_layers}")
    quarter = num_layers // 4
    if layout == "spread":
        segments = 4 if num_layers % 16 == 0 else quarter
        seg_len = num_layers // segments  # a multiple of 4 in both cases
        span = seg_len // 4
        wide = [span <= i % seg_len < 2 * span for i in range(num_layers)]
    else:
        start = {"front": 0, "middle": 2 * quarter, "back": 3 * quarter}[layout]
        wide = [start <= i < start + quarter for i in range(num_layers)]
    return tuple(peak if w else peak - 1 for w in wide)


def mhc_stream_width(config: "TransformerConfig", layer_number: Optional[int] = None) -> int:
    """Stream width of a 1-based decoder layer; the exit width (last layer) if omitted."""
    layout = getattr(config, "mhc_depth_layout", "uniform")
    if layout == "uniform":
        return config.mhc_num_residual_streams
    widths = mhc_depth_widths(layout, config.num_layers, config.mhc_num_residual_streams)
    if layer_number is None:
        return widths[-1]
    if not 1 <= layer_number <= len(widths):
        raise ValueError(f"DA-mHC has no decoder layer {layer_number} (1..{len(widths)})")
    return widths[layer_number - 1]


def resize_streams(x: torch.Tensor, source: int, target: int) -> torch.Tensor:
    """Map a residual [..., source*C] to [..., target*C] for target = source +- 1.

    Widen (k -> k+1): keep the k streams and append their mean.
    Narrow (k+1 -> k): spread the last stream equally over the others,
        x_i' = x_i + (x_{k+1} - x_i) / (k + 1)    (= lerp with weight 1/(k+1)).

    As matrices M (target x source, x' = M x), both have row sums 1 and column sums
    target/source, so the stream mean is preserved exactly, and neither can raise the mean
    squared stream energy. For 3 <-> 4 this is the same map as compass-merge's DA-mHC
    (append the mean; 0.75 x_i + 0.25 x_4).
    """
    if source == target:
        return x
    if x.shape[-1] % source:
        raise ValueError(f"Residual width {x.shape[-1]} is not a multiple of {source} streams")
    streams = x.unflatten(-1, (source, -1))
    if target == source + 1:
        mean = streams.float().mean(dim=-2, keepdim=True).to(x.dtype)
        return torch.cat((streams, mean), dim=-2).flatten(-2)
    if target == source - 1:
        kept, last = streams[..., :target, :], streams[..., target:, :]
        return torch.lerp(kept, last, 1.0 / source).flatten(-2)
    raise ValueError(f"Unsupported DA-mHC transition {source} -> {target}")


@torch.compile
def compiled_resize_streams(x: torch.Tensor, source: int, target: int) -> torch.Tensor:
    """``resize_streams`` as one fused kernel each way (eagerly, widening alone makes an FP32
    copy of the streams and several passes, forward and backward, at every transition)."""
    return resize_streams(x, source, target)


def specialize_compiled_widths() -> None:
    """Compile the mHC helpers once per stream width instead of with dynamic shapes.

    The module-level ``torch.compile`` helpers of mHC see two widths under a non-uniform
    layout. Dynamo's default then marks the stream dimension dynamic and switches to generic
    kernels for every layer, which cost a DA-mHC model more time than its narrower layers
    save. Static specialization compiles each helper once per width (two graphs) instead.
    """
    import torch._dynamo

    torch._dynamo.config.automatic_dynamic_shapes = False
