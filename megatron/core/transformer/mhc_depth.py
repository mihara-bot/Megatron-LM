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
* ``spread0``, ``spread4``, ``spread8``, ``spread12`` place a wide window in each quarter.
  The suffix is the offset in sublayers for a 32-layer decoder. Keep the unnumbered
  ``spread`` schedule above for existing checkpoints at other depths.

Every layout widens exactly q layers, so all of them carry the same residual budget,
L * (n - 1) + q stream-layers. They differ in where the extra stream sits and in how many
width transitions they have.

With ``mhc_learned_transitions`` each transition is a learned map instead (``MHCStreamTransition``):
still mean-preserving and not raising the per-stream energy, but free to choose which stream
differences survive a narrowing, which the fixed map cannot (it always folds the last stream).
"""

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

_SPREAD_LAYOUTS = ("spread0", "spread4", "spread8", "spread12")
MHC_DEPTH_LAYOUTS = ("uniform", "front", "middle", "back", "spread", *_SPREAD_LAYOUTS)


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
    if layout in _SPREAD_LAYOUTS:
        slot = _SPREAD_LAYOUTS.index(layout)
        if quarter < 4:
            # Too few wide layers for four windows. Use one per group of four layers.
            return tuple(peak if i % 4 == slot else peak - 1 for i in range(num_layers))
        # Distribute leftover wide layers to the earliest quarters (28 layers: 2+2+2+1).
        # Round the scaled offset to the nearest layer, anchoring the last slot at the end.
        span, extra = divmod(quarter, 4)
        wide = [False] * num_layers
        for section in range(4):
            length = span + (section < extra)
            offset = quarter - length if slot == 3 else round(slot * quarter / 4)
            start = section * quarter + offset
            wide[start : start + length] = [True] * length
    elif layout == "spread":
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


def fixed_transition_matrix(source: int, target: int) -> torch.Tensor:
    """The (target x source) FP64 matrix of ``resize_streams``: x' = M x over the stream axis."""
    if target == source + 1:
        m = torch.zeros(target, source, dtype=torch.float64)
        m[:source] = torch.eye(source, dtype=torch.float64)
        m[source] = 1.0 / source
        return m
    if target == source - 1:
        m = torch.eye(target, source, dtype=torch.float64) * (target / source)
        m[:, target] = 1.0 / source
        return m
    raise ValueError(f"Unsupported DA-mHC transition {source} -> {target}")


def difference_basis(n: int) -> torch.Tensor:
    """An orthonormal (n x n-1) FP64 basis of the zero-sum stream directions (Helmert columns)."""
    basis = torch.zeros(n, n - 1, dtype=torch.float64)
    for k in range(1, n):
        basis[:k, k - 1] = 1.0
        basis[k, k - 1] = -float(k)
        basis[:, k - 1] /= math.sqrt(k * (k + 1))
    return basis


def mix_streams(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """x' = M x over the stream axis of a residual [..., source*C], in FP32; M is (target x source)."""
    target, source = matrix.shape
    if x.shape[-1] % source:
        raise ValueError(f"Residual width {x.shape[-1]} is not a multiple of {source} streams")
    with torch.autocast(device_type=x.device.type, enabled=False):
        streams = x.unflatten(-1, (source, -1)).float()
        mixed = torch.einsum("ts,...sc->...tc", matrix.float(), streams)
    return mixed.flatten(-2).to(x.dtype)


compiled_mix_streams = torch.compile(mix_streams)


class MHCStreamTransition(MegatronModule):
    """A learned DA-mHC width transition (``mhc_learned_transitions``).

    Write the source streams as their mean plus zero-sum differences, x = 1 mu + P_s d. Every map
    that keeps the stream mean and sends equal streams to equal streams has the form

        x' = 1 mu + P_t D d,    M = (1/s) 1 1^T + P_t D P_s^T,

    with D a free (t-1) x (s-1) matrix (6 numbers for 4 <-> 3). For a narrowing this is every
    choice of which difference directions survive; the fixed map is one point, D_0 = P_t^T M_0 P_s,
    where the parameters start. The per-stream mean energy mu^2 + |d|^2 / s does not grow as long as
    the spectral norm of D stays at most sqrt(t / s), the property the fixed maps have; D is scaled
    back onto that ball when it leaves it. The parameters are one FP32 vector (no weight decay, and
    not a matrix for Muon).
    """

    def __init__(self, config: "TransformerConfig", source: int, target: int):
        super().__init__(config)
        if abs(source - target) != 1:
            raise ValueError(f"Unsupported DA-mHC transition {source} -> {target}")
        self.source, self.target = source, target
        self.max_gain = math.sqrt(target / source)
        # Constants as plain FP64 attributes, not buffers: a bf16 model cast would round them.
        self._basis_in = difference_basis(source)
        self._basis_out = difference_basis(target)
        d0 = self._basis_out.T @ fixed_transition_matrix(source, target) @ self._basis_in
        self.weight = torch.nn.Parameter(d0.flatten().to(torch.float32))
        mark_keep_in_fp32(self.weight)
        if config.sequence_parallel:
            setattr(self.weight, "sequence_parallel", True)

    def difference_map(self) -> torch.Tensor:
        """D after the spectral-norm bound, FP32 (target-1 x source-1)."""
        d = self.weight.float().view(self.target - 1, self.source - 1)
        gain = torch.linalg.matrix_norm(d, ord=2)
        return d * torch.clamp(self.max_gain / gain.clamp_min(1e-12), max=1.0)

    def matrix(self) -> torch.Tensor:
        """The (target x source) FP32 stream map M."""
        dev = self.weight.device
        basis_in = self._basis_in.to(device=dev, dtype=torch.float32)
        basis_out = self._basis_out.to(device=dev, dtype=torch.float32)
        common = torch.full((self.target, self.source), 1.0 / self.source, device=dev)
        return common + basis_out @ self.difference_map() @ basis_in.T

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mix = compiled_mix_streams if hidden_states.is_cuda else mix_streams
        return mix(hidden_states, self.matrix())


def specialize_compiled_widths() -> None:
    """Compile the mHC helpers once per stream width instead of with dynamic shapes.

    The module-level ``torch.compile`` helpers of mHC see two widths under a non-uniform
    layout. Dynamo's default then marks the stream dimension dynamic and switches to generic
    kernels for every layer, which cost a DA-mHC model more time than its narrower layers
    save. Static specialization compiles each helper once per width (two graphs) instead.
    """
    import torch._dynamo

    torch._dynamo.config.automatic_dynamic_shapes = False
