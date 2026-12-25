# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Four-stream Hopper policies. Set switches before starting the training process."""

import os

import torch

# (tokens per rank and microbatch, channels per stream). Never infer from model names.
SHAPES = frozenset({(32768, 768), (32768, 1024), (32768, 1280), (16384, 1536), (49152, 1536)})
TUNE_COLUMNS = os.getenv("HC4_P0", "1") == "1"
WRITE_READ = os.getenv("HC4_P1") == "1"
SINKHORN = os.getenv("HC4_P2") == "1"
IHC_PROJECTION = os.getenv("HC4_P3") == "1"
LOW_MEMORY = os.getenv("HC4_P4") == "1"


def supported(x, n):
    """Restrict experiments to the tested BF16 SM90 launch shapes."""
    return (
        n == 4
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.shape[-1] > 0
        and x.shape[-1] % 4 == 0
        and (x.numel() // x.shape[-1], x.shape[-1] // 4) in SHAPES
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


def validate_write(x, n, write, *, identity):
    """Check every unmasked memory access in the specialized attention write."""
    if not supported(x, n) or len(write) != (2 if identity else 3):
        raise ValueError("Unsupported HC4 write/read shape")
    hp, y = write[-2:]
    c = x.shape[-1] // n
    if not (
        y.ndim == 3
        and y.shape[-1] == c
        and y.numel() * n == x.numel()
        and hp.shape == (*y.shape[:2], n)
        and y.dtype == x.dtype
        and all(v.device == x.device for v in write)
        and (not identity or (x.shape[:2] == y.shape[:2] and hp.dtype == torch.float32))
        and (
            identity or (write[0].shape == (*hp.shape, n) and hp.dtype == write[0].dtype == x.dtype)
        )
    ):
        raise ValueError("Invalid HC4 residual, branch or gate layout")
