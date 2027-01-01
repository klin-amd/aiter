# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed inference-only BF16 FC2 for two Qwen3.5 dense MLP projections."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.fc2_gfx1201 import build_fc2
from .kernels.tensor_shim import _run_compiled, ptr_arg

_TEXT = (8, 384, 16, 2, 16, 8)
_VISION = (64, 256, 2, 16, 8)


def pack_fc2_weight(w):
    """Prepack a PyTorch linear weight [N, K] into contiguous WMMA fragments."""
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 weight")
    if w.shape not in ((1024, 4096), (2048, 6144)):
        raise ValueError("unsupported FC2 weight shape")
    n, k = w.shape
    if n == 1024:
        return w.reshape(n // 16, 16, k // 16, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
    # Pack once per layer. Each K tile contains 16 consecutive N fragments.
    return (
        w.reshape(n // 256, 16, 16, k // 16, 2, 8)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
    )


def _waves_for_rows(m, vision):
    """Choose the FC2 tile by projection and row count."""
    if vision:
        # The wider 96x256 tile helped only in these RX 9070 vision bands.
        if (
            4480 < m <= 4704
            or 5184 < m <= 5376
            or 11136 < m <= 11904
            or 14592 < m <= 16384
        ):
            return 8
        return 4
    if m > 2048:
        return 8
    # One 64-row tile needs 2048 / 256 = 8 wide workgroups.
    # Across a group of four row tiles, a half-full or smaller final
    # group ran faster with the narrower 128-column tile in MLP replay.
    row_tiles = (m + 63) // 64
    tail = row_tiles % 4
    return 4 if 0 < tail <= 2 else 8


def fc2_residual(x, packed, residual, bias=None):
    """Return BF16 linear(x, W, bias) + residual, or None for fallback.

    Pack the weight once with pack_fc2_weight. Text accepts 551 to 4096
    rows and a [2048, 6144] weight. Vision accepts 256 to 29760 rows,
    a [1024, 4096] weight and a [1024] bias. Accumulate the GEMM, bias
    and residual in FP32 before a single BF16 conversion. Before graph
    capture, warm the text tiles at 551 and 2048 rows and vision tiles
    at 256 and 4608 rows. On 28-WGP devices, also warm 704 text rows
    for the narrow 64-row tile. The caller must skip the next residual addition
    when this operation succeeds.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 2:
        return None
    m, k = x.shape
    if k == 4096 and 256 <= m <= 29760:
        n = 1024
        if not isinstance(bias, torch.Tensor) or bias.shape != (n,):
            return None
    elif k == 6144 and 551 <= m <= 4096 and bias is None:
        n = 2048
    else:
        return None
    inputs = (x, packed, residual) if bias is None else (x, packed, residual, bias)
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != x.device
        or t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t in inputs
    ):
        return None
    vision = bias is not None
    if residual.shape != (m, n) or packed.shape != (_VISION if vision else _TEXT):
        return None
    with torch.cuda.device(x.device):
        if get_gfx_runtime() != "gfx1201":
            return None
        waves = _waves_for_rows(m, vision)
        if (
            not vision
            and m <= 2048
            and torch.cuda.get_device_properties(x.device).multi_processor_count == 28
        ):
            # The 80-row tile is useful for long prefills ending on a paired tile.
            if m > 1792 and ((m + 79) // 80) % 2 == 0:
                launch = build_fc2(x.device, False, 4, text_rows=5)
            else:
                if m <= 640:
                    waves = 8
                elif m <= 768:
                    waves = 4
                launch = build_fc2(x.device, False, waves)
        else:
            launch = build_fc2(x.device, vision, waves)
        if (
            torch.cuda.is_current_stream_capturing()
            and getattr(launch, "_cf", None) is None
        ):
            return None
        stream = torch.cuda.current_stream()
        for t in inputs:
            t.record_stream(stream)
        out = x.new_empty((m, n))
        _run_compiled(
            launch,
            ptr_arg(x),
            ptr_arg(packed),
            ptr_arg(out),
            ptr_arg(x if bias is None else bias),
            ptr_arg(residual),
            m,
            stream,
        )
    return out
