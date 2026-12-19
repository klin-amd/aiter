# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed Qwen MLP projections for BF16 inference on gfx1201."""

import torch
import torch.nn.functional as F

from .kernels.mlp_gfx1201 import build_projection
from .kernels.tensor_shim import _run_compiled, ptr_arg


_TEXT = (384, 2, 128, 2, 16, 8)
_VISION = (256, 64, 2, 16, 8)


def pack_mlp_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack once after loading or replacing the original BF16 weight."""
    if weight.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 weight")
    # Address one WMMA fragment at a time. Each lane reads eight values.
    if weight.shape == (12288, 2048):
        # Interleave gate and up fragments so one wave can compute both.
        return (
            weight.reshape(2, 384, 16, 128, 2, 8).permute(1, 0, 3, 4, 2, 5).contiguous()
        )
    if weight.shape == (4096, 1024):
        return weight.reshape(256, 16, 64, 2, 8).permute(0, 2, 3, 1, 4).contiguous()
    raise ValueError("expected stacked Gate/Up [12288, 2048] or FC1 [4096, 1024]")


def gelu_table(device: torch.device) -> torch.Tensor:
    """Index the exact PyTorch GELU result by the input BF16 bit pattern."""
    bits = torch.arange(65536, dtype=torch.int32, device=device).short()
    return F.gelu(bits.view(torch.bfloat16), approximate="none")


def mlp_projection(x, packed, bias=None, table=None, *, out=None):
    """Return SiLU(gate) * up or GELU(FC1 + bias), or None for unsupported calls.

    Pass a 2D input and the result of pack_mlp_weight. Only vision uses
    bias and the lookup table. Warm each tile before graph capture.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 2:
        return None
    rows, features = x.shape
    if features == 2048 and 551 <= rows <= 2048:
        if bias is not None or table is not None:
            return None
        gate = True
        bias = table = x  # Unused pointer arguments in the text specialization.
    elif features == 1024 and 256 <= rows <= 29760:
        if not isinstance(bias, torch.Tensor) or bias.shape != (4096,):
            return None
        if not isinstance(table, torch.Tensor) or table.shape != (65536,):
            return None
        gate = False
    else:
        return None

    if not isinstance(packed, torch.Tensor) or packed.shape != (
        _TEXT if gate else _VISION
    ):
        return None
    inputs = (x, packed, bias, table)
    if any(
        t.device != x.device
        or t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t in inputs
    ):
        return None
    shape = (rows, 6144 if gate else 4096)
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or out.shape != shape
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
        or out.data_ptr() % 16
        or any(
            out.data_ptr() < t.data_ptr() + t.nbytes
            and t.data_ptr() < out.data_ptr() + out.nbytes
            for t in inputs
        )
    ):
        return None
    if (
        getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "").split(
            ":"
        )[0]
        != "gfx1201"
    ):
        return None
    with torch.cuda.device(x.device):
        launch = build_projection(x.device, gate, not gate and rows <= 2048)
        if (
            torch.cuda.is_current_stream_capturing()
            and getattr(launch, "_cf", None) is None
        ):
            return None
        if out is None:
            out = x.new_empty(shape)
        _run_compiled(
            launch,
            ptr_arg(x),
            ptr_arg(packed),
            ptr_arg(out),
            ptr_arg(bias),
            ptr_arg(table),
            rows,
            torch.cuda.current_stream(),
        )
    return out
