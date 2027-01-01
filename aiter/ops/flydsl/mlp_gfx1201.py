# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed Qwen MLP projections for BF16 inference on gfx1201."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from .kernels.mlp_gfx1201 import build_projection
from .kernels.tensor_shim import _run_compiled, ptr_arg

_TEXT = (384, 2, 128, 2, 16, 8)
_VISION = (256, 64, 2, 16, 8)


class PackedProjection(NamedTuple):
    """The logical dimensions may be smaller than the packed allocation."""

    data: torch.Tensor
    n: int
    k: int
    gate: bool


def _packed_shape(n, k, gate):
    tiles = ((n // 2 if gate else n) + 15) // 16
    pair = (2,) if gate else ()
    return (tiles, *pair, (k + 63) // 64 * 4, 2, 16, 8)


def pack_projection_weight(weight: torch.Tensor, *, gate: bool) -> PackedProjection:
    """Pack [N,K] once. Set gate=True for stacked gate/up, False for GELU FC1."""
    if weight.ndim != 2 or weight.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 matrix")
    n, k = weight.shape
    if not isinstance(gate, bool) or not n or not k or (gate and n % 2):
        raise ValueError("expected a nonempty matrix with even N for gate/up")
    parts = 2 if gate else 1
    width = n // parts
    hp, kp = (width + 15) // 16 * 16, (k + 63) // 64 * 64
    if parts * hp * kp * 2 >= 2**31:
        raise ValueError("packed weight exceeds the supported addressing range")
    # Pad each half independently so a gate tail cannot consume an up row.
    w = weight.reshape(parts, width, k)
    if hp != width or kp != k:
        w = F.pad(w, (0, kp - k, 0, hp - width))
    data = (
        w.reshape(parts, hp // 16, 16, kp // 16, 2, 8)
        .permute(1, 0, 3, 4, 2, 5)
        .contiguous()
    )
    return PackedProjection(data if gate else data.squeeze(1), n, k, gate)


def pack_mlp_weight(weight: torch.Tensor) -> torch.Tensor:
    """Preserve the original Qwen tensor layout and shape contract."""
    if weight.shape == (12288, 2048):
        return pack_projection_weight(weight, gate=True).data
    if weight.shape == (4096, 1024):
        return pack_projection_weight(weight, gate=False).data
    raise ValueError("expected stacked Gate/Up [12288, 2048] or FC1 [4096, 1024]")


def gelu_table(device: torch.device) -> torch.Tensor:
    """Index the exact PyTorch GELU result by the input BF16 bit pattern."""
    bits = torch.arange(65536, dtype=torch.int32, device=device).short()
    return F.gelu(bits.view(torch.bfloat16), approximate="none")


def mlp_projection(x, packed, bias=None, table=None, *, out=None, block_n=None):
    """Return SiLU(gate) * up or GELU(FC1 + bias), or None for unsupported calls.

    Pass a tensor from pack_mlp_weight for the original Qwen dispatch limits.
    For other sizes pass the complete result of pack_projection_weight. Only
    GELU uses bias and table. The optional block_n selects 256/512 for gate/up
    or 128/256 for GELU. Warm each shape and tile before graph capture.
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 2:
        return None
    rows, features = x.shape
    if isinstance(packed, PackedProjection):
        packed, n, k, gate = packed
        if rows <= 0 or k != features or k <= 0 or n <= 0 or (gate and n % 2):
            return None
        expected = _packed_shape(n, k, gate)
    elif features == 2048 and 551 <= rows <= 2048:
        n, expected, gate = 12288, _TEXT, True
    elif features == 1024 and 256 <= rows <= 29760:
        n, expected, gate = 4096, _VISION, False
    else:
        return None
    if not isinstance(packed, torch.Tensor) or packed.shape != expected:
        return None
    if block_n is None:
        block_n = 512 if gate else (128 if rows <= 2048 else 256)
    if gate:
        if bias is not None or table is not None or block_n not in (256, 512):
            return None
        bias = table = x  # Unused in the gate epilogue.
    else:
        if block_n not in (128, 256):
            return None
        if not isinstance(bias, torch.Tensor) or bias.shape != (n,):
            return None
        if not isinstance(table, torch.Tensor) or table.shape != (65536,):
            return None
    width = n // 2 if gate else n
    k_pad = (-features) % 64
    out_pad = (-width) % 8
    # Include the largest M tile in the signed buffer offset bound.
    if (
        max(packed.nbytes, (rows + 127) * max(features + k_pad, width + out_pad) * 2)
        >= 2**31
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
    shape = (rows, width)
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
        launch = build_projection(x.device, gate, n, features, block_n)
        if (
            torch.cuda.is_current_stream_capturing()
            and getattr(launch, "_cf", None) is None
        ):
            return None
        if out is None:
            out = x.new_empty(shape)
        a = F.pad(x, (0, k_pad)) if k_pad else x
        if not gate and out_pad:
            bias = F.pad(bias, (0, out_pad))
        y = x.new_empty((rows, width + out_pad)) if out_pad else out
        _run_compiled(
            launch,
            ptr_arg(a),
            ptr_arg(packed),
            ptr_arg(y),
            ptr_arg(bias),
            ptr_arg(table),
            rows,
            torch.cuda.current_stream(),
        )
        if out_pad:
            out.copy_(y[:, :width])
    return out
