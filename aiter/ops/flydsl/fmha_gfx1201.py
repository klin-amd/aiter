# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dispatch for packed BF16 ViT attention on gfx1201."""

from functools import lru_cache

import flydsl.expr as fx
import torch

from .kernels.fmha_gfx1201.flash_attn_varlen_qkv_rope import build_varlen_qkv_rope
from .kernels.tensor_shim import _run_compiled, ptr_arg


def _rope_config(length, batch, total):
    # (waves, transposed V rows per lane, consecutive heads per group).
    if batch == 3 and total == batch * length:
        if 576 < length <= 1024:
            return 16, 2, 1
        if 1024 < length <= 1536:
            return 12, 2, 1
        if 1536 < length <= 4608:
            return 16, 2, 16
        if 4608 < length <= 6144:
            return 16, 2, 8
    if batch == 6 and total != batch * length:
        if length <= 256:
            return 16, 2, 2
        if 1024 < length <= 1536:
            return 16, 2, 16
        if 1536 < length <= 2048:
            return 12, 2, 16
        if 2048 < length <= 4608:
            return 12, 2, 8
        if 4608 < length <= 6144:
            return 16, 2, 8
    # For uniform packs, 12 waves cover 192 rows. Avoid an extra block
    # just past 576 and 960 rows on the multi-image paths.
    if total == batch * length:
        if batch == 1:
            if 256 < length <= 576 or 768 < length <= 960:
                return 12, 2, 4
            if 2048 < length <= 2880:
                return 12, 2, 16
        if batch in (8, 16) and 512 < length <= 576:
            return 12, 2, 4
        if batch == 8 and 896 < length <= 1024:
            return (12, 2, 4) if length <= 960 else (16, 2, 2)
    if length <= 256:
        return 12, 2, 16
    if length <= 1024:
        return 16, 2, 4
    if length <= 4608:
        return 16, 4, 16
    return 32, 2, 16


@lru_cache(maxsize=32)
def _rope_kernel(device, config):
    return build_varlen_qkv_rope(*config)


def flash_attn_varlen_qkv_rope_fwd_gfx1201(
    qkv, num_heads, cos, sin, cu_seqlens, max_seqlen, softmax_scale=None, out=None
):
    """Use device-resident prefix sums. The caller supplies their maximum length."""
    if (
        num_heads != 16
        or not isinstance(max_seqlen, int)
        or not 1 <= max_seqlen <= 8160
        or (
            softmax_scale is not None
            and (torch.is_tensor(softmax_scale) or softmax_scale != 0.125)
        )
        or qkv.shape[1:] not in ((3072,), (1, 3072), (3, 16, 64))
        or any(
            not torch.is_tensor(t)
            or t.device != qkv.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for t in (qkv, cos, sin)
        )
        or not torch.is_tensor(cu_seqlens)
        or cu_seqlens.device != qkv.device
        or cu_seqlens.dtype != torch.int32
        or cu_seqlens.ndim != 1
        or not cu_seqlens.is_contiguous()
    ):
        return None
    total = qkv.shape[0]
    batch = cu_seqlens.numel() - 1
    if (
        not 1 <= batch <= 65535
        or not 0 < total <= min(batch * max_seqlen, (2**31 - 1) // 6144)
        or cos.shape != (total, 32)
        or sin.shape != cos.shape
    ):
        return None
    shape = (total, 16, 64)
    if out is not None and (
        not torch.is_tensor(out)
        or out.device != qkv.device
        or out.shape != shape
        or out.dtype != qkv.dtype
        or not out.is_contiguous()
        or out.data_ptr() % 16
        or any(
            out.data_ptr() < t.data_ptr() + t.nbytes
            and t.data_ptr() < out.data_ptr() + out.nbytes
            for t in (qkv, cos, sin, cu_seqlens)
        )
    ):
        return None
    with torch.cuda.device(qkv.device):
        q, k, v = qkv.view(total, 3, 16, 64).unbind(1)
        if out is None:
            out = qkv.new_empty(shape)
        if (
            batch in (3, 6)
            and total <= 32768
            and (256 < max_seqlen <= 1024 or 2048 < max_seqlen <= 8160)
        ):
            from .kernels.fmha_gfx1201 import shared_kv

            return shared_kv.run(qkv, cos, sin, cu_seqlens, max_seqlen, out)
        config = _rope_config(max_seqlen, batch, total)
        launch = _rope_kernel(qkv.device, config)
        _run_compiled(
            launch,
            ptr_arg(q),
            ptr_arg(k),
            ptr_arg(v),
            ptr_arg(out),
            ptr_arg(cu_seqlens, fx.Int32),
            ptr_arg(cos),
            ptr_arg(sin),
            batch,
            max_seqlen,
            torch.cuda.current_stream(),
        )
    return out
