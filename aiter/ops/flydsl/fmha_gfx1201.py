# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dispatch for packed BF16 ViT attention on gfx1201."""

from functools import lru_cache

import flydsl.expr as fx
import torch

from .kernels.fmha_gfx1201 import shared_kv
from .kernels.fmha_gfx1201.flash_attn_varlen_qkv_rope import build_varlen_qkv_rope
from .kernels.tensor_shim import _run_compiled, ptr_arg


def _shared_config(length, batch, total):
    """Return (waves, heads per group, layout) or use the direct RoPE kernel."""
    # Bound the staging allocation for large packs.
    if total > 32768:
        return None
    if batch == 1:
        if length == 8160:
            return 8, 16, "wide"
        if 6144 < length < 8160:
            return 16, 16, "standard"
        if 2048 < length <= 3072:
            return 8, 4, "standard"
    if batch == 9:
        if 1536 < length <= 2048:
            return 8, 16, "standard"
        if 2048 < length <= 3072:
            return 16, 16, "standard"
    if batch not in (3, 6):
        return None
    if length > 1024:
        # Use 64-key tiles for long packs. Only the exact maximum and
        # total together can establish uniform lengths without a GPU read.
        if batch == 6:
            return 8, 8, "long_first"
        if total == 3 * length:
            if length == 8160:
                return 8, 16, "fixed_8160"
            if 2432 < length <= 2560 or 2944 < length <= 3072:
                return 8, 2, "uniform"
            tail = length % 64
            if length <= 4096 and tail:
                return 8, 16, ("short_tail" if tail <= 32 else "full_tail")
        return 8, 16, "wide"
    if length <= 576:
        return None
    # Sparse BS6 packs spend more time staging KV than dense packs.
    if 640 < length <= 768 or 896 < length <= 960:
        if batch == 6 and 4 * total <= 18 * length:
            return None
        if batch == 3:
            return (16, 8, "standard") if length > 896 else None
    if batch == 3 and length > 960:
        return 16, 1, "standard"
    # Short BS3/BS6 packs use the 32-key WMMA tile. Four waves cover
    # 64 query rows per block, reducing idle rows in the last block.
    return 4, 16, "standard"


def _rope_config(length, batch, total):
    # Waves, transposed V rows per lane, heads per group and optional tail flag.
    # Use the direct tile for the measured BS16 and BS24 bands. It covers 192
    # query rows per block, with a fifth block ending at 960 rows.
    if batch == 24 and 748 <= length <= 1024:
        return (12, 2, 16) if length <= 960 else (16, 2, 16)
    if batch == 16 and 512 < length <= 960:
        return 12, 2, 16
    if batch == 1 and 256 < length <= 1024:
        return 8, 2, 1
    if batch == 3 and length <= 1024:
        if 128 < length <= 192:
            return 12, 2, 16, True
        if length <= 256:
            return 16, 2, 4
        if length <= 320:
            return 10, 2, 16
        if 384 < length <= 512:
            return 8, 2, 16
        return 12, 2, 16
    if batch == 6 and length <= 1024:
        if length <= 256 and total != batch * length:
            return 16, 2, 2
        if 256 < length <= 320 and 4 * total > 18 * length:
            return 10, 2, 16
        if (384 < length <= 448 and 4 * total > 18 * length) or 448 < length <= 512:
            return 16, 2, 16
        return 12, 2, 16
    if batch == 9 and length <= 1024:
        return (16, 2, 16) if length <= 256 else (12, 2, 16)
    if batch == 6 and 4608 < length <= 6144 and total != batch * length:
        return 16, 2, 8
    # For uniform packs, 12 waves cover 192 rows. Avoid an extra block
    # just past 576 and 960 rows on the multi-image paths.
    if total == batch * length:
        if batch == 8 and 512 < length <= 576:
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
    """Launch packed ViT attention without reading offsets back to the host.

    The caller supplies nondecreasing int32 offsets starting at zero and
    ending at the packed token count. max_seqlen must cover every sequence.
    """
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
        stream = torch.cuda.current_stream()
        # The launch uses raw pointers. Keep allocations from other streams
        # alive until this stream finishes both staging and attention.
        for tensor in (qkv, cos, sin, cu_seqlens):
            tensor.record_stream(stream)
        if out is None:
            out = qkv.new_empty(shape)
        else:
            out.record_stream(stream)
        shared = _shared_config(max_seqlen, batch, total)
        if shared is not None:
            return shared_kv.run(qkv, cos, sin, cu_seqlens, max_seqlen, out, *shared)
        config = _rope_config(max_seqlen, batch, total)
        q, k, v = qkv.view(total, 3, 16, 64).unbind(1)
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
            stream,
        )
    return out
