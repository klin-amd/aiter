# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed GDN prefill for gfx1201, with token-major intermediates.

Callers supply trusted contiguous int32 offsets [S+1] spanning the packed
tokens and one [sequence, local chunk] pair per chunk (8 tokens for convolution,
64 for prefix and WY). Guards check shape and layout. Metadata values stay
on the device and must be validated by the caller.
Unsupported inputs return None so callers can use their existing path.
"""

import torch

from .kernels.gdn_conv_gfx1201 import build as _build_conv
from .kernels.gdn_prefix_gfx1201 import build as _build_prefix
from .kernels.gdn_wy_gfx1201 import build as _build_wy
from .kernels.tensor_shim import _run_compiled, ptr_arg


def _supported(k, g, beta, cu, ci):
    args = (k, g, beta, cu, ci)
    if not all(torch.is_tensor(x) for x in args) or not k.is_cuda or k.ndim != 4:
        return False
    n = k.shape[1]
    return (
        0 < n <= 8192
        and k.shape == (1, n, 16, 128)
        and k.dtype == torch.bfloat16
        and g.shape == beta.shape == (1, n, 16)
        and g.dtype == beta.dtype == torch.float32
        and cu.dtype == ci.dtype == torch.int32
        and cu.ndim == 1
        and cu.numel() >= 2
        and ci.ndim == 2
        and ci.shape[1] == 2
        and (n + 63) // 64 <= ci.shape[0] <= n
        and all(x.device == k.device and x.is_contiguous() for x in args)
        and k.data_ptr() % 16 == 0
        # The node-wide runtime query can identify a different GPU on mixed hosts.
        and getattr(
            torch.cuda.get_device_properties(k.device), "gcnArchName", ""
        ).split(":")[0]
        == "gfx1201"
    )


def gdn_prefix_kkt(k, g, beta, cu_seqlens, chunk_indices):
    """Return the FP32 gate scan [1,T,16] and strict lower KKT [1,T,16,64].

    Each chunk restarts the natural-log scan. K is BF16 [1,T,16,128],
    g and beta are FP32 [1,T,16]. The maximum packed length is 8192.
    """
    args = (k, g, beta, cu_seqlens, chunk_indices)
    if not _supported(*args):
        return None
    with torch.cuda.device(k.device):
        prefix = torch.empty_like(g)
        a = g.new_empty((1, k.shape[1], 16, 64))
        _run_compiled(
            _build_prefix(k.device),
            *(ptr_arg(x) for x in (*args, prefix, a)),
            chunk_indices.shape[0],
            torch.cuda.current_stream(k.device),
        )
    return prefix, a


def gdn_solve_wy(a, k, v, prefix, beta, cu_seqlens, chunk_indices):
    """Return BF16 W and U in [1,T,16,128] without materializing the inverse.

    Pass the FP32 strict lower matrix and natural-log prefix returned by
    gdn_prefix_kkt. Values must match the key layout. For fewer than 64
    packed tokens or when the caller needs the inverse, use the separate ops.
    """
    if not _supported(k, prefix, beta, cu_seqlens, chunk_indices):
        return None
    n = k.shape[1]
    if (
        n < 64
        or not all(
            torch.is_tensor(x)
            and x.device == k.device
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            for x in (a, v)
        )
        or a.shape != (1, n, 16, 64)
        or a.dtype != torch.float32
        or v.shape != k.shape
        or v.dtype != k.dtype
    ):
        return None
    with torch.cuda.device(k.device):
        w = torch.empty_like(k)
        u = torch.empty_like(v)
        # The unpadded layout and four-wave hint were measured together.
        long_step = 4096 < n <= 5632
        _run_compiled(
            _build_wy(k.device, long_step),
            *(
                ptr_arg(x)
                for x in (a, k, v, prefix, beta, cu_seqlens, chunk_indices, w, u)
            ),
            chunk_indices.shape[0],
            torch.cuda.current_stream(k.device),
        )
    return w, u


def gdn_conv_prep(
    x,
    weight,
    state,
    cu_seqlens,
    state_indices,
    has_history,
    chunk_seq,
    chunk_idx,
    a,
    b,
    a_log,
    dt_bias,
    num_decodes,
):
    """Apply bias-free width-4 causal Conv1D, SiLU and packed GDN preparation.

    Expect 1024 to 5632 BF16 QKV rows with 16 heads of width 128 per
    projection across 3 to 12 sequences. The first num_decodes sequences have one token each.
    For the remaining rows return normalized Q/K, V and FP32 gate and beta.
    Decode rows are returned first, in packed QKV layout.

    Trusted scheduler metadata stays on device. Offsets must increase strictly
    from 0 to the input row count. Each sequence owns a distinct, valid,
    writable state page disjoint from the inputs. Supply one (sequence, zero-based local chunk)
    pair per eight tokens, including each partial tail, with no duplicates.
    The caller must guarantee these values, including exclusive state access.

    Unsupported shapes or layouts return None without touching state. Success
    writes three history rows per sequence to state. Do not retry after launch.
    """
    args = (
        x,
        weight,
        state,
        cu_seqlens,
        state_indices,
        has_history,
        chunk_seq,
        chunk_idx,
        a,
        b,
        a_log,
        dt_bias,
    )
    if not all(torch.is_tensor(t) for t in args) or not x.is_cuda:
        return None
    if x.ndim != 2 or not 1024 <= x.shape[0] <= 5632:
        return None
    rows = x.shape[0]
    batch = state_indices.numel()
    chunks = chunk_seq.numel()
    if not (
        3 <= batch <= 12
        and type(num_decodes) is int
        and 0 < num_decodes < batch
        and all(t.device == x.device and t.layout == torch.strided for t in args)
        and x.shape[1] == 6144
        and x.stride() == (8192, 1)
        and weight.shape == (6144, 4)
        and weight.is_contiguous()
        and state.ndim == 3
        and state.shape[1:] == (6144, 3)
        and state.stride() == (589824, 1, 6144)
        and state.size(0) >= batch
        and state.size(0) * 589824 * 2 < 2**31
        and all(t.data_ptr() % 8 == 0 for t in (x, weight, state))
        and a.shape == b.shape == (rows, 16)
        and a.stride() == b.stride() == (32, 1)
        and a_log.shape == dt_bias.shape == (16,)
        and a_log.is_contiguous()
        and dt_bias.is_contiguous()
        and a_log.dtype == torch.float32
        and all(t.dtype == torch.bfloat16 for t in (x, weight, state, a, b, dt_bias))
        and state_indices.shape == has_history.shape == (batch,)
        and has_history.dtype == torch.bool
        and has_history.is_contiguous()
        and cu_seqlens.shape == (batch + 1,)
        and (rows + 7) // 8 <= chunks <= (rows + 7) // 8 + batch - 1
        and chunk_seq.shape == chunk_idx.shape == (chunks,)
        and all(
            t.dtype == torch.int32 and t.is_contiguous()
            for t in (cu_seqlens, state_indices, chunk_seq, chunk_idx)
        )
        # Check the tensor's device on hosts with multiple GPU architectures.
        and getattr(
            torch.cuda.get_device_properties(x.device), "gcnArchName", ""
        ).split(":")[0]
        == "gfx1201"
    ):
        return None
    with torch.cuda.device(x.device):
        n = rows - num_decodes
        outputs = (
            x.new_empty((num_decodes, 6144)),
            *(x.new_empty((n, 16, 128)) for _ in range(3)),
            a_log.new_empty((n, 16)),
            a_log.new_empty((n, 16)),
        )
        # Keep fixed grids for the original cases. Share one compiled
        # launcher across all other mixed steps, including partial tails.
        fixed = rows if rows in (2048, 4096) and batch <= 10 else 0
        _run_compiled(
            _build_conv(x.device, fixed),
            *(ptr_arg(t) for t in (*args, *outputs)),
            chunks,
            num_decodes,
            rows,
            torch.cuda.current_stream(x.device),
        )
    return outputs
