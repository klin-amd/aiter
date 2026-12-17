# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed GDN prefill for gfx1201, with token-major intermediates.

Callers supply trusted contiguous int32 offsets [S+1] spanning the packed
tokens and one [sequence, local chunk] pair per 64-token chunk. Their values
stay on the device. The guards check shape and layout, not metadata contents.
Unsupported inputs return None so callers can use their existing path.
"""

import torch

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
        _run_compiled(
            _build_wy(k.device),
            *(
                ptr_arg(x)
                for x in (a, k, v, prefix, beta, cu_seqlens, chunk_indices, w, u)
            ),
            chunk_indices.shape[0],
            torch.cuda.current_stream(k.device),
        )
    return w, u
