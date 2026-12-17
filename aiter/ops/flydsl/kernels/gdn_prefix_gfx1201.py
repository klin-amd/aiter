# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 gate prefix sum and beta-scaled KKT for packed BF16 GDN prefill."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec


@lru_cache(maxsize=24)
def build(device):
    waves = 4
    # A wave computes 16 rows of K beta @ K.T. The two 16-lane
    # halves own consecutive 8-column halves of each WMMA result.
    threads = waves * 32
    elem = fx.BFloat16

    def dot(a, b, acc):
        op = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem, fx.Float32))
        av = fx.make_rmem_tensor(8, elem)
        bv = fx.make_rmem_tensor(8, elem)
        cv = fx.make_rmem_tensor(8, fx.Float32)
        av.store(Vec(a))
        bv.store(Vec(b))
        cv.store(Vec(acc))
        fx.gemm(op, cv, av, bv, cv)
        return Vec(cv.load())

    # One 16-byte pad per row avoids the unpadded LDS bank conflicts.
    stride = 136

    @fx.struct
    class Store:
        kv: fx.Array[elem, 64 * stride, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gdn_prefix_kkt(
        K: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        Indices: fx.Pointer,
        P: fx.Pointer,
        A: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        idx = fx.block_idx.x * waves + tid // 32
        lane = tid % 32
        lo = lane % 16
        half = lane // 16
        head = (idx // 4) % 16
        block = idx // 64
        group = idx % 4
        row = group * 16 + lo
        cu = ptr_buf_tensor(C, elem=fx.Int32)
        ci = ptr_buf_tensor(Indices, elem=fx.Int32)
        seq = fx.Int32(buf_copy_load(ci, block * 2))
        chunk = fx.Int32(buf_copy_load(ci, block * 2 + 1))
        begin = fx.Int32(buf_copy_load(cu, seq)) + chunk * 64
        remain = fx.Int32(buf_copy_load(cu, seq + 1)) - begin
        length = (remain < 64).select(remain, fx.Int32(64))

        def view(ptr, stride, size, dtype, width):
            # Segment-bounded descriptors zero-fill tail loads and suppress tail stores.
            return ptr_buf_tensor(
                buf_base_i64(ptr) + fx.Int64(begin) * stride * size,
                elem=dtype,
                unit_elems=width,
                unit_stride=1,
                num_records_bytes=fx.Int64(length) * stride * size,
            )

        k = view(K, 2048, 2, elem, 8)
        g = view(G, 16, 4, fx.Float32, 1)
        beta = view(B, 16, 4, fx.Float32, 1)
        prefix = view(P, 16, 4, fx.Float32, 1)
        out = view(A, 1024, 4, fx.Float32, 4)
        lds = fx.SharedAllocator().allocate(Store).peek().kv.ptr

        def tile(off):
            p = fx.recast_iter(
                elem, fx.add_offset(lds, fx.make_int_tuple(fx.Int32(off)))
            )
            return fx.make_view(p, fx.make_layout(8, 1))

        for u in range_constexpr(8):
            rr = (tid // 16) + u * 8
            cc = (tid % 16) * 8
            off = (rr * 16 + head) * 128 + cc
            x = Vec(buf_copy_load(k, off, elem=elem, unit_elems=8))
            tile(rr * stride + cc).store(x)
        scale = fx.Float32(buf_copy_load(beta, row * 16 + head, elem=fx.Float32))
        ga = fx.Float32(buf_copy_load(g, lane * 16 + head, elem=fx.Float32))
        gb = fx.Float32(buf_copy_load(g, (lane + 32) * 16 + head, elem=fx.Float32))
        # Scan the two halves independently, then carry the first half.
        for r in range_constexpr(5):
            da = fx.Float32(fx.shuffle_up(ga, 1 << r, 32))
            db = fx.Float32(fx.shuffle_up(gb, 1 << r, 32))
            ga = (lane >= (1 << r)).select(ga + da, ga)
            gb = (lane >= (1 << r)).select(gb + db, gb)
        gb = gb + fx.Float32(fx.shuffle_idx(ga, fx.Int32(31), 32))
        if group == 0:
            buf_copy_store(prefix, lane * 16 + head, ga, elem=fx.Float32)
            buf_copy_store(prefix, (lane + 32) * 16 + head, gb, elem=fx.Float32)
        gr = fx.Float32(fx.shuffle_idx((row < 32).select(ga, gb), row % 32, 32))
        fx.gpu.barrier()
        zero = Vec.filled(8, 0.0, fx.Float32)
        acc = [zero for _ in range_constexpr(4)]
        for u in range_constexpr(8):
            keys = []
            for j in range_constexpr(4):
                pos = (lo + j * 16) * stride + u * 16 + half * 8
                keys.append(Vec(tile(pos).load()))
            qpos = row * stride + u * 16 + half * 8
            qv = Vec(tile(qpos).load())
            scaled = (qv.to(fx.Float32) * Vec.filled(8, scale, fx.Float32)).to(elem)
            for j in range_constexpr(4):
                acc[j] = dot(keys[j], scaled, acc[j])
        for j in range_constexpr(4):
            for part in range_constexpr(2):
                vals = []
                for i in range_constexpr(4):
                    col = j * 16 + half * 8 + part * 4 + i
                    gc = fx.Float32(
                        fx.shuffle_idx(ga if const_expr(j < 2) else gb, col % 32, 32)
                    )
                    weight = fx.exp2((gr - gc) * 1.4426950408889634, fastmath="fast")
                    z = fx.Float32(acc[j][part * 4 + i]) * weight
                    vals.append((row > col).select(z, fx.Float32(0.0)))
                dest = (row * 16 + head) * 64 + j * 16 + half * 8 + part * 4
                buf_copy_store(
                    out,
                    dest,
                    Vec.from_elements(vals, fx.Float32),
                    elem=fx.Float32,
                    unit_elems=4,
                )

    @flyc.jit
    def launch(
        K: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        Indices: fx.Pointer,
        P: fx.Pointer,
        A: fx.Pointer,
        chunks: fx.Int32,
        stream: fx.Stream,
    ):
        gdn_prefix_kkt(K, G, B, C, Indices, P, A).launch(
            grid=(chunks * (64 // waves), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch
