# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 fused triangular solve and WY reconstruction for packed GDN prefill."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


@lru_cache(maxsize=16)
def build(device, long_step=False):
    threads = 128
    elem = fx.BFloat16
    fp = fx.Float32
    pitch = 64 if long_step else 68
    attrs = {"rocdl.waves_per_eu": 4} if long_step else {}
    # Temporaries live in the unused top-right quadrant. After loading
    # the inverse into registers, all 4 waves reuse this LDS for WY.
    scratch = 32

    def dot(a, b, acc):
        op = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem, fp))
        av = fx.make_rmem_tensor(8, elem)
        bv = fx.make_rmem_tensor(8, elem)
        cv = fx.make_rmem_tensor(8, fp)
        av.store(Vec(a))
        bv.store(Vec(b))
        cv.store(Vec(acc))
        fx.gemm(op, cv, av, bv, cv)
        return Vec(cv.load())

    @fx.struct
    class Store:
        mat: fx.Array[fp, 64 * pitch, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def solve_wy(
        A: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        Indices: fx.Pointer,
        W: fx.Pointer,
        U: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        lo = lane % 16
        half = lane // 16
        head = fx.block_idx.x % 16
        block = fx.block_idx.x // 16
        cu = ptr_buf_tensor(C, elem=fx.Int32)
        ci = ptr_buf_tensor(Indices, elem=fx.Int32)
        seq = fx.Int32(buf_copy_load(ci, block * 2))
        chunk = fx.Int32(buf_copy_load(ci, block * 2 + 1))
        begin = fx.Int32(buf_copy_load(cu, seq)) + chunk * 64
        remain = fx.Int32(buf_copy_load(cu, seq + 1)) - begin
        length = (remain < 64).select(remain, fx.Int32(64))

        def view(ptr, stride, size, dtype, width):
            return ptr_buf_tensor(
                buf_base_i64(ptr) + fx.Int64(begin) * stride * size,
                elem=dtype,
                unit_elems=width,
                unit_stride=1,
                num_records_bytes=fx.Int64(length) * stride * size,
            )

        a = view(A, 1024, 4, fp, 4)
        k = view(K, 2048, 2, elem, 8)
        v = view(V, 2048, 2, elem, 8)
        g = view(G, 16, 4, fp, 1)
        beta = view(B, 16, 4, fp, 1)
        w = view(W, 2048, 2, elem, 8)
        u = view(U, 2048, 2, elem, 8)
        mem = fx.SharedAllocator().allocate(Store).peek()
        sm = mem.mat.ptr
        rhs = fx.recast_iter(elem, sm)

        def tile(off):
            p = fx.recast_iter(fp, fx.add_offset(sm, fx.make_int_tuple(fx.Int32(off))))
            return fx.make_view(p, fx.make_layout(4, 1))

        def get(off):
            return fp(fx.ptr_load(sm + fx.Int32(off)))

        def row8(off):
            p = fx.recast_iter(
                elem, fx.add_offset(rhs, fx.make_int_tuple(fx.Int32(off)))
            )
            return fx.make_view(p, fx.make_layout(8, 1))

        # Load strictly lower 64x64 A. Each wave inverts one 16x16 diagonal.
        for part in range_constexpr(8):
            rr = tid // 16 + part * 8
            cc = tid % 16 * 4
            raw = Vec(
                buf_copy_load(a, (rr * 16 + head) * 64 + cc, elem=fp, unit_elems=4)
            )
            tile(rr * pitch + cc).store(raw)
        fx.gpu.barrier()
        diag = wave * 16
        rawdiag = [get((diag + i) * pitch + diag + lo) for i in range_constexpr(16)]
        cols = []
        for i in range_constexpr(16):
            val = -rawdiag[i]
            for j in range_constexpr(1, i):
                coef = fp(fx.shuffle_idx(rawdiag[i], fx.Int32(j), 32))
                val = val - coef * cols[j]
            cols.append(val)
        fx.gpu.barrier()
        if half == 0:
            for i in range_constexpr(16):
                fx.ptr_store(
                    (lo == i).select(fp(1.0), cols[i]),
                    sm + fx.Int32((diag + i) * pitch + diag + lo),
                )
        fx.gpu.barrier()

        # Invert two independent 32x32 blocks, then join the halves.
        # For [D,0;X,E] the lower off-diagonal block is -inv(E) X inv(D).
        def product(left, right, rs, n, negate):
            acc = Vec.filled(4, 0.0, fp)
            for t in range_constexpr(n):
                coef = get(left + t)
                vec = Vec(tile(right + t * rs).load())
                acc = acc + Vec.filled(4, coef, fp) * vec
            if const_expr(negate):
                acc = Vec.filled(4, 0.0, fp) - acc
            return acc

        origin = (tid // 64) * 32
        rr = (tid // 4) % 16
        cc = tid % 4 * 4
        low = (origin + 16) * pitch + origin
        tmp = scratch + (tid // 64) * 16
        first = product(low + 16 + rr * pitch, low + cc, pitch, 16, False)
        tile(tmp + rr * pitch + cc).store(first)
        fx.gpu.barrier()
        last = product(tmp + rr * pitch, origin * pitch + origin + cc, pitch, 16, True)
        tile(low + rr * pitch + cc).store(last)
        fx.gpu.barrier()

        cc2 = tid % 8 * 4
        for part in range_constexpr(2):
            rr2 = tid // 8 + part * 16
            val2 = product((rr2 + 32) * pitch, cc2, pitch, 32, False)
            tile(scratch + rr2 * pitch + cc2).store(val2)
        fx.gpu.barrier()
        for part in range_constexpr(2):
            rr2 = tid // 8 + part * 16
            val3 = product((rr2 + 32) * pitch + 32, scratch + cc2, pitch, 32, True)
            tile((rr2 + 32) * pitch + cc2).store(val3)
        fx.gpu.barrier()

        # WMMA uses the transposed RHS and a row of the BF16 inverse.
        ai = []
        for i in range_constexpr(4):
            for j in range_constexpr(i + 1):
                pos = (i * 16 + lo) * pitch + j * 16 + half * 8
                lo4 = Vec(tile(pos).load()).to(elem)
                hi4 = Vec(tile(pos + 4).load()).to(elem)
                ai.append(lo4.shuffle(hi4, [0, 1, 2, 3, 4, 5, 6, 7]))
        fx.gpu.barrier()
        scales = []
        gates = []
        for i in range_constexpr(4):
            rr3 = i * 16 + lane // 2
            scales.append(fp(buf_copy_load(beta, rr3 * 16 + head, elem=fp)))
            gates.append(
                fp(
                    fx.exp2(
                        fp(buf_copy_load(g, rr3 * 16 + head, elem=fp))
                        * 1.4426950408889634,
                        fastmath="afn",
                    )
                )
            )
        base = wave * 64 * 24
        for panel in range_constexpr(4):
            feature = (panel % 2) * 64 + wave * 16
            for i in range_constexpr(4):
                rr3 = i * 16 + lane // 2
                off = (rr3 * 16 + head) * 128 + feature + (lane % 2) * 8
                if const_expr(panel < 2):
                    vec = Vec(buf_copy_load(v, off, elem=elem, unit_elems=8))
                    scaled = vec.to(fp) * Vec.filled(8, scales[i], fp)
                else:
                    vec = Vec(buf_copy_load(k, off, elem=elem, unit_elems=8))
                    scaled = (
                        vec.to(fp)
                        * Vec.filled(8, scales[i], fp)
                        * Vec.filled(8, gates[i], fp)
                    )
                row8(base + rr3 * 24 + (lane % 2) * 8).store(scaled.to(elem))
            fx.gpu.barrier()
            fragments = []
            for j in range_constexpr(4):
                vals = []
                for z in range_constexpr(8):
                    vals.append(
                        fx.ptr_load(
                            rhs + fx.Int32(base + (j * 16 + half * 8 + z) * 24 + lo)
                        )
                    )
                fragments.append(Vec.from_elements(vals, elem))
            fx.gpu.barrier()
            for i in range_constexpr(4):
                acc = Vec.filled(8, 0.0, fp)
                for j in range_constexpr(i + 1):
                    acc = dot(fragments[j], ai[i * (i + 1) // 2 + j], acc)
                dest = ((i * 16 + lo) * 16 + head) * 128 + feature + half * 8
                if const_expr(panel < 2):
                    buf_copy_store(u, dest, acc.to(elem), elem=elem, unit_elems=8)
                else:
                    buf_copy_store(w, dest, acc.to(elem), elem=elem, unit_elems=8)

    @flyc.jit
    def launch(
        A: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        Indices: fx.Pointer,
        W: fx.Pointer,
        U: fx.Pointer,
        chunks: fx.Int32,
        stream: fx.Stream,
    ):
        solve_wy(A, K, V, G, B, C, Indices, W, U, value_attrs=attrs).launch(
            grid=(chunks * 16, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch
