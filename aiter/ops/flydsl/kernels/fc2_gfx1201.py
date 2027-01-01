# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 down projection, optional bias and unscaled residual on gfx1201."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@lru_cache(maxsize=8)
def build_fc2(device, vision, waves, *, text_rows=4):
    """WMMA with a double-buffered input tile and packed weights."""
    # Each wave owns r x 2 WMMA fragments. Use extra waves for the wider
    # text projection to reuse X across twice as many output features.
    N, K = (1024, 4096) if vision else (2048, 6144)
    assert waves in (4, 8)
    assert text_rows == 4 or (not vision and (waves, text_rows) in ((4, 5), (8, 6)))
    r = (6 if waves == 8 else 5) if vision else text_rows
    c, wn, sk, group, pad = 2, waves, 4, 4, 8
    bm, bn, bk = r * 16, c * wn * 16, 16 * sk
    nt = wn * 32
    # Each step covers 64 input features, with an even step count.
    assert K % (2 * bk) == 0 and N % bn == 0
    nb = N // bn
    assert bm * bk % (nt * 8) == 0
    nr = bm * bk // (nt * 8)
    loops = K // bk
    stride = bk + pad
    sz = bm * stride
    dtype = fx.BFloat16
    fp = fx.Float32

    @fx.struct
    class Shared:
        x: fx.Array[dtype, 2 * sz, 16]

    def mma(a, b, acc):
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, dtype, fp))
        av = fx.make_rmem_tensor(8, dtype)
        bv = fx.make_rmem_tensor(8, dtype)
        cv = fx.make_rmem_tensor(8, fp)
        av.store(Vec(a))
        bv.store(Vec(b))
        cv.store(Vec(acc))
        fx.gemm(atom, cv, av, bv, cv)
        return Vec(cv.load())

    @flyc.kernel(known_block_size=[nt, 1, 1])
    def fc2_residual_kernel(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        B: fx.Pointer,
        R: fx.Pointer,
        rows: fx.Int32,
    ):
        # These descriptors zero out-of-range reads and drop tail stores.
        # Each BF16 row ends on a full eight-element vector.
        x = ptr_buf_tensor(
            X, num_records_bytes=rows * (K * 2), elem=dtype, unit_elems=8, unit_stride=1
        )
        w = ptr_buf_tensor(W, elem=dtype, unit_elems=8, unit_stride=1)
        y = ptr_buf_tensor(
            Y,
            num_records_bytes=rows * (N * 2),
            elem=dtype,
            unit_elems=8,
            unit_stride=1,
        )
        residual = ptr_buf_tensor(
            R, num_records_bytes=rows * (N * 2), elem=dtype, unit_elems=8, unit_stride=1
        )
        if const_expr(vision):
            bias = ptr_buf_tensor(B, elem=dtype, unit_elems=8, unit_stride=1)
        sm = fx.SharedAllocator().allocate(Shared).peek().x.ptr
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        wave = tid // 32
        lane = tid % 32
        lo = lane % 16
        hi = lane // 16
        # Group complete row tiles for weight reuse. Map the final partial group row-major.
        full = ((rows + bm - 1) // (group * bm)) * (group * nb)
        use_group = bid < full
        row_tile = use_group.select(
            bid // (group * nb) * group + bid % group, bid // nb
        )
        col_tile = use_group.select(bid // group % nb, bid % nb)
        m0 = row_tile * bm
        n0 = col_tile * (bn // 16) + (wave % wn) * c

        def lds(row, col, base):
            p = fx.recast_iter(
                dtype,
                fx.add_offset(
                    sm, fx.make_int_tuple(fx.Int32(base + row * stride + col))
                ),
            )
            return fx.make_view(p, fx.make_layout(8, 1))

        def load_x(t):
            regs = []
            for index in range_constexpr(nr):
                idx = tid + index * nt
                row = idx // (bk // 8)
                col = idx % (bk // 8) * 8
                off = (m0 + row) * K + t * bk + col
                regs.append(Vec(buf_copy_load(x, off, elem=dtype, unit_elems=8)))
            return regs

        def store_x(vals, base):
            for index in range_constexpr(nr):
                idx = tid + index * nt
                lds(idx // (bk // 8), idx % (bk // 8) * 8, base).store(Vec(vals[index]))

        def load_w(t):
            regs = []
            for k in range_constexpr(sk):
                for j in range_constexpr(c):
                    frag = n0 + j
                    if const_expr(vision):
                        block = frag * (K // 16) + t * sk + k
                    else:
                        # Text groups 16 neighboring N fragments at each K step.
                        block = (frag // 16) * K + (t * sk + k) * 16 + frag % 16
                    off = block * 256 + lane * 8
                    regs.append(Vec(buf_copy_load(w, off, elem=dtype, unit_elems=8)))
            return regs

        def dot(buf, a, b):
            acc = [Vec(a[index]) for index in range_constexpr(r * c)]
            for k in range_constexpr(sk):
                inputs = [
                    Vec(lds(i * 16 + lo, k * 16 + hi * 8, buf).load())
                    for i in range_constexpr(r)
                ]
                for index in range_constexpr(r * c):
                    i = index % r
                    j = index // r
                    acc[i * c + j] = mma(b[k * c + j], inputs[i], acc[i * c + j])
            return acc

        wt = load_w(fx.Int32(0))
        store_x(load_x(fx.Int32(0)), 0)
        fx.gpu.barrier()
        init = [Vec.filled(8, 0.0, fp) for _ in range_constexpr(r * c)] + wt
        for it, state in range(0, loops - 1, 1, init=init):
            step = fx.Int32(it)
            nxt = step + 1
            buf = (step & 1) * sz
            xr = load_x(nxt)
            wr = load_w(nxt)
            # FlyDSL 0.5.5 has no generic scheduling fence. Keep the next
            # loads ahead of the current WMMA without a workgroup wait.
            fx.rocdl.sched_barrier(0)
            a = dot(
                buf, state, [Vec(state[r * c + z]) for z in range_constexpr(sk * c)]
            )
            store_x(xr, sz - buf)
            fx.gpu.barrier()
            result = yield a + wr
        last = dot(
            fx.Int32(sz),
            result,
            [Vec(result[r * c + z]) for z in range_constexpr(sk * c)],
        )
        # No BF16 rounding between the dot product, bias and residual.
        for j in range_constexpr(c):
            col = (n0 + j) * 16 + hi * 8
            if const_expr(vision):
                b = Vec(buf_copy_load(bias, col, elem=dtype, unit_elems=8)).to(fp)
            for i in range_constexpr(r):
                row = m0 + i * 16 + lo
                off = row * N + col
                skip = Vec(buf_copy_load(residual, off, elem=dtype, unit_elems=8))
                acc = Vec(last[i * c + j])
                if const_expr(vision):
                    acc = acc + b
                value = (acc + skip.to(fp)).to(dtype)
                buf_copy_store(y, off, value, elem=dtype, unit_elems=8)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        B: fx.Pointer,
        R: fx.Pointer,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        fc2_residual_kernel(X, W, Y, B, R, rows).launch(
            grid=(((rows + bm - 1) // bm) * nb, 1, 1), block=(nt, 1, 1), stream=stream
        )

    launch.compile_hints = {"fast_fp_math": True, "unsafe_fp_math": True}
    return launch
