# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 projections with FP32 accumulation and fused Qwen MLP epilogues."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .kernels_common import LOG2E
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@lru_cache(maxsize=16)
def build_projection(device, gate, small=False):
    """Cache by GPU, epilogue and tile. The row count is a runtime argument."""
    # Short vision inputs use 96 x 128 blocks to expose more parallelism.
    # Larger ones use eight waves to cover 128 x 256 elements per block.
    large_vision = not gate and not small
    group, pad = 8, 8
    if large_vision:
        r, c, wm, wn, sk = 8, 2, 1, 8, 1
    elif gate:
        r, c, wm, wn, sk = 4, 4, 1, 4, 2
    else:
        r, c, wm, wn, sk = 6, 2, 1, 4, 2
    N, K = (12288, 2048) if gate else (4096, 1024)
    out_dim = N // 2 if gate else N
    bm, bn, bk = r * wm * 16, c * wn * 16, 16 * sk
    nt = wm * wn * 32
    nb = N // bn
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
    def project(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        B: fx.Pointer,
        T: fx.Pointer,
        rows: fx.Int32,
    ):
        x = ptr_buf_tensor(
            X, num_records_bytes=rows * (K * 2), elem=dtype, unit_elems=8, unit_stride=1
        )
        w = ptr_buf_tensor(W, elem=dtype, unit_elems=8, unit_stride=1)
        y = ptr_buf_tensor(
            Y,
            num_records_bytes=rows * (out_dim * 2),
            elem=dtype,
            unit_elems=8,
            unit_stride=1,
        )
        if const_expr(not gate):
            bias = ptr_buf_tensor(B, elem=dtype, unit_elems=8, unit_stride=1)
            lut = ptr_buf_tensor(T, elem=dtype, unit_elems=1)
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
        rm = wave // wn * (r * 16)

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
                    off = (n0 + j) * 16 * K + (t * sk + k) * 256 + lane * 8
                    regs.append(Vec(buf_copy_load(w, off, elem=dtype, unit_elems=8)))
            return regs

        def dot(buf, a, b):
            acc = [Vec(a[index]) for index in range_constexpr(r * c)]
            for k in range_constexpr(sk):
                inputs = [
                    Vec(lds(rm + i * 16 + lo, k * 16 + hi * 8, buf).load())
                    for i in range_constexpr(r)
                ]
                for index in range_constexpr(r * c):
                    if const_expr(not large_vision):
                        i = index // c
                        j = index % c
                    else:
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
            if const_expr(not large_vision):
                xr = load_x(nxt)
                wr = load_w(nxt)
                # Keep both loads ahead of the WMMA loop.
                fx.rocdl.sched_barrier(0)
            else:
                # Let the scheduler interleave vision loads and WMMA.
                wr = load_w(nxt)
                xr = load_x(nxt)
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
        if const_expr(gate):
            for i in range_constexpr(r):
                for j in range_constexpr(c // 2):
                    g = Vec(last[i * c + j * 2]).to(dtype)
                    u = Vec(last[i * c + j * 2 + 1]).to(dtype)
                    row = m0 + rm + i * 16 + lo
                    col = (n0 // 2 + j) * 16 + hi * 8
                    out = []
                    for index in range_constexpr(8):
                        z = fp(g[index])
                        out.append(
                            (
                                (z / (1.0 + fx.exp2(z * (-LOG2E), fastmath="fast")))
                                * fp(u[index])
                            ).to(dtype)
                        )
                    buf_copy_store(
                        y,
                        row * (N // 2) + col,
                        Vec.from_elements(out, dtype),
                        elem=dtype,
                        unit_elems=8,
                    )
        else:
            for j in range_constexpr(c):
                col = (n0 + j) * 16 + hi * 8
                b = Vec(buf_copy_load(bias, col, elem=dtype, unit_elems=8)).to(fp)
                for i in range_constexpr(r):
                    row = m0 + rm + i * 16 + lo
                    z = (Vec(last[i * c + j]) + b).to(dtype)
                    bits = z.bitcast(fx.Uint16)
                    v = []
                    for index in range_constexpr(8):
                        address = fx.Int32(fx.Uint32(bits[index]))
                        v.append(
                            dtype(buf_copy_load(lut, address, elem=dtype, unit_elems=1))
                        )
                    value = Vec.from_elements(v, dtype)
                    buf_copy_store(y, row * N + col, value, elem=dtype, unit_elems=8)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        Y: fx.Pointer,
        B: fx.Pointer,
        T: fx.Pointer,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        project(X, W, Y, B, T, rows).launch(
            grid=(((rows + bm - 1) // bm) * nb, 1, 1), block=(nt, 1, 1), stream=stream
        )

    launch.compile_hints = {"fast_fp_math": True, "unsafe_fp_math": True}
    return launch
