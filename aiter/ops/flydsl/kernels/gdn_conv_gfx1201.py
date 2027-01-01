# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Width-4 causal convolution and GDN preparation for mixed gfx1201 batches."""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


@lru_cache(maxsize=16)
def build(device, fixed_rows):
    elem = fx.BFloat16
    threads = 32

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def conv_gdn(
        X: fx.Pointer,
        W: fx.Pointer,
        S: fx.Pointer,
        CU: fx.Pointer,
        ID: fx.Pointer,
        H: fx.Pointer,
        BI: fx.Pointer,
        TI: fx.Pointer,
        AA: fx.Pointer,
        BB: fx.Pointer,
        L: fx.Pointer,
        F: fx.Pointer,
        D: fx.Pointer,
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        n: fx.Int32,
        d: fx.Int32,
        rows: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid
        block = fx.block_idx.x
        # Each chunk uses 48 waves, one per 128-channel Q/K/V head.
        count = n * 48
        # Separate blocks compute g and beta concurrently with the convolution.
        if block >= count:
            i = (block - count) * threads + tid
            head = i % 16
            total = fixed_rows if const_expr(fixed_rows != 0) else rows
            if i < (total - d) * 16:

                def rd(ptr, j, ty):
                    return fx.Float32(
                        buf_copy_load(ptr_buf_tensor(ptr, elem=ty), j, elem=ty)
                    )

                off = (i // 16 + d) * 32 + head
                ax = rd(AA, off, elem) + rd(F, head, elem)
                bx = rd(BB, off, elem)
                loga = rd(L, head, fx.Float32)
                one = fx.Float32(1.0)
                sp = (ax > 0.0).select(ax, fx.Float32(0.0)) + fx.log(
                    one + fx.exp((ax > 0.0).select(-ax, ax))
                )
                buf_copy_store(
                    ptr_buf_tensor(G, elem=fx.Float32),
                    i,
                    -fx.exp(loga) * sp,
                    elem=fx.Float32,
                )
                buf_copy_store(
                    ptr_buf_tensor(B, elem=fx.Float32),
                    i,
                    one / (one + fx.exp(-bx)),
                    elem=fx.Float32,
                )
        else:
            tile = block // 48
            head = block % 48
            col = head * 128 + lane * 4

            def meta(P, j):
                return fx.Int32(buf_copy_load(ptr_buf_tensor(P), j))

            seq = meta(BI, tile)
            offset = meta(TI, tile) * 8
            start = meta(CU, seq)
            stop = meta(CU, seq + 1)
            pos = start + offset
            # The [6144, 3] history is a strided view into a padded page.
            ss = meta(ID, seq) * 589824 + col

            def vec(P):
                return ptr_buf_tensor(P, elem=elem, unit_elems=4, unit_stride=1)

            def ld(b, i):
                return Vec(buf_copy_load(b, i, elem=elem, unit_elems=4))

            def put(b, i, x):
                buf_copy_store(b, i, x, elem=elem, unit_elems=4)

            x = vec(X)
            s = vec(S)
            w = vec(W)
            ww = [ld(w, (col + j) * 4) for j in range_constexpr(4)]
            wt = [
                Vec.from_elements([ww[u][j] for u in range_constexpr(4)], elem).to(
                    fx.Float32
                )
                for j in range_constexpr(4)
            ]
            zero = Vec.filled(4, 0.0, fx.Float32).to(elem)
            hist0 = zero
            hist1 = zero
            hist2 = zero
            # Only chunk 0 reads and updates this page. Later chunks read raw X.
            if offset == 0:
                valid = fx.Int32(
                    buf_copy_load(ptr_buf_tensor(H, elem=fx.Int8), seq, elem=fx.Int8)
                )
                if valid != 0:
                    hist0 = ld(s, ss)
                    hist1 = ld(s, ss + 6144)
                    hist2 = ld(s, ss + 12288)
                for j in range_constexpr(3):
                    tail = stop - 3 + j
                    last = hist1
                    if tail >= start:
                        last = ld(x, tail * 8192 + col)
                    else:
                        if tail == start - 1:
                            last = hist2
                    put(s, ss + j * 6144, last)
            else:
                hist0 = ld(x, (pos - 3) * 8192 + col)
                hist1 = ld(x, (pos - 2) * 8192 + col)
                hist2 = ld(x, (pos - 1) * 8192 + col)
            vals = [hist0.to(fx.Float32), hist1.to(fx.Float32), hist2.to(fx.Float32)]
            for t in range_constexpr(8):
                ix = (pos + t < stop).select(pos + t, stop - 1)
                vals.append(ld(x, ix * 8192 + col).to(fx.Float32))
            for t in range_constexpr(8):
                if pos + t < stop:
                    acc = Vec.filled(4, 0.0, fx.Float32)
                    for j in range_constexpr(4):
                        prod = vals[t + j] * wt[j]
                        # Match Triton's BF16 product before FP32 accumulation.
                        prod = prod.to(elem).to(fx.Float32)
                        acc = acc + prod
                    y = (acc / (Vec.filled(4, 1.0, fx.Float32) + fx.exp(-acc))).to(elem)
                    if pos < d:
                        put(vec(D), pos * 6144 + col, y)
                    else:
                        dest = (pos + t - d) * 2048 + col % 2048
                        if head < 32:
                            a = y.to(fx.Float32)
                            sq = a * a
                            total = (fx.Float32(sq[0]) + fx.Float32(sq[1])) + (
                                fx.Float32(sq[2]) + fx.Float32(sq[3])
                            )
                            for j in range_constexpr(5):
                                total = total + fx.Float32(
                                    fx.shuffle_xor(total, 1 << j, 32)
                                )
                            inv = fx.rsqrt(total + fx.Float32(1e-6))
                            norm = (a * Vec.filled(4, inv, fx.Float32)).to(elem)
                            if head < 16:
                                put(vec(Q), dest, norm)
                            else:
                                put(vec(K), dest, norm)
                        else:
                            put(vec(V), dest, y)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        W: fx.Pointer,
        S: fx.Pointer,
        CU: fx.Pointer,
        ID: fx.Pointer,
        H: fx.Pointer,
        BI: fx.Pointer,
        TI: fx.Pointer,
        AA: fx.Pointer,
        BB: fx.Pointer,
        L: fx.Pointer,
        F: fx.Pointer,
        D: fx.Pointer,
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        G: fx.Pointer,
        B: fx.Pointer,
        n: fx.Int32,
        d: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        total = fixed_rows if const_expr(fixed_rows != 0) else rows
        conv_gdn(
            X, W, S, CU, ID, H, BI, TI, AA, BB, L, F, D, Q, K, V, G, B, n, d, rows
        ).launch(
            grid=(n * 48 + (total * 16 + threads - 1) // threads, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
