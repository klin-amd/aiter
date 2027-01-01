# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Stage K and transposed V once per 32 keys and head for gfx1201."""

from functools import lru_cache
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, const_expr
from flydsl.expr.typing import Vector as Vec
from ..kernels_common import LOG2E
from ..tensor_shim import (
    _run_compiled,
    ptr_arg,
    buf_base_i64,
    ptr_buf_tensor,
    buf_copy_load,
    buf_copy_store,
)


_UNIFORM_LAYOUTS = ("uniform", "short_tail", "full_tail", "fixed_8160")


@lru_cache(maxsize=4)
def build_pack(device, wide, uniform):
    elem = fx.BFloat16
    fp = fx.Float32

    @fx.struct
    class Shared:
        v: fx.Array[elem, 64 * 40, 16]

    @flyc.kernel(known_block_size=[128, 1, 1])
    def stage_kv(
        X: fx.Pointer,
        C: fx.Pointer,
        S: fx.Pointer,
        CU: fx.Pointer,
        Y: fx.Pointer,
        mx: fx.Int32,
    ):
        tid = fx.thread_idx.x
        head = fx.block_idx.x % 16
        tile = fx.block_idx.x // 16
        bat = fx.block_idx.z
        if const_expr(uniform):
            length = mx
            start = bat * length
            base = ((bat * 16 + head) * ((length + 31) // 32) + tile) * 4096
        else:
            cu = ptr_buf_tensor(CU, elem=fx.Int32)
            start = fx.Int32(buf_copy_load(cu, bat))
            length = fx.Int32(buf_copy_load(cu, bat + 1)) - start
            # Reserve up to 31 rows of padding per preceding sequence.
            begin = (start + bat * 31) // 32
            if const_expr(wide):
                base = begin * 65536 + (head * ((length + 31) // 32) + tile) * 4096
            else:
                base = (begin + tile) * 65536 + head * 4096
        cap = (tile * 32 < length).select(fx.Int64(8192), fx.Int64(0))
        base = (tile * 32 < length).select(base, fx.Int32(0))
        y = ptr_buf_tensor(
            buf_base_i64(Y) + fx.Int64(base) * 2,
            elem=elem,
            unit_elems=8,
            unit_stride=1,
            num_records_bytes=cap,
        )

        def view(ptr, stride):
            return ptr_buf_tensor(
                buf_base_i64(ptr) + fx.Int64(start) * stride * 2,
                elem=elem,
                unit_elems=8,
                unit_stride=1,
                num_records_bytes=fx.Int64(length) * stride * 2,
            )

        def load(b, off):
            return Vec(buf_copy_load(b, off, elem=elem, unit_elems=8))

        def rnd(z):
            result = []
            for i in range_constexpr(8):
                raw = fp(z[i]).bitcast(fx.Int32)
                raw = raw + 0x7FFF + (raw.shrui(fx.Int32(16)) & 1)
                result.append((raw & fx.Int32(-65536)).bitcast(fp))
            return Vec.from_elements(result, fp)

        x = view(X, 3072)
        row = tile * 32 + tid // 4
        col = (tid % 4) * 8
        src = row * 3072 + 1024 + head * 64 + col
        a = load(x, src).to(fp)
        b = load(x, src + 32).to(fp)
        c = load(view(C, 32), row * 32 + col).to(fp)
        s = load(view(S, 32), row * 32 + col).to(fp)
        vpos = (tile * 32 + tid // 8 * 2) * 3072 + 2048 + head * 64 + tid % 8 * 8
        v0 = load(x, vpos).bitcast(fx.Int32)
        v1 = load(x, vpos + 3072).bitcast(fx.Int32)
        sm = fx.SharedAllocator().allocate(Shared).peek().v.ptr

        def lds(off, n):
            p = fx.recast_iter(
                elem, fx.add_offset(sm, fx.make_int_tuple(fx.Int32(off)))
            )
            return fx.make_view(p, fx.make_layout(n, 1))

        for t in range_constexpr(4):
            left, right = fx.Int32(v0[t]), fx.Int32(v1[t])
            pos = (tid % 8 * 8 + t * 2) * 40 + tid // 8 * 2
            lo = (left & 0xFFFF) | (right << 16)
            hi = left.shrui(fx.Int32(16)) | (right & fx.Int32(-65536))
            lds(pos, 2).store(Vec.from_elements([lo], fx.Int32).bitcast(elem))
            lds(pos + 40, 2).store(Vec.from_elements([hi], fx.Int32).bitcast(elem))
        off = tid // 4 * 64 + col
        buf_copy_store(
            y, off, (rnd(a * c) - rnd(b * s)).to(elem), elem=elem, unit_elems=8
        )
        buf_copy_store(
            y, off + 32, (rnd(b * c) + rnd(a * s)).to(elem), elem=elem, unit_elems=8
        )
        fx.gpu.barrier()
        for j in range_constexpr(2):
            r = j * 32 + tid // 4
            z = Vec(lds(r * 40 + col, 8).load())
            buf_copy_store(y, 2048 + r * 32 + col, z, elem=elem, unit_elems=8)

    @flyc.jit
    def launch(
        X: fx.Pointer,
        C: fx.Pointer,
        S: fx.Pointer,
        CU: fx.Pointer,
        Y: fx.Pointer,
        batch: fx.Int32,
        mx: fx.Int32,
        stream: fx.Stream,
    ):
        stage_kv(X, C, S, CU, Y, mx).launch(
            grid=(((mx + 31) // 32) * 16, 1, batch), block=(128, 1, 1), stream=stream
        )

    return launch


def stage(x, c, s, cu, mx, layout):
    batch = cu.numel() - 1
    uniform = layout in _UNIFORM_LAYOUTS
    capacity = batch * ((mx + 31) // 32) if uniform else (x.shape[0] + batch * 31) // 32
    y = x.new_empty((capacity, 16, 4096))
    _run_compiled(
        build_pack(x.device, layout != "standard", uniform),
        ptr_arg(x),
        ptr_arg(c),
        ptr_arg(s),
        ptr_arg(cu, fx.Int32),
        ptr_arg(y),
        batch,
        mx,
        torch.cuda.current_stream(),
    )
    return y


@lru_cache(maxsize=16)
def build_attn(device, num_waves, head_group, layout):
    H, D = 16, 64
    HALF = D // 2
    TOK = H * D
    PACKED = 3 * TOK
    WAVE_SIZE = 32
    THREADS = WAVE_SIZE * num_waves
    BLOCK_M = 16 * num_waves
    WIDE = layout != "standard"
    LONG_FIRST = layout == "long_first"
    UNIFORM = layout in _UNIFORM_LAYOUTS
    FIXED = layout == "fixed_8160"
    SHORT_TAIL = layout == "short_tail"
    FULL_TAIL = layout == "full_tail"
    PEEL = SHORT_TAIL or FULL_TAIL or FIXED
    EARLY_STORE = SHORT_TAIL or FULL_TAIL or LONG_FIRST
    BLOCK_N = 64 if WIDE else 32
    ND, NK = D // 16, BLOCK_N // 16
    assert num_waves in (8, 16) or (num_waves == 4 and not WIDE)
    # Two alternating LDS buffers, padded by one vector per row.
    # With 64 keys this uses 2 * (64 * 72 + 64 * 72) * 2 = 36,864 bytes.
    K_ROW = D + 8
    V_ROW = BLOCK_N + 8
    K_SIZE = BLOCK_N * K_ROW
    BUF = K_SIZE + D * V_ROW
    elem = fx.BFloat16
    SCALE_LOG2 = LOG2E / 8
    NEG_BIG = -1.0e30

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem, BUF * 2, 16]

    def _wmma(a, b, acc):
        atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem, fx.Float32))
        av = fx.make_rmem_tensor(8, elem)
        bv = fx.make_rmem_tensor(8, elem)
        cv = fx.make_rmem_tensor(8, fx.Float32)
        av.store(Vec(a))
        bv.store(Vec(b))
        cv.store(Vec(acc))
        fx.gemm(atom, cv, av, bv, cv)
        return Vec(cv.load())

    def _exp2(x):
        return fx.exp2(x, fastmath="fast")

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def attn_shared_kv_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        O: fx.Pointer,
        CU: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        batch_size: fx.Int32,
        n_qblk_max: fx.Int32,
        max_length: fx.Int32,
    ):
        lds_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().kv.ptr

        def lds_view(off, n):
            p = fx.recast_iter(
                elem, fx.add_offset(lds_ptr, fx.make_int_tuple(fx.Int32(off)))
            )
            return fx.make_view(p, fx.make_layout(n, 1))

        tid = fx.thread_idx.x
        lin = fx.block_idx.x
        bat = fx.block_idx.z
        if const_expr(UNIFORM):
            if const_expr(FIXED):
                seq_kv = fx.Int32(8160)
            else:
                seq_kv = max_length
            start = bat * seq_kv
        else:
            cu = ptr_buf_tensor(
                CU, elem=fx.Int32, num_records_bytes=(fx.Int64(batch_size) + 1) * 4
            )
            if const_expr(LONG_FIRST):
                # Reorder the six workgroups along Z without moving output rows.
                mid = fx.Int32(buf_copy_load(cu, 3))
                end = fx.Int32(buf_copy_load(cu, 6))
                bat = (mid * 2 < end).select(5 - bat, bat)
            start = fx.Int32(buf_copy_load(cu, bat))
            seq_kv = fx.Int32(buf_copy_load(cu, bat + 1)) - start
            n_qblk = (seq_kv + BLOCK_M - 1) // BLOCK_M
        if const_expr(head_group == H):
            head = lin % H
            qblk = lin // H
        else:
            per_group = n_qblk_max * head_group
            grp = lin // per_group
            rem = lin - grp * per_group
            head = grp * head_group + rem % head_group
            qblk = rem // head_group
        wave = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        l16 = lane % 16
        hh = lane // 16
        if const_expr(UNIFORM):
            n_tiles = (seq_kv + BLOCK_N - 1) // BLOCK_N
        else:
            n_tiles = (qblk < n_qblk).select(
                (seq_kv + BLOCK_N - 1) // BLOCK_N, fx.Int32(0)
            )

        def seq_buf(ptr, stride, row):
            # Bound each descriptor to one sequence, excluding the gap after
            # the last row. Inactive query blocks cannot write the next sequence.
            count = (fx.Int64(seq_kv) * stride - (stride - row)) * 2
            base = buf_base_i64(ptr) + fx.Int64(start) * stride * 2
            return ptr_buf_tensor(
                base,
                elem=elem,
                unit_elems=8,
                unit_stride=1,
                num_records_bytes=(seq_kv > 0).select(count, fx.Int64(0)),
            )

        q_buf = seq_buf(Q, PACKED, TOK)
        if const_expr(UNIFORM):
            kv_offset = (bat * H + head) * ((seq_kv + 31) // 32) * 4096
        elif const_expr(WIDE):
            kv_offset = ((start + bat * 31) // 32) * 65536 + head * (
                (seq_kv + 31) // 32
            ) * 4096
        else:
            kv_offset = ((start + bat * 31) // 32) * 65536 + head * 4096
        kv_base = (seq_kv > 0).select(kv_offset, fx.Int32(0))
        kv = ptr_buf_tensor(K, elem=elem, unit_elems=8, unit_stride=1)
        o_buf = seq_buf(O, TOK, TOK)
        cos_buf = seq_buf(COS, HALF, HALF)
        sin_buf = seq_buf(SIN, HALF, HALF)

        def g_load8(buf, off):
            return buf_copy_load(buf, off, elem=elem, unit_elems=8)

        def tok_off(tok, stride=TOK):
            return tok * stride + head * D

        def cs_load8(buf, tok, d0):
            return Vec(g_load8(buf, tok * HALF + d0)).to(fx.Float32)

        def rotate(x1, x2, c, s):
            f1, f2 = Vec(x1).to(fx.Float32), Vec(x2).to(fx.Float32)

            # Match vLLM's native BF16 RoPE, including product rounding.
            def rnd(z):
                result = []
                for i in range_constexpr(8):
                    raw = fx.Float32(z[i]).bitcast(fx.Int32)
                    raw = raw + 0x7FFF + (raw.shrui(fx.Int32(16)) & 1)
                    result.append((raw & fx.Int32(-65536)).bitcast(fx.Float32))
                return Vec.from_elements(result, fx.Float32)

            return (rnd(f1 * c) - rnd(f2 * s)).to(elem), (rnd(f2 * c) + rnd(f1 * s)).to(
                elem
            )

        def attend():
            q_row = qblk * BLOCK_M + wave * 16 + l16
            q_base = tok_off(q_row, PACKED)
            q_vecs = []
            for g in range_constexpr(ND // 2):
                col = 16 * g + hh * 8
                x0 = g_load8(q_buf, q_base + col)
                x1 = g_load8(q_buf, q_base + col + HALF)
                c = cs_load8(cos_buf, q_row, col)
                sn = cs_load8(sin_buf, q_row, col)
                lo, hi = rotate(x0, x1, c, sn)
                q_vecs.append(lo)
                q_vecs.append(hi)

            # K and V^T share a tile, with one 128-bit copy per participating lane.
            def gload_tile(tile):
                regs = []
                if const_expr(WIDE):
                    first = kv_base + tile * 8192
                    if const_expr(FULL_TAIL):
                        second = first + 4096
                    else:
                        # The last half may lack backing storage. Its scores are masked.
                        second = (tile * 64 + 32 < seq_kv).select(first + 4096, first)
                for part in range_constexpr((512 + THREADS - 1) // THREADS):
                    idx = tid + part * THREADS
                    if const_expr(WIDE):
                        regs.append(Vec(g_load8(kv, first + idx * 8)))
                        regs.append(Vec(g_load8(kv, second + idx * 8)))
                    else:
                        regs.append(Vec(g_load8(kv, kv_base + tile * 65536 + idx * 8)))
                return regs

            def store_tile(regs, bb):
                for part in range_constexpr((512 + THREADS - 1) // THREADS):
                    idx = tid + part * THREADS
                    ko = (idx // 8) * K_ROW + (idx % 8) * 8
                    vo = K_SIZE + ((idx - 256) // 4) * V_ROW + (idx % 4) * 8
                    off = bb + (idx < 256).select(ko, vo)
                    if const_expr(WIDE):
                        off2 = bb + (idx < 256).select(ko + 32 * K_ROW, vo + 32)
                        lds_view(off, 8).store(regs[2 * part])
                        lds_view(off2, 8).store(regs[2 * part + 1])
                    else:
                        lds_view(off, 8).store(regs[part])

            def pack2(a, b):
                # Pack two nonnegative softmax weights with a half-ULP bias.
                ra = a.bitcast(fx.Int32) + 0x8000
                rb = b.bitcast(fx.Int32) + 0x8000
                return ra.shrui(fx.Int32(16)) | (rb & fx.Int32(-65536))

            zero8 = Vec.filled(8, 0.0, fx.Float32)
            m0 = fx.Float32(NEG_BIG)
            init = [m0, fx.Float32(0.0)] + [zero8 for _ in range_constexpr(ND)]

            store_tile(gload_tile(fx.Int32(0)), 0)
            fx.gpu.barrier()

            def tile_step(j32, state, mask_tail, last_full=False):
                """One KV tile: S^T, online softmax, O^T update, next tile into LDS.
                mask_tail (compile-time): mask keys at or past seq_kv; only the last
                KV tile can hold such keys, so the main loop runs without it."""
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(ND)]
                cur = (j32 & 1) * BUF

                if const_expr(not mask_tail and not last_full):
                    nxt = j32 + 1
                    if const_expr(not PEEL and not LONG_FIRST):
                        nxt = (nxt < n_tiles).select(nxt, j32)
                    next_regs = gload_tile(nxt)
                    # Keep the prefetch at the top of the body; the machine scheduler would
                    # otherwise sink it next to its LDS store and lose the overlap.
                    fx.rocdl.sched_barrier(0)

                # ---- S^T = K Q^T; c outer so consecutive WMMAs hit independent accs ----
                s_accs = [zero8 for _ in range_constexpr(NK)]
                for c in range_constexpr(ND):
                    for kb in range_constexpr(NK):
                        if const_expr(not SHORT_TAIL or not mask_tail or kb < 2):
                            a = Vec(
                                lds_view(
                                    cur + (kb * 16 + l16) * K_ROW + 16 * c + hh * 8, 8
                                ).load()
                            )
                            s_accs[kb] = _wmma(
                                a, q_vecs[(c % (ND // 2)) * 2 + c // (ND // 2)], s_accs[kb]
                            )
                if const_expr(EARLY_STORE and not mask_tail and not last_full):
                    store_tile(next_regs, BUF - cur)

                s_vals = []
                for kb in range_constexpr(NK):
                    acc = Vec(s_accs[kb])
                    row = []
                    for si in range_constexpr(8):
                        x = fx.Float32(acc[si])
                        if const_expr(mask_tail):
                            x = x * SCALE_LOG2
                            key = j32 * BLOCK_N + kb * 16 + si + 8 * hh
                            x = (key >= seq_kv).select(fx.Float32(NEG_BIG), x)
                        row.append(x)
                    s_vals.append(row)

                # ---- online softmax; m in raw S units, the scale folds into one fma ----
                if const_expr(WIDE):
                    # Reduce over four 16-key fragments without a serial max chain.
                    red = [
                        s_vals[kb][si]
                        for kb in range_constexpr(NK)
                        for si in range_constexpr(8)
                    ]
                    r16 = [
                        fx.maxnumf(red[2 * i], red[2 * i + 1]) for i in range_constexpr(16)
                    ]
                    r8 = [
                        fx.maxnumf(r16[2 * i], r16[2 * i + 1]) for i in range_constexpr(8)
                    ]
                    r4 = [fx.maxnumf(r8[2 * i], r8[2 * i + 1]) for i in range_constexpr(4)]
                    r2 = [fx.maxnumf(r4[2 * i], r4[2 * i + 1]) for i in range_constexpr(2)]
                    m_loc = fx.maxnumf(r2[0], r2[1])
                else:
                    m_loc = s_vals[0][0]
                    for kb in range_constexpr(NK):
                        for si in range_constexpr(8):
                            if const_expr(kb != 0 or si != 0):
                                m_loc = fx.maxnumf(m_loc, s_vals[kb][si])
                m_loc = fx.maxnumf(m_loc, m_loc.shuffle_xor(16, WAVE_SIZE))
                if const_expr(not mask_tail):
                    m_loc = m_loc * SCALE_LOG2
                m_new = fx.maxnumf(m_old, m_loc)
                alpha = _exp2(m_old - m_new)
                neg_mc = fx.Float32(0.0) - m_new
                if const_expr(WIDE):
                    sums = [fx.Float32(0.0) for i in range_constexpr(4)]
                else:
                    partial_sum = fx.Float32(0.0)
                o_acc = [
                    Vec.from_elements(
                        [fx.Float32(o[si]) * alpha for si in range_constexpr(8)], fx.Float32
                    )
                    for o in o_acc
                ]

                for kb in range_constexpr(NK):
                    if const_expr(not SHORT_TAIL or not mask_tail or kb < 2):
                        own = []
                        for si in range_constexpr(8):
                            if const_expr(mask_tail):
                                p = _exp2(s_vals[kb][si] - m_new)
                            else:
                                p = _exp2(
                                    fx.fma(s_vals[kb][si], fx.Float32(SCALE_LOG2), neg_mc)
                                )
                            if const_expr(WIDE):
                                sums[si % 4] = sums[si % 4] + p
                            else:
                                partial_sum = partial_sum + p
                            own.append(p)
                        ownp = [
                            pack2(own[2 * j2], own[2 * j2 + 1]) for j2 in range_constexpr(4)
                        ]
                        p_vec = Vec.from_elements(ownp, fx.Int32).bitcast(elem)
                        for dc in range_constexpr(ND):
                            a = Vec(
                                lds_view(
                                    cur
                                    + K_SIZE
                                    + (dc * 16 + l16) * V_ROW
                                    + kb * 16
                                    + hh * 8,
                                    8,
                                ).load()
                            )
                            o_acc[dc] = Vec(_wmma(a, p_vec, o_acc[dc]))

                # All waves must see the next tile before they consume it.
                if const_expr(not mask_tail and not last_full):
                    if const_expr(not EARLY_STORE):
                        store_tile(next_regs, BUF - cur)
                    fx.gpu.barrier()
                if const_expr(WIDE):
                    partial_sum = (sums[0] + sums[2]) + (sums[1] + sums[3])
                peer = partial_sum.shuffle_xor(16, WAVE_SIZE)
                l_new = fx.fma(l_old, alpha, peer) + partial_sum
                return [m_new, l_new] + o_acc

            # Uniform tails always have a final block. Mixed packs may contain
            # empty sequences or inactive query blocks.
            if const_expr(PEEL):
                n_full = n_tiles - 1
            else:
                partial = ((seq_kv % BLOCK_N) > 0).select(fx.Int32(1), fx.Int32(0))
                n_full = n_tiles - (n_tiles > 0).select(partial, fx.Int32(0))

            # A full final tile needs no prefetch. Keep its original unmasked
            # arithmetic so that a length divisible by BLOCK_N rounds identically.
            stop = n_tiles - 1 if const_expr(LONG_FIRST) else n_full
            for j, state in range(0, stop, 1, init=init):
                results = yield tile_step(fx.Int32(j), state, False)

            if const_expr(LONG_FIRST):
                for j, state in range(stop, n_full, 1, init=results):
                    results = yield tile_step(fx.Int32(j), state, False, True)
            if const_expr(PEEL):
                results = tile_step(n_full, results, True)
            else:
                for j, state in range(n_full, n_tiles, 1, init=results):
                    results = yield tile_step(fx.Int32(j), state, True)

            # ---- epilogue: O = O^T / l, 128-bit stores ----
            l_fin = fx.Float32(results[1])

            # l is 0 only when no key was seen (a sequence without keys): O = 0 then.
            inv = (l_fin > 0.0).select(fx.Float32(1.0) / l_fin, fx.Float32(0.0))
            # Recomputed rather than kept live across the main loop (VGPR pressure).
            q_base = tok_off(qblk * BLOCK_M + (tid // WAVE_SIZE) * 16 + (tid % 16))
            for dc in range_constexpr(ND):
                o = Vec(results[2 + dc])
                out = [(fx.Float32(o[si]) * inv).to(elem) for si in range_constexpr(8)]
                off = q_base + dc * 16 + hh * 8
                buf_copy_store(
                    o_buf, off, Vec.from_elements(out, elem), elem=elem, unit_elems=8
                )

        if const_expr(LONG_FIRST):
            # The grid follows the longest sequence. Skip the entire workgroup
            # for padding, including the initial RoPE and LDS loads.
            if n_tiles > 0:
                attend()
        else:
            attend()

    @flyc.jit
    def launch_attn_shared_kv(
        Q: fx.Pointer,
        K: fx.Pointer,
        O: fx.Pointer,
        CU: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        batch_size: fx.Int32,
        max_seqlen_q: fx.Int32,
        stream: fx.Stream,
    ):
        n_qblk = (max_seqlen_q + (BLOCK_M - 1)) // BLOCK_M
        attn_shared_kv_kernel(
            Q,
            K,
            O,
            CU,
            COS,
            SIN,
            batch_size,
            n_qblk,
            max_seqlen_q,
            value_attrs={"rocdl.waves_per_eu": 2},
        ).launch(grid=(n_qblk * H, 1, batch_size), block=(THREADS, 1, 1), stream=stream)

    launch_attn_shared_kv.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
    }
    return launch_attn_shared_kv


def run(x, c, s, cu, mx, out, waves, group, layout):
    """Called after the standard packed BF16 checks and inside the device scope."""
    batch = cu.numel() - 1
    kv = stage(x, c, s, cu, mx, layout)
    _run_compiled(
        build_attn(x.device, waves, group, layout),
        ptr_arg(x),
        ptr_arg(kv),
        ptr_arg(out),
        ptr_arg(cu, fx.Int32),
        ptr_arg(c),
        ptr_arg(s),
        batch,
        mx,
        torch.cuda.current_stream(),
    )
    return out
