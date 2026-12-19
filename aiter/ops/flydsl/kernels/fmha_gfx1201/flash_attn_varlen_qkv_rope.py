# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed BF16 ViT self-attention with NeoX RoPE on gfx1201.

As in the gfx11 varlen kernel, compute K @ Q.T and V.T @ P.T. RDNA4
WMMA splits each operand between lane halves instead of replicating it.
Lane i owns query i % 16 and eight consecutive keys or output features
starting at 8 * (i // 16) within a 16x16 tile.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ..kernels_common import LOG2E
from ..tensor_shim import buf_base_i64, buf_copy_load, buf_copy_store, ptr_buf_tensor


def build_varlen_qkv_rope(num_waves, vt_rows, head_group, skip_tail_prefetch=False):
    H, D = 16, 64
    HALF = D // 2
    TOK = H * D
    PACKED = 3 * TOK
    WAVE_SIZE = 32
    THREADS = WAVE_SIZE * num_waves
    BLOCK_M = 16 * num_waves
    BLOCK_N = 32
    ND, NK = D // 16, BLOCK_N // 16
    DBLKS = D // 8
    K_DBLKS = HALF // 8
    K_CHUNKS = BLOCK_N * K_DBLKS
    V_BLOCKS = (BLOCK_N // vt_rows) * DBLKS
    # Two alternating LDS buffers, padded by one vector per row.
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
    def flash_attn_varlen_func_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CU: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        batch_size: fx.Int32,
        n_qblk_max: fx.Int32,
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
        cu = ptr_buf_tensor(
            CU, elem=fx.Int32, num_records_bytes=(fx.Int64(batch_size) + 1) * 4
        )
        start = fx.Int32(buf_copy_load(cu, bat))
        seq_kv = fx.Int32(buf_copy_load(cu, bat + 1)) - start
        n_qblk = (seq_kv + BLOCK_M - 1) // BLOCK_M
        per_group = n_qblk_max * head_group
        grp = lin // per_group
        rem = lin - grp * per_group
        head = grp * head_group + rem % head_group
        qblk = rem // head_group
        wave = tid // WAVE_SIZE
        lane = tid % WAVE_SIZE
        l16 = lane % 16
        hh = lane // 16
        n_tiles = (qblk < n_qblk).select((seq_kv + BLOCK_N - 1) // BLOCK_N, fx.Int32(0))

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
        k_buf = seq_buf(K, PACKED, TOK)
        v_buf = seq_buf(V, PACKED, TOK)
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

        # Each participating lane stages a pair of K vectors and a small
        # transposed V tile. Only the first K_CHUNKS lanes rotate K.
        def gload_tile(tile):
            key0 = tile * BLOCK_N
            chunk = (tid < K_CHUNKS).select(tid, K_CHUNKS - 1)
            row = key0 + chunk // K_DBLKS
            d0 = (chunk % K_DBLKS) * 8
            k_off = tok_off(row, PACKED) + d0
            kregs = (
                g_load8(k_buf, k_off),
                g_load8(k_buf, k_off + HALF),
                g_load8(cos_buf, row * HALF + d0),
                g_load8(sin_buf, row * HALF + d0),
            )
            blk = (tid < V_BLOCKS).select(tid, V_BLOCKS - 1)
            kb0 = key0 + (blk // DBLKS) * vt_rows
            d0 = (blk % DBLKS) * 8
            vregs = [
                g_load8(v_buf, tok_off(kb0 + r, PACKED) + d0)
                for r in range_constexpr(vt_rows)
            ]
            return kregs, vregs

        def store_tile(regs, bb):
            kregs, vregs = regs
            if tid < K_CHUNKS:
                dst = bb + (tid // K_DBLKS) * K_ROW + (tid % K_DBLKS) * 8
                k1, k2, c, s = kregs
                r1, r2 = rotate(k1, k2, Vec(c).to(fx.Float32), Vec(s).to(fx.Float32))
                lds_view(dst, 8).store(Vec(r1))
                lds_view(dst + HALF, 8).store(Vec(r2))
            if tid < V_BLOCKS:
                blk = tid
                krow0 = (blk // DBLKS) * vt_rows
                d0 = (blk % DBLKS) * 8
                # Dword t of a row holds d0+2t (low half) and d0+2t+1 (high half);
                # pair up consecutive keys of one d into dwords along V^T rows.
                words = [Vec(r).bitcast(fx.Int32) for r in vregs]
                for t in range_constexpr(4):
                    lo_w = []
                    hi_w = []
                    for pr in range_constexpr(vt_rows // 2):
                        a = fx.Int32(words[2 * pr][t])
                        b = fx.Int32(words[2 * pr + 1][t])
                        lo_w.append((a & 0xFFFF) | (b << 16))
                        hi_w.append(a.shrui(fx.Int32(16)) | (b & fx.Int32(-65536)))
                    for half, ws in ((0, lo_w), (1, hi_w)):
                        dst = bb + K_SIZE + (d0 + 2 * t + half) * V_ROW + krow0
                        lds_view(dst, vt_rows).store(
                            Vec.from_elements(ws, fx.Int32).bitcast(elem)
                        )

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

        def tile_step(j32, state, mask_tail):
            """One KV tile: S^T, online softmax, O^T update, next tile into LDS.
            mask_tail (compile-time): mask keys at or past seq_kv; only the last
            KV tile can hold such keys, so the main loop runs without it."""
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(ND)]
            cur = (j32 & 1) * BUF

            if const_expr(not skip_tail_prefetch or not mask_tail):
                nxt = j32 + 1
                nxt = (nxt < n_tiles).select(nxt, j32)
                next_regs = gload_tile(nxt)
                # Keep the prefetch at the top of the body; the machine scheduler would
                # otherwise sink it next to its LDS store and lose the overlap.
                fx.rocdl.sched_barrier(0)

            # ---- S^T = K Q^T; c outer so consecutive WMMAs hit independent accs ----
            s_accs = [zero8 for _ in range_constexpr(NK)]
            for c in range_constexpr(ND):
                for kb in range_constexpr(NK):
                    a = Vec(
                        lds_view(
                            cur + (kb * 16 + l16) * K_ROW + 16 * c + hh * 8, 8
                        ).load()
                    )
                    s_accs[kb] = _wmma(
                        a, q_vecs[(c % (ND // 2)) * 2 + c // (ND // 2)], s_accs[kb]
                    )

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
            partial_sum = fx.Float32(0.0)
            o_acc = [
                Vec.from_elements(
                    [fx.Float32(o[si]) * alpha for si in range_constexpr(8)], fx.Float32
                )
                for o in o_acc
            ]

            for kb in range_constexpr(NK):
                own = []
                for si in range_constexpr(8):
                    if const_expr(mask_tail):
                        p = _exp2(s_vals[kb][si] - m_new)
                    else:
                        p = _exp2(
                            fx.fma(s_vals[kb][si], fx.Float32(SCALE_LOG2), neg_mc)
                        )
                    partial_sum = partial_sum + p
                    own.append(p)
                ownp = [
                    pack2(own[2 * j2], own[2 * j2 + 1]) for j2 in range_constexpr(4)
                ]
                p_vec = Vec.from_elements(ownp, fx.Int32).bitcast(elem)
                for dc in range_constexpr(ND):
                    a = Vec(
                        lds_view(
                            cur + K_SIZE + (dc * 16 + l16) * V_ROW + kb * 16 + hh * 8, 8
                        ).load()
                    )
                    o_acc[dc] = Vec(_wmma(a, p_vec, o_acc[dc]))

            # The other buffer was last read in iteration j-1 and every wave has
            # passed that iteration's barrier, so it is free to overwrite now.
            if const_expr(not skip_tail_prefetch or not mask_tail):
                store_tile(next_regs, BUF - cur)
                fx.gpu.barrier()
            peer = partial_sum.shuffle_xor(16, WAVE_SIZE)
            l_new = fx.fma(l_old, alpha, peer) + partial_sum
            return [m_new, l_new] + o_acc

        # Only a partial final key tile needs a mask.
        partial = ((seq_kv % BLOCK_N) > 0).select(fx.Int32(1), fx.Int32(0))
        n_full = n_tiles - (n_tiles > 0).select(partial, fx.Int32(0))

        for j, state in range(0, n_full, 1, init=init):
            results = yield tile_step(fx.Int32(j), state, False)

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

    @flyc.jit
    def launch_flash_attn_varlen_func(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CU: fx.Pointer,
        COS: fx.Pointer,
        SIN: fx.Pointer,
        batch_size: fx.Int32,
        max_seqlen_q: fx.Int32,
        stream: fx.Stream,
    ):
        n_qblk = (max_seqlen_q + (BLOCK_M - 1)) // BLOCK_M
        flash_attn_varlen_func_kernel(
            Q,
            K,
            V,
            O,
            CU,
            COS,
            SIN,
            batch_size,
            n_qblk,
            value_attrs={"rocdl.waves_per_eu": 2},
        ).launch(grid=(n_qblk * H, 1, batch_size), block=(THREADS, 1, 1), stream=stream)

    launch_flash_attn_varlen_func.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
    }
    return launch_flash_attn_varlen_func
