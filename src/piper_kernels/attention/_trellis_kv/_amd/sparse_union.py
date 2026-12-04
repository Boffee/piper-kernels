"""RDNA4 Gluon lock-free LDS hash-table sparse block union kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .attention_helpers import (
    _ID_SHARED,
    _lds_load_4u32,
    _lds_store_b32_nowait,
    _wait_dscnt0,
)

# Maximum union capacity dispatched to the 4096-slot (32 KB LDS) hash table (~62.5% load factor).
RDNA4_SPARSE_UNION_HASH_CAP = 4096
RDNA4_SPARSE_UNION_HASH_MAX_UCAP = 2560
RDNA4_SPARSE_UNION_HASH_MAX_DUPS = 32
RDNA4_SPARSE_UNION_HASH_WARPS = 16


@gluon.jit
def _hash_insert_rdna4(
    smem_addr,
    active_u32,
    key_in,
    q_bit,
    ovf_in,
    HASH_CAP: gl.constexpr,
    MASK_LDS_OFF: gl.constexpr,
):
    """Lock-free LDS open-addressed insert preserving exact per-query duplicate multiplicity.

    Each key packs ``(blk << 5) | dup_idx`` where ``dup_idx in 0..31`` uniquely numbers
    duplicate occurrences of ``blk`` within a single query. Because keys are never removed and
    every thread probes the same deterministic sequence starting at ``hash(blk << 5)``, each
    ``(blk, dup_idx)`` occupies a single canonical slot across the CTA; overflowing 32
    duplicates per query or ``HASH_CAP`` probes sets ``ovf_out = 1`` for zero-sync fallback.
    """
    HASH_MASK: gl.constexpr = HASH_CAP - 1
    ovf_out, _, _, _, _, _, _, _, _, _, _ = gl.inline_asm_elementwise(
        f"v_mov_b32 $4, $14;\n\t"
        f"v_mul_lo_u32 $1, $4, 0x9e3779b1;\n\t"
        f"v_lshrrev_b32 $1, 16, $1;\n\t"
        f"v_and_b32 $1, {HASH_MASK}, $1;\n\t"
        f"v_mov_b32 $5, 0;\n\t"
        f"s_mov_b32 $7, exec_lo;\n\t"
        f"v_cmpx_ne_u32_e32 0, $13;\n\t"
        f"s_cbranch_execz 9f;\n\t"
        f"1:\n\t"
        f"v_lshl_add_u32 $2, $1, 2, $12;\n\t"
        f"v_mov_b32 $6, 0xffffffff;\n\t"
        f"ds_cmpstore_rtn_b32 $3, $2, $4, $6;\n\t"
        f"s_wait_dscnt 0x0;\n\t"
        f"v_cmp_eq_u32_e64 $9, $3, 0xffffffff;\n\t"
        f"v_cmp_eq_u32_e64 $10, $3, $4;\n\t"
        f"s_or_b32 $9, $9, $10;\n\t"
        f"s_mov_b32 $8, exec_lo;\n\t"
        f"s_and_b32 exec_lo, exec_lo, $9;\n\t"
        f"s_cbranch_execz 2f;\n\t"
        f"ds_or_rtn_b32 $6, $2, $15 offset:{MASK_LDS_OFF};\n\t"
        f"s_wait_dscnt 0x0;\n\t"
        f"v_and_b32 $6, $6, $15;\n\t"
        f"v_cmp_eq_u32_e64 $10, $6, 0;\n\t"
        f"s_and_not1_b32 $8, $8, $10;\n\t"
        f"s_and_not1_b32 exec_lo, exec_lo, $10;\n\t"
        f"s_cbranch_execz 2f;\n\t"
        f"v_add_nc_u32 $4, 1, $4;\n\t"
        f"v_and_b32 $6, 31, $4;\n\t"
        f"v_cmp_eq_u32_e64 $10, $6, 0;\n\t"
        f"s_and_b32 exec_lo, exec_lo, $10;\n\t"
        f"v_mov_b32 $0, 1;\n\t"
        f"s_and_not1_b32 $8, $8, $10;\n\t"
        f"2:\n\t"
        f"s_mov_b32 exec_lo, $8;\n\t"
        f"s_cbranch_execz 9f;\n\t"
        f"v_add_nc_u32 $1, 1, $1;\n\t"
        f"v_and_b32 $1, {HASH_MASK}, $1;\n\t"
        f"v_add_nc_u32 $5, 1, $5;\n\t"
        f"v_cmp_ge_u32_e64 $10, $5, {HASH_CAP};\n\t"
        f"s_and_b32 $9, exec_lo, $10;\n\t"
        f"s_cbranch_scc0 3f;\n\t"
        f"s_and_b32 exec_lo, exec_lo, $10;\n\t"
        f"v_mov_b32 $0, 1;\n\t"
        f"s_and_not1_b32 $8, $8, $10;\n\t"
        f"s_mov_b32 exec_lo, $8;\n\t"
        f"3:\n\t"
        f"s_cbranch_execnz 1b;\n\t"
        f"9:\n\t"
        f"s_mov_b32 exec_lo, $7;",
        "=v,=&v,=&v,=&v,=&v,=&v,=&v,=&s,=&s,=&s,=&s,0,v,v,v,v,~{scc}",
        [ovf_in, smem_addr, active_u32, key_in, q_bit],
        dtype=(gl.uint32,) * 11,
        is_pure=False,
        pack=1,
    )
    return ovf_out


@gluon.jit
def _tok_win_mask_u32(
    tok_abs,
    lo_b,
    hi_b,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    G_Q: gl.constexpr,
):
    """Return G_Q-bit query-validity mask for token position ``tok_abs`` in ``[lo_b+q, hi_b+q]``."""
    FULL: gl.constexpr = 0xFFFFFFFF if G_Q == 32 else ((1 << G_Q) - 1)
    layout: gl.constexpr = tok_abs.type.layout
    m = gl.full(tok_abs.shape, FULL, dtype=gl.uint32, layout=layout)
    if HAS_WIN_LEFT:
        sh_l = gl.maximum(0, gl.minimum(tok_abs - lo_b + 1, 32)).to(gl.uint64)
        mask_l = ((gl.full(tok_abs.shape, 1, dtype=gl.uint64, layout=layout) << sh_l) - 1).to(
            gl.uint32
        )
        m = m & mask_l
    if HAS_WIN_RIGHT:
        sh_r = gl.maximum(0, gl.minimum(tok_abs - hi_b, 32)).to(gl.uint64)
        mask_r = (gl.full(tok_abs.shape, 0xFFFFFFFF, dtype=gl.uint64, layout=layout) << sh_r).to(
            gl.uint32
        )
        m = m & mask_r
    return m


@gluon.jit
def _build_sparse_union_hash_rdna4_kernel(
    bt_ptr,
    nb_ptr,
    q_offsets_ptr,
    out_blk_ptr,
    out_mask_ptr,
    out_cnt_ptr,
    bt_sb,
    bt_sh,
    bt_sq,
    nb_sb,
    nb_sq,
    seq_q,
    max_blocks,
    max_valid_blk,
    u_cap,
    win_left,
    win_right,
    q_offset_scalar,
    G_Q: gl.constexpr,
    HASH_CAP: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    SPARSE_PER_HEAD: gl.constexpr,
    H_KV: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Build exact duplicate-preserving per-query block unions in 32 KB LDS on RDNA4.

    Supports ``G_Q <= 16`` (``MASK_WORDS = 2``: 4x packed ``uint16`` token masks) and
    ``16 < G_Q <= 32`` (``MASK_WORDS = 4``: 4x ``uint32`` per-token masks) for
    ``max_valid_blk <= 2^27``. Groups exceeding ``u_cap``, ``HASH_CAP`` probes, or 32
    identical duplicates within a single query emit ``out_cnt = -1`` for zero-sync fallback.
    """
    THREADS: gl.constexpr = NUM_WARPS * 32
    SLOTS_PER_TH: gl.constexpr = HASH_CAP // THREADS
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31

    pid_g = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    b = (bh // H_KV) if SPARSE_PER_HEAD else bh
    h = (bh % H_KV) if SPARSE_PER_HEAD else gl.zeros((), dtype=gl.int64)
    n_groups = gl.num_programs(0).to(gl.int64)
    q0 = (pid_g * G_Q).to(gl.int32)

    HAS_WIN: gl.constexpr = HAS_WIN_LEFT or HAS_WIN_RIGHT
    zero32 = gl.zeros((), dtype=gl.int32)
    if HAS_WIN:
        zero64 = gl.zeros((), dtype=gl.int64)
        lim64 = zero64 + 0x3FFFFFFF
        q_base = (
            gl.load(q_offsets_ptr + b).to(gl.int64) if HAS_Q_OFFSETS else (zero64 + q_offset_scalar)
        )
        q0_64 = q0.to(gl.int64)
        if HAS_WIN_LEFT:
            wl64 = zero64 + win_left
            # Exact clamp of (q_base + q0 - wl64) to [-32, 0x3FFFFFFF] without int64 overflow.
            d_pos = gl.minimum(q_base - wl64, lim64) + q0_64
            g_neg = q_base + q0_64
            g_neg_c = gl.maximum(g_neg, zero64 - 33)
            lo_neg = gl.where(wl64 > (g_neg_c + 32), zero64 - 32, g_neg - wl64)
            lo_64 = gl.where(q_base >= 0, d_pos, lo_neg)
            lo_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, lo_64)).to(gl.int32)
        else:
            lo_b = zero32
        if HAS_WIN_RIGHT:
            wr64 = zero64 + win_right
            # Exact clamp of (q_base + q0 + wr64) to [-32, 0x3FFFFFFF] without int64 overflow.
            g_hi = gl.minimum(gl.minimum(q_base, lim64) + q0_64, lim64)
            hi_raw = gl.where(g_hi >= 0, g_hi + gl.minimum(wr64, lim64 - g_hi), g_hi + wr64)
            hi_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, hi_raw)).to(gl.int32)
        else:
            hi_b = zero32
    else:
        lo_b = zero32
        hi_b = zero32

    SMEM_U32: gl.constexpr = HASH_CAP * 2
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_U32], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    MASK_LDS_OFF: gl.constexpr = HASH_CAP * 4
    EMPTY: gl.constexpr = 0xFFFFFFFF

    # 1. Clear key and mask arrays in 32 KB LDS.
    empty_v = gl.full([THREADS], EMPTY, gl.uint32, layout)
    zero_v = gl.zeros([THREADS], gl.uint32, layout)
    th_lds_base = smem_addr + tid * 4
    STRIDE_B: gl.constexpr = THREADS * 4
    for s in gl.static_range(SLOTS_PER_TH):
        _lds_store_b32_nowait(th_lds_base, empty_v, s * STRIDE_B)
        _lds_store_b32_nowait(th_lds_base, zero_v, MASK_LDS_OFF + s * STRIDE_B)
    _wait_dscnt0()
    gl.barrier()

    # 2. Stream all G_Q * max_blocks entries into the lock-free LDS hash table.
    total_items = G_Q * max_blocks
    n_iters = (total_items + THREADS - 1) // THREADS
    bt_bh_base = bt_ptr + b * bt_sb + (h * bt_sh if SPARSE_PER_HEAD else 0)
    nb_b_base = nb_ptr + b * nb_sb
    th_ovf = gl.zeros([THREADS], gl.uint32, layout)

    for it in range(n_iters):
        idx = it * THREADS + tid
        in_it = idx < total_items
        q_loc = gl.where(in_it, idx // max_blocks, 0)
        slot = gl.where(in_it, idx % max_blocks, 0)
        q_abs = q0 + q_loc
        in_q = in_it & (q_loc < G_Q) & (q_abs < seq_q)
        nb = gl.load(
            nb_b_base + gl.where(in_q, q_abs, 0).to(gl.int64) * nb_sq, mask=in_q, other=0
        ).to(gl.int32)
        nb = gl.maximum(0, gl.minimum(nb, max_blocks))
        valid_slot = in_q & (slot < nb)
        blk = gl.load(
            bt_bh_base
            + gl.where(valid_slot, q_abs, 0).to(gl.int64) * bt_sq
            + gl.where(valid_slot, slot, 0).to(gl.int64),
            mask=valid_slot,
            other=-1,
        ).to(gl.int32)
        valid = valid_slot & (blk >= 0) & (blk < max_valid_blk)
        if HAS_WIN:
            t0_in = blk * 4
            if HAS_WIN_LEFT:
                valid = valid & ((t0_in + 3) >= (lo_b + q_loc))
            if HAS_WIN_RIGHT:
                valid = valid & (t0_in <= (hi_b + q_loc))
        key = blk.to(gl.uint32) << 5
        q_bit = gl.full([THREADS], 1, gl.uint32, layout) << q_loc.to(gl.uint32)
        th_ovf = _hash_insert_rdna4(
            smem_addr, valid.to(gl.uint32), key, q_bit, th_ovf, HASH_CAP, MASK_LDS_OFF
        )

    gl.barrier()

    # 3. Read all 8 (key, mask) slots per thread in 4 batched LDS loads so LDS can hold warp scan.
    k0, k1, k2, k3 = _lds_load_4u32(th_lds_base, 0, STRIDE_B, 2 * STRIDE_B, 3 * STRIDE_B)
    k4, k5, k6, k7 = _lds_load_4u32(
        th_lds_base, 4 * STRIDE_B, 5 * STRIDE_B, 6 * STRIDE_B, 7 * STRIDE_B
    )
    m0, m1, m2, m3 = _lds_load_4u32(
        th_lds_base,
        MASK_LDS_OFF,
        MASK_LDS_OFF + STRIDE_B,
        MASK_LDS_OFF + 2 * STRIDE_B,
        MASK_LDS_OFF + 3 * STRIDE_B,
    )
    m4, m5, m6, m7 = _lds_load_4u32(
        th_lds_base,
        MASK_LDS_OFF + 4 * STRIDE_B,
        MASK_LDS_OFF + 5 * STRIDE_B,
        MASK_LDS_OFF + 6 * STRIDE_B,
        MASK_LDS_OFF + 7 * STRIDE_B,
    )
    ks = (k0, k1, k2, k3, k4, k5, k6, k7)
    ms = (m0, m1, m2, m3, m4, m5, m6, m7)
    my_cnt = gl.zeros([THREADS], gl.uint32, layout)
    for s in gl.static_range(8):
        my_cnt = my_cnt + (ks[s] != EMPTY).to(gl.uint32)
    w_ovf, _ = gl.inline_asm_elementwise(
        "v_cmp_ne_u32_e32 vcc_lo, 0, $2;\n\t"
        "s_cmp_lg_u32 vcc_lo, 0;\n\t"
        "s_cselect_b32 $1, 1, 0;\n\t"
        "v_mov_b32 $0, $1;",
        "=v,=&s,v,~{vcc}",
        [th_ovf],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    pref = my_cnt
    for delta in gl.static_range(5):
        src_lane = gl.where(lane >= (1 << delta), lane - (1 << delta), 0) * 4
        nbr = gl.inline_asm_elementwise(
            "ds_bpermute_b32 $0, $1, $2;\n\ts_wait_dscnt 0x0;",
            "=v,v,v",
            [src_lane, pref],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        pref = gl.where(lane >= (1 << delta), pref + nbr, pref)
    th_off_in_warp = pref - my_cnt
    gl.barrier()

    # 4. Exchange per-warp totals and overflow flags in recycled LDS[0..255] via batched 4-loads.
    st_w = gl.where(lane == 31, smem_addr + warp_id * 4, smem_addr + 256)
    _lds_store_b32_nowait(st_w, pref, 0)
    _lds_store_b32_nowait(st_w, w_ovf, 128)
    _wait_dscnt0()
    gl.barrier()

    warp_base = gl.zeros([THREADS], gl.uint32, layout)
    total_u = gl.zeros([THREADS], gl.uint32, layout)
    any_ovf = gl.zeros([THREADS], gl.uint32, layout)
    for wg in gl.static_range(NUM_WARPS // 4):
        wt0, wt1, wt2, wt3 = _lds_load_4u32(
            smem_addr, wg * 16, wg * 16 + 4, wg * 16 + 8, wg * 16 + 12
        )
        wo0, wo1, wo2, wo3 = _lds_load_4u32(
            smem_addr, 128 + wg * 16, 128 + wg * 16 + 4, 128 + wg * 16 + 8, 128 + wg * 16 + 12
        )
        wts = (wt0, wt1, wt2, wt3)
        for j in gl.static_range(4):
            warp_base = warp_base + gl.where(warp_id > (wg * 4 + j), wts[j], 0)
            total_u = total_u + wts[j]
        any_ovf = any_ovf | wo0 | wo1 | wo2 | wo3

    overflow = (any_ovf != 0) | (total_u > u_cap.to(gl.uint32))
    out_cnt_val = gl.where(overflow, -1, total_u.to(gl.int32))
    gl.store(out_cnt_ptr + bh * n_groups + pid_g + tid.to(gl.int64), out_cnt_val, mask=tid == 0)

    # 5. Compact non-empty slots into global union block + mask buffers.
    out_base = (bh * n_groups + pid_g) * u_cap
    cur_gid = (warp_base + th_off_in_warp).to(gl.int64)
    for s in gl.static_range(8):
        kv = ks[s]
        mv = ms[s]
        is_v = kv != EMPTY
        do_st = is_v & (~overflow) & (cur_gid < u_cap)
        blk_out = (kv >> 5).to(gl.int32)
        safe_g = gl.where(do_st, cur_gid, 0)
        gl.store(out_blk_ptr + out_base + safe_g, blk_out, mask=do_st)
        m_base = (out_base + safe_g) * MASK_WORDS
        if MASK_WORDS == 2:
            if HAS_WIN:
                t0 = blk_out * 4
                m01 = (
                    mv & _tok_win_mask_u32(t0 + 0, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                ) | (
                    (mv & _tok_win_mask_u32(t0 + 1, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                    << 16
                )
                m23 = (
                    mv & _tok_win_mask_u32(t0 + 2, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                ) | (
                    (mv & _tok_win_mask_u32(t0 + 3, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                    << 16
                )
            else:
                m01 = mv | (mv << 16)
                m23 = m01
            gl.store(out_mask_ptr + m_base + 0, m01.to(gl.int32), mask=do_st)
            gl.store(out_mask_ptr + m_base + 1, m23.to(gl.int32), mask=do_st)
        elif HAS_WIN:
            t0 = blk_out * 4
            for j in gl.static_range(4):
                mj = mv & _tok_win_mask_u32(t0 + j, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                gl.store(out_mask_ptr + m_base + j, mj.to(gl.int32), mask=do_st)
        else:
            for j in gl.static_range(4):
                gl.store(out_mask_ptr + m_base + j, mv.to(gl.int32), mask=do_st)
        cur_gid = cur_gid + is_v.to(gl.int64)


__all__ = [
    "RDNA4_SPARSE_UNION_HASH_CAP",
    "RDNA4_SPARSE_UNION_HASH_MAX_DUPS",
    "RDNA4_SPARSE_UNION_HASH_MAX_UCAP",
    "RDNA4_SPARSE_UNION_HASH_WARPS",
    "_build_sparse_union_hash_rdna4_kernel",
]
