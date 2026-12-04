"""RDNA4 Gluon lock-free LDS hash-table sparse block union kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

# Maximum union capacity dispatched to the 4096-slot (32 KB LDS) hash table (~62.5% load factor).
RDNA4_SPARSE_UNION_HASH_CAP = 4096
RDNA4_SPARSE_UNION_HASH_MAX_UCAP = 2560
RDNA4_SPARSE_UNION_HASH_MAX_DUPS = 32
RDNA4_SPARSE_UNION_HASH_WARPS = 16


@gluon.jit
def _ds_store_b32_nowait(addr, val):
    gl.inline_asm("ds_store_b32 $0, $1;", ("v", "v"), [addr, val], (), is_pure=False)


@gluon.jit
def _ds_load_b32(addr):
    return gl.inline_asm_elementwise(
        "ds_load_b32 $0, $1;\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [addr],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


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
    if HAS_WIN:
        zero64 = gl.zeros((), dtype=gl.int64)
        q_base = (
            gl.load(q_offsets_ptr + b).to(gl.int64) if HAS_Q_OFFSETS else (zero64 + q_offset_scalar)
        )
        g_base = q_base + q0.to(gl.int64)
        lo_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, g_base - win_left)).to(gl.int32)
        hi_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, g_base + win_right)).to(gl.int32)
    else:
        lo_b = gl.zeros((), dtype=gl.int32)
        hi_b = gl.zeros((), dtype=gl.int32)

    SMEM_U32: gl.constexpr = HASH_CAP * 2
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_U32], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    MASK_LDS_OFF: gl.constexpr = HASH_CAP * 4
    EMPTY: gl.constexpr = 0xFFFFFFFF

    # 1. Clear key and mask arrays in 32 KB LDS.
    empty_v = gl.full([THREADS], EMPTY, gl.uint32, layout)
    zero_v = gl.zeros([THREADS], gl.uint32, layout)
    for s in gl.static_range(SLOTS_PER_TH):
        off = (s * THREADS + tid) * 4
        _ds_store_b32_nowait(smem_addr + off, empty_v)
        _ds_store_b32_nowait(smem_addr + MASK_LDS_OFF + off, zero_v)
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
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

    # 3. Read all 8 (key, mask) slots per thread into VGPRs so we can reuse LDS for warp scan.
    k0 = _ds_load_b32(smem_addr + (0 * THREADS + tid) * 4)
    m0 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (0 * THREADS + tid) * 4)
    k1 = _ds_load_b32(smem_addr + (1 * THREADS + tid) * 4)
    m1 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (1 * THREADS + tid) * 4)
    k2 = _ds_load_b32(smem_addr + (2 * THREADS + tid) * 4)
    m2 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (2 * THREADS + tid) * 4)
    k3 = _ds_load_b32(smem_addr + (3 * THREADS + tid) * 4)
    m3 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (3 * THREADS + tid) * 4)
    k4 = _ds_load_b32(smem_addr + (4 * THREADS + tid) * 4)
    m4 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (4 * THREADS + tid) * 4)
    k5 = _ds_load_b32(smem_addr + (5 * THREADS + tid) * 4)
    m5 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (5 * THREADS + tid) * 4)
    k6 = _ds_load_b32(smem_addr + (6 * THREADS + tid) * 4)
    m6 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (6 * THREADS + tid) * 4)
    k7 = _ds_load_b32(smem_addr + (7 * THREADS + tid) * 4)
    m7 = _ds_load_b32(smem_addr + MASK_LDS_OFF + (7 * THREADS + tid) * 4)

    my_cnt = (
        (k0 != EMPTY).to(gl.uint32)
        + (k1 != EMPTY).to(gl.uint32)
        + (k2 != EMPTY).to(gl.uint32)
        + (k3 != EMPTY).to(gl.uint32)
        + (k4 != EMPTY).to(gl.uint32)
        + (k5 != EMPTY).to(gl.uint32)
        + (k6 != EMPTY).to(gl.uint32)
        + (k7 != EMPTY).to(gl.uint32)
    )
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

    # 4. Exchange per-warp totals and overflow flags in recycled LDS[0..255].
    st_w = gl.where(lane == 31, smem_addr + warp_id * 4, smem_addr + 256)
    _ds_store_b32_nowait(st_w, pref)
    _ds_store_b32_nowait(st_w + 128, w_ovf)
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
    gl.barrier()

    warp_base = gl.zeros([THREADS], gl.uint32, layout)
    total_u = gl.zeros([THREADS], gl.uint32, layout)
    any_ovf = gl.zeros([THREADS], gl.uint32, layout)
    for w in gl.static_range(NUM_WARPS):
        wt = _ds_load_b32(smem_addr + w * 4)
        wo = _ds_load_b32(smem_addr + 128 + w * 4)
        warp_base = warp_base + gl.where(warp_id > w, wt, 0)
        total_u = total_u + wt
        any_ovf = any_ovf | wo

    overflow = (any_ovf != 0) | (total_u > u_cap.to(gl.uint32))
    out_cnt_val = gl.where(overflow, -1, total_u.to(gl.int32))
    gl.store(out_cnt_ptr + bh * n_groups + pid_g + tid.to(gl.int64), out_cnt_val, mask=tid == 0)

    # 5. Compact non-empty slots into global union block + mask buffers.
    out_base = (bh * n_groups + pid_g) * u_cap
    cur_gid = (warp_base + th_off_in_warp).to(gl.int64)
    ks = (k0, k1, k2, k3, k4, k5, k6, k7)
    ms = (m0, m1, m2, m3, m4, m5, m6, m7)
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
