"""NVIDIA SM80+ Gluon lock-free SMEM hash-table sparse block union kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .attention_helpers import _ID_SHARED
from .isa import lds_v4_u32, shared_address, sts_u32_if, sts_v4_u32
from .policy import (
    NVIDIA_SPARSE_UNION_HASH_CAP_32K,
    NVIDIA_SPARSE_UNION_HASH_CAP_64K,
    NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    NVIDIA_SPARSE_UNION_HASH_WARPS,
)


def select_nvidia_sparse_union_hash_kwargs(u_cap: int) -> dict[str, object]:
    """Select 32 KB (4096-slot) or 64 KB (8192-slot) SMEM hash-table launch kwargs for ``u_cap``."""
    hash_cap = (
        NVIDIA_SPARSE_UNION_HASH_CAP_32K
        if u_cap <= NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
        else NVIDIA_SPARSE_UNION_HASH_CAP_64K
    )
    return {
        "HASH_CAP": hash_cap,
        "NUM_WARPS": NVIDIA_SPARSE_UNION_HASH_WARPS,
        "num_warps": NVIDIA_SPARSE_UNION_HASH_WARPS,
    }


@gluon.jit
def _hash_insert_nvidia(
    smem_addr,
    active_u32,
    key_in,
    q_bit,
    ovf_in,
    HASH_CAP: gl.constexpr,
    MASK_SMEM_OFF: gl.constexpr,
):
    """Lock-free SMEM open-addressed insert preserving exact per-query duplicate multiplicity.

    Each key packs ``(blk << 5) | dup_idx`` where ``dup_idx in 0..31`` uniquely numbers
    duplicate occurrences of ``blk`` within a single query. Because keys are write-once and
    every thread probes the same deterministic linear sequence starting at ``hash(blk << 5)``,
    an initial relaxed shared load skips ``atom.shared.cas`` whenever the key is already
    present or the slot holds a colliding key, eliminating CAS contention on shared blocks.
    Overflowing 32 duplicates per query, hitting ``key == 0xffffffff``, or exceeding
    ``HASH_CAP`` probes sets ``ovf_out = 1`` for zero-sync MODE 0 fallback.
    """
    HASH_MASK: gl.constexpr = HASH_CAP - 1
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .u32 key, slot, probes, addr, maddr, old, pmask, tmp;\n\t"
            ".reg .pred p_act, p_empty, p_match, p_hit, p_dup, p_ovf, p_done;\n\t"
            "mov.u32 $0, $1;\n\t"
            "setp.eq.u32 p_act, $3, 0;\n\t"
            "@p_act bra L_EXIT;\n\t"
            "mov.u32 key, $4;\n\t"
            "mul.lo.u32 slot, key, 0x9e3779b1;\n\t"
            "shr.u32 slot, slot, 16;\n\t"
            f"and.b32 slot, slot, {HASH_MASK};\n\t"
            "mov.u32 probes, 0;\n\t"
            "L_LOOP:\n\t"
            "mad.lo.u32 addr, slot, 4, $2;\n\t"
            "ld.relaxed.cta.shared.u32 old, [addr];\n\t"
            "setp.eq.u32 p_match, old, key;\n\t"
            "@p_match bra L_HIT;\n\t"
            "setp.ne.u32 p_empty, old, 0xffffffff;\n\t"
            "@p_empty bra L_NEXT;\n\t"
            "atom.relaxed.cta.shared.cas.b32 old, [addr], 0xffffffff, key;\n\t"
            "setp.eq.u32 p_empty, old, 0xffffffff;\n\t"
            "setp.eq.u32 p_match, old, key;\n\t"
            "or.pred p_hit, p_empty, p_match;\n\t"
            "@!p_hit bra L_NEXT;\n\t"
            "L_HIT:\n\t"
            f"add.u32 maddr, addr, {MASK_SMEM_OFF};\n\t"
            "atom.relaxed.cta.shared.or.b32 pmask, [maddr], $5;\n\t"
            "and.b32 tmp, pmask, $5;\n\t"
            "setp.eq.u32 p_done, tmp, 0;\n\t"
            "@p_done bra L_EXIT;\n\t"
            "add.u32 key, key, 1;\n\t"
            "and.b32 tmp, key, 31;\n\t"
            "setp.eq.u32 p_dup, tmp, 0;\n\t"
            "setp.eq.u32 p_ovf, key, 0xffffffff;\n\t"
            "or.pred p_ovf, p_dup, p_ovf;\n\t"
            "@p_ovf mov.u32 $0, 1;\n\t"
            "@p_ovf bra L_EXIT;\n\t"
            "L_NEXT:\n\t"
            "add.u32 slot, slot, 1;\n\t"
            f"and.b32 slot, slot, {HASH_MASK};\n\t"
            "add.u32 probes, probes, 1;\n\t"
            f"setp.ge.u32 p_ovf, probes, {HASH_CAP};\n\t"
            "@p_ovf mov.u32 $0, 1;\n\t"
            "@!p_ovf bra L_LOOP;\n\t"
            "L_EXIT:\n\t"
            "}"
        ),
        constraints="=r,0,r,r,r,r",
        args=[ovf_in, smem_addr, active_u32, key_in, q_bit],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _warp_any_nz_u32(val):
    """Return 1 across all lanes in the warp if any lane has ``val != 0``, else 0."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.u32 p, $1, 0;\n\t"
            "vote.sync.any.pred p, p, 0xffffffff;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t"
            "}"
        ),
        constraints="=r,r",
        args=[val],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _warp_inclusive_scan_u32(val):
    """Compute 32-lane warp inclusive prefix sum via ``shfl.sync.up.b32``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .u32 v, t;\n\t"
            ".reg .pred p;\n\t"
            "mov.u32 v, $1;\n\t"
            "shfl.sync.up.b32 t|p, v, 1, 0, 0xffffffff;\n\t"
            "@p add.u32 v, v, t;\n\t"
            "shfl.sync.up.b32 t|p, v, 2, 0, 0xffffffff;\n\t"
            "@p add.u32 v, v, t;\n\t"
            "shfl.sync.up.b32 t|p, v, 4, 0, 0xffffffff;\n\t"
            "@p add.u32 v, v, t;\n\t"
            "shfl.sync.up.b32 t|p, v, 8, 0, 0xffffffff;\n\t"
            "@p add.u32 v, v, t;\n\t"
            "shfl.sync.up.b32 t|p, v, 16, 0, 0xffffffff;\n\t"
            "@p add.u32 v, v, t;\n\t"
            "mov.u32 $0, v;\n\t"
            "}"
        ),
        constraints="=r,r",
        args=[val],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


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
def _store_union_entry(
    out_blk_ptr,
    out_mask_ptr,
    out_base,
    cur_gid,
    kv,
    mv,
    overflow,
    u_cap,
    lo_b,
    hi_b,
    G_Q: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    HAS_WIN: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Compact one hash-table slot into global union block + mask buffers and return next gid."""
    EMPTY: gl.constexpr = 0xFFFFFFFF
    is_v = kv != EMPTY
    do_st = is_v & (~overflow) & (cur_gid < u_cap)
    blk_out = (kv >> 5).to(gl.int32)
    safe_g = gl.where(do_st, cur_gid, 0)
    gl.store(out_blk_ptr + out_base + safe_g, blk_out, mask=do_st)
    m_base = (out_base + safe_g) * MASK_WORDS
    if MASK_WORDS == 2:
        if HAS_WIN:
            t0 = blk_out * 4
            m01 = (mv & _tok_win_mask_u32(t0 + 0, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)) | (
                (mv & _tok_win_mask_u32(t0 + 1, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)) << 16
            )
            m23 = (mv & _tok_win_mask_u32(t0 + 2, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)) | (
                (mv & _tok_win_mask_u32(t0 + 3, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)) << 16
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
        mv_i32 = mv.to(gl.int32)
        for j in gl.static_range(4):
            gl.store(out_mask_ptr + m_base + j, mv_i32, mask=do_st)
    return cur_gid + is_v.to(gl.int64)


@gluon.jit
def _build_sparse_union_hash_nvidia_kernel(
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
    """Build exact duplicate-preserving per-query block unions in 32 KB / 64 KB SMEM on SM80+.

    Supports ``G_Q <= 16`` (``MASK_WORDS = 2``: 4x packed ``uint16`` token masks) and
    ``16 < G_Q <= 32`` (``MASK_WORDS = 4``: 4x ``uint32`` per-token masks) for
    ``max_valid_blk <= 2^27``. Groups exceeding ``u_cap``, ``HASH_CAP`` probes, or duplicate
    multiplicity limits emit ``out_cnt = -1`` for zero-sync MODE 0 fallback.
    """
    THREADS: gl.constexpr = NUM_WARPS * 32
    SLOTS_PER_TH: gl.constexpr = HASH_CAP // THREADS
    VEC4_ITERS: gl.constexpr = SLOTS_PER_TH // 4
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
    smem_addr = shared_address(smem)
    MASK_SMEM_OFF: gl.constexpr = HASH_CAP * 4
    EMPTY: gl.constexpr = 0xFFFFFFFF

    # 1. Clear key and mask arrays in SMEM via bank-conflict-free 128-bit stores.
    empty_v = gl.full([THREADS], EMPTY, gl.uint32, layout)
    zero_v = gl.zeros([THREADS], gl.uint32, layout)
    th_v4_base = smem_addr + tid * 16
    V4_STRIDE_B: gl.constexpr = THREADS * 16
    for v in gl.static_range(VEC4_ITERS):
        sts_v4_u32(th_v4_base, empty_v, empty_v, empty_v, empty_v, v * V4_STRIDE_B)
        sts_v4_u32(th_v4_base, zero_v, zero_v, zero_v, zero_v, MASK_SMEM_OFF + v * V4_STRIDE_B)
    gl.barrier()

    # 2. Stream all G_Q * max_blocks entries into the lock-free SMEM hash table.
    #    Pre-divide once before the loop so each iteration advances (q_loc, slot) division-free.
    total_items = G_Q * max_blocks
    n_iters = (total_items + THREADS - 1) // THREADS
    q_step = THREADS // max_blocks
    s_step = THREADS % max_blocks
    q_loc = tid // max_blocks
    slot = tid % max_blocks

    bt_bh_base = bt_ptr + b * bt_sb + (h * bt_sh if SPARSE_PER_HEAD else 0)
    nb_b_base = nb_ptr + b * nb_sb
    th_ovf = gl.zeros([THREADS], gl.uint32, layout)
    one_v = gl.full([THREADS], 1, gl.uint32, layout)

    for _ in range(n_iters):
        q_abs = q0 + q_loc
        in_q = (q_loc < G_Q) & (q_abs < seq_q)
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
        q_bit = one_v << q_loc.to(gl.uint32)
        th_ovf = _hash_insert_nvidia(
            smem_addr, valid.to(gl.uint32), key, q_bit, th_ovf, HASH_CAP, MASK_SMEM_OFF
        )
        slot = slot + s_step
        wrap = slot >= max_blocks
        slot = gl.where(wrap, slot - max_blocks, slot)
        q_loc = q_loc + q_step + wrap.to(gl.int32)

    gl.barrier()

    # 3. Read all thread-owned (key, mask) slots via 128-bit SMEM loads so SMEM can hold warp scan.
    k0, k1, k2, k3 = lds_v4_u32(th_v4_base, 0)
    k4, k5, k6, k7 = lds_v4_u32(th_v4_base, V4_STRIDE_B)
    m0, m1, m2, m3 = lds_v4_u32(th_v4_base, MASK_SMEM_OFF)
    m4, m5, m6, m7 = lds_v4_u32(th_v4_base, MASK_SMEM_OFF + V4_STRIDE_B)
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
    if VEC4_ITERS == 4:
        k8, k9, k10, k11 = lds_v4_u32(th_v4_base, 2 * V4_STRIDE_B)
        k12, k13, k14, k15 = lds_v4_u32(th_v4_base, 3 * V4_STRIDE_B)
        m8, m9, m10, m11 = lds_v4_u32(th_v4_base, MASK_SMEM_OFF + 2 * V4_STRIDE_B)
        m12, m13, m14, m15 = lds_v4_u32(th_v4_base, MASK_SMEM_OFF + 3 * V4_STRIDE_B)
        my_cnt = (
            my_cnt
            + (k8 != EMPTY).to(gl.uint32)
            + (k9 != EMPTY).to(gl.uint32)
            + (k10 != EMPTY).to(gl.uint32)
            + (k11 != EMPTY).to(gl.uint32)
            + (k12 != EMPTY).to(gl.uint32)
            + (k13 != EMPTY).to(gl.uint32)
            + (k14 != EMPTY).to(gl.uint32)
            + (k15 != EMPTY).to(gl.uint32)
        )

    w_ovf = _warp_any_nz_u32(th_ovf)
    pref = _warp_inclusive_scan_u32(my_cnt)
    th_off_in_warp = pref - my_cnt
    gl.barrier()

    # 4. Exchange per-warp totals and overflow flags in recycled SMEM[0..127].
    is_last_lane = (lane == 31).to(gl.int32)
    st_w = smem_addr + warp_id * 4
    sts_u32_if(st_w, pref, is_last_lane, 0)
    sts_u32_if(st_w, w_ovf, is_last_lane, 64)
    gl.barrier()

    warp_base = gl.zeros([THREADS], gl.uint32, layout)
    total_u = gl.zeros([THREADS], gl.uint32, layout)
    any_ovf = gl.zeros([THREADS], gl.uint32, layout)
    for wg in gl.static_range(NUM_WARPS // 4):
        wt0, wt1, wt2, wt3 = lds_v4_u32(smem_addr, wg * 16)
        wo0, wo1, wo2, wo3 = lds_v4_u32(smem_addr, 64 + wg * 16)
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
    ks_lo = (k0, k1, k2, k3, k4, k5, k6, k7)
    ms_lo = (m0, m1, m2, m3, m4, m5, m6, m7)
    for s in gl.static_range(8):
        cur_gid = _store_union_entry(
            out_blk_ptr, out_mask_ptr, out_base, cur_gid, ks_lo[s], ms_lo[s],
            overflow, u_cap, lo_b, hi_b, G_Q, MASK_WORDS, HAS_WIN, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        )  # fmt: skip
    if VEC4_ITERS == 4:
        ks_hi = (k8, k9, k10, k11, k12, k13, k14, k15)
        ms_hi = (m8, m9, m10, m11, m12, m13, m14, m15)
        for s in gl.static_range(8):
            cur_gid = _store_union_entry(
                out_blk_ptr, out_mask_ptr, out_base, cur_gid, ks_hi[s], ms_hi[s],
                overflow, u_cap, lo_b, hi_b, G_Q, MASK_WORDS, HAS_WIN, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip


__all__ = [
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "_build_sparse_union_hash_nvidia_kernel",
    "select_nvidia_sparse_union_hash_kwargs",
]
