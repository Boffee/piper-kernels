"""AMD gfx1200/gfx1201 Gluon lock-free LDS hash-table sparse block union kernel."""

# Gluon JIT kernels use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...kernels._window_bounds import (
    _EMPTY_HASH_KEY,
    _ID_SHARED,
    _compute_union_window_bounds,
    _count_valid_8keys,
    _load_union_item,
    _resolve_union_max_valid_blk,
    _store_union_8slots,
)
from ._attention_helpers import (
    _lds_load_4u32,
    _lds_store_b32_nowait,
    _wait_dscnt0,
)


@gluon.jit
def _hash_insert_amd(
    smem_addr,
    active_u32,
    key_in,
    q_bit,
    ovf_in,
    hash_cap: gl.constexpr,
    mask_lds_off: gl.constexpr,
):
    """Lock-free LDS open-addressed insert preserving exact per-query duplicate multiplicity.

    Each key packs ``(blk << 5) | dup_idx`` where ``dup_idx in 0..31`` uniquely numbers
    duplicate occurrences of ``blk`` within a single query. Because keys are never removed and
    every thread probes the same deterministic sequence starting at ``hash(blk << 5)``, each
    ``(blk, dup_idx)`` occupies a single canonical slot across the CTA; overflowing 32
    duplicates per query, hitting ``key == 0xffffffff``, or exceeding ``HASH_CAP`` probes sets
    ``ovf_out = 1`` for zero-sync fallback.
    """
    hash_mask: gl.constexpr = hash_cap - 1
    ovf_out, _, _, _, _, _, _, _, _, _, _ = gl.inline_asm_elementwise(
        f"v_mov_b32 $4, $14;\n\t"
        f"v_mul_lo_u32 $1, $4, 0x9e3779b1;\n\t"
        f"v_lshrrev_b32 $1, 16, $1;\n\t"
        f"v_and_b32 $1, {hash_mask}, $1;\n\t"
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
        f"ds_or_rtn_b32 $6, $2, $15 offset:{mask_lds_off};\n\t"
        f"s_wait_dscnt 0x0;\n\t"
        f"v_and_b32 $6, $6, $15;\n\t"
        f"v_cmp_eq_u32_e64 $10, $6, 0;\n\t"
        f"s_and_not1_b32 $8, $8, $10;\n\t"
        f"s_and_not1_b32 exec_lo, exec_lo, $10;\n\t"
        f"s_cbranch_execz 2f;\n\t"
        f"v_add_nc_u32 $4, 1, $4;\n\t"
        f"v_and_b32 $6, 31, $4;\n\t"
        f"v_cmp_eq_u32_e64 $10, $6, 0;\n\t"
        f"v_cmp_eq_u32_e64 $9, -1, $4;\n\t"
        f"s_or_b32 $10, $10, $9;\n\t"
        f"s_and_b32 exec_lo, exec_lo, $10;\n\t"
        f"v_mov_b32 $0, 1;\n\t"
        f"s_and_not1_b32 $8, $8, $10;\n\t"
        f"2:\n\t"
        f"s_mov_b32 exec_lo, $8;\n\t"
        f"s_cbranch_execz 9f;\n\t"
        f"v_add_nc_u32 $1, 1, $1;\n\t"
        f"v_and_b32 $1, {hash_mask}, $1;\n\t"
        f"v_add_nc_u32 $5, 1, $5;\n\t"
        f"v_cmp_ge_u32_e64 $10, $5, {hash_cap};\n\t"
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
def _load_count_8slots_amd(
    th_lds_base,
    base_off: gl.constexpr,
    mask_lds_off: gl.constexpr,
    stride_b: gl.constexpr,
):
    """Load 8 (key, mask) slots from LDS via batched 4-loads and return ``(ks, ms, valid_cnt)``."""
    k0, k1, k2, k3 = _lds_load_4u32(
        th_lds_base,
        base_off,
        base_off + stride_b,
        base_off + 2 * stride_b,
        base_off + 3 * stride_b,
    )
    k4, k5, k6, k7 = _lds_load_4u32(
        th_lds_base,
        base_off + 4 * stride_b,
        base_off + 5 * stride_b,
        base_off + 6 * stride_b,
        base_off + 7 * stride_b,
    )
    m0, m1, m2, m3 = _lds_load_4u32(
        th_lds_base,
        mask_lds_off + base_off,
        mask_lds_off + base_off + stride_b,
        mask_lds_off + base_off + 2 * stride_b,
        mask_lds_off + base_off + 3 * stride_b,
    )
    m4, m5, m6, m7 = _lds_load_4u32(
        th_lds_base,
        mask_lds_off + base_off + 4 * stride_b,
        mask_lds_off + base_off + 5 * stride_b,
        mask_lds_off + base_off + 6 * stride_b,
        mask_lds_off + base_off + 7 * stride_b,
    )
    ks = (k0, k1, k2, k3, k4, k5, k6, k7)
    ms = (m0, m1, m2, m3, m4, m5, m6, m7)
    return ks, ms, _count_valid_8keys(ks)


@gluon.jit
def trellis_kv_sparse_union_hash_amd_kernel(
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
    num_pages_ptr,
    max_pages,
    g_q: gl.constexpr,
    hash_cap: gl.constexpr,
    sparse_per_head: gl.constexpr,
    num_kv_heads: gl.constexpr,
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    n_warps: gl.constexpr,
    blks_per_page: gl.constexpr = 16,
    has_frozen_page_cap: gl.constexpr = False,
    block_tokens: gl.constexpr = 1,
    has_num_blocks: gl.constexpr = True,
):
    """Build exact duplicate-preserving per-query block unions in 32 KB / 64 KB LDS on RDNA4.

    Emits per-token ``uint32`` query+window masks (``block_tokens`` words per block) for
    ``max_valid_blk < 2^27``. Groups exceeding ``u_cap``, ``HASH_CAP`` probes, or duplicate
    multiplicity limits emit ``out_cnt = -1`` for zero-sync fallback.
    """
    threads: gl.constexpr = n_warps * 32
    slots_per_th: gl.constexpr = hash_cap // threads
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31

    pid_g = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    b = (bh // num_kv_heads) if sparse_per_head else bh
    h = (bh % num_kv_heads) if sparse_per_head else gl.zeros((), dtype=gl.int64)
    n_groups = gl.num_programs(0).to(gl.int64)
    q0 = (pid_g * g_q).to(gl.int32)

    lo_b, hi_b = _compute_union_window_bounds(
        q_offsets_ptr, b, q0, win_left, win_right, q_offset_scalar,
        has_q_offsets, has_win_left, has_win_right,
    )  # fmt: skip
    eff_max_valid_blk = _resolve_union_max_valid_blk(
        num_pages_ptr, b, max_pages, max_valid_blk, blks_per_page, has_frozen_page_cap
    )

    smem_u32: gl.constexpr = hash_cap * 2
    smem = gl.allocate_shared_memory(gl.uint32, [smem_u32], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    mask_lds_off: gl.constexpr = hash_cap * 4

    # 1. Clear key and mask arrays in 32 KB / 64 KB LDS.
    empty_v = gl.full([threads], _EMPTY_HASH_KEY, gl.uint32, layout)
    zero_v = gl.zeros([threads], gl.uint32, layout)
    th_lds_base = smem_addr + tid * 4
    stride_b: gl.constexpr = threads * 4
    for s in gl.static_range(slots_per_th):
        _lds_store_b32_nowait(th_lds_base, empty_v, s * stride_b)
        _lds_store_b32_nowait(th_lds_base, zero_v, mask_lds_off + s * stride_b)
    _wait_dscnt0()
    gl.barrier()

    # 2. Stream all G_Q * max_blocks entries into the lock-free LDS hash table (division-free).
    total_items = g_q * max_blocks
    n_iters = (total_items + threads - 1) // threads
    q_step = threads // max_blocks
    s_step = threads % max_blocks
    q_loc = tid // max_blocks
    slot = tid % max_blocks
    bt_bh_base = bt_ptr + b * bt_sb + (h * bt_sh if sparse_per_head else 0)
    nb_b_base = nb_ptr + b * nb_sb
    th_ovf = gl.zeros([threads], gl.uint32, layout)
    one_v = gl.full([threads], 1, gl.uint32, layout)

    for _ in range(n_iters):
        valid_u32, key, q_bit = _load_union_item(
            bt_bh_base, nb_b_base, bt_sq, nb_sq, q0, q_loc, slot, seq_q,
            max_blocks, eff_max_valid_blk, lo_b, hi_b, one_v, g_q, has_win_left, has_win_right,
            block_tokens, has_num_blocks,
        )  # fmt: skip
        th_ovf = _hash_insert_amd(smem_addr, valid_u32, key, q_bit, th_ovf, hash_cap, mask_lds_off)
        slot = slot + s_step
        wrap = slot >= max_blocks
        slot = gl.where(wrap, slot - max_blocks, slot)
        q_loc = q_loc + q_step + wrap.to(gl.int32)

    gl.barrier()

    # 3. Read all thread-owned (key, mask) slots in batched LDS loads so LDS can hold warp scan.
    ks_lo, ms_lo, my_cnt = _load_count_8slots_amd(th_lds_base, 0, mask_lds_off, stride_b)
    if slots_per_th == 16:
        ks_hi, ms_hi, cnt_hi = _load_count_8slots_amd(
            th_lds_base, 8 * stride_b, mask_lds_off, stride_b
        )
        my_cnt = my_cnt + cnt_hi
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

    warp_base = gl.zeros([threads], gl.uint32, layout)
    total_u = gl.zeros([threads], gl.uint32, layout)
    any_ovf = gl.zeros([threads], gl.uint32, layout)
    for wg in gl.static_range(n_warps // 4):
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
    cur_gid = _store_union_8slots(
        out_blk_ptr, out_mask_ptr, out_base, cur_gid, ks_lo, ms_lo,
        overflow, u_cap, lo_b, hi_b, g_q, has_win_left, has_win_right, block_tokens,
    )  # fmt: skip
    if slots_per_th == 16:
        _store_union_8slots(
            out_blk_ptr, out_mask_ptr, out_base, cur_gid, ks_hi, ms_hi,
            overflow, u_cap, lo_b, hi_b, g_q, has_win_left, has_win_right, block_tokens,
        )  # fmt: skip


__all__ = ["trellis_kv_sparse_union_hash_amd_kernel"]
