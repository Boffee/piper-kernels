"""Portable LDS-atomic radix histogram and single-tile 8-bit top-k kernels (CUDA & HIP)."""

# Gluon exposes low-level layouts not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait

from ._bounds import _load_radix_row, _row_open_tail

_SORTABLE_ZERO_U32 = gl.constexpr(0x80000000)


@gluon.constexpr_function
def _1d_shared_layout(n: int) -> gl.SharedLinearLayout:
    return gl.SharedLinearLayout(
        offset_bases=[[1 << bit] for bit in range(n.bit_length() - 1)],
        block_bases=[],
        alignment=16,
    )


@gluon.constexpr_function
def _1d_blocked_layout(n: int, num_warps: int) -> gl.BlockedLayout:
    spt = min(4, max(1, n // (32 * num_warps)))
    return gl.BlockedLayout(
        size_per_thread=[spt],
        threads_per_warp=[32],
        warps_per_cta=[num_warps],
        order=[0],
    )


@gluon.jit
def _select_8bit_bin(smem_256, bin_layout: gl.constexpr, bins, zero64_256, rem, cur_total):
    """Select ``(win_bin, count_above, win_count)`` from a 256-bin shared histogram via 1 sum."""
    shist = smem_256.load(bin_layout)
    csum = gl.cumsum(shist, axis=0)
    suffix_excl = cur_total - csum
    suffix_incl = suffix_excl + shist
    is_win = (suffix_excl < rem) & (suffix_incl >= rem)
    # Pack (win_bin[7:0], count_above[35:8], win_count[63:36]) into one reduction.
    packed = bins.to(gl.uint64) | (suffix_excl.to(gl.uint64) << 8) | (shist.to(gl.uint64) << 36)
    res = gl.sum(gl.where(is_win, packed, zero64_256), axis=0)
    wb = (res & 0xFF).to(gl.int32)
    ca = ((res >> 8) & 0xFFFFFFF).to(gl.int32)
    wc = (res >> 36).to(gl.int32)
    return wb, ca, wc


@gluon.jit
def sparse_indexer_radix_hist_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32 (bins + zero_cnt + cursor)
    stride_ub,
    stride_uq,
    stride_hist_row,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    top_k,
    num_splits,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: gl.constexpr,
    has_num_key_blocks: gl.constexpr,
    hist_bits: gl.constexpr,
    block_n: gl.constexpr,
    use_pdl: gl.constexpr = False,
):
    """Stage 1 of parallel 2-pass radix: LDS-atomic ``HIST_BITS``-bit histogram across splits.

    Allocates one persistent shared-memory histogram per CTA, zeroed once before the K-tile loop
    and updated via CTA-scope shared atomics (``ds_add_u32`` on RDNA4, ``red.shared.cta.inc`` on
    NVIDIA), then flushed once to ``hist_ptr``. This avoids Triton AMDGPU's O(num_bins)
    ballot-popcount lowering and eliminates per-iteration shared-memory zeroing and reloads.
    """
    num_bins: gl.constexpr = 1 << hist_bits
    top_shift: gl.constexpr = 32 - hist_bits
    num_warps_c: gl.constexpr = gl.num_warps()

    split_id = gl.program_id(0)
    row = gl.program_id(1)
    b_i64, q_loc_i64, _q_glob_i64, _p_q, _avail, b_start_i64, b_end_i64, visible_i64, _ = (
        _load_radix_row(
            row,
            q_start,
            q_offset_scalar,
            q_chunk,
            k_blocks,
            block_tokens,
            window_left,
            eff_right,
            q_offsets_ptr,
            num_key_blocks_ptr,
            has_q_offsets=has_q_offsets,
            has_num_key_blocks=has_num_key_blocks,
        )
    )
    visible = visible_i64.to(gl.int32)
    if visible <= top_k:
        gdc_wait(use_pdl)
        gdc_launch_dependents(use_pdl)
        return

    b_start = b_start_i64.to(gl.int32)
    b_end = b_end_i64.to(gl.int32)
    aligned_start = (b_start // block_n) * block_n
    num_tiles = gl.cdiv(b_end - aligned_start, block_n)
    tiles_per_split = gl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = gl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        gdc_wait(use_pdl)
        gdc_launch_dependents(use_pdl)
        return

    elem_layout: gl.constexpr = _1d_blocked_layout(block_n, num_warps_c)
    bin_layout: gl.constexpr = _1d_blocked_layout(num_bins, num_warps_c)
    smem_hist = gl.allocate_shared_memory(gl.int32, [num_bins], _1d_shared_layout(num_bins))
    smem_hist.store(gl.zeros([num_bins], dtype=gl.int32, layout=bin_layout))
    # Sync once before the K-tile loop so CUDA barrier insertion does not emit an in-loop sync.
    gl.barrier()
    zero_vec = gl.zeros([block_n], dtype=gl.int32, layout=elem_layout)
    ones = gl.full([block_n], 1, dtype=gl.int32, layout=elem_layout)

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    offs = gl.arange(0, block_n, layout=elem_layout)

    gdc_wait(use_pdl)
    for t in range(t_start, t_end):
        idx = gl.multiple_of(aligned_start + t * block_n + offs, 4)
        u = gl.load(row_u + idx, mask=idx < k_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        digit = (u >> top_shift).to(gl.int32)
        smem_hist.atomic_scatter_add(ones, digit, axis=0, mask=in_b)
        zero_vec += gl.where(in_b & (u == _SORTABLE_ZERO_U32), 1, 0)

    hist = smem_hist.load(bin_layout)
    row_h = hist_ptr + row.to(gl.int64) * stride_hist_row
    bins = gl.arange(0, num_bins, layout=bin_layout)
    gl.atomic_add(row_h + bins, hist, mask=hist != 0, sem="relaxed")
    zero_cnt = gl.sum(zero_vec, axis=0)
    if zero_cnt != 0:
        gl.atomic_add(row_h + num_bins, zero_cnt, sem="relaxed")
    gdc_launch_dependents(use_pdl)


@gluon.jit
def sparse_indexer_radix_single_tile_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_ub,
    stride_uq,
    stride_ob,
    stride_oq,
    stride_cb,
    stride_cq,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    top_k,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: gl.constexpr,
    has_num_key_blocks: gl.constexpr,
    store_open_tail: gl.constexpr,
    block_n: gl.constexpr,
    use_pdl: gl.constexpr = False,
):
    """Single-tile 1-CTA deterministic 4x8-bit radix top-k for ``top_k < K_blocks <= BLOCK_N``.

    Loads each row once into registers and resolves all 32 bits via 4 LDS-atomic 256-bin (1 KiB)
    passes with zero candidate/histogram workspace and ascending ID output directly. For
    ``BLOCK_N >= 16384``, splits the register tile into two ``BLOCK_N // 2`` halves so peak
    scatter/cumsum temporary registers stay zero-spill across ``sm80``-``sm121`` and RDNA4.
    """
    num_warps_c: gl.constexpr = gl.num_warps()
    two_chunks: gl.constexpr = block_n >= 16384

    row = gl.program_id(0)
    (
        b_i64,
        q_loc_i64,
        q_glob_i64,
        p_q,
        avail,
        b_start_i64,
        b_end_i64,
        visible_i64,
        complete_blocks,
    ) = _load_radix_row(
        row,
        q_start,
        q_offset_scalar,
        q_chunk,
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        q_offsets_ptr,
        num_key_blocks_ptr,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if store_open_tail:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, block_tokens, window_left, eff_right
        )
        gl.store(out_tail_starts_ptr + c_off, t_start)
        gl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(gl.int32)
    b_end = b_end_i64.to(gl.int32)
    visible = visible_i64.to(gl.int32)

    chunk_n: gl.constexpr = block_n // 2 if two_chunks else block_n
    elem_layout: gl.constexpr = _1d_blocked_layout(chunk_n, num_warps_c)
    idx0 = gl.arange(0, chunk_n, layout=elem_layout)

    if visible <= top_k:
        gl.store(out_counts_ptr + c_off, visible)
        val0 = gl.where(idx0 < visible, b_start + idx0, -1).to(gl.int32)
        gl.store(row_out + idx0, val0, mask=idx0 < top_k)
        if two_chunks:
            idx1_short = idx0 + chunk_n
            val1 = gl.where(idx1_short < visible, b_start + idx1_short, -1).to(gl.int32)
            gl.store(row_out + idx1_short, val1, mask=idx1_short < top_k)
        return

    gl.store(out_counts_ptr + c_off, top_k)
    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq

    bin_layout: gl.constexpr = _1d_blocked_layout(256, num_warps_c)
    smem_256 = gl.allocate_shared_memory(gl.int32, [256], _1d_shared_layout(256))
    zeros_256 = gl.zeros([256], dtype=gl.int32, layout=bin_layout)
    zero64_256 = gl.zeros([256], dtype=gl.uint64, layout=bin_layout)
    bins = gl.arange(0, 256, layout=bin_layout)
    ones = gl.full([chunk_n], 1, dtype=gl.int32, layout=elem_layout)

    gdc_wait(use_pdl)
    u0 = gl.load(row_u + idx0, mask=idx0 < k_blocks, other=0)
    in_b0 = (idx0 >= b_start) & (idx0 < b_end)
    if two_chunks:
        idx1 = idx0 + chunk_n
        u1 = gl.load(row_u + idx1, mask=idx1 < k_blocks, other=0)
        in_b1 = (idx1 >= b_start) & (idx1 < b_end)

    prefix = gl.full([], 0, dtype=gl.uint32)
    prefix_mask = gl.full([], 0, dtype=gl.uint32)
    rem = top_k.to(gl.int32)
    cur_total = visible
    done = gl.full([], 0, dtype=gl.int32)

    for p in gl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            smem_256.store(zeros_256)
            act0 = in_b0 if p == 0 else (in_b0 & ((u0 & prefix_mask) == prefix))
            smem_256.atomic_scatter_add(
                ones, ((u0 >> shift) & 0xFF).to(gl.int32), axis=0, mask=act0
            )
            if two_chunks:
                act1 = in_b1 if p == 0 else (in_b1 & ((u1 & prefix_mask) == prefix))
                smem_256.atomic_scatter_add(
                    ones, ((u1 >> shift) & 0xFF).to(gl.int32), axis=0, mask=act1
                )
            wb, ca, wc = _select_8bit_bin(smem_256, bin_layout, bins, zero64_256, rem, cur_total)
            prefix = prefix | (wb.to(gl.uint32) << shift)
            prefix_mask = prefix_mask | (gl.full([], 0xFF, dtype=gl.uint32) << shift)
            rem -= ca
            cur_total = wc
            if cur_total == rem:
                done = 1

    if done != 0:
        take0 = in_b0 & (u0 >= prefix)
        if two_chunks:
            take1 = in_b1 & (u1 >= prefix)
    else:
        eq0 = in_b0 & (u0 == prefix)
        eq_rank0 = gl.cumsum(eq0.to(gl.int32), axis=0)
        take0 = (in_b0 & (u0 > prefix)) | (eq0 & (eq_rank0 <= rem))
        if two_chunks:
            n_eq0 = gl.sum(eq0.to(gl.int32), axis=0)
            eq1 = in_b1 & (u1 == prefix)
            eq_rank1 = n_eq0 + gl.cumsum(eq1.to(gl.int32), axis=0)
            take1 = (in_b1 & (u1 > prefix)) | (eq1 & (eq_rank1 <= rem))

    slot0 = gl.cumsum(take0.to(gl.int32), axis=0) - 1
    gl.store(row_out + slot0, idx0.to(gl.int32), mask=take0 & (slot0 < top_k))
    if two_chunks:
        n_take0 = gl.sum(take0.to(gl.int32), axis=0)
        slot1 = n_take0 + gl.cumsum(take1.to(gl.int32), axis=0) - 1
        gl.store(row_out + slot1, idx1.to(gl.int32), mask=take1 & (slot1 < top_k))


__all__ = [
    "sparse_indexer_radix_hist_kernel",
    "sparse_indexer_radix_single_tile_kernel",
]
