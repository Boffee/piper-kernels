"""Shared NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` tile matmul engine for Trellis v4."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from .isa import (
    gluon_load_bs_word,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    ptx_shfl_decode_v2_4w_packed,
)


@gluon.jit
def _prepare_subtile_meta(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    num_wide_steps,
    wpb,
    row_safe_2d,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
):
    """Compute circular guard-free V=2 subtile word offsets and packed warp-shuffle metadata."""
    meta = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(
            sub,
            g_u32,
            step_bits,
            num_wide_steps,
            wpb,
            block_k=block_k,
            block_size=block_size,
        ),
        0,
    )
    off = (meta >> 20).to(gl.int32)
    return off, meta


@gluon.jit
def _mma_2d(
    smem_a_tile,
    smem_b_tile,
    acc,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
):
    for kc in gl.static_range(0, block_k, mma_k):
        a_frag = smem_a_tile.slice(kc, mma_k, dim=1).load(a_dot_layout)
        b_frag = smem_b_tile.slice(kc, mma_k, dim=1).permute((1, 0)).load(b_dot_layout)
        acc = mma_v2(a_frag, b_frag, acc)
    return acc


@gluon.jit
def _decode_store_mma(
    smem_a_cur,
    smem_b_cur,
    smem_b_u32_nxt,
    acc,
    w_lane,
    meta,
    mb_x4,
    bias,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
):
    # Issue STSM before MMA so decoded weight registers retire without bloating live range.
    packed = ptx_shfl_decode_v2_4w_packed(w_lane, meta, mb_x4, bias, shfl_c)
    smem_b_u32_nxt.store(packed)
    acc = _mma_2d(smem_a_cur, smem_b_cur, acc, a_dot_layout, b_dot_layout, block_k, mma_k)
    async_copy.wait_group(0)
    gl.barrier()
    return acc


@gluon.jit
def _loop_two_subtiles(
    smem_a,
    smem_b,
    smem_b_u32,
    acc,
    a_ptr,
    a_row_base,
    a_m_mask,
    b_scale_ptr,
    row_bscale_base,
    bs_u32_ptr,
    row_wb,
    wpb,
    row_safe_1d,
    row_safe_2d,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_b_i32,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
):
    off0, meta0 = _prepare_subtile_meta(
        0, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    off1, meta1 = _prepare_subtile_meta(
        1, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    blk_wb = row_wb + b_start * wpb
    b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    w_cur = gluon_load_bs_word(bs_u32_ptr, blk_wb + off0, True, False)
    w_nxt = gluon_load_bs_word(bs_u32_ptr, blk_wb + off1, True, False)
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    bias = bias_1d[:, None] + zero_b_i32
    packed = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, bias, shfl_c)
    smem_b_u32.index(0).store(packed)
    async_copy.wait_group(0)
    gl.barrier()

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        blk_wb = row_wb + nb * wpb
        async_copy.async_load(
            smem_a.index(1), a_ptr + a_row_base + (blk * block_size + block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        w_cur = gluon_load_bs_word(bs_u32_ptr, blk_wb + off0, True, False)
        b_sc_nxt_u8 = gl.load(b_scale_ptr + row_bscale_base + nb)
        acc = _decode_store_mma(
            smem_a.index(0),
            smem_b.index(0),
            smem_b_u32.index(1),
            acc,
            w_nxt,
            meta1,
            mb_x4,
            bias,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
        )

        async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + nb * block_size, mask=a_m_mask)
        async_copy.commit_group()
        w_nxt = gluon_load_bs_word(bs_u32_ptr, blk_wb + off1, True, False)
        mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_nxt_u8, row_safe_1d)
        mb_x4 = mb_x4_1d[:, None] + zero_b
        bias = bias_1d[:, None] + zero_b_i32
        acc = _decode_store_mma(
            smem_a.index(1),
            smem_b.index(1),
            smem_b_u32.index(0),
            acc,
            w_cur,
            meta0,
            mb_x4,
            bias,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
        )

    async_copy.async_load(
        smem_a.index(1), a_ptr + a_row_base + ((b_end - 1) * block_size + block_k), mask=a_m_mask
    )
    async_copy.commit_group()
    acc = _decode_store_mma(
        smem_a.index(0),
        smem_b.index(0),
        smem_b_u32.index(1),
        acc,
        w_nxt,
        meta1,
        mb_x4,
        bias,
        a_dot_layout,
        b_dot_layout,
        block_k,
        mma_k,
        shfl_c,
    )
    return _mma_2d(
        smem_a.index(1), smem_b.index(1), acc, a_dot_layout, b_dot_layout, block_k, mma_k
    )


@gluon.jit
def _loop_single_subtile(
    smem_a,
    smem_b,
    smem_b_u32,
    acc,
    a_ptr,
    a_row_base,
    a_m_mask,
    b_scale_ptr,
    row_bscale_base,
    bs_u32_ptr,
    row_wb,
    wpb,
    row_safe_1d,
    row_safe_2d,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_b_i32,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
):
    off0, meta0 = _prepare_subtile_meta(
        0, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    blk_wb0 = row_wb + b_start * wpb
    b_sc0_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    w0 = gluon_load_bs_word(bs_u32_ptr, blk_wb0 + off0, True, False)
    has1 = b_start + 1 < b_end
    blk1 = gl.minimum(b_start + 1, b_end - 1)
    blk_wb1 = row_wb + blk1 * wpb
    b_sc_nxt_u8 = gl.load(b_scale_ptr + row_bscale_base + blk1, mask=has1, other=0)
    w_nxt = gluon_load_bs_word(bs_u32_ptr, blk_wb1 + off0, has1, True)
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc0_u8, row_safe_1d)
    p0 = ptx_shfl_decode_v2_4w_packed(
        w0, meta0, mb_x4_1d[:, None] + zero_b, bias_1d[:, None] + zero_b_i32, shfl_c
    )
    smem_b_u32.index(0).store(p0)
    async_copy.wait_group(0)
    gl.barrier()

    stage = 0
    for blk in range(b_start, b_end - 1):
        nxt_stage = stage ^ 1
        async_copy.async_load(
            smem_a.index(nxt_stage), a_ptr + a_row_base + (blk + 1) * block_size, mask=a_m_mask
        )
        async_copy.commit_group()
        has2 = blk + 2 < b_end
        blk2 = gl.minimum(blk + 2, b_end - 1)
        wb2 = row_wb + blk2 * wpb
        w_cur = gluon_load_bs_word(bs_u32_ptr, wb2 + off0, has2, True)
        b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + blk2, mask=has2, other=0)
        mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_nxt_u8, row_safe_1d)
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_nxt,
            meta0,
            mb_x4_1d[:, None] + zero_b,
            bias_1d[:, None] + zero_b_i32,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
        )
        w_nxt = w_cur
        b_sc_nxt_u8 = b_sc_u8
        stage = nxt_stage

    return _mma_2d(
        smem_a.index(stage), smem_b.index(stage), acc, a_dot_layout, b_dot_layout, block_k, mma_k
    )


@gluon.jit
def _loop_three_subtiles(
    smem_a,
    smem_b,
    smem_b_u32,
    acc,
    a_ptr,
    a_row_base,
    a_m_mask,
    b_scale_ptr,
    row_bscale_base,
    bs_u32_ptr,
    row_wb,
    wpb,
    row_safe_1d,
    row_safe_2d,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    zero_b_i32,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
):
    off0, meta0 = _prepare_subtile_meta(
        0, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    off1, meta1 = _prepare_subtile_meta(
        1, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    off2, meta2 = _prepare_subtile_meta(
        2, g_u32, step_bits, num_wide_steps, wpb, row_safe_2d, block_k, block_size
    )
    blk_wb = row_wb + b_start * wpb
    b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    w_cur = gluon_load_bs_word(bs_u32_ptr, blk_wb + off0, True, False)
    w_nxt = gluon_load_bs_word(bs_u32_ptr, blk_wb + off1, True, False)
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    bias = bias_1d[:, None] + zero_b_i32
    packed = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, bias, shfl_c)
    smem_b_u32.index(0).store(packed)
    async_copy.wait_group(0)
    gl.barrier()

    stage = 0
    for blk in range(b_start, b_end):
        blk_wb = row_wb + blk * wpb
        k_blk = blk * block_size
        nxt_stage = stage ^ 1
        async_copy.async_load(
            smem_a.index(nxt_stage), a_ptr + a_row_base + (k_blk + block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        w_cur = gluon_load_bs_word(bs_u32_ptr, blk_wb + off2, True, False)
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_nxt,
            meta1,
            mb_x4,
            bias,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
        )
        stage = nxt_stage

        nxt_stage = stage ^ 1
        async_copy.async_load(
            smem_a.index(nxt_stage), a_ptr + a_row_base + (k_blk + 2 * block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        has_nxt = blk + 1 < b_end
        nxt_blk = gl.minimum(blk + 1, b_end - 1)
        nxt_blk_wb = row_wb + nxt_blk * wpb
        w_nxt = gluon_load_bs_word(bs_u32_ptr, nxt_blk_wb + off0, has_nxt, True)
        b_sc_nxt_u8 = gl.load(b_scale_ptr + row_bscale_base + nxt_blk, mask=has_nxt, other=0)
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_cur,
            meta2,
            mb_x4,
            bias,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
        )
        stage = nxt_stage

        if has_nxt:
            nxt_stage = stage ^ 1
            async_copy.async_load(
                smem_a.index(nxt_stage),
                a_ptr + a_row_base + (blk + 1) * block_size,
                mask=a_m_mask,
            )
            async_copy.commit_group()
            w_cur = w_nxt
            w_nxt = gluon_load_bs_word(bs_u32_ptr, nxt_blk_wb + off1, True, False)
            mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_nxt_u8, row_safe_1d)
            mb_x4 = mb_x4_1d[:, None] + zero_b
            bias = bias_1d[:, None] + zero_b_i32
            acc = _decode_store_mma(
                smem_a.index(stage),
                smem_b.index(stage),
                smem_b_u32.index(nxt_stage),
                acc,
                w_cur,
                meta0,
                mb_x4,
                bias,
                a_dot_layout,
                b_dot_layout,
                block_k,
                mma_k,
                shfl_c,
            )
            stage = nxt_stage

    return _mma_2d(
        smem_a.index(stage), smem_b.index(stage), acc, a_dot_layout, b_dot_layout, block_k, mma_k
    )


@gluon.jit
def gluon_w8a8_tile_matmul(
    a_ptr,
    a_scale_ptr,
    bs_u32_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    row_offsets_ptr,
    compact_to_pair_ptr,
    pid_n,
    m_start,
    tile_len,
    n,
    blocks_per_row,
    slot_avail_bytes,
    b_start,
    b_end,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    write_raw_int32: gl.constexpr,
    gather_free: gl.constexpr = False,
):
    """Decode variable-row Trellis v4 blocks into SMEM and run SM80+ ``mma_v2``."""
    num_warps_cfg: gl.constexpr = warps_m * warps_n
    num_steps: gl.constexpr = block_size // 2
    sub_tiles: gl.constexpr = block_size // block_k
    gl.static_assert((sub_tiles == 1) | (sub_tiles == 2) | (sub_tiles == 3))
    k_u32: gl.constexpr = block_k // 4
    # shfl.sync.idx.b32 segment mask: 32 lanes (31) for block_k=128, 16 lanes (0x101F) for 64.
    shfl_c: gl.constexpr = 31 if k_u32 == 32 else 0x101F

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[warps_m, warps_n],
        instr_shape=[16, 8],
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)

    smem_a_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([block_m, block_k], gl.int8)
    smem_b_i8_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16,
        per_phase=2 if block_k == 64 else 1,
        max_phase=4 if block_k == 64 else 8,
        order=[1, 0],
    )
    smem_b_u32_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=4,
        per_phase=2 if block_k == 64 else 1,
        max_phase=4 if block_k == 64 else 8,
        order=[1, 0],
    )
    smem_a = gl.allocate_shared_memory(gl.int8, [2, block_m, block_k], smem_a_layout)
    smem_b = gl.allocate_shared_memory(gl.int8, [2, block_n, block_k], smem_b_i8_layout)
    smem_b_u32 = smem_b.reinterpret(gl.uint32, [2, block_n, k_u32], smem_b_u32_layout)

    acc = gl.zeros([block_m, block_n], gl.int32, layout=mma_layout)

    if b_start < b_end:
        a_threads_k: gl.constexpr = 4 if block_k == 64 else 8
        a_threads_m: gl.constexpr = 32 // a_threads_k
        a_load_layout: gl.constexpr = gl.BlockedLayout(
            [1, 16], [a_threads_m, a_threads_k], [num_warps_cfg, 1], [1, 0]
        )
        b_threads_k: gl.constexpr = k_u32 if k_u32 <= 32 else 32
        b_threads_n: gl.constexpr = 32 // b_threads_k
        b_dec_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1], [b_threads_n, b_threads_k], [num_warps_cfg, 1], [1, 0]
        )

        offs_m_a = gl.arange(0, block_m, layout=gl.SliceLayout(1, a_load_layout))
        rk_a = gl.arange(0, block_k, layout=gl.SliceLayout(0, a_load_layout))
        # Derive row stride from block_size (multiple of 64) so cp.async sees 16-byte contiguity.
        k_stride = blocks_per_row * block_size
        if gather_free:
            m_valid_a = offs_m_a < tile_len
            orig_pair_a = gl.load(
                compact_to_pair_ptr + m_start + offs_m_a, mask=m_valid_a, other=-1
            )
            row_valid_a = m_valid_a & (orig_pair_a >= 0)
            rm_a_safe = gl.where(row_valid_a, orig_pair_a, 0) // top_k
            a_m_mask = row_valid_a[:, None]
            a_row_base = rm_a_safe[:, None] * k_stride + rk_a[None, :]
        else:
            a_m_mask = (offs_m_a < tile_len)[:, None]
            a_row_base = (m_start + offs_m_a)[:, None] * k_stride + rk_a[None, :]

        rn_b = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_dec_layout))
        rn_b_safe = gl.minimum(rn_b, n - 1)
        g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_dec_layout))

        row_bscale_base = rn_b_safe * blocks_per_row
        zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_dec_layout)
        zero_b_i32 = zero_b.to(gl.int32)

        base_off = gl.load(row_offsets_ptr).to(gl.int32)
        row_off = gl.load(row_offsets_ptr + rn_b_safe).to(gl.int32)
        row_next = gl.load(row_offsets_ptr + rn_b_safe + 1).to(gl.int32)
        valid_off = (base_off >= 0) & (row_off >= base_off) & (row_next >= row_off)
        rel_off = gl.where(valid_off, row_off - base_off, 0)
        rel_end = gl.where(valid_off, row_next - base_off, 0)
        width = gl.where(valid_off, row_next - row_off, 0)
        max_width: gl.constexpr = (6 * block_size) // 8
        valid_w = valid_off & (width >= 4) & (width <= max_width)
        safe_width = gl.where(valid_w, width, 0)
        eff_bits = safe_width * 8
        eff_step_bits = eff_bits // num_steps
        eff_wide_steps = eff_bits - eff_step_bits * num_steps
        row_in_slot_bytes = rel_off.to(gl.int64) * blocks_per_row.to(gl.int64)
        row_end_in_slot = rel_end.to(gl.int64) * blocks_per_row.to(gl.int64)
        row_safe_1d = valid_w & (rn_b < n) & (row_end_in_slot <= slot_avail_bytes)
        row_safe_2d = row_safe_1d[:, None]
        row_wb = gl.where(row_safe_2d, (row_in_slot_bytes >> 2)[:, None], 0).to(gl.int32)
        wpb = gl.where(row_safe_2d, (safe_width >> 2)[:, None], 0)

        if sub_tiles == 2:
            acc = _loop_two_subtiles(
                smem_a,
                smem_b,
                smem_b_u32,
                acc,
                a_ptr,
                a_row_base,
                a_m_mask,
                b_scale_ptr,
                row_bscale_base,
                bs_u32_ptr,
                row_wb,
                wpb,
                row_safe_1d,
                row_safe_2d,
                g_u32,
                eff_step_bits,
                eff_wide_steps,
                zero_b,
                zero_b_i32,
                b_start,
                b_end,
                a_dot_layout,
                b_dot_layout,
                block_size,
                block_k,
                mma_k,
                shfl_c,
            )
        elif sub_tiles == 1:
            acc = _loop_single_subtile(
                smem_a,
                smem_b,
                smem_b_u32,
                acc,
                a_ptr,
                a_row_base,
                a_m_mask,
                b_scale_ptr,
                row_bscale_base,
                bs_u32_ptr,
                row_wb,
                wpb,
                row_safe_1d,
                row_safe_2d,
                g_u32,
                eff_step_bits,
                eff_wide_steps,
                zero_b,
                zero_b_i32,
                b_start,
                b_end,
                a_dot_layout,
                b_dot_layout,
                block_size,
                block_k,
                mma_k,
                shfl_c,
            )
        else:
            acc = _loop_three_subtiles(
                smem_a,
                smem_b,
                smem_b_u32,
                acc,
                a_ptr,
                a_row_base,
                a_m_mask,
                b_scale_ptr,
                row_bscale_base,
                bs_u32_ptr,
                row_wb,
                wpb,
                row_safe_1d,
                row_safe_2d,
                g_u32,
                eff_step_bits,
                eff_wide_steps,
                zero_b,
                zero_b_i32,
                b_start,
                b_end,
                a_dot_layout,
                b_dot_layout,
                block_size,
                block_k,
                mma_k,
                shfl_c,
            )

    offs_m_out = gl.arange(0, block_m, layout=gl.SliceLayout(1, mma_layout))
    rn_out = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, mma_layout))
    m_mask = offs_m_out < tile_len
    n_mask = rn_out < n
    rm_out = m_start + offs_m_out
    out_off = rm_out.to(gl.int64)[:, None] * n.to(gl.int64) + rn_out.to(gl.int64)[None, :]
    if write_raw_int32:
        gl.store(out_ptr + out_off, acc, mask=m_mask[:, None] & n_mask[None, :])
    else:
        if gather_free:
            orig_pair_out = gl.load(compact_to_pair_ptr + rm_out, mask=m_mask, other=-1)
            pair_valid_out = m_mask & (orig_pair_out >= 0)
            safe_tok_out = gl.where(pair_valid_out, orig_pair_out, 0) // top_k
            a_sc = gl.load(a_scale_ptr + safe_tok_out, mask=pair_valid_out, other=0.0)
        else:
            a_sc = gl.load(a_scale_ptr + rm_out, mask=m_mask, other=0.0)
        r_sc = gl.load(r_scale_ptr + rn_out, mask=n_mask, other=0.0)
        row_scaled = acc.to(gl.float32) * a_sc[:, None]
        if has_bias:
            bias = gl.load(bias_ptr + rn_out, mask=n_mask, other=0.0).to(gl.float32)
            out = gl.fma(row_scaled, r_sc[None, :], bias[None, :])
        else:
            out = row_scaled * r_sc[None, :]
        gl.store(
            out_ptr + out_off,
            out.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


__all__ = ["gluon_w8a8_tile_matmul"]
