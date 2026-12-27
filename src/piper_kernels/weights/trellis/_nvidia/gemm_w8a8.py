"""Shared NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` tile matmul engine for Trellis v4."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalOperand=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from piper_kernels._triton.primitives import arrive_last_cta

from .isa import (
    gluon_decode_row_bounds,
    gluon_load_bs_word,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    ptx_shfl_decode_v2_4w_packed,
)

_MMA_K = gl.constexpr(32)


@gluon.jit
def _prepare_subtile_meta(
    sub: gl.constexpr,
    g_u32,
    step_bits,
    wpb,
    meta_valid,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    whole_block: gl.constexpr = False,
    scalar_rate: gl.constexpr = False,
):
    """Compute circular guard-free V=2 subtile packed warp-shuffle metadata."""
    return gl.where(
        meta_valid,
        gluon_pack_subtile_meta_v2_shfl(
            sub,
            g_u32,
            step_bits,
            wpb,
            block_k=block_k,
            block_size=block_size,
            whole_block=whole_block,
            scalar_rate=scalar_rate,
        ),
        0,
    )


@gluon.jit
def _mma_2d(
    smem_a_tile,
    smem_b_tile,
    acc,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_k: gl.constexpr,
):
    for kc in gl.static_range(0, block_k, _MMA_K):
        a_frag = smem_a_tile.slice(kc, _MMA_K, dim=1).load(a_dot_layout)
        b_frag = smem_b_tile.slice(kc, _MMA_K, dim=1).permute((1, 0)).load(b_dot_layout)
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
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_k: gl.constexpr,
    shfl_c: gl.constexpr,
):
    # Issue ready MMA first to hide in-flight bitstream loads before decoding the next subtile.
    acc = _mma_2d(smem_a_cur, smem_b_cur, acc, a_dot_layout, b_dot_layout, block_k)
    packed = ptx_shfl_decode_v2_4w_packed(w_lane, meta, mb_x4, shfl_c)
    smem_b_u32_nxt.store(packed)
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
    meta_valid,
    g_u32,
    step_bits,
    zero_b,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    shfl_c: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    is_whole = wpb <= 32
    need_sub1 = ~is_whole
    blk_wb = row_wb + b_start * wpb
    b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    scalar_rate: gl.constexpr = not has_row_offsets
    meta0 = gl.where(
        is_whole,
        _prepare_subtile_meta(
            0, g_u32, step_bits, wpb, meta_valid, block_k, block_size, True, scalar_rate
        ),
        _prepare_subtile_meta(
            0, g_u32, step_bits, wpb, meta_valid, block_k, block_size, False, scalar_rate
        ),
    )
    meta1 = gl.where(
        is_whole,
        _prepare_subtile_meta(
            1, g_u32, step_bits, wpb, meta_valid, block_k, block_size, True, scalar_rate
        ),
        _prepare_subtile_meta(
            1, g_u32, step_bits, wpb, meta_valid, block_k, block_size, False, scalar_rate
        ),
    )
    off0 = (meta0 >> 20).to(gl.int32)
    off1 = (meta1 >> 20).to(gl.int32)
    w_cur = gluon_load_bs_word(bs_u32_ptr, blk_wb + off0, True, False)
    w_sub1_raw = gluon_load_bs_word(bs_u32_ptr, blk_wb + off1, need_sub1, True)
    w_nxt = gl.where(is_whole, w_cur, w_sub1_raw)
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    mb_x4_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    packed = ptx_shfl_decode_v2_4w_packed(
        w_cur, meta0 if has_row_offsets else (meta0 + zero_b), mb_x4, shfl_c
    )
    smem_b_u32.index(0).store(packed)
    async_copy.wait_group(0)
    gl.barrier()

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        blk_wb = blk_wb + wpb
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
            meta1 if has_row_offsets else (meta1 + zero_b),
            mb_x4,
            a_dot_layout,
            b_dot_layout,
            block_k,
            shfl_c,
        )

        async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + nb * block_size, mask=a_m_mask)
        async_copy.commit_group()
        w_sub1_raw = gluon_load_bs_word(bs_u32_ptr, blk_wb + off1, need_sub1, True)
        w_nxt = gl.where(is_whole, w_cur, w_sub1_raw)
        mb_x4_1d = gluon_prep_mb_dp4a(b_sc_nxt_u8, row_safe_1d)
        mb_x4 = mb_x4_1d[:, None] + zero_b
        acc = _decode_store_mma(
            smem_a.index(1),
            smem_b.index(1),
            smem_b_u32.index(0),
            acc,
            w_cur,
            meta0 if has_row_offsets else (meta0 + zero_b),
            mb_x4,
            a_dot_layout,
            b_dot_layout,
            block_k,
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
        meta1 if has_row_offsets else (meta1 + zero_b),
        mb_x4,
        a_dot_layout,
        b_dot_layout,
        block_k,
        shfl_c,
    )
    return _mma_2d(smem_a.index(1), smem_b.index(1), acc, a_dot_layout, b_dot_layout, block_k)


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
    meta_valid,
    g_u32,
    step_bits,
    zero_b,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    shfl_c: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    meta0 = _prepare_subtile_meta(
        0, g_u32, step_bits, wpb, meta_valid, block_k, block_size, scalar_rate=not has_row_offsets
    )
    off0 = (meta0 >> 20).to(gl.int32)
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
    mb_x4_1d = gluon_prep_mb_dp4a(b_sc0_u8, row_safe_1d)
    p0 = ptx_shfl_decode_v2_4w_packed(
        w0, meta0 if has_row_offsets else (meta0 + zero_b), mb_x4_1d[:, None] + zero_b, shfl_c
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
        mb_x4_1d = gluon_prep_mb_dp4a(b_sc_nxt_u8, row_safe_1d)
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_nxt,
            meta0 if has_row_offsets else (meta0 + zero_b),
            mb_x4_1d[:, None] + zero_b,
            a_dot_layout,
            b_dot_layout,
            block_k,
            shfl_c,
        )
        w_nxt = w_cur
        b_sc_nxt_u8 = b_sc_u8
        stage = nxt_stage

    return _mma_2d(
        smem_a.index(stage), smem_b.index(stage), acc, a_dot_layout, b_dot_layout, block_k
    )


@gluon.jit
def _finalize_and_store(
    acc,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    compact_to_pair_ptr,
    rm_out,
    rn_out,
    out_off,
    m_mask,
    n_mask,
    out_mask,
    top_k,
    has_bias: gl.constexpr,
    gather_free: gl.constexpr,
    has_bias_active=True,
):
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
        bias = gl.load(bias_ptr + rn_out, mask=n_mask & has_bias_active, other=0.0).to(gl.float32)
        out = gl.fma(row_scaled, r_sc[None, :], bias[None, :])
    else:
        out = row_scaled * r_sc[None, :]
    gl.store(out_ptr + out_off, out.to(out_ptr.dtype.element_ty), mask=out_mask)


@gluon.jit
def gemm_w8a8_tile_accumulate(
    a_ptr,
    bs_u32_ptr,
    b_scale_ptr,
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
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    gather_free: gl.constexpr = False,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis v4 blocks into SMEM and accumulate ``mma_v2``.

    Caller must ensure ``tile_len > 0``.
    """
    num_warps_cfg: gl.constexpr = warps_m * warps_n
    sub_tiles: gl.constexpr = block_size // block_k
    gl.static_assert((sub_tiles == 1) | (sub_tiles == 2))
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

        eff_step_bits, row_safe_1d, meta_valid, row_wb, wpb = gluon_decode_row_bounds(
            row_offsets_ptr,
            rn_b_safe,
            rn_b < n,
            blocks_per_row,
            slot_avail_bytes,
            block_size=block_size,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
            scalar_meta=not has_row_offsets,
        )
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
                meta_valid,
                g_u32,
                eff_step_bits,
                zero_b,
                b_start,
                b_end,
                a_dot_layout,
                b_dot_layout,
                block_size,
                block_k,
                shfl_c,
                has_row_offsets=has_row_offsets,
            )
        else:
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
                meta_valid,
                g_u32,
                eff_step_bits,
                zero_b,
                b_start,
                b_end,
                a_dot_layout,
                b_dot_layout,
                block_size,
                block_k,
                shfl_c,
                has_row_offsets=has_row_offsets,
            )
    return acc


@gluon.jit
def gemm_w8a8_tile_epilogue(
    acc,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    compact_to_pair_ptr,
    pid_n,
    m_start,
    tile_len,
    n,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    partial_ptr=None,
    done_cnt_ptr=None,
    pid_k=0,
    split_k=1,
    tile_id=0,
    split_stride=0,
    has_bias_active=True,
):
    """Reduce optional Split-K partials, dequantize, add optional bias, and store tile output."""
    num_warps_cfg: gl.constexpr = warps_m * warps_n
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[warps_m, warps_n],
        instr_shape=[16, 8],
    )
    offs_m_out = gl.arange(0, block_m, layout=gl.SliceLayout(1, mma_layout))
    rn_out = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, mma_layout))
    m_mask = offs_m_out < tile_len
    n_mask = rn_out < n
    rm_out = m_start + offs_m_out
    out_off = rm_out.to(gl.int64)[:, None] * n.to(gl.int64) + rn_out.to(gl.int64)[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    if is_splitk:
        gl.store(
            partial_ptr + pid_k.to(gl.int64) * split_stride + out_off,
            acc,
            mask=out_mask,
            cache_modifier=".cg",
        )
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "cuda", reset_on_last=True):
            # Reduce and finalize in a row-coalesced layout (32-lane contiguous N reads)
            # rather than strided mma_layout now that acc is dead. Chunk tall tiles
            # (block_m > 64) so live reduction state stays within maxnreg=128 with 0 spills.
            red_chunk_m: gl.constexpr = 64 if block_m > 64 else block_m
            red_threads_n: gl.constexpr = 32 if block_n >= 32 else block_n
            red_threads_m: gl.constexpr = 32 // red_threads_n
            red_warps_m: gl.constexpr = (
                num_warps_cfg
                if red_chunk_m >= num_warps_cfg * red_threads_m
                else (red_chunk_m // red_threads_m)
            )
            red_warps_n: gl.constexpr = num_warps_cfg // red_warps_m
            red_layout: gl.constexpr = gl.BlockedLayout(
                [1, 1],
                [red_threads_m, red_threads_n],
                [red_warps_m, red_warps_n],
                [1, 0],
            )
            rn_red = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, red_layout))
            n_mask_red = rn_red < n
            offs_m_chunk = gl.arange(0, red_chunk_m, layout=gl.SliceLayout(1, red_layout))
            for m_sub in gl.static_range(0, block_m, red_chunk_m):
                offs_m_red = m_sub + offs_m_chunk
                m_mask_red = offs_m_red < tile_len
                rm_red = m_start + offs_m_red
                red_off = (
                    rm_red.to(gl.int64)[:, None] * n.to(gl.int64) + rn_red.to(gl.int64)[None, :]
                )
                red_mask = m_mask_red[:, None] & n_mask_red[None, :]
                total = gl.zeros([red_chunk_m, block_n], gl.int32, layout=red_layout)
                p_base = partial_ptr
                for _ in range(split_k):
                    total += gl.load(p_base + red_off, mask=red_mask, other=0, cache_modifier=".cg")
                    p_base += split_stride
                _finalize_and_store(
                    total,
                    a_scale_ptr,
                    r_scale_ptr,
                    bias_ptr,
                    out_ptr,
                    compact_to_pair_ptr,
                    rm_red,
                    rn_red,
                    red_off,
                    m_mask_red,
                    n_mask_red,
                    red_mask,
                    top_k,
                    has_bias=has_bias,
                    gather_free=gather_free,
                    has_bias_active=has_bias_active,
                )
    else:
        _finalize_and_store(
            acc,
            a_scale_ptr,
            r_scale_ptr,
            bias_ptr,
            out_ptr,
            compact_to_pair_ptr,
            rm_out,
            rn_out,
            out_off,
            m_mask,
            n_mask,
            out_mask,
            top_k,
            has_bias=has_bias,
            gather_free=gather_free,
            has_bias_active=has_bias_active,
        )


@gluon.jit
def gemm_w8a8_tile_matmul(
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
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr = False,
    gather_free: gl.constexpr = False,
    partial_ptr=None,
    done_cnt_ptr=None,
    pid_k=0,
    split_k=1,
    tile_id=0,
    split_stride=0,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis v4 blocks into SMEM and run SM80+ ``mma_v2``."""
    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_u32_ptr,
        b_scale_ptr,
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
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        gather_free=gather_free,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    gemm_w8a8_tile_epilogue(
        acc,
        a_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        compact_to_pair_ptr,
        pid_n,
        m_start,
        tile_len,
        n,
        top_k,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        warps_n=warps_n,
        has_bias=has_bias,
        is_splitk=is_splitk,
        gather_free=gather_free,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=tile_id,
        split_stride=split_stride,
    )


__all__ = [
    "gemm_w8a8_tile_accumulate",
    "gemm_w8a8_tile_epilogue",
    "gemm_w8a8_tile_matmul",
]
