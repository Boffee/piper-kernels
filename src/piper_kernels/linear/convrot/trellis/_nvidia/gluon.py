"""NVIDIA SM12x Gluon SMEM W8A8 ``mma_v2`` kernel and compiler for ConvRot Trellis linear."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import device_sm_count
from piper_kernels.trellis._layout import TrellisLayout
from piper_kernels.trellis._nvidia.isa import (
    gluon_decode_ue4m4,
    ptx_shfl_decode_4_and_pack_u32_fast,
    ptx_shfl_decode_4_and_pack_u32_wide,
)

from .policy import NvidiaGluonW8A8Schedule, select_gluon_w8a8_schedule

REDUCE_BLOCK_N = 128
_MMA_K = 32
_MMA_K_128 = 64


def _mma_k_for_schedule(schedule: NvidiaGluonW8A8Schedule) -> int:
    return _MMA_K_128 if schedule.block_m == 128 and schedule.block_k == 128 else _MMA_K


@gluon.jit
def _subtile_meta_shfl(
    sub,
    g_u32,
    step_bits,
    num_wide_steps,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    needs_w2: gl.constexpr,
):
    s0 = (sub * block_k) + g_u32 * 4
    sbit0 = step_bits * s0 + ((s0 + 1) * num_wide_steps) // block_size
    sbit1 = step_bits * (s0 + 1) + ((s0 + 2) * num_wide_steps) // block_size
    sbit2 = step_bits * (s0 + 2) + ((s0 + 3) * num_wide_steps) // block_size
    sbit3 = step_bits * (s0 + 3) + ((s0 + 4) * num_wide_steps) // block_size
    fw = sbit0 >> 5
    w_min = (
        step_bits * (sub * block_k) + ((sub * block_k + 1) * num_wide_steps) // block_size
    ) >> 5
    last_s = sub * block_k + block_k - 1
    w_max = ((step_bits * last_s + ((last_s + 1) * num_wide_steps) // block_size) + 15) >> 5
    word_off = gl.minimum(w_min + g_u32, w_max)
    bit_bias = -(fw << 5)
    fw_rel = (fw - w_min).to(gl.uint32)
    rel0 = (sbit0 + bit_bias).to(gl.uint32)
    if not needs_w2:
        a1 = (sbit1 - sbit0).to(gl.uint32)
        a2 = (sbit2 - sbit0).to(gl.uint32)
        a3 = (sbit3 - sbit0).to(gl.uint32)
    else:
        a1 = (sbit1 + bit_bias).to(gl.uint32)
        a2 = (sbit2 + bit_bias).to(gl.uint32)
        a3 = (sbit3 + bit_bias).to(gl.uint32)
    return word_off, fw_rel, rel0, a1, a2, a3


@gluon.jit
def _decode_shfl(
    w_lane,
    fw_rel,
    r0,
    a1,
    a2,
    a3,
    zero_b,
    b_sc,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    if not needs_w2:
        return ptx_shfl_decode_4_and_pack_u32_fast(
            w_lane,
            fw_rel[None, :] + zero_b,
            r0[None, :] + zero_b,
            a1[None, :] + zero_b,
            a2[None, :] + zero_b,
            a3[None, :] + zero_b,
            b_sc,
            shfl_c,
        )
    return ptx_shfl_decode_4_and_pack_u32_wide(
        w_lane,
        fw_rel[None, :] + zero_b,
        r0[None, :] + zero_b,
        a1[None, :] + zero_b,
        a2[None, :] + zero_b,
        a3[None, :] + zero_b,
        b_sc,
        shfl_c,
    )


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
    fw_rel,
    r0,
    a1,
    a2,
    a3,
    zero_b,
    b_sc,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    # Issue STSM before MMA so decoded weight registers retire without bloating live range.
    packed = _decode_shfl(w_lane, fw_rel, r0, a1, a2, a3, zero_b, b_sc, shfl_c, needs_w2)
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
    zero_bs_col,
    bs_u32_ptr,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = _subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    off1, fw1, r0_1, a1_1, a2_1, a3_1 = _subtile_meta_shfl(
        1,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    blk_idx = (row_bscale_base + b_start)[:, None]
    blk_wb = blk_idx * words_per_block
    b_sc_u8 = gl.load(b_scale_ptr + blk_idx + zero_bs_col)
    w_cur = gl.load(bs_u32_ptr + blk_wb + off0[None, :], eviction_policy="evict_first")
    w_nxt = gl.load(bs_u32_ptr + blk_wb + off1[None, :], eviction_policy="evict_first")
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    b_sc = gluon_decode_ue4m4(b_sc_u8)
    packed = _decode_shfl(w_cur, fw0, r0_0, a1_0, a2_0, a3_0, zero_b, b_sc, shfl_c, needs_w2)
    smem_b_u32.index(0).store(packed)
    async_copy.wait_group(0)
    gl.barrier()

    for blk in range(b_start, b_end - 1):
        blk_idx = (row_bscale_base + (blk + 1))[:, None]
        blk_wb = blk_idx * words_per_block
        async_copy.async_load(
            smem_a.index(1), a_ptr + a_row_base + (blk * block_size + block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        w_cur = gl.load(bs_u32_ptr + blk_wb + off0[None, :], eviction_policy="evict_first")
        b_sc_nxt_u8 = gl.load(b_scale_ptr + blk_idx + zero_bs_col)
        acc = _decode_store_mma(
            smem_a.index(0),
            smem_b.index(0),
            smem_b_u32.index(1),
            acc,
            w_nxt,
            fw1,
            r0_1,
            a1_1,
            a2_1,
            a3_1,
            zero_b,
            b_sc,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )

        async_copy.async_load(
            smem_a.index(0), a_ptr + a_row_base + (blk + 1) * block_size, mask=a_m_mask
        )
        async_copy.commit_group()
        w_nxt = gl.load(bs_u32_ptr + blk_wb + off1[None, :], eviction_policy="evict_first")
        b_sc = gluon_decode_ue4m4(b_sc_nxt_u8)
        acc = _decode_store_mma(
            smem_a.index(1),
            smem_b.index(1),
            smem_b_u32.index(0),
            acc,
            w_cur,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            b_sc,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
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
        fw1,
        r0_1,
        a1_1,
        a2_1,
        a3_1,
        zero_b,
        b_sc,
        a_dot_layout,
        b_dot_layout,
        block_k,
        mma_k,
        shfl_c,
        needs_w2,
    )
    return _mma_2d(
        smem_a.index(1), smem_b.index(1), acc, a_dot_layout, b_dot_layout, block_k, mma_k
    )


@gluon.jit
def _loop_block_pairs(
    smem_a,
    smem_b,
    smem_b_u32,
    acc,
    a_ptr,
    a_row_base,
    a_m_mask,
    b_scale_ptr,
    row_bscale_base,
    zero_bs_col,
    bs_u32_ptr,
    words_per_block,
    blocks_per_row,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = _subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    blk_idx0 = (row_bscale_base + b_start)[:, None]
    b_sc0_u8 = gl.load(b_scale_ptr + blk_idx0 + zero_bs_col)
    w0 = gl.load(
        bs_u32_ptr + blk_idx0 * words_per_block + off0[None, :], eviction_policy="evict_first"
    )
    has1 = b_start + 1 < b_end
    blk_idx1 = (row_bscale_base + gl.minimum(b_start + 1, blocks_per_row - 1))[:, None]
    b_sc1_u8 = gl.load(b_scale_ptr + blk_idx1 + zero_bs_col, mask=has1, other=0)
    w1 = gl.load(
        bs_u32_ptr + blk_idx1 * words_per_block + off0[None, :],
        mask=has1,
        other=0,
        eviction_policy="evict_first",
    )
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    p0 = _decode_shfl(
        w0, fw0, r0_0, a1_0, a2_0, a3_0, zero_b, gluon_decode_ue4m4(b_sc0_u8), shfl_c, needs_w2
    )
    smem_b_u32.index(0).store(p0)
    async_copy.wait_group(0)
    gl.barrier()

    n_blks = b_end - b_start
    n_pairs = (n_blks - 1) // 2
    for p_idx in range(n_pairs):
        blk = b_start + p_idx * 2
        nxt2 = blk + 2
        idx2 = (row_bscale_base + nxt2)[:, None]
        async_copy.async_load(
            smem_a.index(1), a_ptr + a_row_base + (blk + 1) * block_size, mask=a_m_mask
        )
        async_copy.commit_group()
        w0 = gl.load(
            bs_u32_ptr + idx2 * words_per_block + off0[None, :], eviction_policy="evict_first"
        )
        b_sc0_u8 = gl.load(b_scale_ptr + idx2 + zero_bs_col)
        acc = _decode_store_mma(
            smem_a.index(0),
            smem_b.index(0),
            smem_b_u32.index(1),
            acc,
            w1,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            gluon_decode_ue4m4(b_sc1_u8),
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )

        has3 = blk + 3 < b_end
        idx3 = (row_bscale_base + gl.minimum(blk + 3, blocks_per_row - 1))[:, None]
        async_copy.async_load(
            smem_a.index(0), a_ptr + a_row_base + nxt2 * block_size, mask=a_m_mask
        )
        async_copy.commit_group()
        w1 = gl.load(
            bs_u32_ptr + idx3 * words_per_block + off0[None, :],
            mask=has3,
            other=0,
            eviction_policy="evict_first",
        )
        b_sc1_u8 = gl.load(b_scale_ptr + idx3 + zero_bs_col, mask=has3, other=0)
        acc = _decode_store_mma(
            smem_a.index(1),
            smem_b.index(1),
            smem_b_u32.index(0),
            acc,
            w0,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            gluon_decode_ue4m4(b_sc0_u8),
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )

    if (n_blks & 1) == 0:
        async_copy.async_load(
            smem_a.index(1), a_ptr + a_row_base + (b_end - 1) * block_size, mask=a_m_mask
        )
        async_copy.commit_group()
        acc = _decode_store_mma(
            smem_a.index(0),
            smem_b.index(0),
            smem_b_u32.index(1),
            acc,
            w1,
            fw0,
            r0_0,
            a1_0,
            a2_0,
            a3_0,
            zero_b,
            gluon_decode_ue4m4(b_sc1_u8),
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )
        return _mma_2d(
            smem_a.index(1), smem_b.index(1), acc, a_dot_layout, b_dot_layout, block_k, mma_k
        )
    return _mma_2d(
        smem_a.index(0), smem_b.index(0), acc, a_dot_layout, b_dot_layout, block_k, mma_k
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
    zero_bs_col,
    bs_u32_ptr,
    words_per_block,
    g_u32,
    step_bits,
    num_wide_steps,
    zero_b,
    b_start,
    b_end,
    a_dot_layout: gl.constexpr,
    b_dot_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    shfl_c: gl.constexpr,
    needs_w2: gl.constexpr,
):
    off0, fw0, r0_0, a1_0, a2_0, a3_0 = _subtile_meta_shfl(
        0,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    off1, fw1, r0_1, a1_1, a2_1, a3_1 = _subtile_meta_shfl(
        1,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    off2, fw2, r0_2, a1_2, a2_2, a3_2 = _subtile_meta_shfl(
        2,
        g_u32,
        step_bits,
        num_wide_steps,
        block_k=block_k,
        block_size=block_size,
        needs_w2=needs_w2,
    )
    blk_idx = (row_bscale_base + b_start)[:, None]
    blk_wb = blk_idx * words_per_block
    b_sc = gluon_decode_ue4m4(gl.load(b_scale_ptr + blk_idx + zero_bs_col))
    w_cur = gl.load(bs_u32_ptr + blk_wb + off0[None, :], eviction_policy="evict_first")
    w_nxt = gl.load(bs_u32_ptr + blk_wb + off1[None, :], eviction_policy="evict_first")
    async_copy.async_load(smem_a.index(0), a_ptr + a_row_base + b_start * block_size, mask=a_m_mask)
    async_copy.commit_group()
    packed = _decode_shfl(w_cur, fw0, r0_0, a1_0, a2_0, a3_0, zero_b, b_sc, shfl_c, needs_w2)
    smem_b_u32.index(0).store(packed)
    async_copy.wait_group(0)
    gl.barrier()

    stage = 0
    for blk in range(b_start, b_end):
        blk_idx = (row_bscale_base + blk)[:, None]
        blk_wb = blk_idx * words_per_block
        k_blk = blk * block_size
        nxt_stage = stage ^ 1
        async_copy.async_load(
            smem_a.index(nxt_stage), a_ptr + a_row_base + (k_blk + block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        w_cur = gl.load(bs_u32_ptr + blk_wb + off2[None, :], eviction_policy="evict_first")
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_nxt,
            fw1,
            r0_1,
            a1_1,
            a2_1,
            a3_1,
            zero_b,
            b_sc,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )
        stage = nxt_stage

        nxt_stage = stage ^ 1
        async_copy.async_load(
            smem_a.index(nxt_stage), a_ptr + a_row_base + (k_blk + 2 * block_k), mask=a_m_mask
        )
        async_copy.commit_group()
        has_nxt = blk + 1 < b_end
        nxt_blk_idx = (row_bscale_base + gl.minimum(blk + 1, b_end - 1))[:, None]
        nxt_blk_wb = nxt_blk_idx * words_per_block
        w_nxt = gl.load(
            bs_u32_ptr + nxt_blk_wb + off0[None, :],
            mask=has_nxt,
            other=0,
            eviction_policy="evict_first",
        )
        b_sc_nxt_u8 = gl.load(b_scale_ptr + nxt_blk_idx + zero_bs_col, mask=has_nxt, other=0)
        acc = _decode_store_mma(
            smem_a.index(stage),
            smem_b.index(stage),
            smem_b_u32.index(nxt_stage),
            acc,
            w_cur,
            fw2,
            r0_2,
            a1_2,
            a2_2,
            a3_2,
            zero_b,
            b_sc,
            a_dot_layout,
            b_dot_layout,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )
        stage = nxt_stage

        if has_nxt:
            nxt_stage = stage ^ 1
            async_copy.async_load(
                smem_a.index(nxt_stage), a_ptr + a_row_base + (blk + 1) * block_size, mask=a_m_mask
            )
            async_copy.commit_group()
            w_cur = w_nxt
            w_nxt = gl.load(bs_u32_ptr + nxt_blk_wb + off1[None, :], eviction_policy="evict_first")
            b_sc = gluon_decode_ue4m4(b_sc_nxt_u8)
            acc = _decode_store_mma(
                smem_a.index(stage),
                smem_b.index(stage),
                smem_b_u32.index(nxt_stage),
                acc,
                w_cur,
                fw0,
                r0_0,
                a1_0,
                a2_0,
                a3_0,
                zero_b,
                b_sc,
                a_dot_layout,
                b_dot_layout,
                block_k,
                mma_k,
                shfl_c,
                needs_w2,
            )
            stage = nxt_stage

    return _mma_2d(
        smem_a.index(stage), smem_b.index(stage), acc, a_dot_layout, b_dot_layout, block_k, mma_k
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bytes_per_block",
        "step_bits",
        "num_wide_steps",
        "split_k",
    ]
)
def trellis_gluon_w8a8_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    blocks_per_row,
    bytes_per_block,
    step_bits,
    num_wide_steps,
    split_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    mma_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    needs_w2: gl.constexpr,
    is_splitk: gl.constexpr,
):
    """Decode Trellis blocks via warp-cooperative ``shfl.sync`` and run SM12x ``mma_v2``."""
    num_warps_cfg: gl.constexpr = warps_m * warps_n
    sub_tiles: gl.constexpr = block_size // block_k
    gl.static_assert((sub_tiles == 1) | (sub_tiles == 2) | (sub_tiles == 3))
    k_u32: gl.constexpr = block_k // 4
    # shfl.sync.idx.b32 segment mask: 32 lanes (31) for block_k=128, 16 lanes (0x101F) for 64.
    shfl_c: gl.constexpr = 31 if k_u32 == 32 else 0x101F

    if is_splitk:
        pid_k = gl.program_id(0)
        pid_n = gl.program_id(1)
        pid_m = gl.program_id(2)
    else:
        pid_k = 0
        pid_n = gl.program_id(0)
        pid_m = gl.program_id(1)

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[warps_m, warps_n],
        instr_shape=[16, 8],
    )
    a_dot_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    b_dot_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)

    acc = gl.zeros([block_m, block_n], gl.int32, layout=mma_layout)
    if is_splitk and b_start >= b_end:
        offs_m_z = gl.arange(0, block_m, layout=gl.SliceLayout(1, mma_layout))
        rn_z = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, mma_layout))
        gl.store(
            out_ptr + pid_k * (m * n) + (m_start + offs_m_z)[:, None] * n + rn_z[None, :],
            acc,
            mask=(offs_m_z < tile_len)[:, None] & (rn_z < n)[None, :],
        )
        return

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
    a_m_mask = (offs_m_a < tile_len)[:, None]
    a_row_base = (m_start + offs_m_a)[:, None] * k_stride + rk_a[None, :]

    rn_b = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(1, b_dec_layout))
    rn_b_safe = gl.minimum(rn_b, n - 1)
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_dec_layout))

    bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
    words_per_block = bytes_per_block >> 2
    row_bscale_base = rn_b_safe * blocks_per_row
    zero_b = gl.zeros([block_n, k_u32], gl.uint32, layout=b_dec_layout)
    zero_bs_col = gl.zeros([1, k_u32], gl.int32, layout=b_dec_layout)

    smem_a = gl.allocate_shared_memory(gl.int8, [2, block_m, block_k], smem_a_layout)
    smem_b = gl.allocate_shared_memory(gl.int8, [2, block_n, block_k], smem_b_i8_layout)
    smem_b_u32 = smem_b.reinterpret(gl.uint32, [2, block_n, k_u32], smem_b_u32_layout)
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
            zero_bs_col,
            bs_u32_ptr,
            words_per_block,
            g_u32,
            step_bits,
            num_wide_steps,
            zero_b,
            b_start,
            b_end,
            a_dot_layout,
            b_dot_layout,
            block_size,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )
    elif sub_tiles == 1:
        acc = _loop_block_pairs(
            smem_a,
            smem_b,
            smem_b_u32,
            acc,
            a_ptr,
            a_row_base,
            a_m_mask,
            b_scale_ptr,
            row_bscale_base,
            zero_bs_col,
            bs_u32_ptr,
            words_per_block,
            blocks_per_row,
            g_u32,
            step_bits,
            num_wide_steps,
            zero_b,
            b_start,
            b_end,
            a_dot_layout,
            b_dot_layout,
            block_size,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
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
            zero_bs_col,
            bs_u32_ptr,
            words_per_block,
            g_u32,
            step_bits,
            num_wide_steps,
            zero_b,
            b_start,
            b_end,
            a_dot_layout,
            b_dot_layout,
            block_size,
            block_k,
            mma_k,
            shfl_c,
            needs_w2,
        )

    offs_m_out = gl.arange(0, block_m, layout=gl.SliceLayout(1, mma_layout))
    rn_out = pid_n * block_n + gl.arange(0, block_n, layout=gl.SliceLayout(0, mma_layout))
    m_mask = offs_m_out < tile_len
    n_mask = rn_out < n
    rm_out = m_start + offs_m_out
    if is_splitk:
        gl.store(
            out_ptr + pid_k * (m * n) + rm_out[:, None] * n + rn_out[None, :],
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        return

    a_sc = gl.load(a_scale_ptr + rm_out, mask=m_mask, other=0.0)
    r_sc = gl.load(r_scale_ptr + rn_out, mask=n_mask, other=0.0)
    row_scaled = acc.to(gl.float32) * a_sc[:, None]
    if has_bias:
        bias = gl.load(bias_ptr + rn_out, mask=n_mask, other=0.0).to(gl.float32)
        out = gl.fma(row_scaled, r_sc[None, :], bias[None, :])
    else:
        out = row_scaled * r_sc[None, :]
    gl.store(
        out_ptr + rm_out[:, None] * n + rn_out[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def trellis_gluon_w8a8_reduce_kernel(
    partial_ptr,
    a_scale_ptr,
    r_scale_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    split_k,
    block_n: tl.constexpr,
    has_bias: tl.constexpr,
):
    """Reduce ``int32`` Split-K partials and apply ``row_scaled * r_scale + bias`` FMA."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n
    acc = tl.zeros([block_n], dtype=tl.int32)
    stride_sk = m * n
    row_base = pid_m * n + offs_n
    for sk in range(split_k):
        acc += tl.load(partial_ptr + sk * stride_sk + row_base, mask=n_mask, other=0)
    a_sc = tl.load(a_scale_ptr + pid_m)
    r_sc = tl.load(r_scale_ptr + offs_n, mask=n_mask, other=0.0)
    row_scaled = acc.to(tl.float32) * a_sc
    if has_bias:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        out = tl.fma(row_scaled, r_sc, bias)
    else:
        out = row_scaled * r_sc
    tl.store(out_ptr + row_base, out.to(out_ptr.dtype.element_ty), mask=n_mask)


def try_launch_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_widths: torch.Tensor | None,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Launch SM12x Gluon SMEM W8A8 ``mma_v2`` when eligible; return False to fall back."""
    if (
        row_widths is not None
        or bitstreams.ndim != 3
        or input_qdata.ndim != 2
        or output.ndim != 2
        or input_qdata.dtype != torch.int8
        or input_scale.dtype != torch.float32
        or bitstreams.dtype != torch.uint8
        or block_scales.dtype != torch.uint8
        or scale.dtype != torch.float32
        or not input_qdata.is_contiguous()
        or not input_scale.is_contiguous()
        or not bitstreams.is_contiguous()
        or not block_scales.is_contiguous()
        or not scale.is_contiguous()
        or not output.is_contiguous()
        or input_qdata.data_ptr() % 16 != 0
        or bitstreams.data_ptr() % 4 != 0
    ):
        return False

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    if (
        bitstreams.shape[:2] != (n, blocks_per_row)
        or output.shape != (m, n)
        or input_scale.numel() != m
        or scale.numel() != n
        or (bias is not None and (bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()))
    ):
        return False

    bytes_per_block = bitstreams.shape[2]
    num_sms = device_sm_count(input_qdata.device)
    schedule = select_gluon_w8a8_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        variable_rows=False,
    )
    if schedule is None:
        return False

    layout = TrellisLayout.from_storage(block_size, bytes_per_block)
    needs_w2 = layout.block_bits > 5 * layout.block_size
    m_tiles = triton.cdiv(m, schedule.block_m)
    n_tiles = triton.cdiv(n, schedule.block_n)
    is_splitk = schedule.split_k > 1
    bias_arg = bias if bias is not None else output
    mma_k = _mma_k_for_schedule(schedule)
    grid = (schedule.split_k, n_tiles, m_tiles) if is_splitk else (n_tiles, m_tiles)

    with device_context(input_qdata.device):
        partial = (
            torch.empty((schedule.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_gluon_w8a8_kernel[grid](
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            bias_arg,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            layout.bytes_per_block,
            layout.step_bits,
            layout.num_wide_steps,
            schedule.split_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            mma_k=mma_k,
            warps_m=schedule.warps_m,
            warps_n=schedule.warps_n,
            block_size=block_size,
            has_bias=False if is_splitk else (bias is not None),
            needs_w2=needs_w2,
            is_splitk=is_splitk,
            num_warps=schedule.num_warps,
        )
        if partial is not None:
            trellis_gluon_w8a8_reduce_kernel[(triton.cdiv(n, REDUCE_BLOCK_N), m)](
                partial,
                input_scale,
                scale,
                bias_arg,
                output,
                m,
                n,
                schedule.split_k,
                block_n=REDUCE_BLOCK_N,
                has_bias=bias is not None,
                num_warps=4,
            )
    return True


def compile_gluon_w8a8(
    target: GPUTarget,
    *,
    schedule: NvidiaGluonW8A8Schedule,
    block_size: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile the SM12x Gluon W8A8 kernel (and Split-K reducer if used) offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    needs_w2 = layout.block_bits > 5 * layout.block_size
    is_splitk = schedule.split_k > 1
    has_bias = bias_dtype is not None

    signature: dict[str, str] = {
        "a_ptr": "*i8",
        "a_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "out_ptr": "*i32" if is_splitk else out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bytes_per_block": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "block_k": schedule.block_k,
        "mma_k": _mma_k_for_schedule(schedule),
        "warps_m": schedule.warps_m,
        "warps_n": schedule.warps_n,
        "block_size": block_size,
        "has_bias": False if is_splitk else has_bias,
        "needs_w2": needs_w2,
        "is_splitk": is_splitk,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(7)}
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "gluon_w8a8": compile_fn(
            GluonASTSource(
                trellis_gluon_w8a8_kernel,
                signature,
                attrs=attrs,
                constexprs=constexprs,
            ),
            target,
            {"num_warps": schedule.num_warps},
        )
    }
    if is_splitk:
        reduce_signature: dict[str, str] = {
            "partial_ptr": "*i32",
            "a_scale_ptr": "*fp32",
            "r_scale_ptr": "*fp32",
            "bias_ptr": bias_ty,
            "out_ptr": out_ty,
            "m": "i32",
            "n": "i32",
            "split_k": "i32",
        }
        reduce_constexprs: dict[str, object] = {
            "block_n": REDUCE_BLOCK_N,
            "has_bias": has_bias,
        }
        compiled["gluon_w8a8_reduce"] = compile_fn(
            ASTSource(
                trellis_gluon_w8a8_reduce_kernel,
                reduce_signature,
                attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
                constexprs=reduce_constexprs,
            ),
            target,
            {"num_warps": 4},
        )
    return compiled


__all__ = [
    "REDUCE_BLOCK_N",
    "compile_gluon_w8a8",
    "trellis_gluon_w8a8_kernel",
    "trellis_gluon_w8a8_reduce_kernel",
    "try_launch_w8a8",
]
