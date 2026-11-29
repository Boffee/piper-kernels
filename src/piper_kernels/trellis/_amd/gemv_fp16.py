"""Shared RDNA4 FP16x2 continuous A16 GEMV decode and accumulation loop."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import splitk_tile_bounds

from ..triton import _decode_words_4, decode_ue4m4
from .isa import (
    decode_fp16x2_pairs_from_3words,
    decode_fp16x2_pairs_packed32,
    dot2_f32_f16,
    dot2_f32_f16_zero,
)


@triton.jit
def _prepare_fp16_row_state(
    row_base_bytes,
    width64,
    sb0,
    sb1,
    sb2,
    sb3,
    word_aligned_rows: tl.constexpr,
    needs_w2: tl.constexpr,
):
    """Precompute loop-invariant word offsets and relative bit shifts for one output row."""
    first_byte = sb0 >> 3
    if word_aligned_rows:
        fw = sb0 >> 5
        bit_bias = -(fw << 5)
        rel0 = (sb0 + bit_bias).to(tl.uint32)
        if not needs_w2:
            d1 = (sb1 - sb0).to(tl.uint32)
            d2 = (sb2 - sb0).to(tl.uint32)
            d3 = (sb3 - sb0).to(tl.uint32)
            rel1 = rel0
            rel2 = rel0
            rel3 = rel0
        else:
            d1 = rel0
            d2 = rel0
            d3 = rel0
            rel1 = (sb1 + bit_bias).to(tl.uint32)
            rel2 = (sb2 + bit_bias).to(tl.uint32)
            rel3 = (sb3 + bit_bias).to(tl.uint32)
        row_w = (row_base_bytes >> 2) + fw.to(tl.int64)
        words_per_block = (width64 >> 2).to(tl.int32)
    else:
        zero_u = tl.zeros_like(sb0).to(tl.uint32)
        rel0 = zero_u
        d1 = zero_u
        d2 = zero_u
        d3 = zero_u
        rel1 = zero_u
        rel2 = zero_u
        rel3 = zero_u
        row_w = row_base_bytes
        words_per_block = tl.full((), 0, tl.int32)
    return row_w, words_per_block, first_byte, rel0, d1, d2, d3, rel1, rel2, rel3


@triton.jit
def _decode_fp16_row_block(
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk,
    row_w,
    row_base_bytes,
    b,
    b64,
    words_per_block,
    width64,
    bitstreams_words,
    limit_bytes,
    first_byte,
    rel0,
    d1,
    d2,
    d3,
    rel1,
    rel2,
    rel3,
    sb0,
    sb1,
    sb2,
    sb3,
    g_valid,
    non_empty,
    exact_pow2: tl.constexpr,
    variable_rows: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    needs_w2: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Decode one Trellis block into packed ``fp16x2`` pairs and UE4M4 multiplier."""
    if word_aligned_rows:
        idx = row_w + b64 * words_per_block
        if exact_pow2 and not variable_rows:
            w0 = tl.load(bs_u32_ptr + idx, eviction_policy="evict_first")
            w1 = tl.load(bs_u32_ptr + idx + 1, eviction_policy="evict_first")
        elif not variable_rows:
            w0 = tl.load(bs_u32_ptr + idx, mask=g_valid, other=0, eviction_policy="evict_first")
            w1 = tl.load(bs_u32_ptr + idx + 1, mask=g_valid, other=0, eviction_policy="evict_first")
        else:
            valid_base = non_empty if exact_pow2 else (g_valid & non_empty)
            w0 = tl.load(
                bs_u32_ptr + idx,
                mask=valid_base & (idx < bitstreams_words),
                other=0,
                eviction_policy="evict_first",
            )
            w1 = tl.load(
                bs_u32_ptr + idx + 1,
                mask=valid_base & ((idx + 1) < bitstreams_words),
                other=0,
                eviction_policy="evict_first",
            )
        sc_u8 = tl.load(
            bscale_u8_ptr + row_blk + b,
            mask=non_empty if variable_rows else True,
            other=0,
            eviction_policy="evict_first",
        )
        sc = decode_ue4m4(sc_u8)
        if variable_rows:
            sc = tl.where(non_empty, sc, 0.0)
        if not needs_w2:
            p01, p23 = decode_fp16x2_pairs_packed32(w0, w1, rel0, d1, d2, d3)
            return p01, p23, sc
        m_w2 = (idx + 2) < bitstreams_words
        if not exact_pow2:
            m_w2 = m_w2 & g_valid
        if variable_rows:
            m_w2 = m_w2 & non_empty
        w2 = tl.load(bs_u32_ptr + idx + 2, mask=m_w2, other=0, eviction_policy="evict_first")
        p01, p23 = decode_fp16x2_pairs_from_3words(w0, w1, w2, rel0, rel1, rel2, rel3)
        return p01, p23, sc

    base_byte = row_base_bytes + b64 * width64
    decode_valid = non_empty if exact_pow2 else (non_empty & g_valid)
    w0, w1, w2, bit_bias = _decode_words_4(
        bs_u32_ptr,
        bs_u8_ptr,
        base_byte,
        first_byte,
        bitstreams_words,
        limit_bytes,
        decode_valid,
        needs_w2=True,
        has_tail_bytes=has_tail_bytes,
        ptr_aligned=True,
        evict_first=True,
        uniform_aligned=False,
    )
    sc_u8 = tl.load(
        bscale_u8_ptr + row_blk + b,
        mask=non_empty,
        other=0,
        eviction_policy="evict_first",
    )
    sc = tl.where(non_empty, decode_ue4m4(sc_u8), 0.0)
    r0 = (sb0 + bit_bias).to(tl.uint32)
    r1 = (sb1 + bit_bias).to(tl.uint32)
    r2 = (sb2 + bit_bias).to(tl.uint32)
    r3 = (sb3 + bit_bias).to(tl.uint32)
    p01, p23 = decode_fp16x2_pairs_from_3words(w0, w1, w2, r0, r1, r2, r3)
    return p01, p23, sc


@triton.jit
def _load_fp16_x_row_block(
    x_u32_ptr,
    x_scale_ptr,
    row_idx,
    b,
    blocks_per_row,
    stride_xm,
    xb_base,
    g_valid,
    exact_pow2: tl.constexpr,
):
    """Load packed ``fp16x2`` activation words and per-block exponent scale."""
    row64 = row_idx.to(tl.int64)
    offs_x = row64 * stride_xm + xb_base
    if exact_pow2:
        x01 = tl.load(x_u32_ptr + offs_x)
        x23 = tl.load(x_u32_ptr + offs_x + 1)
    else:
        x01 = tl.load(x_u32_ptr + offs_x, mask=g_valid, other=0)
        x23 = tl.load(x_u32_ptr + offs_x + 1, mask=g_valid, other=0)
    xsc = tl.load(x_scale_ptr + row64 * blocks_per_row + b)
    return x01, x23, xsc


@triton.jit
def fp16x2_gemv_accumulate_k_blocks(
    x_u32_ptr,
    x_scale_ptr,
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row_base0,
    width64_0,
    sb0_0,
    sb0_1,
    sb0_2,
    sb0_3,
    non_empty0,
    m0,
    m1,
    m2,
    m3,
    pid_k,
    blocks_per_row,
    limit_bytes,
    block_size,
    split_k,
    row_blk1=None,
    row_base1=None,
    width64_1=None,
    sb1_0=None,
    sb1_1=None,
    sb1_2=None,
    sb1_3=None,
    non_empty1=None,
    tile_steps: tl.constexpr = 256,
    exact_pow2: tl.constexpr = True,
    block_m: tl.constexpr = 1,
    block_n: tl.constexpr = 1,
    variable_rows: tl.constexpr = False,
    word_aligned_rows: tl.constexpr = True,
    needs_w2: tl.constexpr = False,
    has_tail_bytes: tl.constexpr = False,
):
    """Run the unified single- or paired-row RDNA4 ``fp16x2`` ``dot2`` K-block loop."""
    tl.static_assert((block_m >= 1) & (block_m <= 4))
    tl.static_assert((block_n == 1) | (block_n == 2))
    tl.static_assert((not variable_rows) | (block_n == 1))

    num_groups: tl.constexpr = tile_steps // 4
    g = tl.arange(0, num_groups)
    g_valid = (g * 4) < block_size
    b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    half_bs = block_size >> 1
    stride_xm = blocks_per_row.to(tl.int64) * half_bs
    bitstreams_words = limit_bytes >> 2

    row0_w, wpb0, fb0, r0_0, d0_1, d0_2, d0_3, r0_1, r0_2, r0_3 = _prepare_fp16_row_state(
        row_base0,
        width64_0,
        sb0_0,
        sb0_1,
        sb0_2,
        sb0_3,
        word_aligned_rows=word_aligned_rows,
        needs_w2=needs_w2,
    )
    if block_n == 2:
        row1_w, wpb1, fb1, r1_0, d1_1, d1_2, d1_3, r1_1, r1_2, r1_3 = _prepare_fp16_row_state(
            row_base1,
            width64_1,
            sb1_0,
            sb1_1,
            sb1_2,
            sb1_3,
            word_aligned_rows=word_aligned_rows,
            needs_w2=needs_w2,
        )
    else:
        row1_w, wpb1, fb1 = row0_w, wpb0, fb0
        r1_0, d1_1, d1_2, d1_3, r1_1, r1_2, r1_3 = r0_0, d0_1, d0_2, d0_3, r0_1, r0_2, r0_3

    a0_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_3 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_3 = tl.zeros((num_groups,), dtype=tl.float32)
    zero_x = tl.zeros((num_groups,), dtype=tl.uint32)
    x01_1 = zero_x
    x23_1 = zero_x
    xsc_1 = 0.0
    x01_2 = zero_x
    x23_2 = zero_x
    xsc_2 = 0.0
    x01_3 = zero_x
    x23_3 = zero_x
    xsc_3 = 0.0

    for b in range(b_start, b_end):
        b64 = tl.full((), b, tl.int64)
        p01_a, p23_a, sc0 = _decode_fp16_row_block(
            bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w, row_base0, b, b64, wpb0,
            width64_0, bitstreams_words, limit_bytes, fb0, r0_0, d0_1, d0_2, d0_3, r0_1, r0_2,
            r0_3, sb0_0, sb0_1, sb0_2, sb0_3, g_valid, non_empty0, exact_pow2=exact_pow2,
            variable_rows=variable_rows, word_aligned_rows=word_aligned_rows, needs_w2=needs_w2,
            has_tail_bytes=has_tail_bytes,
        )  # fmt: skip
        xb_base = b64 * half_bs + g * 2
        x01_0, x23_0, xsc_0 = _load_fp16_x_row_block(
            x_u32_ptr, x_scale_ptr, m0, b, blocks_per_row, stride_xm, xb_base, g_valid, exact_pow2
        )
        a0_0 += dot2_f32_f16(p23_a, x23_0, dot2_f32_f16_zero(p01_a, x01_0)) * (sc0 * xsc_0)

        if block_m >= 2:
            x01_1, x23_1, xsc_1 = _load_fp16_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m1,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_1 += dot2_f32_f16(p23_a, x23_1, dot2_f32_f16_zero(p01_a, x01_1)) * (sc0 * xsc_1)
        if block_m >= 3:
            x01_2, x23_2, xsc_2 = _load_fp16_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m2,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_2 += dot2_f32_f16(p23_a, x23_2, dot2_f32_f16_zero(p01_a, x01_2)) * (sc0 * xsc_2)
        if block_m >= 4:
            x01_3, x23_3, xsc_3 = _load_fp16_x_row_block(
                x_u32_ptr,
                x_scale_ptr,
                m3,
                b,
                blocks_per_row,
                stride_xm,
                xb_base,
                g_valid,
                exact_pow2,
            )
            a0_3 += dot2_f32_f16(p23_a, x23_3, dot2_f32_f16_zero(p01_a, x01_3)) * (sc0 * xsc_3)

        if block_n == 2:
            p01_b, p23_b, sc1 = _decode_fp16_row_block(
                bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk1, row1_w, row_base1, b, b64, wpb1,
                width64_1, bitstreams_words, limit_bytes, fb1, r1_0, d1_1, d1_2, d1_3, r1_1, r1_2,
                r1_3, sb1_0, sb1_1, sb1_2, sb1_3, g_valid, non_empty1, exact_pow2=exact_pow2,
                variable_rows=False, word_aligned_rows=word_aligned_rows, needs_w2=needs_w2,
                has_tail_bytes=has_tail_bytes,
            )  # fmt: skip
            a1_0 += dot2_f32_f16(p23_b, x23_0, dot2_f32_f16_zero(p01_b, x01_0)) * (sc1 * xsc_0)
            if block_m >= 2:
                a1_1 += dot2_f32_f16(p23_b, x23_1, dot2_f32_f16_zero(p01_b, x01_1)) * (sc1 * xsc_1)
            if block_m >= 3:
                a1_2 += dot2_f32_f16(p23_b, x23_2, dot2_f32_f16_zero(p01_b, x01_2)) * (sc1 * xsc_2)
            if block_m >= 4:
                a1_3 += dot2_f32_f16(p23_b, x23_3, dot2_f32_f16_zero(p01_b, x01_3)) * (sc1 * xsc_3)

    return a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3


__all__ = ["fp16x2_gemv_accumulate_k_blocks"]
