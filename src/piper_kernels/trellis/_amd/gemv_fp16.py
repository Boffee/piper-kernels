"""Shared RDNA4 FP16x2 continuous A16 GEMV decode and accumulation loop."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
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
):
    """Precompute loop-invariant word offsets and relative bit shifts for one output row."""
    first_byte = sb0 >> 3
    d1 = (sb1 - sb0).to(tl.uint32)
    d2 = (sb2 - sb0).to(tl.uint32)
    d3 = (sb3 - sb0).to(tl.uint32)
    if word_aligned_rows:
        align_bits = ((row_base_bytes & 3) << 3).to(tl.int32)
        s0_aligned = sb0 + align_bits
        fw = (s0_aligned >> 5).to(tl.uint32)
        bit_bias = -(fw.to(tl.int32) << 5)
        rel0 = (s0_aligned + bit_bias).to(tl.uint32)
        rel3 = (sb3 + align_bits + bit_bias).to(tl.uint32)
        row_w = row_base_bytes >> 2
        words_per_block = (width64 >> 2).to(tl.int32)
    else:
        zero_u = tl.zeros_like(sb0).to(tl.uint32)
        fw = zero_u
        rel0 = zero_u
        rel3 = zero_u
        row_w = row_base_bytes
        words_per_block = tl.full((), 0, tl.int32)
    return row_w, words_per_block, first_byte, fw, rel0, d1, d2, d3, rel3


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
    last_word,
    limit_bytes,
    first_byte,
    fw,
    rel0,
    d1,
    d2,
    d3,
    rel3,
    sb0,
    sb3,
    g_valid,
    non_empty,
    needs_w2_row,
    exact_pow2: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    use_3word: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Decode one Trellis block into packed ``fp16x2`` pairs and UE4M4 multiplier."""
    if word_aligned_rows:
        blk_word = row_w + b64 * words_per_block
        blk_ptr = bs_u32_ptr + blk_word
        pair_ptr = (blk_ptr + fw).to(tl.pointer_type(tl.uint64))
        if exact_pow2:
            w01 = tl.load(pair_ptr, eviction_policy="evict_first")
        else:
            w01 = tl.load(pair_ptr, mask=g_valid, other=0, eviction_policy="evict_first")
        w0 = w01.to(tl.uint32)
        w1 = (w01 >> 32).to(tl.uint32)
        if not use_3word:
            p01, p23 = decode_fp16x2_pairs_packed32(w0, w1, rel0, d1, d2, d3)
        else:
            if needs_w2_row:
                idx = blk_word + fw.to(tl.int64)
                w2_idx = tl.where(rel3 > 48, tl.minimum(idx + 2, last_word), idx)
                if exact_pow2:
                    w2 = tl.load(bs_u32_ptr + w2_idx, eviction_policy="evict_first")
                else:
                    w2 = tl.load(
                        bs_u32_ptr + w2_idx, mask=g_valid, other=0, eviction_policy="evict_first"
                    )
            else:
                w2 = tl.zeros_like(w0)
            p01, p23 = decode_fp16x2_pairs_from_3words(w0, w1, w2, rel0, d1, d2, rel3)
        # Load block scale after issuing and decoding weights so it never stalls global_load_b64.
        sc_u8 = tl.load(bscale_u8_ptr + row_blk + b, eviction_policy="evict_first")
        sc = decode_ue4m4(sc_u8)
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
        sbit3=sb3,
    )
    sc_u8 = tl.load(
        bscale_u8_ptr + row_blk + b,
        mask=non_empty,
        other=0,
        eviction_policy="evict_first",
    )
    sc = tl.where(non_empty, decode_ue4m4(sc_u8), 0.0)
    r0 = (sb0 + bit_bias).to(tl.uint32)
    r3 = (sb3 + bit_bias).to(tl.uint32)
    p01, p23 = decode_fp16x2_pairs_from_3words(w0, w1, w2, r0, d1, d2, r3)
    return p01, p23, sc


@triton.jit
def _load_fp16_x_row_block(
    x_row_ptr,
    x_scale_row_ptr,
    b,
    x_blk_off,
    g2,
    g_valid,
    exact_pow2: tl.constexpr,
):
    """Load packed ``fp16x2`` activation pairs via a single 64-bit load and per-block scale."""
    pair_ptr = ((x_row_ptr + x_blk_off) + g2).to(tl.pointer_type(tl.uint64))
    x64 = tl.load(pair_ptr) if exact_pow2 else tl.load(pair_ptr, mask=g_valid, other=0)
    x01 = x64.to(tl.uint32)
    x23 = (x64 >> 32).to(tl.uint32)
    xsc = tl.load(x_scale_row_ptr + b)
    return x01, x23, xsc


@triton.jit
def _fp16x2_k_step(
    b,
    a0_0,
    a0_1,
    a0_2,
    a0_3,
    a1_0,
    a1_1,
    a1_2,
    a1_3,
    x_row0,
    x_row1,
    x_row2,
    x_row3,
    xs_row0,
    xs_row1,
    xs_row2,
    xs_row3,
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row0_w,
    row_base0,
    wpb0,
    width64_0,
    fb0,
    fw0,
    r0_0,
    d0_1,
    d0_2,
    d0_3,
    r0_3,
    sb0_0,
    sb0_3,
    non_empty0,
    row_blk1,
    row1_w,
    row_base1,
    wpb1,
    width64_1,
    fb1,
    fw1,
    r1_0,
    d1_1,
    d1_2,
    d1_3,
    r1_3,
    sb1_0,
    sb1_3,
    non_empty1,
    half_bs,
    bitstreams_words,
    last_word,
    limit_bytes,
    g2,
    g_valid,
    needs_w2_row,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    use_3word: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Execute one K-block decode and FP16x2 dot2 accumulation step."""
    b64 = tl.full((), b, tl.int64)
    p01_a, p23_a, sc0 = _decode_fp16_row_block(
        bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w, row_base0, b, b64, wpb0,
        width64_0, bitstreams_words, last_word, limit_bytes, fb0, fw0, r0_0, d0_1, d0_2, d0_3,
        r0_3, sb0_0, sb0_3, g_valid, non_empty0, needs_w2_row, exact_pow2=exact_pow2,
        word_aligned_rows=word_aligned_rows, use_3word=use_3word,
        has_tail_bytes=has_tail_bytes,
    )  # fmt: skip
    x_blk_off = b64 * half_bs
    x01_0, x23_0, xsc_0 = _load_fp16_x_row_block(
        x_row0, xs_row0, b, x_blk_off, g2, g_valid, exact_pow2
    )
    a0_0 += dot2_f32_f16(p23_a, x23_0, dot2_f32_f16_zero(p01_a, x01_0)) * (sc0 * xsc_0)

    x01_1 = x01_0
    x23_1 = x23_0
    xsc_1 = xsc_0
    x01_2 = x01_0
    x23_2 = x23_0
    xsc_2 = xsc_0
    x01_3 = x01_0
    x23_3 = x23_0
    xsc_3 = xsc_0
    if block_m >= 2:
        x01_1, x23_1, xsc_1 = _load_fp16_x_row_block(
            x_row1, xs_row1, b, x_blk_off, g2, g_valid, exact_pow2
        )
        a0_1 += dot2_f32_f16(p23_a, x23_1, dot2_f32_f16_zero(p01_a, x01_1)) * (sc0 * xsc_1)
    if block_m >= 3:
        x01_2, x23_2, xsc_2 = _load_fp16_x_row_block(
            x_row2, xs_row2, b, x_blk_off, g2, g_valid, exact_pow2
        )
        a0_2 += dot2_f32_f16(p23_a, x23_2, dot2_f32_f16_zero(p01_a, x01_2)) * (sc0 * xsc_2)
    if block_m >= 4:
        x01_3, x23_3, xsc_3 = _load_fp16_x_row_block(
            x_row3, xs_row3, b, x_blk_off, g2, g_valid, exact_pow2
        )
        a0_3 += dot2_f32_f16(p23_a, x23_3, dot2_f32_f16_zero(p01_a, x01_3)) * (sc0 * xsc_3)

    if block_n == 2:
        p01_b, p23_b, sc1 = _decode_fp16_row_block(
            bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk1, row1_w, row_base1, b, b64, wpb1,
            width64_1, bitstreams_words, last_word, limit_bytes, fb1, fw1, r1_0, d1_1, d1_2,
            d1_3, r1_3, sb1_0, sb1_3, g_valid, non_empty1, needs_w2_row, exact_pow2=exact_pow2,
            word_aligned_rows=word_aligned_rows, use_3word=use_3word,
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


@triton.jit
def _fp16x2_k_loop(
    x_u32_ptr,
    x_scale_ptr,
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row0_w,
    row_base0,
    wpb0,
    width64_0,
    fb0,
    fw0,
    r0_0,
    d0_1,
    d0_2,
    d0_3,
    r0_3,
    sb0_0,
    sb0_3,
    non_empty0,
    row_blk1,
    row1_w,
    row_base1,
    wpb1,
    width64_1,
    fb1,
    fw1,
    r1_0,
    d1_1,
    d1_2,
    d1_3,
    r1_3,
    sb1_0,
    sb1_3,
    non_empty1,
    m0,
    m1,
    m2,
    m3,
    b_start,
    b_end,
    blocks_per_row,
    half_bs,
    stride_xm,
    bitstreams_words,
    last_word,
    limit_bytes,
    g,
    g_valid,
    needs_w2_row,
    num_groups: tl.constexpr,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    use_3word: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Accumulate ``b_start..b_end`` K-blocks for a compile-time decode tier."""
    a0_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a0_3 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_0 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_1 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_2 = tl.zeros((num_groups,), dtype=tl.float32)
    a1_3 = tl.zeros((num_groups,), dtype=tl.float32)

    g2 = g * 2
    x_row0 = x_u32_ptr + m0.to(tl.int64) * stride_xm
    xs_row0 = x_scale_ptr + m0.to(tl.int64) * blocks_per_row
    x_row1 = x_u32_ptr + m1.to(tl.int64) * stride_xm if block_m >= 2 else x_row0
    xs_row1 = x_scale_ptr + m1.to(tl.int64) * blocks_per_row if block_m >= 2 else xs_row0
    x_row2 = x_u32_ptr + m2.to(tl.int64) * stride_xm if block_m >= 3 else x_row0
    xs_row2 = x_scale_ptr + m2.to(tl.int64) * blocks_per_row if block_m >= 3 else xs_row0
    x_row3 = x_u32_ptr + m3.to(tl.int64) * stride_xm if block_m >= 4 else x_row0
    xs_row3 = x_scale_ptr + m3.to(tl.int64) * blocks_per_row if block_m >= 4 else xs_row0

    if block_m >= 2 and block_n == 1 and word_aligned_rows and not use_3word:
        # LLVM stops auto-unrolling at block_m >= 2; explicit 2x unroll overlaps K-block loads.
        for b in tl.range(b_start, b_end, loop_unroll_factor=2):
            a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3 = _fp16x2_k_step(
                b, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3, x_row0, x_row1, x_row2, x_row3,
                xs_row0, xs_row1, xs_row2, xs_row3, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0,
                row0_w, row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0,
                sb0_3, non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0,
                d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, non_empty1, half_bs, bitstreams_words,
                last_word, limit_bytes, g2, g_valid, needs_w2_row, exact_pow2=exact_pow2,
                block_m=block_m, block_n=block_n, word_aligned_rows=word_aligned_rows,
                use_3word=use_3word, has_tail_bytes=has_tail_bytes,
            )  # fmt: skip
    else:
        for b in range(b_start, b_end):
            a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3 = _fp16x2_k_step(
                b, a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3, x_row0, x_row1, x_row2, x_row3,
                xs_row0, xs_row1, xs_row2, xs_row3, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0,
                row0_w, row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0,
                sb0_3, non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0,
                d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, non_empty1, half_bs, bitstreams_words,
                last_word, limit_bytes, g2, g_valid, needs_w2_row, exact_pow2=exact_pow2,
                block_m=block_m, block_n=block_n, word_aligned_rows=word_aligned_rows,
                use_3word=use_3word, has_tail_bytes=has_tail_bytes,
            )  # fmt: skip

    return a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3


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
    is_splitk: tl.constexpr = True,
):
    """Run the unified single- or paired-row RDNA4 ``fp16x2`` ``dot2`` K-block loop."""
    tl.static_assert((block_m >= 1) & (block_m <= 4))
    tl.static_assert((block_n == 1) | (block_n == 2))
    tl.static_assert((not variable_rows) | (block_n == 1))

    num_groups: tl.constexpr = tile_steps // 4
    if variable_rows and not non_empty0:
        z = tl.zeros((num_groups,), dtype=tl.float32)
        return z, z, z, z, z, z, z, z

    eff_bs = tile_steps if exact_pow2 else block_size
    g = tl.arange(0, num_groups)
    g_valid = (g * 4) < eff_bs
    if is_splitk:
        b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    else:
        b_start = tl.full((), 0, tl.int32)
        b_end = blocks_per_row
    if variable_rows and word_aligned_rows:
        # Guard malformed/truncated bitstreams without 64-bit division or per-block clamps.
        row_fits = (row_base0 + b_end.to(tl.int64) * width64_0) <= limit_bytes
        b_end = tl.where(row_fits, b_end, b_start)
    half_bs = eff_bs >> 1
    stride_xm = blocks_per_row.to(tl.int64) * half_bs
    bitstreams_words = limit_bytes >> 2
    last_word = tl.maximum(bitstreams_words - 1, 0)

    row0_w, wpb0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3 = _prepare_fp16_row_state(
        row_base0,
        width64_0,
        sb0_0,
        sb0_1,
        sb0_2,
        sb0_3,
        word_aligned_rows=word_aligned_rows,
    )
    if block_n == 2:
        row1_w, wpb1, fb1, fw1, r1_0, d1_1, d1_2, d1_3, r1_3 = _prepare_fp16_row_state(
            row_base1,
            width64_1,
            sb1_0,
            sb1_1,
            sb1_2,
            sb1_3,
            word_aligned_rows=word_aligned_rows,
        )
    else:
        row1_w, wpb1, fb1, fw1 = row0_w, wpb0, fb0, fw0
        r1_0, d1_1, d1_2, d1_3, r1_3 = r0_0, d0_1, d0_2, d0_3, r0_3

    if not word_aligned_rows:
        return _fp16x2_k_loop(
            x_u32_ptr, x_scale_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w,
            row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3,
            non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0, d1_1, d1_2,
            d1_3, r1_3, sb1_0, sb1_3, non_empty1, m0, m1, m2, m3, b_start, b_end, blocks_per_row,
            half_bs, stride_xm, bitstreams_words, last_word, limit_bytes, g, g_valid, True,
            num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
            word_aligned_rows=False, use_3word=True, has_tail_bytes=has_tail_bytes,
        )  # fmt: skip
    else:
        max_5bpw = (5 * eff_bs) // 8 + 4
        max_55bpw = (11 * eff_bs) // 16 + 4
        max_6bpw = (6 * eff_bs) // 8 + 4
        width_bytes = width64_0.to(tl.int32)
        needs_w2_row = (width_bytes > max_55bpw) & (width_bytes < max_6bpw)

        if variable_rows:
            # 1 wave = 1 output row -> scalar 2-way branch keeps the <=5 bpw loop fast.
            if width_bytes <= max_5bpw:
                return _fp16x2_k_loop(
                    x_u32_ptr, x_scale_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w,
                    row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0,
                    sb0_3, non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1,
                    r1_0, d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, non_empty1, m0, m1, m2, m3,
                    b_start, b_end, blocks_per_row, half_bs, stride_xm, bitstreams_words,
                    last_word, limit_bytes, g, g_valid, False, num_groups=num_groups,
                    exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
                    word_aligned_rows=True, use_3word=False, has_tail_bytes=False,
                )  # fmt: skip
            return _fp16x2_k_loop(
                x_u32_ptr, x_scale_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w,
                row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3,
                non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0, d1_1,
                d1_2, d1_3, r1_3, sb1_0, sb1_3, non_empty1, m0, m1, m2, m3, b_start, b_end,
                blocks_per_row, half_bs, stride_xm, bitstreams_words, last_word, limit_bytes, g,
                g_valid, needs_w2_row, num_groups=num_groups, exact_pow2=exact_pow2,
                block_m=block_m, block_n=block_n, word_aligned_rows=True, use_3word=True,
                has_tail_bytes=False,
            )  # fmt: skip

        return _fp16x2_k_loop(
            x_u32_ptr, x_scale_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row0_w,
            row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3,
            non_empty0, row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0, d1_1, d1_2,
            d1_3, r1_3, sb1_0, sb1_3, non_empty1, m0, m1, m2, m3, b_start, b_end, blocks_per_row,
            half_bs, stride_xm, bitstreams_words, last_word, limit_bytes, g, g_valid, needs_w2_row,
            num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
            word_aligned_rows=True, use_3word=needs_w2, has_tail_bytes=False,
        )  # fmt: skip


__all__ = ["fp16x2_gemv_accumulate_k_blocks"]
