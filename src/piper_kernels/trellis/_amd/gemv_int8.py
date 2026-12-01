"""Shared RDNA4 INT8 ``v_dot4_i32_i8`` W8A8 GEMV decode and accumulation loop."""

# Triton JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import splitk_tile_bounds

from ..triton import _decode_words_4, decode_ue4m4
from .isa import decode_int8_pack4_2w, decode_int8_pack4_3w, dot4_i32_i8


@triton.jit
def _prepare_int8_row_state(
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
def _load_aligned_w01(bs_u32_ptr, blk_word, fw, g_valid, exact_pow2: tl.constexpr):
    """Load adjacent ``(w0, w1)`` bitstream words via a single 4B-aligned ``global_load_b64``."""
    pair_ptr = (bs_u32_ptr + blk_word + fw).to(tl.pointer_type(tl.uint64))
    if exact_pow2:
        return tl.load(pair_ptr, eviction_policy="evict_first")
    return tl.load(pair_ptr, mask=g_valid, other=0, eviction_policy="evict_first")


@triton.jit
def _load_aligned_w2(bs_u32_ptr, blk_word, fw, rel3, last_word, g_valid, exact_pow2: tl.constexpr):
    """Conditionally load the 3rd bitstream word when ``rel3 > 48`` (5.5 < bpw < 6.0)."""
    idx = blk_word + fw.to(tl.int64)
    w2_idx = tl.where(rel3 > 48, tl.minimum(idx + 2, last_word), idx)
    if exact_pow2:
        return tl.load(bs_u32_ptr + w2_idx, eviction_policy="evict_first")
    return tl.load(bs_u32_ptr + w2_idx, mask=g_valid, other=0, eviction_policy="evict_first")


@triton.jit
def _decode_row_aligned(
    w01,
    bs_u32_ptr,
    blk_word,
    fw,
    rel0,
    d1,
    d2,
    d3,
    rel3,
    sc,
    cb,
    last_word,
    g_valid,
    use_3w_row,
    needs_w2_row,
    exact_pow2: tl.constexpr,
    variable_rows: tl.constexpr,
    tier_3w: tl.constexpr,
):
    """Decode one word-aligned row's 4-step groups into packed 4xINT8 u32 values."""
    w0 = w01.to(tl.uint32)
    w1 = (w01 >> 32).to(tl.uint32)
    if not tier_3w:
        return decode_int8_pack4_2w(w0, w1, rel0, d1, d2, d3, sc, cb)
    if variable_rows:  # noqa: SIM102 - variable_rows is tl.constexpr; keep static DCE guard
        if not use_3w_row:
            return decode_int8_pack4_2w(w0, w1, rel0, d1, d2, d3, sc, cb)
    if needs_w2_row:
        w2 = _load_aligned_w2(bs_u32_ptr, blk_word, fw, rel3, last_word, g_valid, exact_pow2)
    else:
        w2 = tl.zeros_like(w0)
    return decode_int8_pack4_3w(w0, w1, w2, rel0, d1, d2, rel3, sc, cb)


@triton.jit
def _decode_row_unaligned(
    bs_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk,
    row_base_bytes,
    b,
    b64,
    width64,
    bitstreams_words,
    limit_bytes,
    first_byte,
    d1,
    d2,
    sb0,
    sb3,
    g_valid,
    non_empty,
    exact_pow2: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Decode one unaligned/byte-bounded row into packed 4xINT8 u32 values."""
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
    cb = tl.fma(sc, -12582912.0, 12582912.0)
    r0 = (sb0 + bit_bias).to(tl.uint32)
    r3 = (sb3 + bit_bias).to(tl.uint32)
    return decode_int8_pack4_3w(w0, w1, w2, r0, d1, d2, r3, sc, cb)


@triton.jit
def _load_x_u32(x_row_ptr, x_blk_off, g_valid, exact_pow2: tl.constexpr):
    if exact_pow2:
        return tl.load(x_row_ptr + x_blk_off)
    return tl.load(x_row_ptr + x_blk_off, mask=g_valid, other=0)


@triton.jit
def _int8_dot4_k_step(
    b,
    a0_0,
    a0_1,
    a0_2,
    a0_3,
    a0_4,
    a0_5,
    a0_6,
    a0_7,
    a1_0,
    a1_1,
    a1_2,
    a1_3,
    a1_4,
    a1_5,
    a1_6,
    a1_7,
    xp0,
    xp1,
    xp2,
    xp3,
    xp4,
    xp5,
    xp6,
    xp7,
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
    use3w_0,
    needs_w2_0,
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
    use3w_1,
    needs_w2_1,
    blk_words_x,
    bitstreams_words,
    last_word,
    limit_bytes,
    g_valid,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    variable_rows: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    tier_3w: tl.constexpr,
    has_tail_bytes: tl.constexpr,
):
    """Execute one K-block decode and ``v_dot4_i32_i8`` accumulation step."""
    b64 = tl.full((), b, tl.int64)
    x_blk_off = b64 * blk_words_x

    if word_aligned_rows:
        # Issue bitstream loads for both rows before activation loads and decode to overlap latency.
        blk_w0 = row0_w + b64 * wpb0
        w01_0 = _load_aligned_w01(bs_u32_ptr, blk_w0, fw0, g_valid, exact_pow2)
        if block_n == 2:
            blk_w1 = row1_w + b64 * wpb1
            w01_1 = _load_aligned_w01(bs_u32_ptr, blk_w1, fw1, g_valid, exact_pow2)
        else:
            blk_w1 = blk_w0
            w01_1 = w01_0

        sc0 = decode_ue4m4(tl.load(bscale_u8_ptr + row_blk0 + b, eviction_policy="evict_first"))
        cb0 = tl.fma(sc0, -12582912.0, 12582912.0)
        if block_n == 2:
            sc1 = decode_ue4m4(tl.load(bscale_u8_ptr + row_blk1 + b, eviction_policy="evict_first"))
            cb1 = tl.fma(sc1, -12582912.0, 12582912.0)
        else:
            sc1 = sc0
            cb1 = cb0

        x0 = _load_x_u32(xp0, x_blk_off, g_valid, exact_pow2)
        x1 = _load_x_u32(xp1, x_blk_off, g_valid, exact_pow2) if block_m >= 2 else x0
        x2 = _load_x_u32(xp2, x_blk_off, g_valid, exact_pow2) if block_m >= 3 else x0
        x3 = _load_x_u32(xp3, x_blk_off, g_valid, exact_pow2) if block_m >= 4 else x0
        x4 = _load_x_u32(xp4, x_blk_off, g_valid, exact_pow2) if block_m >= 5 else x0
        x5 = _load_x_u32(xp5, x_blk_off, g_valid, exact_pow2) if block_m >= 6 else x0
        x6 = _load_x_u32(xp6, x_blk_off, g_valid, exact_pow2) if block_m >= 7 else x0
        x7 = _load_x_u32(xp7, x_blk_off, g_valid, exact_pow2) if block_m >= 8 else x0

        qw0 = _decode_row_aligned(
            w01_0, bs_u32_ptr, blk_w0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3, sc0, cb0,
            last_word, g_valid, use3w_0, needs_w2_0, exact_pow2=exact_pow2,
            variable_rows=variable_rows, tier_3w=tier_3w,
        )  # fmt: skip
        a0_0 = dot4_i32_i8(qw0, x0, a0_0)
        if block_m >= 2:
            a0_1 = dot4_i32_i8(qw0, x1, a0_1)
        if block_m >= 3:
            a0_2 = dot4_i32_i8(qw0, x2, a0_2)
        if block_m >= 4:
            a0_3 = dot4_i32_i8(qw0, x3, a0_3)
        if block_m >= 5:
            a0_4 = dot4_i32_i8(qw0, x4, a0_4)
        if block_m >= 6:
            a0_5 = dot4_i32_i8(qw0, x5, a0_5)
        if block_m >= 7:
            a0_6 = dot4_i32_i8(qw0, x6, a0_6)
        if block_m >= 8:
            a0_7 = dot4_i32_i8(qw0, x7, a0_7)

        if block_n == 2:
            qw1 = _decode_row_aligned(
                w01_1, bs_u32_ptr, blk_w1, fw1, r1_0, d1_1, d1_2, d1_3, r1_3, sc1, cb1,
                last_word, g_valid, use3w_1, needs_w2_1, exact_pow2=exact_pow2,
                variable_rows=variable_rows, tier_3w=tier_3w,
            )  # fmt: skip
            a1_0 = dot4_i32_i8(qw1, x0, a1_0)
            if block_m >= 2:
                a1_1 = dot4_i32_i8(qw1, x1, a1_1)
            if block_m >= 3:
                a1_2 = dot4_i32_i8(qw1, x2, a1_2)
            if block_m >= 4:
                a1_3 = dot4_i32_i8(qw1, x3, a1_3)
            if block_m >= 5:
                a1_4 = dot4_i32_i8(qw1, x4, a1_4)
            if block_m >= 6:
                a1_5 = dot4_i32_i8(qw1, x5, a1_5)
            if block_m >= 7:
                a1_6 = dot4_i32_i8(qw1, x6, a1_6)
            if block_m >= 8:
                a1_7 = dot4_i32_i8(qw1, x7, a1_7)
    else:
        qw0 = _decode_row_unaligned(
            bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk0, row_base0, b, b64, width64_0,
            bitstreams_words, limit_bytes, fb0, d0_1, d0_2, sb0_0, sb0_3, g_valid, non_empty0,
            exact_pow2=exact_pow2, has_tail_bytes=has_tail_bytes,
        )  # fmt: skip
        x0 = _load_x_u32(xp0, x_blk_off, g_valid, exact_pow2)
        x1 = _load_x_u32(xp1, x_blk_off, g_valid, exact_pow2) if block_m >= 2 else x0
        x2 = _load_x_u32(xp2, x_blk_off, g_valid, exact_pow2) if block_m >= 3 else x0
        x3 = _load_x_u32(xp3, x_blk_off, g_valid, exact_pow2) if block_m >= 4 else x0
        x4 = _load_x_u32(xp4, x_blk_off, g_valid, exact_pow2) if block_m >= 5 else x0
        x5 = _load_x_u32(xp5, x_blk_off, g_valid, exact_pow2) if block_m >= 6 else x0
        x6 = _load_x_u32(xp6, x_blk_off, g_valid, exact_pow2) if block_m >= 7 else x0
        x7 = _load_x_u32(xp7, x_blk_off, g_valid, exact_pow2) if block_m >= 8 else x0

        a0_0 = dot4_i32_i8(qw0, x0, a0_0)
        if block_m >= 2:
            a0_1 = dot4_i32_i8(qw0, x1, a0_1)
        if block_m >= 3:
            a0_2 = dot4_i32_i8(qw0, x2, a0_2)
        if block_m >= 4:
            a0_3 = dot4_i32_i8(qw0, x3, a0_3)
        if block_m >= 5:
            a0_4 = dot4_i32_i8(qw0, x4, a0_4)
        if block_m >= 6:
            a0_5 = dot4_i32_i8(qw0, x5, a0_5)
        if block_m >= 7:
            a0_6 = dot4_i32_i8(qw0, x6, a0_6)
        if block_m >= 8:
            a0_7 = dot4_i32_i8(qw0, x7, a0_7)

        if block_n == 2:
            qw1 = _decode_row_unaligned(
                bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr, row_blk1, row_base1, b, b64, width64_1,
                bitstreams_words, limit_bytes, fb1, d1_1, d1_2, sb1_0, sb1_3, g_valid, non_empty1,
                exact_pow2=exact_pow2, has_tail_bytes=has_tail_bytes,
            )  # fmt: skip
            a1_0 = dot4_i32_i8(qw1, x0, a1_0)
            if block_m >= 2:
                a1_1 = dot4_i32_i8(qw1, x1, a1_1)
            if block_m >= 3:
                a1_2 = dot4_i32_i8(qw1, x2, a1_2)
            if block_m >= 4:
                a1_3 = dot4_i32_i8(qw1, x3, a1_3)
            if block_m >= 5:
                a1_4 = dot4_i32_i8(qw1, x4, a1_4)
            if block_m >= 6:
                a1_5 = dot4_i32_i8(qw1, x5, a1_5)
            if block_m >= 7:
                a1_6 = dot4_i32_i8(qw1, x6, a1_6)
            if block_m >= 8:
                a1_7 = dot4_i32_i8(qw1, x7, a1_7)

    return (
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
        a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
    )  # fmt: skip


@triton.jit
def _int8_dot4_k_loop(
    xq_u32_ptr,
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
    use3w_0,
    needs_w2_0,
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
    use3w_1,
    needs_w2_1,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    b_start,
    b_end,
    blk_words_x,
    stride_xm,
    bitstreams_words,
    last_word,
    limit_bytes,
    g,
    g_valid,
    num_groups: tl.constexpr,
    exact_pow2: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    variable_rows: tl.constexpr,
    word_aligned_rows: tl.constexpr,
    tier_3w: tl.constexpr,
    has_tail_bytes: tl.constexpr,
    unroll_k: tl.constexpr,
):
    """Accumulate ``b_start..b_end`` K-blocks for one compile-time decode tier."""
    a0_0 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_1 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_2 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_3 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_4 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_5 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_6 = tl.zeros((num_groups,), dtype=tl.int32)
    a0_7 = tl.zeros((num_groups,), dtype=tl.int32)

    a1_0 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_1 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_2 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_3 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_4 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_5 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_6 = tl.zeros((num_groups,), dtype=tl.int32)
    a1_7 = tl.zeros((num_groups,), dtype=tl.int32)

    xp0 = xq_u32_ptr + m0.to(tl.int64) * stride_xm + g
    xp1 = xq_u32_ptr + m1.to(tl.int64) * stride_xm + g if block_m >= 2 else xp0
    xp2 = xq_u32_ptr + m2.to(tl.int64) * stride_xm + g if block_m >= 3 else xp0
    xp3 = xq_u32_ptr + m3.to(tl.int64) * stride_xm + g if block_m >= 4 else xp0
    xp4 = xq_u32_ptr + m4.to(tl.int64) * stride_xm + g if block_m >= 5 else xp0
    xp5 = xq_u32_ptr + m5.to(tl.int64) * stride_xm + g if block_m >= 6 else xp0
    xp6 = xq_u32_ptr + m6.to(tl.int64) * stride_xm + g if block_m >= 7 else xp0
    xp7 = xq_u32_ptr + m7.to(tl.int64) * stride_xm + g if block_m >= 8 else xp0

    eff_unroll: tl.constexpr = (  # pyright: ignore[reportAssignmentType]
        unroll_k if word_aligned_rows else 1
    )
    for b in tl.range(b_start, b_end, loop_unroll_factor=eff_unroll):
        (
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
            a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
        ) = _int8_dot4_k_step(
            b,
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
            a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
            xp0, xp1, xp2, xp3, xp4, xp5, xp6, xp7,
            bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row0_w, row_base0, wpb0, width64_0, fb0, fw0, r0_0, d0_1, d0_2, d0_3,
            r0_3, sb0_0, sb0_3, non_empty0, use3w_0, needs_w2_0,
            row_blk1, row1_w, row_base1, wpb1, width64_1, fb1, fw1, r1_0, d1_1, d1_2, d1_3,
            r1_3, sb1_0, sb1_3, non_empty1, use3w_1, needs_w2_1,
            blk_words_x, bitstreams_words, last_word, limit_bytes, g_valid,
            exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
            variable_rows=variable_rows, word_aligned_rows=word_aligned_rows,
            tier_3w=tier_3w, has_tail_bytes=has_tail_bytes,
        )  # fmt: skip

    return (
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
        a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
    )  # fmt: skip


@triton.jit
def int8_dot4_gemv_accumulate_k_blocks(
    xq_u32_ptr,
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
    m4,
    m5,
    m6,
    m7,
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
    unroll_k: tl.constexpr = 2,
):
    """Run the unified single- or paired-row RDNA4 INT8 ``v_dot4_i32_i8`` K-block loop."""
    tl.static_assert((block_m >= 1) & (block_m <= 8))
    tl.static_assert((block_n == 1) | (block_n == 2))

    num_groups: tl.constexpr = tile_steps // 4
    z = tl.zeros((num_groups,), dtype=tl.int32)

    eff_bs = tile_steps if exact_pow2 else block_size
    g = tl.arange(0, num_groups)
    g_valid = (g * 4) < eff_bs
    if is_splitk:
        b_start, b_end = splitk_tile_bounds(blocks_per_row, pid_k, split_k)
    else:
        b_start = tl.full((), 0, tl.int32)
        b_end = blocks_per_row

    row0_ok = non_empty0
    row1_ok = non_empty1 if block_n == 2 else False
    if variable_rows and word_aligned_rows:
        # Guard malformed/truncated bitstreams once per row without per-block clamps.
        row0_ok = row0_ok & ((row_base0 + b_end.to(tl.int64) * width64_0) <= limit_bytes)
        if block_n == 2:
            row1_ok = row1_ok & ((row_base1 + b_end.to(tl.int64) * width64_1) <= limit_bytes)
            if (not row0_ok) & (not row1_ok):
                return z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z
        elif not row0_ok:
            return z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z
    elif variable_rows:
        if block_n == 2:
            if (not row0_ok) & (not row1_ok):
                return z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z
        elif not row0_ok:
            return z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z

    blk_words_x = eff_bs >> 2
    stride_xm = blocks_per_row.to(tl.int64) * blk_words_x
    bitstreams_words = limit_bytes >> 2
    last_word = tl.maximum(bitstreams_words - 1, 0)

    row0_w, wpb0, fb0, fw0, r0_0, d0_1, d0_2, d0_3, r0_3 = _prepare_int8_row_state(
        row_base0, width64_0, sb0_0, sb0_1, sb0_2, sb0_3, word_aligned_rows=word_aligned_rows
    )
    if block_n == 2:
        row1_w, wpb1, fb1, fw1, r1_0, d1_1, d1_2, d1_3, r1_3 = _prepare_int8_row_state(
            row_base1, width64_1, sb1_0, sb1_1, sb1_2, sb1_3, word_aligned_rows=word_aligned_rows
        )
    else:
        row1_w, wpb1, fb1, fw1 = row0_w, wpb0, fb0, fw0
        r1_0, d1_1, d1_2, d1_3, r1_3 = r0_0, d0_1, d0_2, d0_3, r0_3
        row_blk1, row_base1, width64_1, sb1_0, sb1_3 = (
            row_blk0,
            row_base0,
            width64_0,
            sb0_0,
            sb0_3,
        )

    if word_aligned_rows and block_n == 2:
        # Redirect any invalid/odd-tail/truncated half to the valid partner so loads never fault.
        eff_row_blk0 = tl.where(row0_ok, row_blk0, row_blk1)
        eff_row0_w = tl.where(row0_ok, row0_w, row1_w)
        eff_wpb0 = tl.where(row0_ok, wpb0, wpb1)
        eff_fw0 = tl.where(row0_ok, fw0, fw1)
        eff_row_blk1 = tl.where(row1_ok, row_blk1, eff_row_blk0)
        eff_row1_w = tl.where(row1_ok, row1_w, eff_row0_w)
        eff_wpb1 = tl.where(row1_ok, wpb1, eff_wpb0)
        eff_fw1 = tl.where(row1_ok, fw1, eff_fw0)
    else:
        eff_row_blk0, eff_row0_w, eff_wpb0, eff_fw0 = row_blk0, row0_w, wpb0, fw0
        eff_row_blk1, eff_row1_w, eff_wpb1, eff_fw1 = row_blk1, row1_w, wpb1, fw1

    if not word_aligned_rows:
        return _int8_dot4_k_loop(
            xq_u32_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            eff_row_blk0, eff_row0_w, row_base0, eff_wpb0, width64_0, fb0, eff_fw0,
            r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3, row0_ok, True, True,
            eff_row_blk1, eff_row1_w, row_base1, eff_wpb1, width64_1, fb1, eff_fw1,
            r1_0, d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, row1_ok, True, True,
            m0, m1, m2, m3, m4, m5, m6, m7, b_start, b_end, blk_words_x, stride_xm,
            bitstreams_words, last_word, limit_bytes, g, g_valid,
            num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
            variable_rows=variable_rows, word_aligned_rows=False, tier_3w=True,
            has_tail_bytes=has_tail_bytes, unroll_k=1,
        )  # fmt: skip

    max_5bpw = (5 * eff_bs) // 8 + 4
    max_55bpw = (11 * eff_bs) // 16 + 4
    max_6bpw = (6 * eff_bs) // 8 + 4
    not_div16 = (eff_bs % 16) != 0

    w0_b = tl.where(row0_ok, width64_0.to(tl.int32), 0)
    use3w_0 = w0_b > max_5bpw
    needs_w2_0 = (w0_b > max_55bpw) & (not_div16 | (w0_b != max_6bpw))
    if block_n == 2:
        w1_b = tl.where(row1_ok, width64_1.to(tl.int32), 0)
        use3w_1 = w1_b > max_5bpw
        needs_w2_1 = (w1_b > max_55bpw) & (not_div16 | (w1_b != max_6bpw))
    else:
        use3w_1 = False
        needs_w2_1 = False

    if variable_rows:
        both_fast = (not use3w_0) if block_n == 1 else ((not use3w_0) & (not use3w_1))
        if both_fast:
            (
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
            ) = _int8_dot4_k_loop(
                xq_u32_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                eff_row_blk0, eff_row0_w, row_base0, eff_wpb0, width64_0, fb0, eff_fw0,
                r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3, row0_ok, False, False,
                eff_row_blk1, eff_row1_w, row_base1, eff_wpb1, width64_1, fb1, eff_fw1,
                r1_0, d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, row1_ok, False, False,
                m0, m1, m2, m3, m4, m5, m6, m7, b_start, b_end, blk_words_x, stride_xm,
                bitstreams_words, last_word, limit_bytes, g, g_valid,
                num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
                variable_rows=True, word_aligned_rows=True, tier_3w=False,
                has_tail_bytes=False, unroll_k=unroll_k,
            )  # fmt: skip
        else:
            (
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
            ) = _int8_dot4_k_loop(
                xq_u32_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                eff_row_blk0, eff_row0_w, row_base0, eff_wpb0, width64_0, fb0, eff_fw0,
                r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3, row0_ok, use3w_0, needs_w2_0,
                eff_row_blk1, eff_row1_w, row_base1, eff_wpb1, width64_1, fb1, eff_fw1,
                r1_0, d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, row1_ok, use3w_1, needs_w2_1,
                m0, m1, m2, m3, m4, m5, m6, m7, b_start, b_end, blk_words_x, stride_xm,
                bitstreams_words, last_word, limit_bytes, g, g_valid,
                num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
                variable_rows=True, word_aligned_rows=True, tier_3w=True,
                has_tail_bytes=False, unroll_k=unroll_k,
            )  # fmt: skip
    else:
        (
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
            a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
        ) = _int8_dot4_k_loop(
            xq_u32_ptr, bs_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            eff_row_blk0, eff_row0_w, row_base0, eff_wpb0, width64_0, fb0, eff_fw0,
            r0_0, d0_1, d0_2, d0_3, r0_3, sb0_0, sb0_3, row0_ok, needs_w2, needs_w2_0,
            eff_row_blk1, eff_row1_w, row_base1, eff_wpb1, width64_1, fb1, eff_fw1,
            r1_0, d1_1, d1_2, d1_3, r1_3, sb1_0, sb1_3, row1_ok, needs_w2, needs_w2_1,
            m0, m1, m2, m3, m4, m5, m6, m7, b_start, b_end, blk_words_x, stride_xm,
            bitstreams_words, last_word, limit_bytes, g, g_valid,
            num_groups=num_groups, exact_pow2=exact_pow2, block_m=block_m, block_n=block_n,
            variable_rows=False, word_aligned_rows=True, tier_3w=needs_w2,
            has_tail_bytes=False, unroll_k=unroll_k,
        )  # fmt: skip

    if block_n == 2:
        if not row0_ok:
            a0_0 = z
            a0_1 = z
            a0_2 = z
            a0_3 = z
            a0_4 = z
            a0_5 = z
            a0_6 = z
            a0_7 = z
        if not row1_ok:
            a1_0 = z
            a1_1 = z
            a1_2 = z
            a1_3 = z
            a1_4 = z
            a1_5 = z
            a1_6 = z
            a1_7 = z

    return (
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
        a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7,
    )  # fmt: skip


__all__ = ["int8_dot4_gemv_accumulate_k_blocks"]
