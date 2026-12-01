"""Shared NVIDIA SM12x Gluon ``dp4a`` W8A8 GEMV decode and MAC loops."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalOperand=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .isa import (
    gluon_decode_ue4m4,
    gluon_load_tail_word,
    gluon_pack_subtile_meta_shfl,
    gluon_subtile_meta_shfl,
    ptx_dp4a_s32,
    ptx_shfl_decode_4_and_pack_u32_fast,
    ptx_shfl_decode_4_and_pack_u32_packed,
    ptx_shfl_decode_4_and_pack_u32_wide,
)


@gluon.jit
def _load_bs_word(
    bs_u32_ptr,
    word_idx,
    row_safe,
    extra_mask,
    rem_full_words,
    tail_word,
    variable_rows: gl.constexpr,
    has_extra_mask: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):
    """Load one warp-segmented ``uint32`` bitstream word with minimal masking."""
    if has_tail_bytes:
        m = row_safe if variable_rows else True
        if has_extra_mask:
            m = m & extra_mask
        w = gl.load(
            bs_u32_ptr + word_idx,
            mask=m & (word_idx < rem_full_words),
            other=0,
            eviction_policy="evict_first",
        )
        res = gl.where(m & (word_idx == rem_full_words), tail_word, w)
    elif has_extra_mask:
        # When not has_tail_bytes, unsafe rows have row_wb=0, wpb=0, meta=0 (word 0 is
        # guaranteed in-bounds) and b_sc=0.0, so no per-load row_safe predicate is needed.
        res = gl.load(
            bs_u32_ptr + word_idx,
            mask=extra_mask,
            other=0,
            eviction_policy="evict_first",
        )
    else:
        res = gl.load(bs_u32_ptr + word_idx, eviction_policy="evict_first")
    return res


@gluon.jit
def _decode_b_scale(b_sc_u8, row_safe, variable_rows: gl.constexpr):
    b_sc = gluon_decode_ue4m4(b_sc_u8)
    return gl.where(row_safe, b_sc, 0.0) if variable_rows else b_sc


@gluon.jit
def _decode_i8x4(
    w_lane,
    meta,
    fw,
    r0,
    d1,
    d2,
    d3,
    zero_b,
    b_sc,
    shfl_c: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
):
    """Decode four signed ``int8`` weights packed into one ``uint32`` per lane."""
    if variable_rows:
        out = ptx_shfl_decode_4_and_pack_u32_packed(w_lane, meta, b_sc, shfl_c)
    elif not needs_w2:
        out = ptx_shfl_decode_4_and_pack_u32_fast(
            w_lane,
            fw[None, :] + zero_b,
            r0[None, :] + zero_b,
            d1[None, :] + zero_b,
            d2[None, :] + zero_b,
            d3[None, :] + zero_b,
            b_sc,
            shfl_c,
        )
    else:
        out = ptx_shfl_decode_4_and_pack_u32_wide(
            w_lane,
            fw[None, :] + zero_b,
            r0[None, :] + zero_b,
            d1[None, :] + zero_b,
            d2[None, :] + zero_b,
            d3[None, :] + zero_b,
            b_sc,
            shfl_c,
        )
    return out


@gluon.jit
def _dp4a_row(acc, p_w, x_u32_ptr, x_off, x_mask, zero_b, has_mask: gl.constexpr):
    if has_mask:
        xv = gl.load(x_u32_ptr + x_off, mask=x_mask, other=0)
    else:
        xv = gl.load(x_u32_ptr + x_off)
    return ptx_dp4a_s32(p_w, xv[None, :] + zero_b, acc)


@gluon.jit
def _dp4a_subtile(
    acc0,
    acc1,
    acc2,
    acc3,
    acc4,
    acc5,
    acc6,
    acc7,
    p_w,
    x_u32_ptr,
    x_base_i64,
    x_mask,
    zero_b,
    x_row0,
    x_row1,
    x_row2,
    x_row3,
    x_row4,
    x_row5,
    x_row6,
    x_row7,
    block_m: gl.constexpr,
    has_mask: gl.constexpr,
):
    acc0 = _dp4a_row(acc0, p_w, x_u32_ptr, x_row0 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 2:
        acc1 = _dp4a_row(acc1, p_w, x_u32_ptr, x_row1 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 3:
        acc2 = _dp4a_row(acc2, p_w, x_u32_ptr, x_row2 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 4:
        acc3 = _dp4a_row(acc3, p_w, x_u32_ptr, x_row3 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 5:
        acc4 = _dp4a_row(acc4, p_w, x_u32_ptr, x_row4 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 6:
        acc5 = _dp4a_row(acc5, p_w, x_u32_ptr, x_row5 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 7:
        acc6 = _dp4a_row(acc6, p_w, x_u32_ptr, x_row6 + x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 8:
        acc7 = _dp4a_row(acc7, p_w, x_u32_ptr, x_row7 + x_base_i64, x_mask, zero_b, has_mask)
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):  # fmt: skip
    if variable_rows:
        meta0 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(0, g_u32, step_bits, num_wide_steps, bit_align, 128, 256),
            0,
        )
        meta1 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(1, g_u32, step_bits, num_wide_steps, bit_align, 128, 256),
            0,
        )
        fw0, r0_0, d1_0, d2_0, d3_0 = None, None, None, None, None
        fw1, r0_1, d1_1, d2_1, d3_1 = None, None, None, None, None
        off0 = (meta0 >> 25).to(gl.int32)
        off1 = (meta1 >> 25).to(gl.int32)
        blk_wb = row_wb + b_start * wpb
        w_idx0 = blk_wb + off0
        w_idx1 = blk_wb + off1
    else:
        off0_1d, fw0, r0_0, d1_0, d2_0, d3_0 = gluon_subtile_meta_shfl(
            0, g_u32, step_bits, num_wide_steps, block_k=128, block_size=256
        )
        off1_1d, fw1, r0_1, d1_1, d2_1, d3_1 = gluon_subtile_meta_shfl(
            1, g_u32, step_bits, num_wide_steps, block_k=128, block_size=256
        )
        meta0, meta1 = None, None
        off0 = off0_1d[None, :]
        off1 = off1_1d[None, :]
        blk_wb0 = (row_bscale_base + b_start)[:, None] * wpb
        w_idx0 = blk_wb0 + off0
        w_idx1 = blk_wb0 + off1

    b_sc_u8 = gl.load(b_scale_ptr + (row_bscale_base + b_start)[:, None] + zero_bs_col)
    w_cur = _load_bs_word(
        bs_u32_ptr, w_idx0, row_safe, True, rem_full_words, tail_word,
        variable_rows, False, has_tail_bytes,
    )  # fmt: skip
    w_nxt = _load_bs_word(
        bs_u32_ptr, w_idx1, row_safe, True, rem_full_words, tail_word,
        variable_rows, False, has_tail_bytes,
    )  # fmt: skip

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        if variable_rows:
            w_idx0 = w_idx0 + wpb
            w_idx1 = w_idx1 + wpb
        else:
            nb_wb = (row_bscale_base + nb)[:, None] * wpb
            w_idx0 = nb_wb + off0
            w_idx1 = nb_wb + off1
        b_sc = _decode_b_scale(b_sc_u8, row_safe, variable_rows)
        p0 = _decode_i8x4(
            w_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, b_sc, 31, variable_rows, needs_w2
        )
        w_cur = _load_bs_word(
            bs_u32_ptr, w_idx0, row_safe, True, rem_full_words, tail_word,
            variable_rows, False, has_tail_bytes,
        )  # fmt: skip
        b_sc_u8 = gl.load(b_scale_ptr + (row_bscale_base + nb)[:, None] + zero_bs_col)
        x_off0 = blk.to(gl.int64) * 64 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
        p1 = _decode_i8x4(
            w_nxt, meta1, fw1, r0_1, d1_1, d2_1, d3_1, zero_b, b_sc, 31, variable_rows, needs_w2
        )
        w_nxt = _load_bs_word(
            bs_u32_ptr, w_idx1, row_safe, True, rem_full_words, tail_word,
            variable_rows, False, has_tail_bytes,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

    lb = b_end - 1
    b_sc = _decode_b_scale(b_sc_u8, row_safe, variable_rows)
    x_off0 = lb.to(gl.int64) * 64 + g_u32
    p0 = _decode_i8x4(
        w_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, b_sc, 31, variable_rows, needs_w2
    )
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = _decode_i8x4(
        w_nxt, meta1, fw1, r0_1, d1_1, d2_1, d3_1, zero_b, b_sc, 31, variable_rows, needs_w2
    )
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs128(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):  # fmt: skip
    if variable_rows:
        meta0 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(0, g_u32, step_bits, num_wide_steps, bit_align, 128, 128),
            0,
        )
        fw0, r0_0, d1_0, d2_0, d3_0 = None, None, None, None, None
        off0 = (meta0 >> 25).to(gl.int32)
        w_idx = row_wb + b_start * wpb + off0
    else:
        off0_1d, fw0, r0_0, d1_0, d2_0, d3_0 = gluon_subtile_meta_shfl(
            0, g_u32, step_bits, num_wide_steps, block_k=128, block_size=128
        )
        meta0 = None
        off0 = off0_1d[None, :]
        w_idx = (row_bscale_base + b_start)[:, None] * wpb + off0

    b_sc_u8 = gl.load(b_scale_ptr + (row_bscale_base + b_start)[:, None] + zero_bs_col)
    w_cur = _load_bs_word(
        bs_u32_ptr, w_idx, row_safe, True, rem_full_words, tail_word,
        variable_rows, False, has_tail_bytes,
    )  # fmt: skip

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        w_idx = w_idx + wpb if variable_rows else (row_bscale_base + nb)[:, None] * wpb + off0
        b_sc = _decode_b_scale(b_sc_u8, row_safe, variable_rows)
        p0 = _decode_i8x4(
            w_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, b_sc, 31, variable_rows, needs_w2
        )
        w_cur = _load_bs_word(
            bs_u32_ptr, w_idx, row_safe, True, rem_full_words, tail_word,
            variable_rows, False, has_tail_bytes,
        )  # fmt: skip
        b_sc_u8 = gl.load(b_scale_ptr + (row_bscale_base + nb)[:, None] + zero_bs_col)
        x_off = blk.to(gl.int64) * 32 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

    lb = b_end - 1
    b_sc = _decode_b_scale(b_sc_u8, row_safe, variable_rows)
    p0 = _decode_i8x4(
        w_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, b_sc, 31, variable_rows, needs_w2
    )
    x_off = lb.to(gl.int64) * 32 + g_u32
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs64(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe, bit_align,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):  # fmt: skip
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    if variable_rows:
        meta0 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(0, g_loc, step_bits, num_wide_steps, bit_align, 64, 64),
            0,
        )
        fw0, r0_0, d1_0, d2_0, d3_0 = None, None, None, None, None
        pair_off = None
        w_idx = row_wb + (b_start + half[None, :]) * wpb + (meta0 >> 25).to(gl.int32)
    else:
        off0_1d, fw0, r0_0, d1_0, d2_0, d3_0 = gluon_subtile_meta_shfl(
            0, g_loc, step_bits, num_wide_steps, block_k=64, block_size=64
        )
        meta0 = None
        pair_off = (half * wpb + off0_1d)[None, :]
        w_idx = (row_bscale_base + b_start)[:, None] * wpb + pair_off

    m0 = (~is_hi) | (b_start + 1 < b_end)
    xs_0 = gl.minimum(b_start + half, b_end - 1)
    b_sc_u8 = gl.load(
        b_scale_ptr + row_bscale_base[:, None] + xs_0[None, :],
        mask=m0[None, :],
        other=0,
    )
    w_cur = _load_bs_word(
        bs_u32_ptr, w_idx, row_safe, m0[None, :], rem_full_words, tail_word,
        variable_rows, True, has_tail_bytes,
    )  # fmt: skip

    for blk in range(b_start, b_end, 2):
        lane_m = (~is_hi) | (blk + 1 < b_end)
        has_nxt = blk + 2 < b_end
        nxt_blk = gl.minimum(blk + 2, b_end - 1)
        nxt_m = has_nxt & ((~is_hi) | (blk + 3 < b_end))
        if variable_rows:
            w_idx = w_idx + 2 * wpb
            w_nxt_idx = w_idx
        else:
            w_nxt_idx = (row_bscale_base + nxt_blk)[:, None] * wpb + pair_off
        b_sc = _decode_b_scale(b_sc_u8, row_safe, variable_rows)
        p0 = _decode_i8x4(
            w_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, b_sc, 0x101F, variable_rows, needs_w2
        )
        w_cur = _load_bs_word(
            bs_u32_ptr, w_nxt_idx, row_safe, nxt_m[None, :], rem_full_words, tail_word,
            variable_rows, True, has_tail_bytes,
        )  # fmt: skip
        b_sc_u8 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(nxt_blk + half, b_end - 1)[None, :],
            mask=nxt_m[None, :],
            other=0,
        )
        x_off = blk.to(gl.int64) * 16 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, lane_m, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs192(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):  # fmt: skip
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    if variable_rows:
        blk_wb = row_wb + b_start * wpb
        meta0 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(0, g_u32, step_bits, num_wide_steps, bit_align, 128, 192),
            0,
        )
        m1_lo = gluon_pack_subtile_meta_shfl(
            2, g_loc, step_bits, num_wide_steps, bit_align, 64, 192
        )
        m1_hi = gluon_pack_subtile_meta_shfl(
            0, g_loc, step_bits, num_wide_steps, bit_align, 64, 192
        )
        meta1 = gl.where(row_safe, gl.where(is_hi[None, :], m1_hi, m1_lo), 0)
        meta2 = gl.where(
            row_safe,
            gluon_pack_subtile_meta_shfl(
                0, g_u32, step_bits, num_wide_steps, bit_align, 128, 192, k_offset=64
            ),
            0,
        )
        fw0, r0_0, d1_0, d2_0, d3_0 = None, None, None, None, None
        fw1, r0_1, d1_1, d2_1, d3_1 = None, None, None, None, None
        fw2, r0_2, d1_2, d2_2, d3_2 = None, None, None, None, None
        w0_off, w1_off, w2_off = None, None, None
        w0_init_idx = blk_wb + (meta0 >> 25).to(gl.int32)
        w1_init_idx = blk_wb + gl.where(
            is_hi[None, :], wpb + (meta1 >> 25).to(gl.int32), (meta1 >> 25).to(gl.int32)
        )
    else:
        blk_wb = 0
        off0_1d, fw0, r0_0, d1_0, d2_0, d3_0 = gluon_subtile_meta_shfl(
            0, g_u32, step_bits, num_wide_steps, block_k=128, block_size=192
        )
        o1_lo, fw1_lo, r1_lo, d11_lo, d21_lo, d31_lo = gluon_subtile_meta_shfl(
            2, g_loc, step_bits, num_wide_steps, block_k=64, block_size=192
        )
        o1_hi, fw1_hi, r1_hi, d11_hi, d21_hi, d31_hi = gluon_subtile_meta_shfl(
            0, g_loc, step_bits, num_wide_steps, block_k=64, block_size=192
        )
        fw1 = gl.where(is_hi, fw1_hi, fw1_lo)
        r0_1 = gl.where(is_hi, r1_hi, r1_lo)
        d1_1 = gl.where(is_hi, d11_hi, d11_lo)
        d2_1 = gl.where(is_hi, d21_hi, d21_lo)
        d3_1 = gl.where(is_hi, d31_hi, d31_lo)
        off2_rel, fw2, r0_2, d1_2, d2_2, d3_2 = gluon_subtile_meta_shfl(
            0, g_u32, step_bits, num_wide_steps, block_k=128, block_size=192, k_offset=64
        )
        meta0, meta1, meta2 = None, None, None
        w0_off = off0_1d[None, :]
        w1_off = gl.where(is_hi, wpb + o1_hi, o1_lo)[None, :]
        w2_off = (wpb + off2_rel)[None, :]
        blk0_wb = (row_bscale_base + b_start)[:, None] * wpb
        w0_init_idx = blk0_wb + w0_off
        w1_init_idx = blk0_wb + w1_off

    has_b1_0 = b_start + 1 < b_end
    w0_cur = _load_bs_word(
        bs_u32_ptr, w0_init_idx, row_safe, True, rem_full_words, tail_word,
        variable_rows, False, has_tail_bytes,
    )  # fmt: skip
    w1_cur = _load_bs_word(
        bs_u32_ptr, w1_init_idx, row_safe, ((~is_hi) | has_b1_0)[None, :], rem_full_words,
        tail_word, variable_rows, True, has_tail_bytes,
    )  # fmt: skip

    for blk in range(b_start, b_end, 2):
        bsc0 = _decode_b_scale(
            gl.load(b_scale_ptr + (row_bscale_base + blk)[:, None] + zero_bs_col),
            row_safe,
            variable_rows,
        )
        p0 = _decode_i8x4(
            w0_cur, meta0, fw0, r0_0, d1_0, d2_0, d3_0, zero_b, bsc0, 31, variable_rows, needs_w2
        )
        has_nxt = blk + 2 < b_end
        nxt_blk = gl.minimum(blk + 2, b_end - 1)
        if variable_rows:
            nxt_wb = blk_wb + 2 * wpb
            w0_nxt_idx = nxt_wb + (meta0 >> 25).to(gl.int32)
            w2_idx = blk_wb + wpb + (meta2 >> 25).to(gl.int32)
            blk_wb = nxt_wb
        else:
            cur_wb = (row_bscale_base + blk)[:, None] * wpb
            nxt_wb = (row_bscale_base + nxt_blk)[:, None] * wpb
            w0_nxt_idx = nxt_wb + w0_off
            w2_idx = cur_wb + w2_off
        w0_cur = _load_bs_word(
            bs_u32_ptr, w0_nxt_idx, row_safe, has_nxt, rem_full_words, tail_word,
            variable_rows, True, has_tail_bytes,
        )  # fmt: skip
        x_base = blk.to(gl.int64) * 48 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_base, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

        has_b1 = blk + 1 < b_end
        blk1 = gl.minimum(blk + 1, b_end - 1)
        bsc1 = _decode_b_scale(
            gl.load(
                b_scale_ptr + (row_bscale_base + blk1)[:, None] + zero_bs_col,
                mask=has_b1,
                other=0,
            ),
            row_safe,
            variable_rows,
        )
        bsc_h = gl.where(is_hi[None, :], bsc1, bsc0)
        w2 = _load_bs_word(
            bs_u32_ptr, w2_idx, row_safe, has_b1, rem_full_words, tail_word,
            variable_rows, True, has_tail_bytes,
        )  # fmt: skip
        p1 = _decode_i8x4(
            w1_cur, meta1, fw1, r0_1, d1_1, d2_1, d3_1, zero_b, bsc_h, 0x101F, variable_rows,
            needs_w2,
        )  # fmt: skip
        if variable_rows:
            w1_nxt_idx = blk_wb + gl.where(
                is_hi[None, :], wpb + (meta1 >> 25).to(gl.int32), (meta1 >> 25).to(gl.int32)
            )
        else:
            w1_nxt_idx = (row_bscale_base + nxt_blk)[:, None] * wpb + w1_off
        w1_cur = _load_bs_word(
            bs_u32_ptr, w1_nxt_idx, row_safe, (has_nxt & ((~is_hi) | (blk + 3 < b_end)))[None, :],
            rem_full_words, tail_word, variable_rows, True, has_tail_bytes,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_base + 32,
            (~is_hi) | has_b1, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

        p2 = _decode_i8x4(
            w2, meta2, fw2, r0_2, d1_2, d2_2, d3_2, zero_b, bsc1, 31, variable_rows, needs_w2
        )
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p2, x_u32_ptr, x_base + 64, has_b1,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def dp4a_w8a8_gemv_accumulate(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
):  # fmt: skip
    """Run SM12x zero-SMEM Gluon ``dp4a`` W8A8 GEMV loop for ``block_size`` in 64..256."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    if block_size == 64:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _loop_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe, bit_align,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, needs_w2, has_tail_bytes,
        )  # fmt: skip
    elif block_size == 128:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _loop_bs128(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, needs_w2, has_tail_bytes,
        )  # fmt: skip
    elif block_size == 192:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _loop_bs192(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, needs_w2, has_tail_bytes,
        )  # fmt: skip
    else:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _loop_bs256(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, zero_bs_col, row_wb, wpb, row_safe, bit_align,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, needs_w2, has_tail_bytes,
        )  # fmt: skip
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


__all__ = [
    "dp4a_w8a8_gemv_accumulate",
    "gluon_load_tail_word",
]
