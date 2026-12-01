"""Shared NVIDIA SM12x Gluon ``dp4a`` W8A8 GEMV decode and MAC loops for Trellis v4."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalOperand=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .isa import (
    gluon_load_bs_word,
    gluon_load_tail_word,
    gluon_onewin_meta_v2_shfl,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    gluon_subtile_meta_v2_shfl,
    ptx_dp4a_s32,
    ptx_shfl_decode_v2_4w,
    ptx_shfl_decode_v2_4w_packed,
    ptx_shfl_decode_v2_8w_onewin,
)

_load_bs_word = gluon_load_bs_word


@gluon.jit
def _decode_i8x4(
    w_lane,
    meta,
    fw0,
    fw1,
    r0,
    d1,
    zero_b,
    mb_x4,
    bias,
    shfl_c: gl.constexpr,
    variable_rows: gl.constexpr,
):
    """Decode two V=2 18-bit states into four packed Fix8+Rnd ``int8`` weights per lane."""
    if variable_rows:
        res = ptx_shfl_decode_v2_4w_packed(w_lane, meta, mb_x4, bias, shfl_c)
    else:
        res = ptx_shfl_decode_v2_4w(
            w_lane,
            fw0[None, :] + zero_b,
            fw1[None, :] + zero_b,
            r0[None, :] + zero_b,
            d1[None, :] + zero_b,
            mb_x4,
            bias,
            shfl_c,
        )
    return res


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
def _dp4a_row_pair64(acc, p0, p1, x_u64_ptr, x_off64, zero_b):
    x64 = gl.load(x_u64_ptr + x_off64)
    acc = ptx_dp4a_s32(p0, x64.to(gl.uint32)[None, :] + zero_b, acc)
    return ptx_dp4a_s32(p1, (x64 >> 32).to(gl.uint32)[None, :] + zero_b, acc)


@gluon.jit
def _dp4a_subtile_pair64(
    acc0,
    acc1,
    acc2,
    acc3,
    acc4,
    acc5,
    acc6,
    acc7,
    p0,
    p1,
    x_u64_ptr,
    x_base64,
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
):
    acc0 = _dp4a_row_pair64(acc0, p0, p1, x_u64_ptr, (x_row0 >> 1) + x_base64, zero_b)
    if block_m >= 2:
        acc1 = _dp4a_row_pair64(acc1, p0, p1, x_u64_ptr, (x_row1 >> 1) + x_base64, zero_b)
    if block_m >= 3:
        acc2 = _dp4a_row_pair64(acc2, p0, p1, x_u64_ptr, (x_row2 >> 1) + x_base64, zero_b)
    if block_m >= 4:
        acc3 = _dp4a_row_pair64(acc3, p0, p1, x_u64_ptr, (x_row3 >> 1) + x_base64, zero_b)
    if block_m >= 5:
        acc4 = _dp4a_row_pair64(acc4, p0, p1, x_u64_ptr, (x_row4 >> 1) + x_base64, zero_b)
    if block_m >= 6:
        acc5 = _dp4a_row_pair64(acc5, p0, p1, x_u64_ptr, (x_row5 >> 1) + x_base64, zero_b)
    if block_m >= 7:
        acc6 = _dp4a_row_pair64(acc6, p0, p1, x_u64_ptr, (x_row6 >> 1) + x_base64, zero_b)
    if block_m >= 8:
        acc7 = _dp4a_row_pair64(acc7, p0, p1, x_u64_ptr, (x_row7 >> 1) + x_base64, zero_b)
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _step_onewin(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u64_ptr,
    row_bscale_base, wpb, off, fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    mx, bi = gluon_prep_mb_dp4a(sc, True, False)
    p0, p1 = ptx_shfl_decode_v2_8w_onewin(
        wc, fw0, fw1, r0, d123, mx[:, None] + zero_b, bi[:, None] + zero_b_i32
    )
    w_out, s_out = wc, sc
    if do_prefetch:
        w_out = gl.load(
            bs_u32_ptr + (row_bscale_base + cur_blk + 2)[:, None] * wpb + off,
            eviction_policy="evict_first",
        )
        s_out = gl.load(b_scale_ptr + row_bscale_base + cur_blk + 2)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile_pair64(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, p1, x_u64_ptr,
        cur_blk.to(gl.int64) * 32 + g_u32, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w_out, s_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_onewin(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, wpb, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    """Uniform ``block_size == 256, <= 2.25 bpw`` 2-stage 4-state ``one_win`` loop."""
    off_1d, fw0_1d, fw1_1d, r0_1d, d123_1d = gluon_onewin_meta_v2_shfl(
        g_u32, step_bits, num_wide_steps, wpb
    )
    fw0 = fw0_1d[None, :] + zero_b
    fw1 = fw1_1d[None, :] + zero_b
    r0 = r0_1d[None, :] + zero_b
    d123 = d123_1d[None, :] + zero_b
    zero_b_i32 = zero_b.to(gl.int32)
    off = off_1d[None, :]
    x_u64_ptr = x_u32_ptr.to(gl.pointer_type(gl.uint64))
    n_blks = b_end - b_start

    if n_blks == 1:
        w0 = gl.load(
            bs_u32_ptr + (row_bscale_base + b_start)[:, None] * wpb + off,
            eviction_policy="evict_first",
        )
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_onewin(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, b_start,
            bs_u32_ptr, b_scale_ptr, x_u64_ptr, row_bscale_base, wpb, off,
            fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
    else:
        w0 = gl.load(
            bs_u32_ptr + (row_bscale_base + b_start)[:, None] * wpb + off,
            eviction_policy="evict_first",
        )
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = gl.load(
            bs_u32_ptr + (row_bscale_base + b_start + 1)[:, None] * wpb + off,
            eviction_policy="evict_first",
        )
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)

        for blk in range(b_start, b_end - 3, 2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_onewin(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, blk,
                bs_u32_ptr, b_scale_ptr, x_u64_ptr, row_bscale_base, wpb, off,
                fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_onewin(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u64_ptr, row_bscale_base, wpb, off,
                fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_onewin(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u64_ptr, row_bscale_base, wpb, off,
                fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_onewin(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u64_ptr, row_bscale_base, wpb, off,
                fw0, fw1, r0, d123, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _step_bs256_whole(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, wi_or_off, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, meta0, meta1,
    fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1,
    g_u32, zero_b, zero_b_i32,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    mx, bi = gluon_prep_mb_dp4a(sc, row_safe_1d, variable_rows)
    mb_x4 = mx[:, None] + zero_b
    bias = bi[:, None] + zero_b_i32
    x_off = cur_blk.to(gl.int64) * 64 + g_u32
    p0 = _decode_i8x4(wc, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b, mb_x4, bias, 31, variable_rows)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = _decode_i8x4(wc, meta1, fw0_1, fw1_1, r0_1, d1_1, zero_b, mb_x4, bias, 31, variable_rows)
    w_out, s_out = wc, sc
    if do_prefetch:
        next_wi = (
            wi_or_off
            if variable_rows
            else (row_bscale_base + cur_blk + 2)[:, None] * wpb + wi_or_off
        )
        w_out = _load_bs_word(
            bs_u32_ptr, next_wi, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s_out = gl.load(b_scale_ptr + row_bscale_base + cur_blk + 2)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w_out, s_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_whole(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):  # fmt: skip
    """Whole-block 2-stage ``block_size == 256, wpb <= 32`` (``<= 4.0 bpw``) GEMV loop."""
    zero_b_i32 = zero_b.to(gl.int32)
    if variable_rows:
        meta0 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(
                0, g_u32, step_bits, num_wide_steps, wpb, 128, 256, whole_block=True
            ),
            0,
        )
        meta1 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(
                1, g_u32, step_bits, num_wide_steps, wpb, 128, 256, whole_block=True
            ),
            0,
        )
        fw0_0, fw1_0, r0_0, d1_0 = None, None, None, None
        fw0_1, fw1_1, r0_1, d1_1 = None, None, None, None
        off = (meta0 >> 20).to(gl.int32)
        wi0 = row_wb + b_start * wpb + off
    else:
        off_1d, fw0_0, fw1_0, r0_0, d1_0 = gluon_subtile_meta_v2_shfl(
            0, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=256, whole_block=True
        )
        _off1, fw0_1, fw1_1, r0_1, d1_1 = gluon_subtile_meta_v2_shfl(
            1, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=256, whole_block=True
        )
        meta0, meta1 = None, None
        off = off_1d[None, :]
        wi0 = (row_bscale_base + b_start)[:, None] * wpb + off

    n_blks = b_end - b_start
    if n_blks == 1:
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs256_whole(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, off, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
            row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word, meta0, meta1,
            fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1, g_u32, zero_b, zero_b_i32,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, variable_rows, has_tail_bytes, has_align, False,
        )  # fmt: skip
    else:
        wi = wi0 + wpb
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = _load_bs_word(
            bs_u32_ptr, wi, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)

        for blk in range(b_start, b_end - 3, 2):
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else off, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word, meta0, meta1,
                fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1, s1, wi if variable_rows else off, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word, meta0, meta1,
                fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else off, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word, meta0, meta1,
                fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, off, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word, meta0, meta1,
                fw0_0, fw1_0, r0_0, d1_0, fw0_1, fw1_1, r0_1, d1_1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_sub2(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):  # fmt: skip
    """Two-subtile ``block_size == 256`` loop (covers rates up to 6.0 bpw / ``wpb <= 48``)."""
    zero_b_i32 = zero_b.to(gl.int32)
    if variable_rows:
        meta0 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, num_wide_steps, wpb, 128, 256),
            0,
        )
        meta1 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(1, g_u32, step_bits, num_wide_steps, wpb, 128, 256),
            0,
        )
        fw0_0, fw1_0, r0_0, d1_0 = None, None, None, None
        fw0_1, fw1_1, r0_1, d1_1 = None, None, None, None
        off0 = (meta0 >> 20).to(gl.int32)
        off1 = (meta1 >> 20).to(gl.int32)
        blk_wb = row_wb + b_start * wpb
        w_idx0 = blk_wb + off0
        w_idx1 = blk_wb + off1
    else:
        off0_1d, fw0_0, fw1_0, r0_0, d1_0 = gluon_subtile_meta_v2_shfl(
            0, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=256
        )
        off1_1d, fw0_1, fw1_1, r0_1, d1_1 = gluon_subtile_meta_v2_shfl(
            1, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=256
        )
        meta0, meta1 = None, None
        off0 = off0_1d[None, :]
        off1 = off1_1d[None, :]
        blk_wb0 = (row_bscale_base + b_start)[:, None] * wpb
        w_idx0 = blk_wb0 + off0
        w_idx1 = blk_wb0 + off1

    b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    w_cur = _load_bs_word(
        bs_u32_ptr, w_idx0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
        variable_rows, False, has_tail_bytes, has_align,
    )  # fmt: skip
    w_nxt = _load_bs_word(
        bs_u32_ptr, w_idx1, row_safe_2d, True, rem_full_words, tail_word, align_bits,
        variable_rows, False, has_tail_bytes, has_align,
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
        mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d, variable_rows)
        mb_x4 = mb_x4_1d[:, None] + zero_b
        bias = bias_1d[:, None] + zero_b_i32
        p0 = _decode_i8x4(
            w_cur, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b, mb_x4, bias, 31, variable_rows
        )
        w_cur = _load_bs_word(
            bs_u32_ptr, w_idx0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + nb)
        x_off0 = blk.to(gl.int64) * 64 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
        p1 = _decode_i8x4(
            w_nxt, meta1, fw0_1, fw1_1, r0_1, d1_1, zero_b, mb_x4, bias, 31, variable_rows
        )
        w_nxt = _load_bs_word(
            bs_u32_ptr, w_idx1, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

    lb = b_end - 1
    mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d, variable_rows)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    bias = bias_1d[:, None] + zero_b_i32
    x_off0 = lb.to(gl.int64) * 64 + g_u32
    p0 = _decode_i8x4(
        w_cur, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b, mb_x4, bias, 31, variable_rows
    )
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = _decode_i8x4(
        w_nxt, meta1, fw0_1, fw1_1, r0_1, d1_1, zero_b, mb_x4, bias, 31, variable_rows
    )
    return _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip


@gluon.jit
def _loop_bs256(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
    single_warp: gl.constexpr,
    whole_blk: gl.constexpr,
):  # fmt: skip
    """Dispatch ``bs=256`` to whole-block 2-stage when ``wpb <= 32`` (<= 4 bpw), else 2-subtile."""
    if (not variable_rows) and whole_blk:
        res = _loop_bs256_whole(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, False, has_tail_bytes, has_align,
        )  # fmt: skip
    elif variable_rows and single_warp:
        if gl.max(wpb) <= 32:
            res = _loop_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
                rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, block_m, True, has_tail_bytes, has_align,
            )  # fmt: skip
        else:
            res = _loop_bs256_sub2(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
                rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, block_m, True, has_tail_bytes, has_align,
            )  # fmt: skip
    else:
        res = _loop_bs256_sub2(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, has_tail_bytes, has_align,
        )  # fmt: skip
    return res


@gluon.jit
def _step_bs128(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, wi_or_off, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    mx, bi = gluon_prep_mb_dp4a(sc, row_safe_1d, variable_rows)
    p0 = _decode_i8x4(
        wc, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b,
        mx[:, None] + zero_b, bi[:, None] + zero_b_i32, 31, variable_rows,
    )  # fmt: skip
    w_out, s_out = wc, sc
    if do_prefetch:
        next_wi = (
            wi_or_off
            if variable_rows
            else (row_bscale_base + cur_blk + 2)[:, None] * wpb + wi_or_off
        )
        w_out = _load_bs_word(
            bs_u32_ptr, next_wi, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s_out = gl.load(b_scale_ptr + row_bscale_base + cur_blk + 2)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr,
        cur_blk.to(gl.int64) * 32 + g_u32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w_out, s_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs128(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):  # fmt: skip
    """Two-stage whole-block ``block_size == 128`` GEMV loop."""
    zero_b_i32 = zero_b.to(gl.int32)
    if variable_rows:
        meta0 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, num_wide_steps, wpb, 128, 128),
            0,
        )
        fw0_0, fw1_0, r0_0, d1_0 = None, None, None, None
        off0 = (meta0 >> 20).to(gl.int32)
        wi0 = row_wb + b_start * wpb + off0
    else:
        off0_1d, fw0_0, fw1_0, r0_0, d1_0 = gluon_subtile_meta_v2_shfl(
            0, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=128
        )
        meta0 = None
        off0 = off0_1d[None, :]
        wi0 = (row_bscale_base + b_start)[:, None] * wpb + off0

    n_blks = b_end - b_start
    if n_blks == 1:
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs128(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, off0, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
            row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word,
            meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, variable_rows, has_tail_bytes, has_align, False,
        )  # fmt: skip
    else:
        wi = wi0 + wpb
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = _load_bs_word(
            bs_u32_ptr, wi, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)

        for blk in range(b_start, b_end - 3, 2):
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else off0, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word,
                meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1, s1, wi if variable_rows else off0, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word,
                meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            if variable_rows:
                wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else off0, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word,
                meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, off0, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb,
                row_safe_1d, row_safe_2d, align_bits, rem_full_words, tail_word,
                meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _step_bs64(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, wi_or_off, cur_blk, b_end, cur_mask,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, wpb, half, is_hi, row_safe_2d, align_bits,
    rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0, g_u32, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
    do_prefetch: gl.constexpr,
    has_next_mask: gl.constexpr,
    has_cur_mask: gl.constexpr,
):  # fmt: skip
    mb_x4, bias = gluon_prep_mb_dp4a(sc, row_safe_2d, variable_rows)
    p0 = _decode_i8x4(
        wc, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b, mb_x4, bias, 0x101F, variable_rows
    )
    w_out, s_out = wc, sc
    if do_prefetch:
        next_wi = (
            wi_or_off
            if variable_rows
            else (row_bscale_base + cur_blk + 4)[:, None] * wpb + wi_or_off
        )
        if has_next_mask:
            next_mask = (~is_hi) | (cur_blk + 5 < b_end)
            w_out = _load_bs_word(
                bs_u32_ptr, next_wi, row_safe_2d, next_mask[None, :], rem_full_words, tail_word,
                align_bits, variable_rows, True, has_tail_bytes, has_align,
            )  # fmt: skip
            s_out = gl.load(
                b_scale_ptr
                + row_bscale_base[:, None]
                + gl.minimum(cur_blk + 4 + half, b_end - 1)[None, :],
                mask=next_mask[None, :],
                other=0,
            )
        else:
            w_out = _load_bs_word(
                bs_u32_ptr, next_wi, row_safe_2d, True, rem_full_words, tail_word,
                align_bits, variable_rows, False, has_tail_bytes, has_align,
            )  # fmt: skip
            s_out = gl.load(b_scale_ptr + row_bscale_base[:, None] + (cur_blk + 4 + half)[None, :])
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr,
        cur_blk.to(gl.int64) * 16 + g_u32, cur_mask, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, has_cur_mask,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w_out, s_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs64(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):  # fmt: skip
    """Two-stage half-warp pair ``block_size == 64`` GEMV loop (4 blocks in flight)."""
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    if variable_rows:
        meta0 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(0, g_loc, step_bits, num_wide_steps, wpb, 64, 64),
            0,
        )
        fw0_0, fw1_0, r0_0, d1_0 = None, None, None, None
        pair_off = (half[None, :] * wpb) + (meta0 >> 20).to(gl.int32)
        wi0 = row_wb + b_start * wpb + pair_off
    else:
        off0_1d, fw0_0, fw1_0, r0_0, d1_0 = gluon_subtile_meta_v2_shfl(
            0, g_loc, step_bits, num_wide_steps, wpb, block_k=64, block_size=64
        )
        meta0 = None
        pair_off = (half * wpb + off0_1d)[None, :]
        wi0 = (row_bscale_base + b_start)[:, None] * wpb + pair_off

    n_pairs = (b_end - b_start + 1) // 2
    if n_pairs == 1:
        m0 = (~is_hi) | (b_start + 1 < b_end)
        s0 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(b_start + half, b_end - 1)[None, :],
            mask=m0[None, :],
            other=0,
        )
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, m0[None, :], rem_full_words, tail_word, align_bits,
            variable_rows, True, has_tail_bytes, has_align,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            w0, s0, pair_off, b_start, b_end, m0,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb, half, is_hi,
            row_safe_2d, align_bits, rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0,
            g_u32, zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, variable_rows, has_tail_bytes, has_align, False, False, True,
        )  # fmt: skip
    else:
        b1 = b_start + 2
        m1 = (~is_hi) | (b1 + 1 < b_end)
        wi = wi0 + 2 * wpb
        s0 = gl.load(b_scale_ptr + row_bscale_base[:, None] + (b_start + half)[None, :])
        w0 = _load_bs_word(
            bs_u32_ptr, wi0, row_safe_2d, True, rem_full_words, tail_word, align_bits,
            variable_rows, False, has_tail_bytes, has_align,
        )  # fmt: skip
        s1 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(b1 + half, b_end - 1)[None, :],
            mask=m1[None, :],
            other=0,
        )
        w1 = _load_bs_word(
            bs_u32_ptr, wi, row_safe_2d, m1[None, :], rem_full_words, tail_word, align_bits,
            variable_rows, True, has_tail_bytes, has_align,
        )  # fmt: skip

        for p in range(0, n_pairs - 3, 2):
            blk0 = b_start + 2 * p
            if variable_rows:
                wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else pair_off, blk0, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb, half, is_hi,
                row_safe_2d, align_bits, rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0,
                g_u32, zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True, False, False,
            )  # fmt: skip
            if variable_rows:
                wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1, s1, wi if variable_rows else pair_off, blk0 + 2, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb, half, is_hi,
                row_safe_2d, align_bits, rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0,
                g_u32, zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True, True, False,
            )  # fmt: skip

        if (n_pairs & 1) == 1:
            blk_m3 = b_start + 2 * (n_pairs - 3)
            if variable_rows:
                wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi if variable_rows else pair_off, blk_m3, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb, half, is_hi,
                row_safe_2d, align_bits, rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0,
                g_u32, zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, True, True, False,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            blk_d = b_start + 2 * (n_pairs - 2 + j)
            md = (~is_hi) | (blk_d + 1 < b_end)
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, pair_off, blk_d, b_end, md,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, wpb, half, is_hi,
                row_safe_2d, align_bits, rem_full_words, tail_word, meta0, fw0_0, fw1_0, r0_0, d1_0,
                g_u32, zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, variable_rows, has_tail_bytes, has_align, False, False, True,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs192(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
):  # fmt: skip
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    zero_b_i32 = zero_b.to(gl.int32)
    if variable_rows:
        blk_wb = row_wb + b_start * wpb
        meta0 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, num_wide_steps, wpb, 128, 192),
            0,
        )
        m1_lo = gluon_pack_subtile_meta_v2_shfl(2, g_loc, step_bits, num_wide_steps, wpb, 64, 192)
        m1_hi = gluon_pack_subtile_meta_v2_shfl(0, g_loc, step_bits, num_wide_steps, wpb, 64, 192)
        meta1 = gl.where(row_safe_2d, gl.where(is_hi[None, :], m1_hi, m1_lo), 0)
        meta2 = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(
                0, g_u32, step_bits, num_wide_steps, wpb, 128, 192, k_offset=64
            ),
            0,
        )
        fw0_0, fw1_0, r0_0, d1_0 = None, None, None, None
        fw0_1, fw1_1, r0_1, d1_1 = None, None, None, None
        fw0_2, fw1_2, r0_2, d1_2 = None, None, None, None
        w0_off, w1_off, w2_off = None, None, None
        w0_init_idx = blk_wb + (meta0 >> 20).to(gl.int32)
        w1_init_idx = blk_wb + gl.where(
            is_hi[None, :], wpb + (meta1 >> 20).to(gl.int32), (meta1 >> 20).to(gl.int32)
        )
    else:
        blk_wb = 0
        off0_1d, fw0_0, fw1_0, r0_0, d1_0 = gluon_subtile_meta_v2_shfl(
            0, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=192
        )
        o1_lo, fw0_1_lo, fw1_1_lo, r1_lo, d11_lo = gluon_subtile_meta_v2_shfl(
            2, g_loc, step_bits, num_wide_steps, wpb, block_k=64, block_size=192
        )
        o1_hi, fw0_1_hi, fw1_1_hi, r1_hi, d11_hi = gluon_subtile_meta_v2_shfl(
            0, g_loc, step_bits, num_wide_steps, wpb, block_k=64, block_size=192
        )
        fw0_1 = gl.where(is_hi, fw0_1_hi, fw0_1_lo)
        fw1_1 = gl.where(is_hi, fw1_1_hi, fw1_1_lo)
        r0_1 = gl.where(is_hi, r1_hi, r1_lo)
        d1_1 = gl.where(is_hi, d11_hi, d11_lo)
        off2_rel, fw0_2, fw1_2, r0_2, d1_2 = gluon_subtile_meta_v2_shfl(
            0, g_u32, step_bits, num_wide_steps, wpb, block_k=128, block_size=192, k_offset=64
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
        bs_u32_ptr, w0_init_idx, row_safe_2d, True, rem_full_words, tail_word, align_bits,
        variable_rows, False, has_tail_bytes, has_align,
    )  # fmt: skip
    w1_cur = _load_bs_word(
        bs_u32_ptr, w1_init_idx, row_safe_2d, ((~is_hi) | has_b1_0)[None, :], rem_full_words,
        tail_word, align_bits, variable_rows, True, has_tail_bytes, has_align,
    )  # fmt: skip

    for blk in range(b_start, b_end, 2):
        mb_x4_0, bias_0 = gluon_prep_mb_dp4a(
            gl.load(b_scale_ptr + row_bscale_base + blk), row_safe_1d, variable_rows
        )
        p0 = _decode_i8x4(
            w0_cur, meta0, fw0_0, fw1_0, r0_0, d1_0, zero_b,
            mb_x4_0[:, None] + zero_b, bias_0[:, None] + zero_b_i32, 31, variable_rows,
        )  # fmt: skip
        has_nxt = blk + 2 < b_end
        nxt_blk = gl.minimum(blk + 2, b_end - 1)
        if variable_rows:
            nxt_wb = blk_wb + 2 * wpb
            w0_nxt_idx = nxt_wb + (meta0 >> 20).to(gl.int32)
            w2_idx = blk_wb + wpb + (meta2 >> 20).to(gl.int32)
            blk_wb = nxt_wb
        else:
            cur_wb = (row_bscale_base + blk)[:, None] * wpb
            nxt_wb = (row_bscale_base + nxt_blk)[:, None] * wpb
            w0_nxt_idx = nxt_wb + w0_off
            w2_idx = cur_wb + w2_off
        w0_cur = _load_bs_word(
            bs_u32_ptr, w0_nxt_idx, row_safe_2d, has_nxt, rem_full_words, tail_word, align_bits,
            variable_rows, True, has_tail_bytes, has_align,
        )  # fmt: skip
        x_base = blk.to(gl.int64) * 48 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_base, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

        has_b1 = blk + 1 < b_end
        blk1 = gl.minimum(blk + 1, b_end - 1)
        mb_x4_1, bias_1 = gluon_prep_mb_dp4a(
            gl.load(b_scale_ptr + row_bscale_base + blk1, mask=has_b1, other=0),
            row_safe_1d,
            variable_rows,
        )
        mb_x4_h = gl.where(is_hi[None, :], mb_x4_1[:, None], mb_x4_0[:, None]) + zero_b
        bias_h = gl.where(is_hi[None, :], bias_1[:, None], bias_0[:, None]) + zero_b_i32
        w2 = _load_bs_word(
            bs_u32_ptr, w2_idx, row_safe_2d, has_b1, rem_full_words, tail_word, align_bits,
            variable_rows, True, has_tail_bytes, has_align,
        )  # fmt: skip
        p1 = _decode_i8x4(
            w1_cur, meta1, fw0_1, fw1_1, r0_1, d1_1, zero_b, mb_x4_h, bias_h, 0x101F, variable_rows
        )
        if variable_rows:
            w1_nxt_idx = blk_wb + gl.where(
                is_hi[None, :], wpb + (meta1 >> 20).to(gl.int32), (meta1 >> 20).to(gl.int32)
            )
        else:
            w1_nxt_idx = (row_bscale_base + nxt_blk)[:, None] * wpb + w1_off
        w1_nxt_m = (has_nxt & ((~is_hi) | (blk + 3 < b_end)))[None, :]
        w1_cur = _load_bs_word(
            bs_u32_ptr, w1_nxt_idx, row_safe_2d, w1_nxt_m, rem_full_words, tail_word, align_bits,
            variable_rows, True, has_tail_bytes, has_align,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_base + 32,
            (~is_hi) | has_b1, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

        p2 = _decode_i8x4(
            w2, meta2, fw0_2, fw1_2, r0_2, d1_2, zero_b,
            mb_x4_1[:, None] + zero_b, bias_1[:, None] + zero_b_i32, 31, variable_rows,
        )  # fmt: skip
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p2, x_u32_ptr, x_base + 64, has_b1,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def dp4a_w8a8_gemv_accumulate(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
    rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    variable_rows: gl.constexpr,
    one_win: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    has_align: gl.constexpr,
    single_warp: gl.constexpr = True,
    whole_blk: gl.constexpr = False,
):  # fmt: skip
    """Run SM12x zero-SMEM Gluon ``dp4a`` W8A8 GEMV loop for ``block_size`` in 64..256."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    if block_size == 64:
        res = _loop_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, has_tail_bytes, has_align,
        )  # fmt: skip
    elif block_size == 128:
        res = _loop_bs128(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, has_tail_bytes, has_align,
        )  # fmt: skip
    elif block_size == 192:
        res = _loop_bs192(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, has_tail_bytes, has_align,
        )  # fmt: skip
    elif (not variable_rows) and (not has_tail_bytes) and (not has_align) and one_win:
        res = _loop_bs256_onewin(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, wpb, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m,
        )  # fmt: skip
    else:
        res = _loop_bs256(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, align_bits,
            rem_full_words, tail_word, g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, variable_rows, has_tail_bytes, has_align, single_warp,
            whole_blk,
        )  # fmt: skip
    return res


__all__ = [
    "dp4a_w8a8_gemv_accumulate",
    "gluon_load_tail_word",
]
