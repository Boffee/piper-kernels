"""Shared NVIDIA SM80+ Gluon ``dp4a`` W8A8 GEMV decode and MAC loops for Trellis v4."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalOperand=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .isa import (
    gluon_load_bs_word,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    ptx_dp4a_s32,
    ptx_shfl_decode_v2_4w_packed,
)

_load_bs_word = gluon_load_bs_word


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
def _step_bs256_whole(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, next_wi, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, meta0, meta1,
    g_u32, zero_b, zero_b_i32,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    mx, bi = gluon_prep_mb_dp4a(sc, row_safe_1d)
    mb_x4 = mx[:, None] + zero_b
    bias = bi[:, None] + zero_b_i32
    x_off = cur_blk.to(gl.int64) * 64 + g_u32
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mb_x4, bias, 31)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = ptx_shfl_decode_v2_4w_packed(wc, meta1, mb_x4, bias, 31)
    w_out, s_out = wc, sc
    if do_prefetch:
        w_out = _load_bs_word(bs_u32_ptr, next_wi, True, False)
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
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    """Whole-block 2-stage ``block_size == 256, wpb <= 32`` (``<= 4.0 bpw``) GEMV loop."""
    zero_b_i32 = zero_b.to(gl.int32)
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
    off = (meta0 >> 20).to(gl.int32)
    wi0 = row_wb + b_start * wpb + off

    n_blks = b_end - b_start
    if n_blks == 1:
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs256_whole(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi0, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
            row_safe_1d, meta0, meta1, g_u32, zero_b, zero_b_i32,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
    else:
        wi = wi0 + wpb
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = _load_bs_word(bs_u32_ptr, wi, True, False)
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)

        for blk in range(b_start, b_end - 3, 2):
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1, wi, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, wi, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_sub2(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    """Two-subtile ``block_size == 256`` loop (covers rates up to 6.0 bpw / ``wpb <= 48``)."""
    zero_b_i32 = zero_b.to(gl.int32)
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
    off0 = (meta0 >> 20).to(gl.int32)
    off1 = (meta1 >> 20).to(gl.int32)
    blk_wb = row_wb + b_start * wpb
    w_idx0 = blk_wb + off0
    w_idx1 = blk_wb + off1

    b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    w_cur = _load_bs_word(bs_u32_ptr, w_idx0, True, False)
    w_nxt = _load_bs_word(bs_u32_ptr, w_idx1, True, False)

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        w_idx0 = w_idx0 + wpb
        w_idx1 = w_idx1 + wpb
        mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
        mb_x4 = mb_x4_1d[:, None] + zero_b
        bias = bias_1d[:, None] + zero_b_i32
        p0 = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, bias, 31)
        w_cur = _load_bs_word(bs_u32_ptr, w_idx0, True, False)
        b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + nb)
        x_off0 = blk.to(gl.int64) * 64 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
        p1 = ptx_shfl_decode_v2_4w_packed(w_nxt, meta1, mb_x4, bias, 31)
        w_nxt = _load_bs_word(bs_u32_ptr, w_idx1, True, False)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

    lb = b_end - 1
    mb_x4_1d, bias_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    bias = bias_1d[:, None] + zero_b_i32
    x_off0 = lb.to(gl.int64) * 64 + g_u32
    p0 = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, bias, 31)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = ptx_shfl_decode_v2_4w_packed(w_nxt, meta1, mb_x4, bias, 31)
    return _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip


@gluon.jit
def _loop_bs256(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    single_warp: gl.constexpr,
):  # fmt: skip
    """Dispatch ``bs=256`` to whole-block 2-stage if ``single_warp`` and ``wpb <= 32`` else sub2."""
    if single_warp:
        if gl.max(wpb) <= 32:
            res = _loop_bs256_whole(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
                g_u32, step_bits, num_wide_steps, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, block_m,
            )  # fmt: skip
        else:
            res = _loop_bs256_sub2(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
                g_u32, step_bits, num_wide_steps, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, block_m,
            )  # fmt: skip
    else:
        res = _loop_bs256_sub2(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m,
        )  # fmt: skip
    return res


@gluon.jit
def _step_bs128(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, next_wi, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    mx, bi = gluon_prep_mb_dp4a(sc, row_safe_1d)
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mx[:, None] + zero_b, bi[:, None] + zero_b_i32, 31)
    w_out, s_out = wc, sc
    if do_prefetch:
        w_out = _load_bs_word(bs_u32_ptr, next_wi, True, False)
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
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    """Two-stage whole-block ``block_size == 128`` GEMV loop."""
    zero_b_i32 = zero_b.to(gl.int32)
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, num_wide_steps, wpb, 128, 128),
        0,
    )
    off0 = (meta0 >> 20).to(gl.int32)
    wi0 = row_wb + b_start * wpb + off0

    n_blks = b_end - b_start
    if n_blks == 1:
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs128(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi0, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
            row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
    else:
        wi = wi0 + wpb
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = _load_bs_word(bs_u32_ptr, wi, True, False)
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)

        for blk in range(b_start, b_end - 3, 2):
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1, wi, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs128(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, wi, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, g_u32, zero_b, zero_b_i32,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _step_bs64(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, next_wi, cur_blk, b_end, cur_mask,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, half, is_hi, row_safe_2d, meta0, g_u32, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
    has_next_mask: gl.constexpr,
    has_cur_mask: gl.constexpr,
):  # fmt: skip
    mb_x4, bias = gluon_prep_mb_dp4a(sc, row_safe_2d)
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mb_x4, bias, 0x101F)
    w_out, s_out = wc, sc
    if do_prefetch:
        if has_next_mask:
            next_mask = (~is_hi) | (cur_blk + 5 < b_end)
            w_out = _load_bs_word(bs_u32_ptr, next_wi, next_mask[None, :], True)
            s_out = gl.load(
                b_scale_ptr
                + row_bscale_base[:, None]
                + gl.minimum(cur_blk + 4 + half, b_end - 1)[None, :],
                mask=next_mask[None, :],
                other=0,
            )
        else:
            w_out = _load_bs_word(bs_u32_ptr, next_wi, True, False)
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
    row_bscale_base, row_wb, wpb, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    """Two-stage half-warp pair ``block_size == 64`` GEMV loop (4 blocks in flight)."""
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(0, g_loc, step_bits, num_wide_steps, wpb, 64, 64),
        0,
    )
    pair_off = (half[None, :] * wpb) + (meta0 >> 20).to(gl.int32)
    wi0 = row_wb + b_start * wpb + pair_off

    n_pairs = (b_end - b_start + 1) // 2
    if n_pairs == 1:
        m0 = (~is_hi) | (b_start + 1 < b_end)
        s0 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(b_start + half, b_end - 1)[None, :],
            mask=m0[None, :],
            other=0,
        )
        w0 = _load_bs_word(bs_u32_ptr, wi0, m0[None, :], True)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            w0, s0, wi0, b_start, b_end, m0,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
            row_safe_2d, meta0, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, False, False, True,
        )  # fmt: skip
    else:
        b1 = b_start + 2
        m1 = (~is_hi) | (b1 + 1 < b_end)
        wi = wi0 + 2 * wpb
        s0 = gl.load(b_scale_ptr + row_bscale_base[:, None] + (b_start + half)[None, :])
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s1 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(b1 + half, b_end - 1)[None, :],
            mask=m1[None, :],
            other=0,
        )
        w1 = _load_bs_word(bs_u32_ptr, wi, m1[None, :], True)

        for p in range(0, n_pairs - 3, 2):
            blk0 = b_start + 2 * p
            wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi, blk0, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, False, False,
            )  # fmt: skip
            wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1, s1, wi, blk0 + 2, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, True, False,
            )  # fmt: skip

        if (n_pairs & 1) == 1:
            blk_m3 = b_start + 2 * (n_pairs - 3)
            wi = wi + 2 * wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0, s0, wi, blk_m3, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, True, False,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            blk_d = b_start + 2 * (n_pairs - 2 + j)
            md = (~is_hi) | (blk_d + 1 < b_end)
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs64(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, wi, blk_d, b_end, md,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, False, False, True,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs192(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
):  # fmt: skip
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    zero_b_i32 = zero_b.to(gl.int32)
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
    w0_init_idx = blk_wb + (meta0 >> 20).to(gl.int32)
    w1_init_idx = blk_wb + gl.where(
        is_hi[None, :], wpb + (meta1 >> 20).to(gl.int32), (meta1 >> 20).to(gl.int32)
    )

    has_b1_0 = b_start + 1 < b_end
    w0_cur = _load_bs_word(bs_u32_ptr, w0_init_idx, True, False)
    w1_cur = _load_bs_word(bs_u32_ptr, w1_init_idx, ((~is_hi) | has_b1_0)[None, :], True)

    for blk in range(b_start, b_end, 2):
        mb_x4_0, bias_0 = gluon_prep_mb_dp4a(
            gl.load(b_scale_ptr + row_bscale_base + blk), row_safe_1d
        )
        p0 = ptx_shfl_decode_v2_4w_packed(
            w0_cur, meta0, mb_x4_0[:, None] + zero_b, bias_0[:, None] + zero_b_i32, 31
        )
        has_nxt = blk + 2 < b_end
        nxt_wb = blk_wb + 2 * wpb
        w0_nxt_idx = nxt_wb + (meta0 >> 20).to(gl.int32)
        w2_idx = blk_wb + wpb + (meta2 >> 20).to(gl.int32)
        blk_wb = nxt_wb
        w0_cur = _load_bs_word(bs_u32_ptr, w0_nxt_idx, has_nxt, True)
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
        )
        mb_x4_h = gl.where(is_hi[None, :], mb_x4_1[:, None], mb_x4_0[:, None]) + zero_b
        bias_h = gl.where(is_hi[None, :], bias_1[:, None], bias_0[:, None]) + zero_b_i32
        w2 = _load_bs_word(bs_u32_ptr, w2_idx, has_b1, True)
        p1 = ptx_shfl_decode_v2_4w_packed(w1_cur, meta1, mb_x4_h, bias_h, 0x101F)
        w1_nxt_idx = blk_wb + gl.where(
            is_hi[None, :], wpb + (meta1 >> 20).to(gl.int32), (meta1 >> 20).to(gl.int32)
        )
        w1_nxt_m = (has_nxt & ((~is_hi) | (blk + 3 < b_end)))[None, :]
        w1_cur = _load_bs_word(bs_u32_ptr, w1_nxt_idx, w1_nxt_m, True)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_base + 32,
            (~is_hi) | has_b1, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, True,
        )  # fmt: skip

        p2 = ptx_shfl_decode_v2_4w_packed(
            w2, meta2, mb_x4_1[:, None] + zero_b, bias_1[:, None] + zero_b_i32, 31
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
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, num_wide_steps, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    single_warp: gl.constexpr = True,
):  # fmt: skip
    """Run SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV loop for ``block_size`` in 64..256."""
    gl.static_assert(
        (block_size == 64) | (block_size == 128) | (block_size == 192) | (block_size == 256)
    )
    if block_size == 64:
        res = _loop_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_2d,
            g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m,
        )  # fmt: skip
    elif block_size == 128:
        res = _loop_bs128(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m,
        )  # fmt: skip
    elif block_size == 192:
        res = _loop_bs192(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m,
        )  # fmt: skip
    else:
        res = _loop_bs256(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, num_wide_steps, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, single_warp,
        )  # fmt: skip
    return res


__all__ = ["dp4a_w8a8_gemv_accumulate"]
