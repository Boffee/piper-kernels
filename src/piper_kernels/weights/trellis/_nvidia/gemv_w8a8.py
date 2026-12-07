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
    gl_gdc_wait,
    gluon_load_bs_word,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    ptx_dp4a_s32,
    ptx_shfl_decode_v2_4w_packed,
)

_load_bs_word = gluon_load_bs_word


@gluon.jit
def _dp4a_row(acc, p_w, x_u32_ptr, x_row, x_base_i64, x_mask, zero_b, has_mask: gl.constexpr):
    per_row: gl.constexpr = isinstance(x_row, gl.tensor) and len(x_row.shape) == 2
    x_off = x_row + (x_base_i64[None, :] if per_row else x_base_i64)
    if has_mask:
        mask = (x_mask[None, :] & (zero_b == 0)) if per_row else x_mask
        xv = gl.load(x_u32_ptr + x_off, mask=mask, other=0)
    else:
        xv = gl.load(x_u32_ptr + x_off)
    return ptx_dp4a_s32(p_w, xv if per_row else (xv[None, :] + zero_b), acc)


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
    acc0 = _dp4a_row(acc0, p_w, x_u32_ptr, x_row0, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 2:
        acc1 = _dp4a_row(acc1, p_w, x_u32_ptr, x_row1, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 3:
        acc2 = _dp4a_row(acc2, p_w, x_u32_ptr, x_row2, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 4:
        acc3 = _dp4a_row(acc3, p_w, x_u32_ptr, x_row3, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 5:
        acc4 = _dp4a_row(acc4, p_w, x_u32_ptr, x_row4, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 6:
        acc5 = _dp4a_row(acc5, p_w, x_u32_ptr, x_row5, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 7:
        acc6 = _dp4a_row(acc6, p_w, x_u32_ptr, x_row6, x_base_i64, x_mask, zero_b, has_mask)
    if block_m >= 8:
        acc7 = _dp4a_row(acc7, p_w, x_u32_ptr, x_row7, x_base_i64, x_mask, zero_b, has_mask)
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _step_whole_2stage(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wc, sc, next_wi, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, meta0, meta1,
    g_u32, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
):  # fmt: skip
    x_stride: gl.constexpr = block_size // 4
    mx = gluon_prep_mb_dp4a(sc, row_safe_1d)
    mb_x4 = mx[:, None] + zero_b
    x_off = cur_blk.to(gl.int64) * x_stride + g_u32
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mb_x4, 31)
    if block_size == 256:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
        p_tail = ptx_shfl_decode_v2_4w_packed(wc, meta1, mb_x4, 31)
        x_tail = x_off + 32
    else:
        p_tail = p0
        x_tail = x_off
    w_out, s_out = wc, sc
    if do_prefetch:
        w_out = _load_bs_word(bs_u32_ptr, next_wi, True, False)
        s_out = gl.load(b_scale_ptr + row_bscale_base + cur_blk + 2)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p_tail, x_u32_ptr, x_tail, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w_out, s_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_whole_2stage(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Two-stage whole-block GEMV loop for ``block_size == 128`` or ``256`` (``wpb <= 32``)."""
    is_bs256: gl.constexpr = block_size == 256
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(
            0, g_u32, step_bits, wpb, 128, block_size, whole_block=is_bs256
        ),
        0,
    )
    meta1 = (
        gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(1, g_u32, step_bits, wpb, 128, 256, whole_block=True),
            0,
        )
        if is_bs256
        else meta0
    )
    off = (meta0 >> 20).to(gl.int32)
    wi0 = row_wb + b_start * wpb + off

    n_blks = b_end - b_start
    if n_blks == 1:
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        if pdl_wait:
            gl_gdc_wait()
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_whole_2stage(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi0, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
            row_safe_1d, meta0, meta1, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_size, block_m, False,
        )  # fmt: skip
    else:
        wi = wi0 + wpb
        w0 = _load_bs_word(bs_u32_ptr, wi0, True, False)
        s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
        w1 = _load_bs_word(bs_u32_ptr, wi, True, False)
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)
        if pdl_wait:
            gl_gdc_wait()

        for blk in range(b_start, b_end - 3, 2):
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0 = _step_whole_2stage(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_size, block_m, True,
            )  # fmt: skip
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1 = _step_whole_2stage(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1, s1, wi, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_size, block_m, True,
            )  # fmt: skip

        if (n_blks & 1) == 1:
            wi = wi + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w2, s2 = _step_whole_2stage(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0, s0, wi, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_size, block_m, True,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_whole_2stage(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0 if j == 0 else w1, s0 if j == 0 else s1, wi, b_end - 2 + j,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base,
                row_safe_1d, meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_size, block_m, False,
            )  # fmt: skip

    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_sub2(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Two-subtile ``block_size == 256`` loop (covers rates up to 6.0 bpw / ``wpb <= 48``)."""
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, wpb, 128, 256),
        0,
    )
    meta1 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(1, g_u32, step_bits, wpb, 128, 256),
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
    if pdl_wait:
        gl_gdc_wait()

    for blk in range(b_start, b_end - 1):
        nb = blk + 1
        w_idx0 = w_idx0 + wpb
        w_idx1 = w_idx1 + wpb
        mb_x4_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
        mb_x4 = mb_x4_1d[:, None] + zero_b
        p0 = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, 31)
        w_cur = _load_bs_word(bs_u32_ptr, w_idx0, True, False)
        b_sc_u8 = gl.load(b_scale_ptr + row_bscale_base + nb)
        x_off0 = blk.to(gl.int64) * 64 + g_u32
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip
        p1 = ptx_shfl_decode_v2_4w_packed(w_nxt, meta1, mb_x4, 31)
        w_nxt = _load_bs_word(bs_u32_ptr, w_idx1, True, False)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True,
            zero_b, x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
        )  # fmt: skip

    lb = b_end - 1
    mb_x4_1d = gluon_prep_mb_dp4a(b_sc_u8, row_safe_1d)
    mb_x4 = mb_x4_1d[:, None] + zero_b
    x_off0 = lb.to(gl.int64) * 64 + g_u32
    p0 = ptx_shfl_decode_v2_4w_packed(w_cur, meta0, mb_x4, 31)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off0, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = ptx_shfl_decode_v2_4w_packed(w_nxt, meta1, mb_x4, 31)
    return _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off0 + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip


@gluon.jit
def _load_bscale(b_scale_ptr, offset, mask, masked: gl.constexpr):
    """Load block scale, skipping predicate masking when invalid rows are pre-clamped."""
    if masked:
        return gl.load(b_scale_ptr + offset, mask=mask, other=0)
    return gl.load(b_scale_ptr + offset)


@gluon.jit
def _step_bs256_unified(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    wa, wb, sc, next_wi0, next_wi1, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
    meta0, meta1, g_u32, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    do_prefetch: gl.constexpr,
    masked_loads: gl.constexpr,
):  # fmt: skip
    """One pipelined step of ``_loop_bs256_unified_2stage`` with optional 2-block-ahead prefetch."""
    mb_x4 = gluon_prep_mb_dp4a(sc, row_safe_1d)[:, None] + zero_b
    x_off = cur_blk.to(gl.int64) * 64 + g_u32
    w_sub1 = gl.where(is_whole, wa, wb)
    p0 = ptx_shfl_decode_v2_4w_packed(wa, meta0, mb_x4, 31)
    wa_out, wb_out, sc_out = wa, wb, sc
    if do_prefetch:
        wa_out = _load_bs_word(
            bs_u32_ptr, next_wi0, row_safe_2d if masked_loads else True, masked_loads
        )
        sc_out = _load_bscale(b_scale_ptr, row_bscale_base + cur_blk + 2, row_safe_1d, masked_loads)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p0, x_u32_ptr, x_off, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    p1 = ptx_shfl_decode_v2_4w_packed(w_sub1, meta1, mb_x4, 31)
    if do_prefetch:
        wb_out = _load_bs_word(bs_u32_ptr, next_wi1, need_sub1, True)
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _dp4a_subtile(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, p1, x_u32_ptr, x_off + 32, True, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7, block_m, False,
    )  # fmt: skip
    if do_prefetch:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, wa_out, wb_out, sc_out
    else:
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _drain_bs256_unified_pair(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    fa, fb, fs, sa, sb, ss, wi0, wi1, first_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
    meta0, meta1, g_u32, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    block_m: gl.constexpr,
    masked_loads: gl.constexpr,
):  # fmt: skip
    """Drain the final two prefetched blocks of ``_loop_bs256_unified_2stage`` without rotation."""
    for j in gl.static_range(2):
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _step_bs256_unified(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            fa if j == 0 else sa, fb if j == 0 else sb, fs if j == 0 else ss,
            wi0, wi1, first_blk + j,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
            meta0, meta1, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, False, masked_loads,
        )  # fmt: skip
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _loop_bs256_unified_2stage(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    ping_pong: gl.constexpr = False,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Per-row predicated 2-stage ``bs=256`` loop avoiding CTA-wide ``gl.max(wpb)`` barriers."""
    # Keep masked loads on the compact 1-step path (down_fused) to hold SM12x maxnreg=64 at 0
    # spills across two inlined passes; single-pass ping-pong uses unmasked clamped loads.
    masked_loads: gl.constexpr = not ping_pong
    is_whole = wpb <= 32
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, wpb, 128, 256, whole_block=is_whole),
        0,
    )
    meta1 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(1, g_u32, step_bits, wpb, 128, 256, whole_block=is_whole),
        0,
    )
    need_sub1 = row_safe_2d & (~is_whole)
    blk_wb = row_wb + b_start * wpb
    wi0 = blk_wb + (meta0 >> 20).to(gl.int32)
    wi1 = blk_wb + (meta1 >> 20).to(gl.int32)

    s0 = _load_bscale(b_scale_ptr, row_bscale_base + b_start, row_safe_1d, masked_loads)
    w0a = _load_bs_word(bs_u32_ptr, wi0, row_safe_2d if masked_loads else True, masked_loads)
    w0b = _load_bs_word(bs_u32_ptr, wi1, need_sub1, True)
    if b_end - b_start == 1:
        if pdl_wait:
            gl_gdc_wait()
        return _step_bs256_unified(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            w0a, w0b, s0, wi0, wi1, b_start,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
            meta0, meta1, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, False, masked_loads,
        )  # fmt: skip

    wi0, wi1 = wi0 + wpb, wi1 + wpb
    s1 = _load_bscale(b_scale_ptr, row_bscale_base + b_start + 1, row_safe_1d, masked_loads)
    w1a = _load_bs_word(bs_u32_ptr, wi0, row_safe_2d if masked_loads else True, masked_loads)
    w1b = _load_bs_word(bs_u32_ptr, wi1, need_sub1, True)
    if pdl_wait:
        gl_gdc_wait()
    if ping_pong:
        for blk in range(b_start, b_end - 3, 2):
            wi0, wi1 = wi0 + wpb, wi1 + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0a, w0b, s0 = _step_bs256_unified(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0a, w0b, s0, wi0, wi1, blk,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
                meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, masked_loads,
            )  # fmt: skip
            wi0, wi1 = wi0 + wpb, wi1 + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w1a, w1b, s1 = _step_bs256_unified(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1a, w1b, s1, wi0, wi1, blk + 1,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
                meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, masked_loads,
            )  # fmt: skip
        # Separate odd/even drain avoids rotating 6 live regs (0 spills at maxnreg=64 on SM12x).
        if ((b_end - b_start) & 1) == 1:
            wi0, wi1 = wi0 + wpb, wi1 + wpb
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, w0a, w0b, s0 = _step_bs256_unified(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w0a, w0b, s0, wi0, wi1, b_end - 3,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
                meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, True, masked_loads,
            )  # fmt: skip
            return _drain_bs256_unified_pair(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                w1a, w1b, s1, w0a, w0b, s0, wi0, wi1, b_end - 2,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
                meta0, meta1, g_u32, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                block_m, masked_loads,
            )  # fmt: skip
        return _drain_bs256_unified_pair(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            w0a, w0b, s0, w1a, w1b, s1, wi0, wi1, b_end - 2,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
            meta0, meta1, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, masked_loads,
        )  # fmt: skip

    for blk in range(b_start, b_end - 2):
        wi0, wi1 = wi0 + wpb, wi1 + wpb
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, wna, wnb, sn = _step_bs256_unified(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            w0a, w0b, s0, wi0, wi1, blk,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
            meta0, meta1, g_u32, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            block_m, True, masked_loads,
        )  # fmt: skip
        w0a, w0b, s0, w1a, w1b, s1 = w1a, w1b, s1, wna, wnb, sn
    return _drain_bs256_unified_pair(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
        w0a, w0b, s0, w1a, w1b, s1, wi0, wi1, b_end - 2,
        bs_u32_ptr, b_scale_ptr, x_u32_ptr,
        row_bscale_base, row_safe_1d, row_safe_2d, need_sub1, is_whole,
        meta0, meta1, g_u32, zero_b,
        x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
        block_m, masked_loads,
    )  # fmt: skip


@gluon.jit
def _loop_bs256(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    single_warp: gl.constexpr,
    unified_bs256: gl.constexpr = False,
    ping_pong_bs256: gl.constexpr = False,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Dispatch ``bs=256`` to unified 2-stage, whole-block 2-stage (``wpb <= 32``), or sub2."""
    if unified_bs256:
        return _loop_bs256_unified_2stage(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, ping_pong_bs256, pdl_wait,
        )  # fmt: skip
    if single_warp:
        if gl.max(wpb) <= 32:
            res = _loop_whole_2stage(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
                g_u32, step_bits, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, 256, block_m, pdl_wait,
            )  # fmt: skip
        else:
            res = _loop_bs256_sub2(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
                g_u32, step_bits, zero_b,
                x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
                b_start, b_end, block_m, pdl_wait,
            )  # fmt: skip
    else:
        res = _loop_bs256_sub2(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, pdl_wait,
        )  # fmt: skip
    return res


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
    mb_x4 = gluon_prep_mb_dp4a(sc, row_safe_2d)
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mb_x4, 0x101F)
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
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_m: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Two-stage half-warp pair ``block_size == 64`` GEMV loop (4 blocks in flight)."""
    half = g_u32 >> 4
    g_loc = g_u32 & 15
    is_hi = half == 1
    meta0 = gl.where(
        row_safe_2d,
        gluon_pack_subtile_meta_v2_shfl(0, g_loc, step_bits, wpb, 64, 64),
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
        if pdl_wait:
            gl_gdc_wait()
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
        if pdl_wait:
            gl_gdc_wait()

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
def dp4a_w8a8_gemv_accumulate(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
    g_u32, step_bits, zero_b,
    x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
    b_start, b_end,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    single_warp: gl.constexpr = True,
    unified_bs256: gl.constexpr = False,
    ping_pong_bs256: gl.constexpr = False,
    pdl_wait: gl.constexpr = False,
):  # fmt: skip
    """Run SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV loop for ``block_size`` in 64/128/256."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    if block_size == 64:
        res = _loop_bs64(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_2d,
            g_u32, step_bits, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, pdl_wait,
        )  # fmt: skip
    elif block_size == 128:
        res = _loop_whole_2stage(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, 128, block_m, pdl_wait,
        )  # fmt: skip
    else:
        res = _loop_bs256(
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d,
            g_u32, step_bits, zero_b,
            x_row0, x_row1, x_row2, x_row3, x_row4, x_row5, x_row6, x_row7,
            b_start, b_end, block_m, single_warp, unified_bs256, ping_pong_bs256, pdl_wait,
        )  # fmt: skip
    return res


__all__ = ["dp4a_w8a8_gemv_accumulate"]
