"""Shared NVIDIA SM80+ Gluon ``dp4a`` W8A8 GEMV decode and MAC loops for Trellis v4."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportOptionalOperand=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import gdc_wait

from .isa import (
    gluon_load_bs_pair_u32,
    gluon_load_bs_word,
    gluon_load_x_pair_u32,
    gluon_pack_bs256_meta_v2_shfl,
    gluon_pack_subtile_meta_v2_shfl,
    gluon_prep_mb_dp4a,
    ptx_dp4a_s32,
    ptx_shfl_decode_v2_4w_packed,
    ptx_shfl_decode_v2_8w,
)


@gluon.jit
def _broadcast_warp_x(xv, zero_b, zero_b3, per_warp: gl.constexpr, per_row: gl.constexpr):
    if per_warp:
        res = gl.reshape(xv[:, None, :] + zero_b3, zero_b.shape)
    elif per_row:
        res = xv
    else:
        res = xv[None, :] + zero_b
    return res


@gluon.jit
def _dp4a_row(
    acc, p0, p1, x_u32_ptr, x_off, x_mask, zero_b, zero_b3,
    is_pair: gl.constexpr, has_mask: gl.constexpr,
    per_warp: gl.constexpr, per_row: gl.constexpr,
):  # fmt: skip
    if is_pair:
        x0, x1 = gluon_load_x_pair_u32(x_u32_ptr, x_off)
        acc = ptx_dp4a_s32(p0, _broadcast_warp_x(x0, zero_b, zero_b3, per_warp, per_row), acc)
        return ptx_dp4a_s32(p1, _broadcast_warp_x(x1, zero_b, zero_b3, per_warp, per_row), acc)
    if has_mask:
        xv = gl.load(x_u32_ptr + x_off, mask=x_mask, other=0)
    else:
        xv = gl.load(x_u32_ptr + x_off)
    return ptx_dp4a_s32(p0, _broadcast_warp_x(xv, zero_b, zero_b3, per_warp, per_row), acc)


@gluon.jit
def _dp4a_subtile(
    accs, p0, p1, x_u32_ptr, x_base_i64, x_mask, zero_b, x_rows,
    block_m: gl.constexpr, is_pair: gl.constexpr, has_mask: gl.constexpr,
    x_row_stride=0,
):  # fmt: skip
    x_row0 = x_rows[0]
    per_row: gl.constexpr = isinstance(x_row0, gl.tensor) and len(x_row0.shape) == 2
    per_warp: gl.constexpr = per_row and (x_row0.shape[0] < zero_b.shape[0])
    contiguous_m: gl.constexpr = len(x_rows) == 1 and block_m > 1
    if per_warp:
        warps_k: gl.constexpr = x_row0.shape[0]
        rpw: gl.constexpr = zero_b.shape[0] // warps_k
        k_u32: gl.constexpr = zero_b.shape[1]
        b3_layout: gl.constexpr = gl.BlockedLayout(
            [1, rpw, 1], [1, 1, k_u32], [warps_k, 1, 1], [2, 1, 0]
        )
        x2_layout: gl.constexpr = gl.SliceLayout(1, b3_layout)
        zero_b3 = gl.zeros([warps_k, rpw, k_u32], gl.uint32, layout=b3_layout)
        x_lane = gl.convert_layout(x_base_i64, gl.SliceLayout(0, x2_layout))[None, :]
        eff_mask = (
            gl.convert_layout(x_mask, gl.SliceLayout(0, x2_layout))[None, :]
            & (gl.zeros([warps_k, k_u32], gl.uint32, layout=x2_layout) == 0)
            if has_mask
            else True
        )
    else:
        zero_b3 = zero_b
        x_lane = x_base_i64[None, :] if per_row else x_base_i64
        eff_mask = ((x_mask[None, :] & (zero_b == 0)) if per_row else x_mask) if has_mask else True

    out = ()
    x_off = x_row0 + x_lane
    for i in gl.static_range(block_m):
        if (not contiguous_m) and i > 0:
            x_off = x_rows[i] + x_lane
        out += (
            _dp4a_row(
                accs[i], p0, p1, x_u32_ptr, x_off, eff_mask, zero_b, zero_b3,
                is_pair, has_mask, per_warp, per_row,
            ),
        )  # fmt: skip
        if contiguous_m and i + 1 < block_m:
            x_off = x_off + x_row_stride
    return out


@gluon.jit
def _load_whole_bs(bs_u32_ptr, wi, is_256: gl.constexpr, split_bs_pair: gl.constexpr = False):
    if is_256:
        return gluon_load_bs_pair_u32(bs_u32_ptr, wi, split_u32=split_bs_pair)
    w = gluon_load_bs_word(bs_u32_ptr, wi, True, False)
    return w, w


@gluon.jit
def _step_whole(
    accs, we, wo, sc, next_wi, cur_blk,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
    block_size: gl.constexpr, block_m: gl.constexpr, win64: gl.constexpr,
    do_prefetch: gl.constexpr, split_bs_pair: gl.constexpr = False,
    x_row_stride=0,
):  # fmt: skip
    """One pipelined whole-block step for ``block_size`` in ``{128, 256}``."""
    is_256: gl.constexpr = block_size == 256
    mb_x4 = gluon_prep_mb_dp4a(sc, row_safe_1d)[:, None] + zero_b
    x_off = (
        cur_blk.to(gl.int64) * 64 + (g_u32.to(gl.int64) << 1)
        if is_256
        else cur_blk.to(gl.int64) * 32 + g_u32
    )
    if is_256:
        p0, p1 = ptx_shfl_decode_v2_8w(we, wo, meta, sb_2d, mb_x4, win64=win64)
    else:
        p0 = ptx_shfl_decode_v2_4w_packed(we, meta, mb_x4, 31)
        p1 = p0
    we_out, wo_out, s_out = we, wo, sc
    if do_prefetch:
        we_out, wo_out = _load_whole_bs(bs_u32_ptr, next_wi, is_256, split_bs_pair)
        s_out = gl.load(b_scale_ptr + row_bscale_base + cur_blk + 2)
    accs = _dp4a_subtile(
        accs, p0, p1, x_u32_ptr, x_off, True, zero_b, x_rows, block_m, is_256, False,
        x_row_stride=x_row_stride,
    )  # fmt: skip
    if do_prefetch:
        return accs, we_out, wo_out, s_out
    else:
        return accs


@gluon.jit
def _loop_whole_short(
    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, wi, wpb, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows, b_start,
    block_size: gl.constexpr, block_m: gl.constexpr, win64: gl.constexpr,
    pdl_wait: gl.constexpr, split_bs_pair: gl.constexpr, static_bpr: gl.constexpr,
    x_row_stride=0,
):  # fmt: skip
    """Straight-line short-K ``static_bpr in {1, 2}`` whole-block path (~32-64 regs)."""
    gl.static_assert((static_bpr == 1) | (static_bpr == 2))
    is_256: gl.constexpr = block_size == 256
    s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    we0, wo0 = _load_whole_bs(bs_u32_ptr, wi, is_256, split_bs_pair)
    if static_bpr == 2:
        s1 = gl.load(b_scale_ptr + row_bscale_base + b_start + 1)
        we1, wo1 = _load_whole_bs(bs_u32_ptr, wi + wpb, is_256, split_bs_pair)
    else:
        s1, we1, wo1 = s0, we0, wo0
    gdc_wait(pdl_wait)
    accs = _step_whole(
        accs, we0, wo0, s0, wi, b_start,
        bs_u32_ptr, b_scale_ptr, x_u32_ptr,
        row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
        block_size, block_m, win64, False, split_bs_pair, x_row_stride=x_row_stride,
    )  # fmt: skip
    if static_bpr == 2:
        accs = _step_whole(
            accs, we1, wo1, s1, wi, b_start + 1,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
            block_size, block_m, win64, False, split_bs_pair, x_row_stride=x_row_stride,
        )  # fmt: skip
    return accs


@gluon.jit
def _loop_whole(
    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits, zero_b, x_rows,
    b_start, b_end,
    block_size: gl.constexpr, block_m: gl.constexpr, win64: gl.constexpr,
    pdl_wait: gl.constexpr = False, split_bs_pair: gl.constexpr = False,
    static_bpr: gl.constexpr = 0,
    x_row_stride=0,
):  # fmt: skip
    """Unified 2-stage whole-block GEMV loop for ``block_size`` in ``{128, 256}`` (1..6 bpw)."""
    is_256: gl.constexpr = block_size == 256
    if is_256:
        g2d = g_u32[None, :].to(gl.uint32) + zero_b
        w_off = gl.minimum(g2d << 1, gl.maximum(wpb - 2, 0).to(gl.uint32)).to(gl.int32)
        meta = gl.where(
            row_safe_2d,
            gluon_pack_bs256_meta_v2_shfl(g_u32, step_bits, wpb, win64=win64),
            0,
        )
        sb_2d = zero_b if win64 else (step_bits[:, None].to(gl.uint32) + zero_b)
    else:
        meta = gl.where(
            row_safe_2d,
            gluon_pack_subtile_meta_v2_shfl(0, g_u32, step_bits, wpb, 128, 128),
            0,
        )
        w_off = (meta >> 20).to(gl.int32)
        sb_2d = zero_b
    wi = row_wb + b_start * wpb + w_off

    if static_bpr >= 1:
        return _loop_whole_short(
            accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, wi, wpb, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
            b_start, block_size, block_m, win64, pdl_wait, split_bs_pair, static_bpr,
            x_row_stride=x_row_stride,
        )  # fmt: skip

    n_blks = b_end - b_start
    s0 = gl.load(b_scale_ptr + row_bscale_base + b_start)
    we0, wo0 = _load_whole_bs(bs_u32_ptr, wi, is_256, split_bs_pair)
    wi = gl.where(n_blks >= 2, wi + wpb, wi)
    s1 = gl.load(b_scale_ptr + row_bscale_base + gl.minimum(b_start + 1, b_end - 1))
    we1, wo1 = _load_whole_bs(bs_u32_ptr, wi, is_256, split_bs_pair)
    gdc_wait(pdl_wait)

    for blk in range(b_start, b_end - 3, 2):
        wi = wi + wpb
        accs, we0, wo0, s0 = _step_whole(
            accs, we0, wo0, s0, wi, blk,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
            block_size, block_m, win64, True, split_bs_pair, x_row_stride=x_row_stride,
        )  # fmt: skip
        wi = wi + wpb
        accs, we1, wo1, s1 = _step_whole(
            accs, we1, wo1, s1, wi, blk + 1,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
            block_size, block_m, win64, True, split_bs_pair, x_row_stride=x_row_stride,
        )  # fmt: skip

    # Compact 1-step epilogue drains the final 1, 2 (even), or 3 (odd) blocks (keeps cubin in L1I).
    rem_count = gl.where(n_blks == 1, 1, 2 + (n_blks & 1))
    rem_base = b_end - rem_count
    for r in range(rem_count):
        if r == 0:
            ce, co, cs = we0, wo0, s0
        elif r == 1:
            ce, co, cs = we1, wo1, s1
        else:
            ce, co = _load_whole_bs(bs_u32_ptr, wi + wpb, is_256, split_bs_pair)
            cs = gl.load(b_scale_ptr + row_bscale_base + b_end - 1)
        accs = _step_whole(
            accs, ce, co, cs, wi, rem_base + r,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_safe_1d, meta, sb_2d, g_u32, zero_b, x_rows,
            block_size, block_m, win64, False, split_bs_pair, x_row_stride=x_row_stride,
        )  # fmt: skip
    return accs


@gluon.jit
def _step_bs64(
    accs, wc, sc, next_wi, cur_blk, b_end, cur_mask,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, half, is_hi, row_safe_2d, meta0, g_u32, zero_b, x_rows,
    block_m: gl.constexpr, do_prefetch: gl.constexpr,
    has_next_mask: gl.constexpr, has_cur_mask: gl.constexpr,
    x_row_stride=0,
):  # fmt: skip
    mb_x4 = gluon_prep_mb_dp4a(sc, row_safe_2d)
    p0 = ptx_shfl_decode_v2_4w_packed(wc, meta0, mb_x4, 0x101F)
    w_out, s_out = wc, sc
    if do_prefetch:
        if has_next_mask:
            next_mask = (~is_hi) | (cur_blk + 5 < b_end)
            w_out = gluon_load_bs_word(bs_u32_ptr, next_wi, next_mask[None, :], True)
            s_out = gl.load(
                b_scale_ptr
                + row_bscale_base[:, None]
                + gl.minimum(cur_blk + 4 + half, b_end - 1)[None, :],
                mask=next_mask[None, :],
                other=0,
            )
        else:
            w_out = gluon_load_bs_word(bs_u32_ptr, next_wi, True, False)
            s_out = gl.load(b_scale_ptr + row_bscale_base[:, None] + (cur_blk + 4 + half)[None, :])
    accs = _dp4a_subtile(
        accs, p0, p0, x_u32_ptr, cur_blk.to(gl.int64) * 16 + g_u32, cur_mask, zero_b, x_rows,
        block_m, False, has_cur_mask, x_row_stride=x_row_stride,
    )  # fmt: skip
    if do_prefetch:
        return accs, w_out, s_out
    else:
        return accs


@gluon.jit
def _loop_bs64(
    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_2d, g_u32, step_bits, zero_b, x_rows,
    b_start, b_end,
    block_m: gl.constexpr, pdl_wait: gl.constexpr = False,
    x_row_stride=0,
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
        w0 = gluon_load_bs_word(bs_u32_ptr, wi0, m0[None, :], True)
        gdc_wait(pdl_wait)
        accs = _step_bs64(
            accs, w0, s0, wi0, b_start, b_end, m0,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
            row_safe_2d, meta0, g_u32, zero_b, x_rows, block_m, False, False, True,
            x_row_stride=x_row_stride,
        )  # fmt: skip
    else:
        b1 = b_start + 2
        m1 = (~is_hi) | (b1 + 1 < b_end)
        wi = wi0 + 2 * wpb
        s0 = gl.load(b_scale_ptr + row_bscale_base[:, None] + (b_start + half)[None, :])
        w0 = gluon_load_bs_word(bs_u32_ptr, wi0, True, False)
        s1 = gl.load(
            b_scale_ptr + row_bscale_base[:, None] + gl.minimum(b1 + half, b_end - 1)[None, :],
            mask=m1[None, :],
            other=0,
        )
        w1 = gluon_load_bs_word(bs_u32_ptr, wi, m1[None, :], True)
        gdc_wait(pdl_wait)

        for p in range(0, n_pairs - 3, 2):
            blk0 = b_start + 2 * p
            wi = wi + 2 * wpb
            accs, w0, s0 = _step_bs64(
                accs, w0, s0, wi, blk0, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b, x_rows, block_m, True, False, False,
                x_row_stride=x_row_stride,
            )  # fmt: skip
            wi = wi + 2 * wpb
            accs, w1, s1 = _step_bs64(
                accs, w1, s1, wi, blk0 + 2, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b, x_rows, block_m, True, True, False,
                x_row_stride=x_row_stride,
            )  # fmt: skip

        if (n_pairs & 1) == 1:
            blk_m3 = b_start + 2 * (n_pairs - 3)
            wi = wi + 2 * wpb
            accs, w2, s2 = _step_bs64(
                accs, w0, s0, wi, blk_m3, b_end, True,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b, x_rows, block_m, True, True, False,
                x_row_stride=x_row_stride,
            )  # fmt: skip
            w0, s0, w1, s1 = w1, s1, w2, s2

        for j in gl.static_range(2):
            blk_d = b_start + 2 * (n_pairs - 2 + j)
            md = (~is_hi) | (blk_d + 1 < b_end)
            accs = _step_bs64(
                accs, w0 if j == 0 else w1, s0 if j == 0 else s1, wi, blk_d, b_end, md,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr, row_bscale_base, half, is_hi,
                row_safe_2d, meta0, g_u32, zero_b, x_rows, block_m, False, False, True,
                x_row_stride=x_row_stride,
            )  # fmt: skip

    return accs


@gluon.jit
def dp4a_w8a8_gemv_accumulate(
    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits, zero_b, x_rows,
    b_start, b_end,
    block_size: gl.constexpr, block_m: gl.constexpr, cta_win64=False,
    pdl_wait: gl.constexpr = False, split_bs_pair: gl.constexpr = False,
    static_bpr: gl.constexpr = 0,
    x_row_stride=0,
):  # fmt: skip
    """Run SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV loop for ``block_size`` in 64/128/256."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    if block_size == 64:
        res = _loop_bs64(
            accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_2d, g_u32, step_bits, zero_b, x_rows,
            b_start, b_end, block_m, pdl_wait, x_row_stride=x_row_stride,
        )  # fmt: skip
    elif block_size == 128:
        res = _loop_whole(
            accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits, zero_b,
            x_rows, b_start, b_end, 128, block_m, False, pdl_wait, False, static_bpr,
            x_row_stride=x_row_stride,
        )  # fmt: skip
    else:
        dynamic_win64: gl.constexpr = isinstance(cta_win64, gl.tensor)
        if dynamic_win64:
            if cta_win64:
                res = _loop_whole(
                    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits,
                    zero_b, x_rows, b_start, b_end, 256, block_m, True, pdl_wait, split_bs_pair,
                    static_bpr, x_row_stride=x_row_stride,
                )  # fmt: skip
            else:
                res = _loop_whole(
                    accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits,
                    zero_b, x_rows, b_start, b_end, 256, block_m, False, pdl_wait, split_bs_pair,
                    static_bpr, x_row_stride=x_row_stride,
                )  # fmt: skip
        else:
            res = _loop_whole(
                accs, bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32, step_bits, zero_b,
                x_rows, b_start, b_end, 256, block_m, cta_win64, pdl_wait, split_bs_pair,
                static_bpr, x_row_stride=x_row_stride,
            )  # fmt: skip
    return res


__all__ = ["dp4a_w8a8_gemv_accumulate"]
