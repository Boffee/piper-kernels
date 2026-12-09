"""Shared RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Trellis v4 GEMV loop."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import BLOCK_SCALE_MASK
from .isa import (
    gluon_bpermute1_1src,
    gluon_bpermute2_1src,
    gluon_bpermute4_2src,
    gluon_decode_v2_4w_int8,
    gluon_decode_v2_8w_int8,
    gluon_dot4_i32_i8,
    gluon_unpack2_states_18,
    gluon_unpack4_states_18_w128,
    gluon_unpack4_states_18_win64,
)

_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)


@gluon.jit
def _gluon_splitk_bounds(total_blocks, pid_k, split_k, is_splitk: gl.constexpr):
    """Return balanced Split-K block interval ``[blk_start, blk_end)`` for ``pid_k``."""
    if not is_splitk:
        return gl.full((), 0, gl.int32), total_blocks
    base = total_blocks // split_k
    rem = total_blocks % split_k
    start = pid_k * base + gl.minimum(pid_k, rem)
    end = start + base + gl.where(pid_k < rem, 1, 0)
    return start, end


@gluon.jit
def gluon_step_bits_v2_2(
    first_step,
    step_bits,
    wpb,
    block_size: gl.constexpr,
    exact_full: gl.constexpr,
    single_b32: gl.constexpr,
):
    """Compute circular ``ds_bpermute_b32`` addresses and LE bit offsets for 2 V=2 states."""
    num_steps: gl.constexpr = block_size // 2
    s0 = first_step if exact_full else gl.minimum(first_step, num_steps - 1)
    sb0 = s0 * step_bits
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    fw0 = (sb0 >> 5).to(gl.uint32)
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, gl.zeros_like(fw0))
    rel0 = (sb0 & 31).to(gl.uint32)
    d1 = gl.zeros_like(rel0) + step_bits.to(gl.uint32)
    is_odd = (fw0 & 1) != 0
    if single_b32:
        addr_e = fw0 << 2
        addr_o = fw1 << 2
    else:
        # wpb is always even in b64 mode (block_size == 256, width_bytes % 16 == 0):
        # Even fw0: w0=we[fw0>>1], w1=wo[fw0>>1].
        # Odd fw0:  w0=wo[fw0>>1], w1=we[fw1>>1] (wraps cleanly to we[0]=W[0]).
        addr_e = gl.where(is_odd, fw1 >> 1, fw0 >> 1) << 2
        addr_o = (fw0 >> 1) << 2
    return addr_e, addr_o, is_odd, rel0, d1


@gluon.jit
def _step_bits_v2_4(first_step, step_bits, wpb):
    """Compute circular ``ds_bpermute_b32`` addresses for 4 V=2 states in one 64-bit window."""
    sb0 = first_step * step_bits
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    fw0 = (sb0 >> 5).to(gl.uint32)
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, gl.zeros_like(fw0))
    rel0 = (sb0 & 31).to(gl.uint32)
    z = gl.zeros_like(rel0)
    sb_u = step_bits.to(gl.uint32)
    return fw0 << 2, fw1 << 2, rel0, z + sb_u, z + (sb_u << 1), z + sb_u * 3


@gluon.jit
def _load_block_fast(bs_u32_ptr, blk_word, lane_off, single_b32: gl.constexpr):
    """Branchless unmasked coalesced wave32 block load into ``(w_even, w_odd)``."""
    if single_b32:
        w = gl.load(bs_u32_ptr + blk_word + lane_off, eviction_policy="evict_first")
        return w, w
    pair_ptr = (bs_u32_ptr + blk_word + lane_off).to(gl.pointer_type(gl.uint64))
    w01 = gl.load(pair_ptr, eviction_policy="evict_first")
    return w01.to(gl.uint32), (w01 >> 32).to(gl.uint32)


@gluon.jit
def _load_x_row(
    xq_u32_ptr,
    m_i,
    b64,
    k_u32,
    t,
    num_groups: gl.constexpr,
    two_groups: gl.constexpr,
    exact_full: gl.constexpr,
    nw: gl.constexpr = 1,
):
    """Load 1 (``bs<=128``) or 2 (``bs>128``) packed 4xINT8 activation words per lane."""
    if two_groups:
        xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
        x64 = gl.load(xq_u64 + m_i * (k_u32 >> 1) + b64 * 32 + t)
        x64 = x64[None, :] if nw > 1 else x64
        return x64.to(gl.uint32), (x64 >> 32).to(gl.uint32)
    if exact_full:
        xa = gl.load(xq_u32_ptr + m_i * k_u32 + b64 * 32 + t)
        xa = xa[None, :] if nw > 1 else xa
        return xa, xa
    xa = gl.load(xq_u32_ptr + m_i * k_u32 + b64 * num_groups + t, mask=t < num_groups, other=0)
    xa = xa[None, :] if nw > 1 else xa
    return xa, xa


@gluon.jit
def _load_bscale(bscale_u8_ptr, idx, z_u8, nw: gl.constexpr = 1):
    """Load scalar (``nw == 1``) or ``(nw, 32)`` broadcast (``nw > 1``) uint8 block scale."""
    sc = gl.load(bscale_u8_ptr + idx)
    return (sc[:, None] + z_u8) if nw > 1 else sc


@gluon.jit
def gluon_decode_row_groups(
    we,
    wo,
    sc_u8,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    d2_a,
    d3_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
    two_groups: gl.constexpr,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
):
    """Route words via ``ds_bpermute_b32`` and decode 1 or 2 packed 4xINT8 V=2 weight words."""
    mb = (sc_u8 & _SCALE_MASK_GL).to(gl.int32)
    mb_x4 = (mb * 0x01010101).to(gl.uint32)
    if not two_groups:
        w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
        s0, s1 = gluon_unpack2_states_18(w0, w1, r0_a, d1_a)
        p = gluon_decode_v2_4w_int8(s0, s1, mb_x4)
        return p, p

    if w128:
        w1 = gluon_bpermute1_1src(we, lo_a)
        s0, s1, s2, s3 = gluon_unpack4_states_18_w128(we, w1)
        return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb_x4)

    if win64:
        w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
        s0, s1, s2, s3 = gluon_unpack4_states_18_win64(w0, w1, r0_a, d1_a, d2_a, d3_a)
        return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb_x4)

    ea, oa, eb, ob = gluon_bpermute4_2src(we, wo, le_a, lo_a, le_b, lo_b)
    w0a = gl.where(odd_a, oa, ea)
    w1a = gl.where(odd_a, ea, oa)
    w0b = gl.where(odd_b, ob, eb)
    w1b = gl.where(odd_b, eb, ob)
    s0, s1 = gluon_unpack2_states_18(w0a, w1a, r0_a, d1_a)
    s2, s3 = gluon_unpack2_states_18(w0b, w1b, r0_b, d1_b)
    return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb_x4)


@gluon.jit
def _accum_m(
    pa,
    pb,
    x0a,
    x0b,
    x1a,
    x1b,
    x2a,
    x2b,
    x3a,
    x3b,
    x4a,
    x4b,
    x5a,
    x5b,
    x6a,
    x6b,
    x7a,
    x7b,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    block_m: gl.constexpr,
    two_groups: gl.constexpr,
):
    a0 = gluon_dot4_i32_i8(pa, x0a, a0)
    if two_groups:
        a0 = gluon_dot4_i32_i8(pb, x0b, a0)
    if block_m >= 2:
        a1 = gluon_dot4_i32_i8(pa, x1a, a1)
        if two_groups:
            a1 = gluon_dot4_i32_i8(pb, x1b, a1)
    if block_m >= 3:
        a2 = gluon_dot4_i32_i8(pa, x2a, a2)
        if two_groups:
            a2 = gluon_dot4_i32_i8(pb, x2b, a2)
    if block_m >= 4:
        a3 = gluon_dot4_i32_i8(pa, x3a, a3)
        if two_groups:
            a3 = gluon_dot4_i32_i8(pb, x3b, a3)
    if block_m >= 5:
        a4 = gluon_dot4_i32_i8(pa, x4a, a4)
        if two_groups:
            a4 = gluon_dot4_i32_i8(pb, x4b, a4)
    if block_m >= 6:
        a5 = gluon_dot4_i32_i8(pa, x5a, a5)
        if two_groups:
            a5 = gluon_dot4_i32_i8(pb, x5b, a5)
    if block_m >= 7:
        a6 = gluon_dot4_i32_i8(pa, x6a, a6)
        if two_groups:
            a6 = gluon_dot4_i32_i8(pb, x6b, a6)
    if block_m >= 8:
        a7 = gluon_dot4_i32_i8(pa, x7a, a7)
        if two_groups:
            a7 = gluon_dot4_i32_i8(pb, x7b, a7)
    return a0, a1, a2, a3, a4, a5, a6, a7


@gluon.jit
def _load_x_all(
    xq_u32_ptr,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    b,
    k_u32,
    t,
    num_groups: gl.constexpr,
    two_groups: gl.constexpr,
    exact_full: gl.constexpr,
    block_m: gl.constexpr,
    nw: gl.constexpr = 1,
):
    """Load packed 4xINT8 activation words for up to ``block_m`` rows at K-block ``b``."""
    b64 = b.to(gl.int64)
    x0a, x0b = _load_x_row(xq_u32_ptr, m0, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
    x1a, x1b = (
        _load_x_row(xq_u32_ptr, m1, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 2
        else (x0a, x0b)
    )
    x2a, x2b = (
        _load_x_row(xq_u32_ptr, m2, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 3
        else (x0a, x0b)
    )
    x3a, x3b = (
        _load_x_row(xq_u32_ptr, m3, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 4
        else (x0a, x0b)
    )
    x4a, x4b = (
        _load_x_row(xq_u32_ptr, m4, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 5
        else (x0a, x0b)
    )
    x5a, x5b = (
        _load_x_row(xq_u32_ptr, m5, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 6
        else (x0a, x0b)
    )
    x6a, x6b = (
        _load_x_row(xq_u32_ptr, m6, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 7
        else (x0a, x0b)
    )
    x7a, x7b = (
        _load_x_row(xq_u32_ptr, m7, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
        if block_m >= 8
        else (x0a, x0b)
    )
    return (
        x0a,
        x0b,
        x1a,
        x1b,
        x2a,
        x2b,
        x3a,
        x3b,
        x4a,
        x4b,
        x5a,
        x5b,
        x6a,
        x6b,
        x7a,
        x7b,
    )


@gluon.jit
def _accum_one_m(
    xq_u32_ptr,
    m_i,
    b64,
    k_u32,
    t,
    p0a,
    p0b,
    acc,
    num_groups: gl.constexpr,
    two_groups: gl.constexpr,
    exact_full: gl.constexpr,
    nw: gl.constexpr = 1,
):
    """Load one activation row block and accumulate its packed 4xINT8 dot product."""
    xa, xb = _load_x_row(xq_u32_ptr, m_i, b64, k_u32, t, num_groups, two_groups, exact_full, nw)
    acc = gluon_dot4_i32_i8(p0a, xa, acc)
    if two_groups:
        acc = gluon_dot4_i32_i8(p0b, xb, acc)
    return acc


@gluon.jit
def _decode_and_accum_step(
    we0,
    wo0,
    sc0,
    xq_u32_ptr,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    b,
    k_u32,
    t,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    d2_a,
    d3_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
    a0_0,
    a0_1,
    a0_2,
    a0_3,
    a0_4,
    a0_5,
    a0_6,
    a0_7,
    num_groups: gl.constexpr,
    two_groups: gl.constexpr,
    exact_full: gl.constexpr,
    block_m: gl.constexpr,
    sparse_m: gl.constexpr,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
    nw: gl.constexpr = 1,
):
    """Decode one K-block and accumulate into up to ``block_m`` lanes (prefix-sparse when set)."""
    if sparse_m:
        b64 = b.to(gl.int64)
        x0a, x0b = _load_x_row(
            xq_u32_ptr, m0, b64, k_u32, t, num_groups, two_groups, exact_full, nw
        )
        p0a, p0b = gluon_decode_row_groups(
            we0, wo0, sc0,
            le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            two_groups, w128, win64,
        )  # fmt: skip
        a0_0 = gluon_dot4_i32_i8(p0a, x0a, a0_0)
        if two_groups:
            a0_0 = gluon_dot4_i32_i8(p0b, x0b, a0_0)
        if block_m >= 2:  # noqa: SIM102 - constexpr outer guard
            if v1:
                a0_1 = _accum_one_m(
                    xq_u32_ptr, m1, b64, k_u32, t, p0a, p0b, a0_1,
                    num_groups, two_groups, exact_full, nw,
                )  # fmt: skip
                if block_m >= 3:  # noqa: SIM102 - constexpr outer guard
                    if v2:
                        a0_2 = _accum_one_m(
                            xq_u32_ptr, m2, b64, k_u32, t, p0a, p0b, a0_2,
                            num_groups, two_groups, exact_full, nw,
                        )  # fmt: skip
                        if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
                            if v3:
                                a0_3 = _accum_one_m(
                                    xq_u32_ptr, m3, b64, k_u32, t, p0a, p0b, a0_3,
                                    num_groups, two_groups, exact_full, nw,
                                )  # fmt: skip
                                if block_m >= 5:  # noqa: SIM102 - constexpr outer guard
                                    if v4:
                                        a0_4 = _accum_one_m(
                                            xq_u32_ptr, m4, b64, k_u32, t, p0a, p0b, a0_4,
                                            num_groups, two_groups, exact_full, nw,
                                        )  # fmt: skip
                                        if block_m >= 6:  # noqa: SIM102 - constexpr outer guard
                                            if v5:
                                                a0_5 = _accum_one_m(
                                                    xq_u32_ptr, m5, b64, k_u32, t, p0a, p0b, a0_5,
                                                    num_groups, two_groups, exact_full, nw,
                                                )  # fmt: skip
                                                if block_m >= 7:  # noqa: SIM102
                                                    if v6:
                                                        a0_6 = _accum_one_m(
                                                            xq_u32_ptr, m6, b64, k_u32, t, p0a, p0b,
                                                            a0_6, num_groups, two_groups,
                                                            exact_full, nw,
                                                        )  # fmt: skip
                                                        if block_m >= 8:  # noqa: SIM102
                                                            if v7:
                                                                a0_7 = _accum_one_m(
                                                                    xq_u32_ptr, m7, b64, k_u32, t,
                                                                    p0a, p0b, a0_7, num_groups,
                                                                    two_groups, exact_full, nw,
                                                                )  # fmt: skip
        return a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7

    (
        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b,
        x4a, x4b, x5a, x5b, x6a, x6b, x7a, x7b,
    ) = _load_x_all(
        xq_u32_ptr, m0, m1, m2, m3, m4, m5, m6, m7, b, k_u32, t,
        num_groups, two_groups, exact_full, block_m, nw,
    )  # fmt: skip
    p0a, p0b = gluon_decode_row_groups(
        we0, wo0, sc0,
        le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        two_groups, w128, win64,
    )  # fmt: skip
    return _accum_m(
        p0a, p0b, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, x5a, x5b, x6a, x6b,
        x7a, x7b, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7, block_m, two_groups,
    )  # fmt: skip


@gluon.jit
def _run_k_loop(
    xq_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row0_w,
    wpb,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    blk_start,
    blk_end,
    blocks_per_row,
    t_x,
    t_lane,
    step_bits,
    lane_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    unroll_k: gl.constexpr,
    sparse_m: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
    nw: gl.constexpr = 1,
):
    """Run one specialized tier of the 2-stage software-prefetched wave32 ``ds_bpermute`` loop."""
    two_groups: gl.constexpr = block_size == 256
    num_groups: gl.constexpr = block_size // 4
    exact_full: gl.constexpr = block_size >= 128
    single_b32: gl.constexpr = (not two_groups) or w128 or win64

    if w128:
        le_a = t_lane.to(gl.uint32) << 2
        lo_a = ((t_lane + 1) & 31).to(gl.uint32) << 2
        odd_a = t_lane < 0
        r0_a = gl.zeros_like(le_a)
        d1_a, d2_a, d3_a = r0_a, r0_a, r0_a
        le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a
    elif win64:
        le_a, lo_a, r0_a, d1_a, d2_a, d3_a = _step_bits_v2_4(t_lane * 4, step_bits, wpb)
        odd_a = t_lane < 0
        le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a
    else:
        first_a = (t_lane * 4) if two_groups else (t_lane * 2)
        le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(
            first_a, step_bits, wpb, block_size, exact_full, single_b32
        )
        d2_a, d3_a = d1_a, d1_a
        if two_groups:
            le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
                t_lane * 4 + 2, step_bits, wpb, block_size, exact_full, single_b32
            )
        else:
            le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a

    if nw > 1:
        z_acc = gl.zeros((nw, 32), dtype=gl.int32, layout=lane_layout)
        z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=lane_layout)
    else:
        z_acc = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
        z_u8 = gl.full((), 0, gl.uint8)
    a0_0, a0_1, a0_2, a0_3 = z_acc, z_acc, z_acc, z_acc
    a0_4, a0_5, a0_6, a0_7 = z_acc, z_acc, z_acc, z_acc

    bs_u32_ptr = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    k_u32 = blocks_per_row.to(gl.int64) * num_groups
    max_w = gl.maximum(wpb - 1, 0)
    max_pair = (max_w >> 1) << 1
    lane_off = (
        t_lane
        if w128
        else (gl.minimum(t_lane, max_w) if single_b32 else gl.minimum(t_lane << 1, max_pair))
    )

    wpb64 = wpb.to(gl.int64)
    single_m_fast: gl.constexpr = (block_m == 1) and (not sparse_m)

    if single_m_fast and fast_bpr2:
        if blk_start < blk_end:
            x0a, x0b = _load_x_row(
                xq_u32_ptr, m0, gl.full((), 0, gl.int64), k_u32, t_x,
                num_groups, two_groups, exact_full, nw,
            )  # fmt: skip
            x1a, x1b = _load_x_row(
                xq_u32_ptr, m0, gl.full((), 1, gl.int64), k_u32, t_x,
                num_groups, two_groups, exact_full, nw,
            )  # fmt: skip
            we0_0, wo0_0 = _load_block_fast(bs_u32_ptr, row0_w, lane_off, single_b32)
            we0_1, wo0_1 = _load_block_fast(bs_u32_ptr, row0_w + wpb64, lane_off, single_b32)
            sc0_0 = _load_bscale(bscale_u8_ptr, row_blk0, z_u8, nw)
            sc0_1 = _load_bscale(bscale_u8_ptr, row_blk0 + 1, z_u8, nw)
            p0a, p0b = gluon_decode_row_groups(
                we0_0, wo0_0, sc0_0,
                le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                two_groups, w128, win64,
            )  # fmt: skip
            a0_0 = gluon_dot4_i32_i8(p0a, x0a, a0_0)
            if two_groups:
                a0_0 = gluon_dot4_i32_i8(p0b, x0b, a0_0)
            p1a, p1b = gluon_decode_row_groups(
                we0_1, wo0_1, sc0_1,
                le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                two_groups, w128, win64,
            )  # fmt: skip
            a0_0 = gluon_dot4_i32_i8(p1a, x1a, a0_0)
            if two_groups:
                a0_0 = gluon_dot4_i32_i8(p1b, x1b, a0_0)
        return a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7

    if blk_start < blk_end:
        we0, wo0 = _load_block_fast(
            bs_u32_ptr, row0_w + blk_start.to(gl.int64) * wpb64, lane_off, single_b32
        )
        sc0 = _load_bscale(bscale_u8_ptr, row_blk0 + blk_start, z_u8, nw)
        for b in tl.range(blk_start, blk_end - 1, loop_unroll_factor=unroll_k):
            if single_m_fast:
                xa, xb = _load_x_row(
                    xq_u32_ptr, m0, b.to(gl.int64), k_u32, t_x, num_groups, two_groups,
                    exact_full, nw,
                )  # fmt: skip
                we0_n, wo0_n = _load_block_fast(
                    bs_u32_ptr, row0_w + (b + 1).to(gl.int64) * wpb64, lane_off, single_b32
                )
                p0a, p0b = gluon_decode_row_groups(
                    we0, wo0, sc0,
                    le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                    le_b, lo_b, odd_b, r0_b, d1_b,
                    two_groups, w128, win64,
                )  # fmt: skip
                a0_0 = gluon_dot4_i32_i8(p0a, xa, a0_0)
                if two_groups:
                    a0_0 = gluon_dot4_i32_i8(p0b, xb, a0_0)
                sc0_n = _load_bscale(bscale_u8_ptr, row_blk0 + b + 1, z_u8, nw)
            else:
                we0_n, wo0_n = _load_block_fast(
                    bs_u32_ptr, row0_w + (b + 1).to(gl.int64) * wpb64, lane_off, single_b32
                )
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _decode_and_accum_step(
                    we0, wo0, sc0, xq_u32_ptr,
                    m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                    b, k_u32, t_x,
                    le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                    le_b, lo_b, odd_b, r0_b, d1_b,
                    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                    num_groups, two_groups, exact_full, block_m, sparse_m, w128, win64, nw,
                )  # fmt: skip
                sc0_n = _load_bscale(bscale_u8_ptr, row_blk0 + b + 1, z_u8, nw)
            we0, wo0, sc0 = we0_n, wo0_n, sc0_n

        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _decode_and_accum_step(
            we0, wo0, sc0, xq_u32_ptr,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_end - 1, k_u32, t_x,
            le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
            num_groups, two_groups, exact_full, block_m, sparse_m, w128, win64, nw,
        )  # fmt: skip

    return a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7


@gluon.jit
def gluon_int8_dot4_gemv_accumulate_k_blocks(
    xq_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row_base0,
    width_bytes,
    step_bits,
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
    split_k,
    *,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    is_splitk: gl.constexpr,
    unroll_k: gl.constexpr,
    v1=True,
    v2=True,
    v3=True,
    v4=True,
    v5=True,
    v6=True,
    v7=True,
    sparse_m: gl.constexpr = False,
    fast_bpr2: gl.constexpr = False,
    nw: gl.constexpr = 1,
):
    """Run the shared RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Trellis v4 loop.

    With ``nw == 1`` (default), returns ``(32,)`` lane accumulators with scalar per-row tier
    dispatch (``w128`` / ``win64`` / unified ``b64``). With ``nw > 1``, broadcasts per-warp
    row metadata across ``(nw, 32)`` and uses the unified branchless decoder across all warps.
    """
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    blk_start, blk_end_raw = _gluon_splitk_bounds(blocks_per_row, pid_k, split_k, is_splitk)
    eff_bpr2: gl.constexpr = (not is_splitk) and fast_bpr2

    if nw > 1:
        acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
        t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
        z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
        z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
        t_x = gl.arange(0, 32, layout=t_layout)
        t_lane = t_x[None, :] + z_i32
        row0_w = gl.where(non_empty0, row_base0 >> 2, 0)[:, None] + z_i64
        wpb_2d = gl.where(non_empty0, (width_bytes >> 2).to(gl.int32), 0)[:, None] + z_i32
        sb_2d = step_bits[:, None] + z_i32
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row0_w, wpb_2d,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_start, blk_end_raw, blocks_per_row, t_x, t_lane, sb_2d,
            acc_layout, block_size, block_m, unroll_k, sparse_m, eff_bpr2,
            False, False, nw,
        )  # fmt: skip
    else:
        lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
        t = gl.arange(0, 32, layout=lane_layout)
        blk_end = gl.where(non_empty0, blk_end_raw, blk_start)
        row0_w = row_base0 >> 2
        wpb = (width_bytes >> 2).to(gl.int32)

        if block_size != 256:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row0_w, wpb,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t, t, step_bits,
                lane_layout, block_size, block_m, unroll_k, sparse_m, eff_bpr2,
            )  # fmt: skip
        elif width_bytes == 128:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row0_w, wpb,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t, t, step_bits,
                lane_layout, block_size, block_m, unroll_k, sparse_m, eff_bpr2, True, False,
            )  # fmt: skip
        elif width_bytes <= 96:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row0_w, wpb,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t, t, step_bits,
                lane_layout, block_size, block_m, unroll_k, sparse_m, eff_bpr2, False, True,
            )  # fmt: skip
        else:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row0_w, wpb,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t, t, step_bits,
                lane_layout, block_size, block_m, unroll_k, sparse_m, eff_bpr2,
            )  # fmt: skip
    return res


__all__ = [
    "gluon_decode_row_groups",
    "gluon_int8_dot4_gemv_accumulate_k_blocks",
    "gluon_step_bits_v2_2",
]
