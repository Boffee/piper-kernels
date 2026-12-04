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

from .._layout import BLOCK_SCALE_MASK, BLOCK_SCALE_ROUND
from .isa import (
    gluon_bpermute1_1src,
    gluon_bpermute2_1src,
    gluon_bpermute4_1src,
    gluon_bpermute4_2src,
    gluon_decode_v2_4w_int8,
    gluon_decode_v2_8w_int8,
    gluon_dot4_i32_i8,
    gluon_unpack2_states_18,
    gluon_unpack4_states_18,
    gluon_unpack4_states_18_w128,
    gluon_unpack4_states_18_win64,
)

_SCALE_MASK_GL = gl.constexpr(BLOCK_SCALE_MASK)
_ROUND_GL = gl.constexpr(BLOCK_SCALE_ROUND)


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
def _step_bits_v2_2(
    first_step,
    step_bits,
    num_wide_steps,
    wpb,
    block_size: gl.constexpr,
    exact_full: gl.constexpr,
    single_b32: gl.constexpr,
):
    """Compute circular ``ds_bpermute_b32`` addresses and LE bit offsets for 2 V=2 states."""
    num_steps: gl.constexpr = block_size // 2
    ns_is_pow2: gl.constexpr = (num_steps & (num_steps - 1)) == 0
    ns_log2: gl.constexpr = (
        7
        if num_steps == 128
        else (6 if num_steps == 64 else (5 if num_steps == 32 else (4 if num_steps == 16 else 3)))
    )
    s0 = first_step if exact_full else gl.minimum(first_step, num_steps - 1)
    s1 = (first_step + 1) if exact_full else gl.minimum(first_step + 1, num_steps - 1)
    if ns_is_pow2:
        sb0 = s0 * step_bits + (((s0 + 1) * num_wide_steps) >> ns_log2)
        sb1 = s1 * step_bits + (((s1 + 1) * num_wide_steps) >> ns_log2)
    else:
        sb0 = s0 * step_bits + ((s0 + 1) * num_wide_steps) // num_steps
        sb1 = s1 * step_bits + ((s1 + 1) * num_wide_steps) // num_steps
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    fw0 = (sb0 >> 5).to(gl.uint32)
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, gl.zeros_like(fw0))
    rel0 = (sb0 & 31).to(gl.uint32)
    d1 = (sb1 - sb0).to(gl.uint32)
    is_odd = (fw0 & 1) != 0
    if single_b32:
        addr_e = fw0 << 2
        addr_o = fw1 << 2
    else:
        # Even fw0: w0=we[fw0>>1], w1=wo[fw0>>1] (when wpb is odd and fw0==wpb-1,
        # wo[wpb>>1] is patched to we[0]=W[0] right after load).
        # Odd fw0:  w0=wo[fw0>>1], w1=we[fw1>>1] (wraps to we[0]=W[0] when wpb is even).
        addr_e = gl.where(is_odd, fw1 >> 1, fw0 >> 1) << 2
        addr_o = (fw0 >> 1) << 2
    return addr_e, addr_o, is_odd, rel0, d1


@gluon.jit
def _step_bits_v2_4(
    first_step,
    step_bits,
    num_wide_steps,
    wpb,
    block_size: gl.constexpr,
    exact_full: gl.constexpr,
):
    """Compute circular ``ds_bpermute_b32`` addresses for 4 V=2 states in one 32-bit window."""
    num_steps: gl.constexpr = block_size // 2
    ns_is_pow2: gl.constexpr = (num_steps & (num_steps - 1)) == 0
    ns_log2: gl.constexpr = 7 if num_steps == 128 else 6
    s0 = first_step if exact_full else gl.minimum(first_step, num_steps - 1)
    s1 = (first_step + 1) if exact_full else gl.minimum(first_step + 1, num_steps - 1)
    s2 = (first_step + 2) if exact_full else gl.minimum(first_step + 2, num_steps - 1)
    s3 = (first_step + 3) if exact_full else gl.minimum(first_step + 3, num_steps - 1)
    if ns_is_pow2:
        sb0 = s0 * step_bits + (((s0 + 1) * num_wide_steps) >> ns_log2)
        sb1 = s1 * step_bits + (((s1 + 1) * num_wide_steps) >> ns_log2)
        sb2 = s2 * step_bits + (((s2 + 1) * num_wide_steps) >> ns_log2)
        sb3 = s3 * step_bits + (((s3 + 1) * num_wide_steps) >> ns_log2)
    else:
        sb0 = s0 * step_bits + ((s0 + 1) * num_wide_steps) // num_steps
        sb1 = s1 * step_bits + ((s1 + 1) * num_wide_steps) // num_steps
        sb2 = s2 * step_bits + ((s2 + 1) * num_wide_steps) // num_steps
        sb3 = s3 * step_bits + ((s3 + 1) * num_wide_steps) // num_steps
    wpb_u = gl.maximum(wpb, 1).to(gl.uint32)
    fw0 = (sb0 >> 5).to(gl.uint32)
    fw1 = gl.where(fw0 + 1 < wpb_u, fw0 + 1, gl.zeros_like(fw0))
    rel0 = (sb0 & 31).to(gl.uint32)
    d1 = (sb1 - sb0).to(gl.uint32)
    d2 = (sb2 - sb0).to(gl.uint32)
    d3 = (sb3 - sb0).to(gl.uint32)
    return fw0 << 2, fw1 << 2, rel0, d1, d2, d3


@gluon.jit
def _patch_odd_wpb_wrap(
    we,
    wo,
    is_last_odd_lane,
    odd_wpb,
    single_b32: gl.constexpr,
    odd_wpb_mode: gl.constexpr = -1,
):
    """Mirror ``W[0]`` into unused ``wo[wpb >> 1]`` when ``wpb`` is odd in ``b64`` mode."""
    if single_b32 or (odd_wpb_mode == 0):
        return wo
    if odd_wpb_mode == 1:
        w0_bcast = gluon_bpermute1_1src(we, gl.zeros_like(we))
        return gl.where(is_last_odd_lane, w0_bcast, wo)
    if odd_wpb:
        w0_bcast = gluon_bpermute1_1src(we, gl.zeros_like(we))
        return gl.where(is_last_odd_lane, w0_bcast, wo)
    return wo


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
def _load_block_safe(bs_u32_ptr, blk_word, t, wpb, limit_words):
    """Bounds-safe b64 load used only for the single peeled odd-``wpb`` tail block."""
    idx_e = blk_word + (t << 1)
    can_b64 = ((t << 1) < wpb) & (idx_e + 1 < limit_words)
    pair_ptr = (bs_u32_ptr + idx_e).to(gl.pointer_type(gl.uint64))
    w01 = gl.load(pair_ptr, mask=can_b64, other=0, eviction_policy="evict_first")
    w_even = w01.to(gl.uint32)
    w_odd = (w01 >> 32).to(gl.uint32)
    is_last_odd = ((t << 1) < wpb) & (~can_b64) & (idx_e < limit_words)
    w_tail = gl.load(bs_u32_ptr + idx_e, mask=is_last_odd, other=0, eviction_policy="evict_first")
    w_even = gl.where(is_last_odd, w_tail, w_even)
    return w_even, w_odd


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
):
    """Load 1 (``bs<=128``) or 2 (``bs>128``) packed 4xINT8 activation words per lane."""
    if two_groups:
        if exact_full:
            xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
            x64 = gl.load(xq_u64 + m_i * (k_u32 >> 1) + b64 * 32 + t)
            return x64.to(gl.uint32), (x64 >> 32).to(gl.uint32)
        g_a = t << 1
        g_b = g_a + 1
        base = xq_u32_ptr + m_i * k_u32 + b64 * num_groups
        xa = gl.load(base + g_a, mask=g_a < num_groups, other=0)
        xb = gl.load(base + g_b, mask=g_b < num_groups, other=0)
        return xa, xb
    if exact_full:
        xa = gl.load(xq_u32_ptr + m_i * k_u32 + b64 * 32 + t)
        return xa, xa
    xa = gl.load(xq_u32_ptr + m_i * k_u32 + b64 * num_groups + t, mask=t < num_groups, other=0)
    return xa, xa


@gluon.jit
def _decode_row_groups(
    we,
    wo,
    sc_u8,
    is_last_odd_lane,
    odd_wpb,
    rnd_v,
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
    single_b32: gl.constexpr,
    one_win: gl.constexpr,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
    odd_wpb_mode: gl.constexpr = -1,
):
    """Route words via ``ds_bpermute_b32`` and decode 1 or 2 packed 4xINT8 V=2 weight words."""
    wo_p = _patch_odd_wpb_wrap(we, wo, is_last_odd_lane, odd_wpb, single_b32, odd_wpb_mode)
    mb = (sc_u8 & _SCALE_MASK_GL).to(gl.int32)
    if not two_groups:
        w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
        s0, s1 = gluon_unpack2_states_18(w0, w1, r0_a, d1_a)
        p = gluon_decode_v2_4w_int8(s0, s1, mb, rnd_v)
        return p, p

    if w128:
        w1 = gluon_bpermute1_1src(we, lo_a)
        s0, s1, s2, s3 = gluon_unpack4_states_18_w128(we, w1)
        return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb, rnd_v)

    if win64:
        w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
        s0, s1, s2, s3 = gluon_unpack4_states_18_win64(w0, w1, r0_a, d1_a, d2_a, d3_a)
        return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb, rnd_v)

    if one_win:
        w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
        s0, s1, s2, s3 = gluon_unpack4_states_18(w0, w1, r0_a, d1_a, d2_a, d3_a)
        return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb, rnd_v)

    if single_b32:
        w0a, w1a, w0b, w1b = gluon_bpermute4_1src(we, le_a, lo_a, le_b, lo_b)
    else:
        ea, oa, eb, ob = gluon_bpermute4_2src(we, wo_p, le_a, lo_a, le_b, lo_b)
        w0a = gl.where(odd_a, oa, ea)
        w1a = gl.where(odd_a, ea, oa)
        w0b = gl.where(odd_b, ob, eb)
        w1b = gl.where(odd_b, eb, ob)
    s0, s1 = gluon_unpack2_states_18(w0a, w1a, r0_a, d1_a)
    s2, s3 = gluon_unpack2_states_18(w0b, w1b, r0_b, d1_b)
    return gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb, rnd_v)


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
):
    """Load packed 4xINT8 activation words for up to ``block_m`` rows at K-block ``b``."""
    b64 = b.to(gl.int64)
    x0a, x0b = _load_x_row(xq_u32_ptr, m0, b64, k_u32, t, num_groups, two_groups, exact_full)
    x1a, x1b = (
        _load_x_row(xq_u32_ptr, m1, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 2
        else (x0a, x0b)
    )
    x2a, x2b = (
        _load_x_row(xq_u32_ptr, m2, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 3
        else (x0a, x0b)
    )
    x3a, x3b = (
        _load_x_row(xq_u32_ptr, m3, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 4
        else (x0a, x0b)
    )
    x4a, x4b = (
        _load_x_row(xq_u32_ptr, m4, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 5
        else (x0a, x0b)
    )
    x5a, x5b = (
        _load_x_row(xq_u32_ptr, m5, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 6
        else (x0a, x0b)
    )
    x6a, x6b = (
        _load_x_row(xq_u32_ptr, m6, b64, k_u32, t, num_groups, two_groups, exact_full)
        if block_m >= 7
        else (x0a, x0b)
    )
    x7a, x7b = (
        _load_x_row(xq_u32_ptr, m7, b64, k_u32, t, num_groups, two_groups, exact_full)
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
):
    """Load one activation row block and accumulate its packed 4xINT8 dot product."""
    xa, xb = _load_x_row(xq_u32_ptr, m_i, b64, k_u32, t, num_groups, two_groups, exact_full)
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
    is_last_odd_lane,
    odd_wpb,
    rnd_v,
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
    single_b32: gl.constexpr,
    one_win: gl.constexpr,
    sparse_m: gl.constexpr,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
    odd_wpb_mode: gl.constexpr = -1,
):
    """Decode one K-block and accumulate into up to ``block_m`` lanes (prefix-sparse when set)."""
    if sparse_m:
        b64 = b.to(gl.int64)
        x0a, x0b = _load_x_row(xq_u32_ptr, m0, b64, k_u32, t, num_groups, two_groups, exact_full)
        p0a, p0b = _decode_row_groups(
            we0, wo0, sc0, is_last_odd_lane, odd_wpb, rnd_v,
            le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            two_groups, single_b32, one_win, w128, win64, odd_wpb_mode,
        )  # fmt: skip
        a0_0 = gluon_dot4_i32_i8(p0a, x0a, a0_0)
        if two_groups:
            a0_0 = gluon_dot4_i32_i8(p0b, x0b, a0_0)
        if block_m >= 2:  # noqa: SIM102 - constexpr outer guard
            if v1:
                a0_1 = _accum_one_m(
                    xq_u32_ptr, m1, b64, k_u32, t, p0a, p0b, a0_1,
                    num_groups, two_groups, exact_full,
                )  # fmt: skip
                if block_m >= 3:  # noqa: SIM102 - constexpr outer guard
                    if v2:
                        a0_2 = _accum_one_m(
                            xq_u32_ptr, m2, b64, k_u32, t, p0a, p0b, a0_2,
                            num_groups, two_groups, exact_full,
                        )  # fmt: skip
                        if block_m >= 4:  # noqa: SIM102 - constexpr outer guard
                            if v3:
                                a0_3 = _accum_one_m(
                                    xq_u32_ptr, m3, b64, k_u32, t, p0a, p0b, a0_3,
                                    num_groups, two_groups, exact_full,
                                )  # fmt: skip
                                if block_m >= 5:  # noqa: SIM102 - constexpr outer guard
                                    if v4:
                                        a0_4 = _accum_one_m(
                                            xq_u32_ptr, m4, b64, k_u32, t, p0a, p0b, a0_4,
                                            num_groups, two_groups, exact_full,
                                        )  # fmt: skip
                                        if block_m >= 6:  # noqa: SIM102 - constexpr outer guard
                                            if v5:
                                                a0_5 = _accum_one_m(
                                                    xq_u32_ptr, m5, b64, k_u32, t, p0a, p0b, a0_5,
                                                    num_groups, two_groups, exact_full,
                                                )  # fmt: skip
                                                if block_m >= 7:  # noqa: SIM102
                                                    if v6:
                                                        a0_6 = _accum_one_m(
                                                            xq_u32_ptr, m6, b64, k_u32, t, p0a, p0b,
                                                            a0_6, num_groups, two_groups,
                                                            exact_full,
                                                        )  # fmt: skip
                                                        if block_m >= 8:  # noqa: SIM102
                                                            if v7:
                                                                a0_7 = _accum_one_m(
                                                                    xq_u32_ptr, m7, b64, k_u32, t,
                                                                    p0a, p0b, a0_7, num_groups,
                                                                    two_groups, exact_full,
                                                                )  # fmt: skip
        return a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7

    (
        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b,
        x4a, x4b, x5a, x5b, x6a, x6b, x7a, x7b,
    ) = _load_x_all(
        xq_u32_ptr, m0, m1, m2, m3, m4, m5, m6, m7, b, k_u32, t,
        num_groups, two_groups, exact_full, block_m,
    )  # fmt: skip
    p0a, p0b = _decode_row_groups(
        we0, wo0, sc0, is_last_odd_lane, odd_wpb, rnd_v,
        le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        two_groups, single_b32, one_win, w128, win64, odd_wpb_mode,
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
    row_base0,
    wpb,
    limit_bytes,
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
    t,
    step_bits,
    num_wide_steps,
    lane_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    single_b32: gl.constexpr,
    one_win: gl.constexpr,
    unroll_k: gl.constexpr,
    sparse_m: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
    w128: gl.constexpr = False,
    win64: gl.constexpr = False,
    odd_wpb_mode: gl.constexpr = -1,
):
    """Run one specialized tier of the 2-stage software-prefetched wave32 ``ds_bpermute`` loop."""
    two_groups: gl.constexpr = block_size > 128
    num_groups: gl.constexpr = block_size // 4
    exact_full: gl.constexpr = (block_size == 256) if two_groups else (block_size == 128)

    if w128:
        le_a = t.to(gl.uint32) << 2
        lo_a = ((t + 1) & 31).to(gl.uint32) << 2
        odd_a = t < 0
        r0_a = gl.zeros_like(le_a)
        d1_a, d2_a, d3_a = r0_a, r0_a, r0_a
        le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a
    elif one_win or win64:
        le_a, lo_a, r0_a, d1_a, d2_a, d3_a = _step_bits_v2_4(
            t * 4, step_bits, num_wide_steps, wpb, block_size, exact_full
        )
        odd_a = t < 0
        le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a
    else:
        first_a = (t * 4) if two_groups else (t * 2)
        le_a, lo_a, odd_a, r0_a, d1_a = _step_bits_v2_2(
            first_a, step_bits, num_wide_steps, wpb, block_size, exact_full, single_b32
        )
        d2_a, d3_a = d1_a, d1_a
        if two_groups:
            le_b, lo_b, odd_b, r0_b, d1_b = _step_bits_v2_2(
                t * 4 + 2, step_bits, num_wide_steps, wpb, block_size, exact_full, single_b32
            )
        else:
            le_b, lo_b, odd_b, r0_b, d1_b = le_a, lo_a, odd_a, r0_a, d1_a

    rnd_v = gl.full((32,), _ROUND_GL, gl.int32, layout=lane_layout)
    a0_0 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_1 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_2 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_3 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_4 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_5 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_6 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_7 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)

    bs_u32_ptr = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    k_u32 = blocks_per_row.to(gl.int64) * num_groups
    max_w = gl.maximum(wpb - 1, 0)
    max_pair = (max_w >> 1) << 1
    lane_off = t if w128 else (gl.minimum(t, max_w) if single_b32 else gl.minimum(t << 1, max_pair))
    odd_wpb = (wpb & 1) != 0
    is_last_odd_lane = t == (wpb >> 1)

    row0_w = row_base0 >> 2
    limit_words = limit_bytes >> 2
    wpb64 = wpb.to(gl.int64)
    can_peel: gl.constexpr = (not single_b32) and (odd_wpb_mode != 0)
    single_m_fast: gl.constexpr = (block_m == 1) and (not sparse_m)

    if single_m_fast and fast_bpr2:
        if blk_start < blk_end:
            x0a, x0b = _load_x_row(
                xq_u32_ptr, m0, gl.full((), 0, gl.int64), k_u32, t,
                num_groups, two_groups, exact_full,
            )  # fmt: skip
            x1a, x1b = _load_x_row(
                xq_u32_ptr, m0, gl.full((), 1, gl.int64), k_u32, t,
                num_groups, two_groups, exact_full,
            )  # fmt: skip
            we0_0, wo0_0 = _load_block_fast(bs_u32_ptr, row0_w, lane_off, single_b32)
            if can_peel:
                if odd_wpb & ((row0_w + wpb64 + wpb64) >= limit_words):
                    we0_1, wo0_1 = _load_block_safe(bs_u32_ptr, row0_w + wpb64, t, wpb, limit_words)
                else:
                    we0_1, wo0_1 = _load_block_fast(bs_u32_ptr, row0_w + wpb64, lane_off, False)
            else:
                we0_1, wo0_1 = _load_block_fast(bs_u32_ptr, row0_w + wpb64, lane_off, single_b32)
            sc0_0 = gl.load(bscale_u8_ptr + row_blk0, eviction_policy="evict_first")
            sc0_1 = gl.load(bscale_u8_ptr + row_blk0 + 1, eviction_policy="evict_first")
            p0a, p0b = _decode_row_groups(
                we0_0, wo0_0, sc0_0, is_last_odd_lane, odd_wpb, rnd_v,
                le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                two_groups, single_b32, one_win, w128, win64, odd_wpb_mode,
            )  # fmt: skip
            a0_0 = gluon_dot4_i32_i8(p0a, x0a, a0_0)
            if two_groups:
                a0_0 = gluon_dot4_i32_i8(p0b, x0b, a0_0)
            p1a, p1b = _decode_row_groups(
                we0_1, wo0_1, sc0_1, is_last_odd_lane, odd_wpb, rnd_v,
                le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                two_groups, single_b32, one_win, w128, win64, odd_wpb_mode,
            )  # fmt: skip
            a0_0 = gluon_dot4_i32_i8(p1a, x1a, a0_0)
            if two_groups:
                a0_0 = gluon_dot4_i32_i8(p1b, x1b, a0_0)
        return a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7

    if can_peel:
        need_peel = (
            odd_wpb
            & (blk_end > blk_start)
            & ((row0_w + (blk_end - 1).to(gl.int64) * wpb64 + wpb64) >= limit_words)
        )
        fast_end = blk_end - gl.where(need_peel, 1, 0)
    else:
        need_peel = False
        fast_end = blk_end

    if blk_start < fast_end:
        we0, wo0 = _load_block_fast(
            bs_u32_ptr, row0_w + blk_start.to(gl.int64) * wpb64, lane_off, single_b32
        )
        sc0 = gl.load(bscale_u8_ptr + row_blk0 + blk_start, eviction_policy="evict_first")
        for b in tl.range(blk_start, fast_end - 1, loop_unroll_factor=unroll_k):
            if single_m_fast:
                xa, xb = _load_x_row(
                    xq_u32_ptr, m0, b.to(gl.int64), k_u32, t, num_groups, two_groups, exact_full
                )
                we0_n, wo0_n = _load_block_fast(
                    bs_u32_ptr, row0_w + (b + 1).to(gl.int64) * wpb64, lane_off, single_b32
                )
                sc0_n = gl.load(bscale_u8_ptr + row_blk0 + b + 1, eviction_policy="evict_first")
                p0a, p0b = _decode_row_groups(
                    we0, wo0, sc0, is_last_odd_lane, odd_wpb, rnd_v,
                    le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                    le_b, lo_b, odd_b, r0_b, d1_b,
                    two_groups, single_b32, one_win, w128, win64, odd_wpb_mode,
                )  # fmt: skip
                a0_0 = gluon_dot4_i32_i8(p0a, xa, a0_0)
                if two_groups:
                    a0_0 = gluon_dot4_i32_i8(p0b, xb, a0_0)
            else:
                we0_n, wo0_n = _load_block_fast(
                    bs_u32_ptr, row0_w + (b + 1).to(gl.int64) * wpb64, lane_off, single_b32
                )
                sc0_n = gl.load(bscale_u8_ptr + row_blk0 + b + 1, eviction_policy="evict_first")
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _decode_and_accum_step(
                    we0, wo0, sc0, xq_u32_ptr,
                    m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                    b, k_u32, t, is_last_odd_lane, odd_wpb, rnd_v,
                    le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                    le_b, lo_b, odd_b, r0_b, d1_b,
                    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                    num_groups, two_groups, exact_full, block_m, single_b32, one_win, sparse_m,
                    w128, win64, odd_wpb_mode,
                )  # fmt: skip
            we0, wo0, sc0 = we0_n, wo0_n, sc0_n

        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _decode_and_accum_step(
            we0, wo0, sc0, xq_u32_ptr,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            fast_end - 1, k_u32, t, is_last_odd_lane, odd_wpb, rnd_v,
            le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
            num_groups, two_groups, exact_full, block_m, single_b32, one_win, sparse_m,
            w128, win64, odd_wpb_mode,
        )  # fmt: skip

    if can_peel:  # noqa: SIM102 - constexpr outer guard
        if need_peel:
            b = blk_end - 1
            bw = b.to(gl.int64) * wpb64
            we0, wo0 = _load_block_safe(bs_u32_ptr, row0_w + bw, t, wpb, limit_words)
            sc0 = gl.load(bscale_u8_ptr + row_blk0 + b, eviction_policy="evict_first")
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _decode_and_accum_step(
                we0, wo0, sc0, xq_u32_ptr,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                b, k_u32, t, is_last_odd_lane, odd_wpb, rnd_v,
                le_a, lo_a, odd_a, r0_a, d1_a, d2_a, d3_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7,
                num_groups, two_groups, exact_full, block_m, False, False, sparse_m,
                False, False, odd_wpb_mode,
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
    num_wide_steps,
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
):
    """Run the shared RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Trellis v4 loop."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    t = gl.arange(0, 32, layout=lane_layout)
    blk_start, blk_end_raw = _gluon_splitk_bounds(blocks_per_row, pid_k, split_k, is_splitk)
    blk_end = gl.where(non_empty0, blk_end_raw, blk_start)
    wpb = (width_bytes >> 2).to(gl.int32)
    two_groups: gl.constexpr = block_size > 128
    eff_bpr2: gl.constexpr = (not is_splitk) and fast_bpr2

    if not two_groups:
        return _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, wpb, limit_bytes,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_start, blk_end, blocks_per_row, t,
            step_bits, num_wide_steps,
            lane_layout, block_size, block_m, True, False, unroll_k, sparse_m, eff_bpr2,
        )  # fmt: skip

    if block_size == 256:
        if width_bytes == 128:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, True, False, unroll_k, sparse_m, eff_bpr2,
                True, False, 0,
            )  # fmt: skip
        elif width_bytes <= 72:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, True, True, unroll_k, sparse_m, eff_bpr2,
                False, False, 0,
            )  # fmt: skip
        elif (width_bytes <= 80) | (width_bytes == 96):
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, True, False, unroll_k, sparse_m, eff_bpr2,
                False, True, 0,
            )  # fmt: skip
        elif wpb <= 32:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, True, False, unroll_k, sparse_m, eff_bpr2,
                False, False, 0,
            )  # fmt: skip
        elif (wpb & 1) == 0:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, False, False, unroll_k, sparse_m, eff_bpr2,
                False, False, 0,
            )  # fmt: skip
        else:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, wpb, limit_bytes,
                m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
                blk_start, blk_end, blocks_per_row, t,
                step_bits, num_wide_steps,
                lane_layout, block_size, block_m, False, False, unroll_k, sparse_m, eff_bpr2,
                False, False, 1,
            )  # fmt: skip
        return res

    if (wpb <= 32) & (24 * width_bytes <= 7 * block_size):
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, wpb, limit_bytes,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_start, blk_end, blocks_per_row, t,
            step_bits, num_wide_steps,
            lane_layout, block_size, block_m, True, True, unroll_k, sparse_m, eff_bpr2,
        )  # fmt: skip
    elif wpb <= 32:
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, wpb, limit_bytes,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_start, blk_end, blocks_per_row, t,
            step_bits, num_wide_steps,
            lane_layout, block_size, block_m, True, False, unroll_k, sparse_m, eff_bpr2,
        )  # fmt: skip
    else:
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, wpb, limit_bytes,
            m0, m1, m2, m3, m4, m5, m6, m7, v1, v2, v3, v4, v5, v6, v7,
            blk_start, blk_end, blocks_per_row, t,
            step_bits, num_wide_steps,
            lane_layout, block_size, block_m, False, False, unroll_k, sparse_m, eff_bpr2,
        )  # fmt: skip
    return res


__all__ = ["gluon_int8_dot4_gemv_accumulate_k_blocks"]
