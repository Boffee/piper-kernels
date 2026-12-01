"""Shared RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` W8A8 GEMV loop."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import WRAP_GUARD_BYTES
from .isa import (
    gluon_bpermute2_1src,
    gluon_bpermute3_1src,
    gluon_bpermute4_1src,
    gluon_bpermute4_2src,
    gluon_decode_int8_pack4_2w,
    gluon_decode_int8_pack4_3w,
    gluon_decode_ue4m4,
    gluon_dot4_i32_i8,
)

_WRAP_GUARD_GL = gl.constexpr(WRAP_GUARD_BYTES)


def uniform_gemv_tier_flags(block_size: int, bytes_per_block: int) -> tuple[bool, bool, bool]:
    """Return ``(single_b32, tier_3w, needs_w2)`` for a uniform word-aligned block layout."""
    single_b32 = (block_size <= 128) or ((bytes_per_block >> 2) <= 32)
    code_bits = max(bytes_per_block - WRAP_GUARD_BYTES, 0) * 8
    tier_3w = code_bits > 5 * block_size
    max_55bpw_bytes = (11 * block_size) // 16 + WRAP_GUARD_BYTES
    needs_w2 = tier_3w and (bytes_per_block > max_55bpw_bytes) and (code_bits < 6 * block_size)
    return single_b32, tier_3w, needs_w2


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
def _step_bits_4(
    first_step,
    step_bits,
    num_wide_steps,
    align_bits,
    block_size: gl.constexpr,
    exact_full: gl.constexpr,
    single_b32: gl.constexpr,
):
    """Compute per-lane ``ds_bpermute_b32`` byte addresses and 4-step LE bit deltas."""
    bs_is_pow2: gl.constexpr = (block_size & (block_size - 1)) == 0
    bs_log2: gl.constexpr = (
        8
        if block_size == 256
        else (
            7 if block_size == 128 else (6 if block_size == 64 else (5 if block_size == 32 else 4))
        )
    )
    s0 = first_step if exact_full else gl.minimum(first_step, block_size - 4)
    s1 = s0 + 1
    s2 = s0 + 2
    s3 = s0 + 3
    if bs_is_pow2:
        sb0 = s0 * step_bits + (((s0 + 1) * num_wide_steps) >> bs_log2)
        sb1 = s1 * step_bits + (((s1 + 1) * num_wide_steps) >> bs_log2)
        sb2 = s2 * step_bits + (((s2 + 1) * num_wide_steps) >> bs_log2)
        sb3 = s3 * step_bits + (((s3 + 1) * num_wide_steps) >> bs_log2)
    else:
        sb0 = s0 * step_bits + ((s0 + 1) * num_wide_steps) // block_size
        sb1 = s1 * step_bits + ((s1 + 1) * num_wide_steps) // block_size
        sb2 = s2 * step_bits + ((s2 + 1) * num_wide_steps) // block_size
        sb3 = s3 * step_bits + ((s3 + 1) * num_wide_steps) // block_size
    s0_a = sb0 + align_bits
    fw = (s0_a >> 5).to(gl.uint32)
    bias = -(fw.to(gl.int32) << 5)
    rel0 = (s0_a + bias).to(gl.uint32)
    rel3 = (sb3 + align_bits + bias).to(gl.uint32)
    d1 = (sb1 - sb0).to(gl.uint32)
    d2 = (sb2 - sb0).to(gl.uint32)
    d3 = (sb3 - sb0).to(gl.uint32)
    if single_b32:
        addr_e = fw << 2
        addr_o = (fw + 1) << 2
        addr_w2 = (fw + 2) << 2
    else:
        addr_e = ((fw + 1) >> 1) << 2
        addr_o = (fw >> 1) << 2
        addr_w2 = ((fw + 2) >> 1) << 2
    is_odd = (fw & 1) != 0
    return addr_e, addr_o, is_odd, addr_w2, rel0, d1, d2, d3, rel3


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
def _load_block_safe(bs_u32_ptr, blk_word, t, wpb, limit_words, single_b32: gl.constexpr):
    """Bounds-safe load used only for the single peeled tail block at ``limit_words``."""
    if single_b32:
        w = gl.load(
            bs_u32_ptr + blk_word + gl.minimum(t, gl.maximum(wpb - 1, 0)),
            mask=(blk_word + gl.minimum(t, gl.maximum(wpb - 1, 0))) < limit_words,
            other=0,
            eviction_policy="evict_first",
        )
        return w, w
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
def _load_u32_from_bytes(bs_u8_ptr, byte_off, limit_bytes):
    """Load one LE uint32 from an unaligned byte offset within ``limit_bytes``."""
    b0 = gl.load(bs_u8_ptr + byte_off, mask=byte_off < limit_bytes, other=0).to(gl.uint32)
    b1 = gl.load(bs_u8_ptr + byte_off + 1, mask=(byte_off + 1) < limit_bytes, other=0).to(gl.uint32)
    b2 = gl.load(bs_u8_ptr + byte_off + 2, mask=(byte_off + 2) < limit_bytes, other=0).to(gl.uint32)
    b3 = gl.load(bs_u8_ptr + byte_off + 3, mask=(byte_off + 3) < limit_bytes, other=0).to(gl.uint32)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@gluon.jit
def _load_block_bytes(bs_u8_ptr, base_byte, t, wpb, limit_bytes, single_b32: gl.constexpr):
    """Byte-bounded fallback load for unaligned 2-D variable-row MoE slabs."""
    max_w = gl.maximum(wpb - 1, 0)
    if single_b32:
        off = base_byte + (gl.minimum(t, max_w).to(gl.int64) << 2)
        w = _load_u32_from_bytes(bs_u8_ptr, off, limit_bytes)
        return w, w
    max_pair = (max_w >> 1) << 1
    off_e = base_byte + (gl.minimum(t << 1, max_pair).to(gl.int64) << 2)
    we = _load_u32_from_bytes(bs_u8_ptr, off_e, limit_bytes)
    wo = _load_u32_from_bytes(bs_u8_ptr, off_e + 4, limit_bytes)
    return we, wo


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
    le_a,
    lo_a,
    odd_a,
    lw2_a,
    r0_a,
    d1_a,
    d2_a,
    d3_a,
    r3_a,
    le_b,
    lo_b,
    odd_b,
    lw2_b,
    r0_b,
    d1_b,
    d2_b,
    d3_b,
    r3_b,
    two_groups: gl.constexpr,
    single_b32: gl.constexpr,
    tier_3w: gl.constexpr,
    needs_w2: gl.constexpr,
):
    """Route words via ``ds_bpermute_b32`` and decode 1 or 2 packed 4xINT8 weight words."""
    sc = gluon_decode_ue4m4(sc_u8)
    cb = gl.fma(sc, -12582912.0, 12582912.0)
    if not two_groups:
        if not tier_3w:
            w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
            p = gluon_decode_int8_pack4_2w(w0, w1, r0_a, d1_a, d2_a, d3_a, sc, cb)
            return p, p
        if needs_w2:
            w0, w1, w2 = gluon_bpermute3_1src(we, le_a, lo_a, lw2_a)
        else:
            w0, w1 = gluon_bpermute2_1src(we, le_a, lo_a)
            w2 = gl.zeros_like(w0)
        p = gluon_decode_int8_pack4_3w(w0, w1, w2, r0_a, d1_a, d2_a, r3_a, sc, cb)
        return p, p

    if single_b32:
        w0a, w1a, w0b, w1b = gluon_bpermute4_1src(we, le_a, lo_a, le_b, lo_b)
        if not tier_3w:
            return (
                gluon_decode_int8_pack4_2w(w0a, w1a, r0_a, d1_a, d2_a, d3_a, sc, cb),
                gluon_decode_int8_pack4_2w(w0b, w1b, r0_b, d1_b, d2_b, d3_b, sc, cb),
            )
        if needs_w2:
            w2a, w2b = gluon_bpermute2_1src(we, lw2_a, lw2_b)
        else:
            w2a = gl.zeros_like(w0a)
            w2b = w2a
        return (
            gluon_decode_int8_pack4_3w(w0a, w1a, w2a, r0_a, d1_a, d2_a, r3_a, sc, cb),
            gluon_decode_int8_pack4_3w(w0b, w1b, w2b, r0_b, d1_b, d2_b, r3_b, sc, cb),
        )

    ea, oa, eb, ob = gluon_bpermute4_2src(we, wo, le_a, lo_a, le_b, lo_b)
    w0a = gl.where(odd_a, oa, ea)
    w1a = gl.where(odd_a, ea, oa)
    w0b = gl.where(odd_b, ob, eb)
    w1b = gl.where(odd_b, eb, ob)
    if not tier_3w:
        return (
            gluon_decode_int8_pack4_2w(w0a, w1a, r0_a, d1_a, d2_a, d3_a, sc, cb),
            gluon_decode_int8_pack4_2w(w0b, w1b, r0_b, d1_b, d2_b, d3_b, sc, cb),
        )
    if needs_w2:
        e2a, o2a, e2b, o2b = gluon_bpermute4_2src(we, wo, lw2_a, lw2_a, lw2_b, lw2_b)
        w2a = gl.where(odd_a, o2a, e2a)
        w2b = gl.where(odd_b, o2b, e2b)
    else:
        w2a = gl.zeros_like(w0a)
        w2b = w2a
    return (
        gluon_decode_int8_pack4_3w(w0a, w1a, w2a, r0_a, d1_a, d2_a, r3_a, sc, cb),
        gluon_decode_int8_pack4_3w(w0b, w1b, w2b, r0_b, d1_b, d2_b, r3_b, sc, cb),
    )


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
def _run_k_loop(
    xq_u32_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    row_blk0,
    row_base0,
    row_blk1,
    row_base1,
    width64,
    wpb,
    eff_wpb,
    align_bits,
    limit_bytes,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    blk_start,
    blk_end,
    blocks_per_row,
    t,
    step_bits,
    num_wide_steps,
    lane_layout: gl.constexpr,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    single_b32: gl.constexpr,
    tier_3w: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    unroll_k: gl.constexpr,
):
    """Run one specialized tier of the wave32 ``ds_bpermute_b32`` K-block loop."""
    two_groups: gl.constexpr = block_size > 128
    num_groups: gl.constexpr = block_size // 4
    exact_full: gl.constexpr = (block_size == 256) if two_groups else (block_size == 128)

    first_a = (t * 8) if two_groups else (t * 4)
    le_a, lo_a, odd_a, lw2_a, r0_a, d1_a, d2_a, d3_a, r3_a = _step_bits_4(
        first_a, step_bits, num_wide_steps, align_bits, block_size, exact_full, single_b32
    )
    if two_groups:
        le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b = _step_bits_4(
            t * 8 + 4, step_bits, num_wide_steps, align_bits, block_size, exact_full, single_b32
        )
    else:
        le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b = (
            le_a,
            lo_a,
            odd_a,
            lw2_a,
            r0_a,
            d1_a,
            d2_a,
            d3_a,
            r3_a,
        )

    a0_0 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_1 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_2 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_3 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_4 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_5 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_6 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a0_7 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)

    a1_0 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_1 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_2 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_3 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_4 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_5 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_6 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)
    a1_7 = gl.zeros((32,), dtype=gl.int32, layout=lane_layout)

    bs_u32_ptr = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    k_u32 = blocks_per_row.to(gl.int64) * num_groups
    max_w = gl.maximum(eff_wpb - 1, 0)
    max_pair = (max_w >> 1) << 1
    lane_off = gl.minimum(t, max_w) if single_b32 else gl.minimum(t << 1, max_pair)

    row0_w = row_base0 >> 2
    row1_w = row_base1 >> 2
    limit_words = limit_bytes >> 2
    last_row_w = row1_w if block_n == 2 else row0_w
    wpb64 = wpb.to(gl.int64)
    need_peel = (
        (not has_tail_bytes)
        & (not single_b32)
        & ((eff_wpb & 1) != 0)
        & (blk_end > blk_start)
        & ((last_row_w + (blk_end - 1).to(gl.int64) * wpb64 + eff_wpb.to(gl.int64)) >= limit_words)
    )
    fast_end = blk_end - gl.where(need_peel, 1, 0)

    for b in tl.range(blk_start, fast_end, loop_unroll_factor=unroll_k):
        b64 = b.to(gl.int64)
        if has_tail_bytes:
            we0, wo0 = _load_block_bytes(
                bs_u8_ptr, row_base0 + b64 * width64, t, wpb, limit_bytes, single_b32
            )
            sc0 = gl.load(bscale_u8_ptr + row_blk0 + b, eviction_policy="evict_first")
            if block_n == 2:
                we1, wo1 = _load_block_bytes(
                    bs_u8_ptr, row_base1 + b64 * width64, t, wpb, limit_bytes, single_b32
                )
                sc1 = gl.load(bscale_u8_ptr + row_blk1 + b, eviction_policy="evict_first")
            else:
                we1, wo1, sc1 = we0, wo0, sc0
        else:
            bw = b64 * wpb64
            we0, wo0 = _load_block_fast(bs_u32_ptr, row0_w + bw, lane_off, single_b32)
            sc0 = gl.load(bscale_u8_ptr + row_blk0 + b, eviction_policy="evict_first")
            if block_n == 2:
                we1, wo1 = _load_block_fast(bs_u32_ptr, row1_w + bw, lane_off, single_b32)
                sc1 = gl.load(bscale_u8_ptr + row_blk1 + b, eviction_policy="evict_first")
            else:
                we1, wo1, sc1 = we0, wo0, sc0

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

        p0a, p0b = _decode_row_groups(
            we0, wo0, sc0, le_a, lo_a, odd_a, lw2_a, r0_a, d1_a, d2_a, d3_a, r3_a,
            le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b,
            two_groups, single_b32, tier_3w, needs_w2,
        )  # fmt: skip
        a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _accum_m(
            p0a, p0b, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, x5a, x5b, x6a, x6b,
            x7a, x7b, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7, block_m, two_groups,
        )  # fmt: skip
        if block_n == 2:
            p1a, p1b = _decode_row_groups(
                we1, wo1, sc1, le_a, lo_a, odd_a, lw2_a, r0_a, d1_a, d2_a, d3_a, r3_a,
                le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b,
                two_groups, single_b32, tier_3w, needs_w2,
            )  # fmt: skip
            a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7 = _accum_m(
                p1a, p1b, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, x5a, x5b, x6a, x6b,
                x7a, x7b, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7, block_m, two_groups,
            )  # fmt: skip

    if not has_tail_bytes and not single_b32:  # noqa: SIM102 - constexpr outer guard
        if need_peel:
            b = blk_end - 1
            b64 = b.to(gl.int64)
            bw = b64 * wpb64
            x0a, x0b = _load_x_row(
                xq_u32_ptr, m0, b64, k_u32, t, num_groups, two_groups, exact_full
            )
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
            we0, wo0 = _load_block_safe(bs_u32_ptr, row0_w + bw, t, eff_wpb, limit_words, False)
            sc0 = gl.load(bscale_u8_ptr + row_blk0 + b, eviction_policy="evict_first")
            p0a, p0b = _decode_row_groups(
                we0, wo0, sc0, le_a, lo_a, odd_a, lw2_a, r0_a, d1_a, d2_a, d3_a, r3_a,
                le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b,
                two_groups, False, tier_3w, needs_w2,
            )  # fmt: skip
            a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = _accum_m(
                p0a, p0b, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, x5a, x5b, x6a, x6b,
                x7a, x7b, a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7, block_m, two_groups,
            )  # fmt: skip
            if block_n == 2:
                we1, wo1 = _load_block_safe(bs_u32_ptr, row1_w + bw, t, eff_wpb, limit_words, False)
                sc1 = gl.load(bscale_u8_ptr + row_blk1 + b, eviction_policy="evict_first")
                p1a, p1b = _decode_row_groups(
                    we1, wo1, sc1, le_a, lo_a, odd_a, lw2_a, r0_a, d1_a, d2_a, d3_a, r3_a,
                    le_b, lo_b, odd_b, lw2_b, r0_b, d1_b, d2_b, d3_b, r3_b,
                    two_groups, False, tier_3w, needs_w2,
                )  # fmt: skip
                a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7 = _accum_m(
                    p1a, p1b, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, x4a, x4b, x5a, x5b, x6a, x6b,
                    x7a, x7b, a1_0, a1_1, a1_2, a1_3, a1_4, a1_5, a1_6, a1_7, block_m, two_groups,
                )  # fmt: skip

    return (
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
    )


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
    row_blk1=None,
    row_base1=None,
    *,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    variable_rows: gl.constexpr,
    single_b32: gl.constexpr,
    tier_3w: gl.constexpr,
    needs_w2: gl.constexpr,
    has_tail_bytes: gl.constexpr,
    is_splitk: gl.constexpr,
    unroll_k: gl.constexpr,
):
    """Run the shared RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` K-block loop."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert((block_n == 1) | (block_n == 2))
    gl.static_assert((not variable_rows) | (block_n == 1))

    lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    t = gl.arange(0, 32, layout=lane_layout)
    blk_start, blk_end_raw = _gluon_splitk_bounds(blocks_per_row, pid_k, split_k, is_splitk)
    blk_end = gl.where(non_empty0, blk_end_raw, blk_start)
    width64 = width_bytes.to(gl.int64)
    wpb = (width_bytes >> 2).to(gl.int32)
    r1_blk = row_blk1 if block_n == 2 else row_blk0
    r1_base = row_base1 if block_n == 2 else row_base0

    if not variable_rows:
        return _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, r1_blk, r1_base, width64, wpb, wpb, 0, limit_bytes,
            m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row, t,
            step_bits, num_wide_steps,
            lane_layout, block_size, block_m, block_n,
            single_b32, tier_3w, needs_w2, has_tail_bytes, unroll_k,
        )  # fmt: skip

    # Variable-rate wave32 scalar outer tier dispatch (zero lane divergence).
    # Unaligned 1-D slot offsets (row_base0 & 3 != 0) shift bit positions by align_bits
    # and span eff_wpb = wpb + 1 words while keeping word-aligned block loads.
    if has_tail_bytes:
        align_bits = 0
        eff_wpb = wpb
    else:
        align_bytes = (row_base0 & 3).to(gl.int32)
        align_bits = align_bytes << 3
        eff_wpb = wpb + gl.where(align_bytes != 0, 1, 0)

    two_groups: gl.constexpr = block_size > 128
    max_5bpw_bits: gl.constexpr = 5 * block_size
    max_55bpw_bytes: gl.constexpr = (11 * block_size) // 16 + 4
    max_6bpw_bits: gl.constexpr = 6 * block_size
    code_bits = gl.maximum(width_bytes - _WRAP_GUARD_GL, 0) * 8

    if not two_groups:
        if code_bits <= max_5bpw_bits:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
                limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
                t, step_bits, num_wide_steps,
                lane_layout, block_size, block_m, 1, True, False, False, has_tail_bytes, unroll_k,
            )  # fmt: skip
        elif (width_bytes <= max_55bpw_bytes) | (code_bits >= max_6bpw_bits):
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
                limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
                t, step_bits, num_wide_steps,
                lane_layout, block_size, block_m, 1, True, True, False, has_tail_bytes, unroll_k,
            )  # fmt: skip
        else:
            res = _run_k_loop(
                xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
                row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
                limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
                t, step_bits, num_wide_steps,
                lane_layout, block_size, block_m, 1, True, True, True, has_tail_bytes, unroll_k,
            )  # fmt: skip
        return res

    if (eff_wpb <= 32) & (code_bits <= max_5bpw_bits):
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
            limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
            t, step_bits, num_wide_steps,
            lane_layout, block_size, block_m, 1, True, False, False, has_tail_bytes, unroll_k,
        )  # fmt: skip
    elif code_bits <= max_5bpw_bits:
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
            limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
            t, step_bits, num_wide_steps,
            lane_layout, block_size, block_m, 1, False, False, False, has_tail_bytes, unroll_k,
        )  # fmt: skip
    elif (width_bytes <= max_55bpw_bytes) | (code_bits >= max_6bpw_bits):
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
            limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
            t, step_bits, num_wide_steps,
            lane_layout, block_size, block_m, 1, False, True, False, has_tail_bytes, unroll_k,
        )  # fmt: skip
    else:
        res = _run_k_loop(
            xq_u32_ptr, bs_u8_ptr, bscale_u8_ptr,
            row_blk0, row_base0, r1_blk, r1_base, width64, wpb, eff_wpb, align_bits,
            limit_bytes, m0, m1, m2, m3, m4, m5, m6, m7, blk_start, blk_end, blocks_per_row,
            t, step_bits, num_wide_steps,
            lane_layout, block_size, block_m, 1, False, True, True, has_tail_bytes, unroll_k,
        )  # fmt: skip
    return res


__all__ = ["gluon_int8_dot4_gemv_accumulate_k_blocks", "uniform_gemv_tier_flags"]
