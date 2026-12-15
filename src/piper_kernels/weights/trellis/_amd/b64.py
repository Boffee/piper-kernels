"""Shared RDNA4 ``block_size == 256`` branchless ``b64`` Trellis v4 Gluon helpers.

Single L1 owner for the cold-DRAM ``global_load_b64`` Trellis weight stream, FIFO-ordered
``uint32`` block-scale preloads, slice-invariant Trellis row metadata clamping (2-D dense
and 3-D slotted), and LDS-cached Trellis ``v_dot4_i32_i8`` block decoding shared across
dense Trellis ``linear`` and ``moe_ffn``.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton._amd.gluon_wave32 import fence_accs, fence_i32

from .gemv_int8 import gluon_decode_row_groups
from .isa import gluon_dot4_i32_i8


@gluon.jit
def load_b64_evict(bs_u32_ptr, word_off):
    """Coalesced 64-bit cold-DRAM Trellis block load covering all 1..6 bpw rates."""
    return gl.load(
        (bs_u32_ptr + word_off).to(gl.pointer_type(gl.uint64)),
        eviction_policy="evict_first",
    )


@gluon.jit
def load_bscales_u32_4(bscale_u32_ptr, base_u32, n_u32: gl.constexpr):
    """Bulk-load 1..4 uint32 words (4..16 uint8 block scales) before weight prefetch."""
    w0 = gl.load(bscale_u32_ptr + base_u32)
    w1 = gl.load(bscale_u32_ptr + base_u32 + 1) if n_u32 >= 2 else w0
    w2 = gl.load(bscale_u32_ptr + base_u32 + 2) if n_u32 >= 3 else w0
    w3 = gl.load(bscale_u32_ptr + base_u32 + 3) if n_u32 >= 4 else w0
    return w0, w1, w2, w3


@gluon.jit
def extract_u8(w0, w1, w2, w3, kb: gl.constexpr):
    """Extract byte ``kb`` (0..15) from four preloaded uint32 block-scale words."""
    w = w0 if kb < 4 else (w1 if kb < 8 else (w2 if kb < 12 else w3))
    sh: gl.constexpr = (kb % 4) * 8
    return ((w >> sh) & 0xFF).to(gl.uint8)


@gluon.jit
def prep_b64_row_2d(
    off_lo,
    off_hi,
    base_off,
    sbase,
    valid_in,
    bpr: gl.constexpr,
    t_2d,
    z_i32,
    z_i64,
    has_slot: gl.constexpr = False,
):
    """Compute clamped 2-D ``(nw, 32)`` unified ``b64`` metadata for one output row."""
    rel = off_lo - base_off
    wb = (off_hi - off_lo).to(gl.int32)
    ne = valid_in & (rel >= 0) & (wb > 0)
    byte_off = (sbase + gl.maximum(rel, 0) * bpr) if has_slot else (gl.maximum(rel, 0) * bpr)
    rw = gl.where(ne, byte_off >> 2, 0)[:, None] + z_i64
    wpb = gl.where(ne, (wb >> 2).to(gl.int32), 0)[:, None] + z_i32
    sb = (gl.minimum(gl.maximum(wb, 0) * 8, 128 * 12) // 128)[:, None] + z_i32
    loff = gl.minimum(t_2d << 1, (gl.maximum(wpb - 1, 0) >> 1) << 1)
    return ne, rw, wpb, sb, loff


@gluon.jit
def load_b64_row_meta(
    row_offsets_ptr,
    sob,
    row_idx,
    out_features,
    base_off,
    sbase,
    vbase,
    bpr: gl.constexpr,
    t_2d,
    z_i32,
    z_i64,
    has_slot: gl.constexpr = False,
):
    """Load clamped 2-D/3-D per-warp ``b64`` row metadata with separate ``rw`` and ``loff``."""
    ok = row_idx < out_features
    r64 = gl.minimum(row_idx, out_features - 1).to(gl.int64)
    off_ptr = (row_offsets_ptr + sob + r64) if has_slot else (row_offsets_ptr + r64)
    off_lo = gl.load(off_ptr).to(gl.int64)
    off_hi = gl.load(off_ptr + 1).to(gl.int64)
    valid_in = (vbase & ok) if has_slot else ok
    ne, rw, wpb, sb, loff = prep_b64_row_2d(
        off_lo, off_hi, base_off, sbase, valid_in, bpr, t_2d, z_i32, z_i64, has_slot
    )
    return ok, r64, ne, rw, loff, wpb, wpb.to(gl.int64), sb


@gluon.jit
def load_row_meta_2d(
    row_offsets_ptr,
    base_off,
    rn,
    out_features,
    t_2d,
    z_i32,
    z_i64,
    bpr: gl.constexpr,
):
    """Load 2-D dense per-warp ``b64`` row metadata with combined ``rw + loff`` base."""
    rok, rsafe, rne, rw, loff, rwpb, rwpb64, rsb = load_b64_row_meta(
        row_offsets_ptr, 0, rn, out_features, base_off, 0, True, bpr, t_2d, z_i32, z_i64, False
    )
    return rok, rsafe, rne, rwpb, rwpb64, rsb, rw + loff


@gluon.jit
def prefetch_row_bscales_and_3blks(
    row_offsets_ptr,
    bscale_u32_ptr,
    bs_u32_ptr,
    base_off,
    rn,
    out_features,
    t_2d,
    z_i32,
    z_i64,
    bpr: gl.constexpr,
):
    """Load 2-D row metadata, then FIFO-ordered ``block_scales`` BEFORE 3-block weight prefetch."""
    n_halves: gl.constexpr = 2 if bpr > 16 else 1
    half_b: gl.constexpr = 16 if bpr > 16 else bpr
    rem_b: gl.constexpr = bpr - half_b
    n_u32_h: gl.constexpr = half_b // 4
    n_u32_r: gl.constexpr = rem_b // 4 if rem_b > 0 else 1

    rok, rsafe, rne, rwpb, rwpb64, rsb, rbase = load_row_meta_2d(
        row_offsets_ptr, base_off, rn, out_features, t_2d, z_i32, z_i64, bpr
    )
    bs_a0, bs_a1, bs_a2, bs_a3 = load_bscales_u32_4(bscale_u32_ptr, rsafe * (bpr // 4), n_u32_h)
    if n_halves == 2:
        bs_b0, bs_b1, bs_b2, bs_b3 = load_bscales_u32_4(
            bscale_u32_ptr, rsafe * (bpr // 4) + 4, n_u32_r
        )
    else:
        bs_b0, bs_b1, bs_b2, bs_b3 = bs_a0, bs_a1, bs_a2, bs_a3

    w0 = load_b64_evict(bs_u32_ptr, rbase)
    w1 = load_b64_evict(bs_u32_ptr, rbase + rwpb64)
    w2 = load_b64_evict(bs_u32_ptr, rbase + 2 * rwpb64)
    return (
        rok,
        rsafe,
        rne,
        rwpb,
        rwpb64,
        rsb,
        rbase,
        bs_a0,
        bs_a1,
        bs_a2,
        bs_a3,
        bs_b0,
        bs_b1,
        bs_b2,
        bs_b3,
        w0,
        w1,
        w2,
    )


@gluon.jit
def decode_b64_pair(
    w01,
    sc,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
):
    """Decode one 256-weight ``b64`` block into two packed 4xINT8 ``v_dot4`` weight words."""
    return gluon_decode_row_groups(
        w01.to(gl.uint32),
        (w01 >> 32).to(gl.uint32),
        sc,
        le_a,
        lo_a,
        odd_a,
        r0_a,
        d1_a,
        d1_a,
        d1_a,
        le_b,
        lo_b,
        odd_b,
        r0_b,
        d1_b,
        True,
        False,
        False,
    )


@gluon.jit
def decode_b64_dot4_m(
    w01,
    sc,
    x0,
    x1,
    x2,
    x3,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
    acc0,
    acc1,
    acc2,
    acc3,
    active_m: gl.constexpr,
):
    """Decode one 256-weight ``b64`` block and accumulate ``v_dot4_i32_i8`` for ``active_m``."""
    pa, pb = decode_b64_pair(w01, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b)
    acc0 = gluon_dot4_i32_i8(pa, x0.to(gl.uint32), acc0)
    acc0 = gluon_dot4_i32_i8(pb, (x0 >> 32).to(gl.uint32), acc0)
    if active_m >= 2:
        acc1 = gluon_dot4_i32_i8(pa, x1.to(gl.uint32), acc1)
        acc1 = gluon_dot4_i32_i8(pb, (x1 >> 32).to(gl.uint32), acc1)
    if active_m >= 3:
        acc2 = gluon_dot4_i32_i8(pa, x2.to(gl.uint32), acc2)
        acc2 = gluon_dot4_i32_i8(pb, (x2 >> 32).to(gl.uint32), acc2)
    if active_m >= 4:
        acc3 = gluon_dot4_i32_i8(pa, x3.to(gl.uint32), acc3)
        acc3 = gluon_dot4_i32_i8(pb, (x3 >> 32).to(gl.uint32), acc3)
    return acc0, acc1, acc2, acc3


@gluon.jit
def _smem_dot4_quad(
    smem_xq,
    kb_abs: gl.constexpr,
    smem_bpr: gl.constexpr,
    pa,
    pb,
    acc0,
    acc1,
    acc2,
    acc3,
    z_u64,
    acc_layout: gl.constexpr,
    m_offset: gl.constexpr,
    active_m: gl.constexpr,
):
    """Stream up to 4 LDS activation rows one ``uint64`` at a time into ``v_dot4_i32_i8``."""
    if active_m >= 1:
        x = smem_xq.slice(m_offset * smem_bpr + kb_abs, 1, dim=0).load(acc_layout) + z_u64
        acc0 = gluon_dot4_i32_i8(pa, x.to(gl.uint32), acc0)
        acc0 = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), acc0)
    if active_m >= 2:
        x = smem_xq.slice((m_offset + 1) * smem_bpr + kb_abs, 1, dim=0).load(acc_layout) + z_u64
        acc1 = gluon_dot4_i32_i8(pa, x.to(gl.uint32), acc1)
        acc1 = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), acc1)
    if active_m >= 3:
        x = smem_xq.slice((m_offset + 2) * smem_bpr + kb_abs, 1, dim=0).load(acc_layout) + z_u64
        acc2 = gluon_dot4_i32_i8(pa, x.to(gl.uint32), acc2)
        acc2 = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), acc2)
    if active_m >= 4:
        x = smem_xq.slice((m_offset + 3) * smem_bpr + kb_abs, 1, dim=0).load(acc_layout) + z_u64
        acc3 = gluon_dot4_i32_i8(pa, x.to(gl.uint32), acc3)
        acc3 = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), acc3)
    return acc0, acc1, acc2, acc3


@gluon.jit
def decode_lds_half_m8(
    bs_u32,
    rbase,
    rwpb64,
    smem_xq,
    w0,
    w1,
    w2,
    bs0,
    bs1,
    bs2,
    bs3,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
    acc0,
    acc1,
    acc2,
    acc3,
    acc4,
    acc5,
    acc6,
    acc7,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    smem_bpr: gl.constexpr,
    kb_offset: gl.constexpr,
    n_blks: gl.constexpr,
    bpr: gl.constexpr,
    block_m: gl.constexpr,
    fence_every: gl.constexpr,
    fence_all_m: gl.constexpr = True,
):
    """Decode ``n_blks`` (<=16) LDS-cached blocks for ``block_m <= 8`` with 3-block prefetch."""
    lo_m: gl.constexpr = 4 if block_m >= 4 else block_m
    hi_m: gl.constexpr = block_m - 4 if block_m > 4 else 0
    for kb in gl.static_range(n_blks):
        wn = (
            load_b64_evict(bs_u32, rbase + (kb_offset + kb + 3) * rwpb64)
            if kb_offset + kb + 3 < bpr
            else w0
        )
        sc = extract_u8(bs0, bs1, bs2, bs3, kb)[:, None] + z_u8
        pa, pb = decode_b64_pair(
            w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
        )
        acc0, acc1, acc2, acc3 = _smem_dot4_quad(
            smem_xq,
            kb_offset + kb,
            smem_bpr,
            pa,
            pb,
            acc0,
            acc1,
            acc2,
            acc3,
            z_u64,
            acc_layout,
            0,
            lo_m,
        )
        if hi_m > 0:
            acc4, acc5, acc6, acc7 = _smem_dot4_quad(
                smem_xq,
                kb_offset + kb,
                smem_bpr,
                pa,
                pb,
                acc4,
                acc5,
                acc6,
                acc7,
                z_u64,
                acc_layout,
                4,
                hi_m,
            )
        if ((kb + 1) % fence_every == 0) and (kb_offset + kb < bpr - 1):
            if fence_all_m:
                acc0, acc1, acc2, acc3 = fence_accs(acc0, acc1, acc2, acc3, lo_m)
                if hi_m > 0:
                    acc4, acc5, acc6, acc7 = fence_accs(acc4, acc5, acc6, acc7, hi_m)
            else:
                acc0 = fence_i32(acc0)
        w0, w1, w2 = w1, w2, wn
    return w0, w1, w2, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def decode_lds_half(
    bs_u32,
    rbase,
    rwpb64,
    smem_xq,
    w0,
    w1,
    w2,
    bs0,
    bs1,
    bs2,
    bs3,
    le_a,
    lo_a,
    odd_a,
    r0_a,
    d1_a,
    le_b,
    lo_b,
    odd_b,
    r0_b,
    d1_b,
    acc0,
    acc1,
    acc2,
    acc3,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    smem_bpr: gl.constexpr,
    kb_offset: gl.constexpr,
    n_blks: gl.constexpr,
    bpr: gl.constexpr,
    block_m: gl.constexpr,
    fence_every: gl.constexpr,
    fence_all_m: gl.constexpr = True,
):
    """Decode ``n_blks`` (<=16) LDS-cached blocks for ``block_m <= 4`` with 3-block prefetch."""
    w0, w1, w2, acc0, acc1, acc2, acc3, _, _, _, _ = decode_lds_half_m8(
        bs_u32, rbase, rwpb64, smem_xq,
        w0, w1, w2, bs0, bs1, bs2, bs3,
        le_a, lo_a, odd_a, r0_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        acc0, acc1, acc2, acc3, acc0, acc0, acc0, acc0, z_u8, z_u64,
        acc_layout, smem_bpr, kb_offset, n_blks, bpr, block_m, fence_every, fence_all_m,
    )  # fmt: skip
    return w0, w1, w2, acc0, acc1, acc2, acc3


__all__ = [
    "decode_b64_dot4_m",
    "decode_b64_pair",
    "decode_lds_half",
    "decode_lds_half_m8",
    "extract_u8",
    "load_b64_evict",
    "load_b64_row_meta",
    "load_bscales_u32_4",
    "load_row_meta_2d",
    "prefetch_row_bscales_and_3blks",
    "prep_b64_row_2d",
]
