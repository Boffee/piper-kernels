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
def _pack_u8_word(ptr, off, n_bytes: gl.constexpr):
    """Pack ``1..4`` consecutive ``uint8`` block scales into one ``uint32`` word."""
    w = gl.load(ptr + off).to(gl.uint32)
    if n_bytes >= 2:
        w = w | (gl.load(ptr + off + 1).to(gl.uint32) << 8)
    if n_bytes >= 3:
        w = w | (gl.load(ptr + off + 2).to(gl.uint32) << 16)
    if n_bytes >= 4:
        w = w | (gl.load(ptr + off + 3).to(gl.uint32) << 24)
    return w


@gluon.jit
def _load_bscales_u8_4(ptr, bs_off, n_blks: gl.constexpr):
    """Pack ``1..16`` consecutive ``uint8`` block scales into four ``uint32`` words."""
    w0 = _pack_u8_word(ptr, bs_off, 4 if n_blks >= 4 else n_blks)
    w1 = _pack_u8_word(ptr, bs_off + 4, 4 if n_blks >= 8 else n_blks - 4) if n_blks > 4 else w0
    w2 = _pack_u8_word(ptr, bs_off + 8, 4 if n_blks >= 12 else n_blks - 8) if n_blks > 8 else w0
    w3 = _pack_u8_word(ptr, bs_off + 12, n_blks - 12) if n_blks > 12 else w0
    return w0, w1, w2, w3


@gluon.jit
def _align_u32_pair(lo, hi, sh):
    """Extract 4 consecutive bytes at byte offset ``sh // 8`` from adjacent ``uint32`` words."""
    combined = (hi.to(gl.uint64) << 32) | lo.to(gl.uint64)
    return (combined >> sh.to(gl.uint64)).to(gl.uint32)


@gluon.jit
def load_bscales_chunk(
    bscale_u8_ptr,
    bscale_u32_ptr,
    bs_off,
    max_u32_idx,
    n_blks: gl.constexpr,
    bscale_mode: gl.constexpr,
):
    """Load ``1..16`` block scales into 4 packed ``u32`` words for any ``bpr`` and alignment.

    ``bscale_mode`` selects the load path:
    - ``2``: exact 4-byte-aligned bulk ``uint32`` loads (when ``n_blks % 4 == 0``),
    - ``1``: shifted 4-byte-aligned ``uint32`` loads (<=5 words, when total bytes ``% 4 == 0``),
    - ``0``: universal 1-byte ``uint8`` packing fallback.
    """
    if bscale_mode == 2 and (n_blks % 4 == 0):
        return load_bscales_u32_4(bscale_u32_ptr, bs_off >> 2, n_blks // 4)
    if bscale_mode >= 1:
        w_base = bs_off >> 2
        sh = ((bs_off & 3) << 3).to(gl.uint32)
        u0 = gl.load(bscale_u32_ptr + gl.minimum(w_base, max_u32_idx))
        u1 = gl.load(bscale_u32_ptr + gl.minimum(w_base + 1, max_u32_idx)) if n_blks > 1 else u0
        u2 = gl.load(bscale_u32_ptr + gl.minimum(w_base + 2, max_u32_idx)) if n_blks > 5 else u1
        u3 = gl.load(bscale_u32_ptr + gl.minimum(w_base + 3, max_u32_idx)) if n_blks > 9 else u2
        u4 = gl.load(bscale_u32_ptr + gl.minimum(w_base + 4, max_u32_idx)) if n_blks > 13 else u3
        w0 = _align_u32_pair(u0, u1, sh)
        w1 = _align_u32_pair(u1, u2, sh) if n_blks > 4 else w0
        w2 = _align_u32_pair(u2, u3, sh) if n_blks > 8 else w0
        w3 = _align_u32_pair(u3, u4, sh) if n_blks > 12 else w0
        return w0, w1, w2, w3
    return _load_bscales_u8_4(bscale_u8_ptr, bs_off, n_blks)


@gluon.jit
def load_bscales_packed(block_scales_ptr, bscale_u32, bs_off, n_blks: gl.constexpr):
    """Load ``1..16`` block scales into 4 packed ``u32`` words (bulk ``u32`` if ``n_blks%4==0``)."""
    if n_blks % 4 == 0:
        return load_bscales_u32_4(bscale_u32, bs_off >> 2, n_blks // 4)
    return _load_bscales_u8_4(block_scales_ptr, bs_off, n_blks)


@gluon.jit
def extract_u8(w0, w1, w2, w3, kb: gl.constexpr):
    """Extract byte ``kb`` (0..15) from four preloaded uint32 block-scale words."""
    w = w0 if kb < 4 else (w1 if kb < 8 else (w2 if kb < 12 else w3))
    sh: gl.constexpr = (kb % 4) * 8
    return ((w >> sh) & 0xFF).to(gl.uint8)


@gluon.jit
def prep_b64_row_2d(
    rel,
    wb,
    sbase,
    valid_in,
    bpr: gl.constexpr,
    t_2d,
    z_i32,
    z_i64,
    has_slot: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Compute clamped 2-D ``(nw, 32)`` unified ``b64`` metadata for one output row."""
    if has_row_offsets:
        ne = valid_in & (rel >= 0) & (wb > 0)
        byte_off = (sbase + gl.maximum(rel, 0) * bpr) if has_slot else (gl.maximum(rel, 0) * bpr)
        wpb_1d = gl.where(ne, (wb >> 2).to(gl.int32), 0)
        sb_1d = gl.minimum(gl.maximum(wb, 0) * 8, 128 * 12) // 128
    else:
        ne = valid_in
        byte_off = (sbase + rel * bpr) if has_slot else (rel * bpr)
        wpb_1d = (wb >> 2).to(gl.int32)
        sb_1d = wb >> 4
    rw = gl.where(ne, byte_off >> 2, 0)[:, None] + z_i64
    wpb = wpb_1d[:, None] + z_i32
    sb = sb_1d[:, None] + z_i32
    loff = gl.minimum(t_2d << 1, (gl.maximum(wpb - 1, 0) >> 1) << 1)
    return ne, rw, wpb, sb, loff


@gluon.jit
def load_row_base_off(row_offsets_ptr, has_row_offsets: gl.constexpr = True):
    """Load scalar row-0 offset when variable-row, else constant 0 (SGPR-hoistable)."""
    return gl.load(row_offsets_ptr).to(gl.int64) if has_row_offsets else gl.full((), 0, gl.int64)


@gluon.jit
def load_validated_slot_base(
    slot_offsets_ptr,
    row_offsets_ptr,
    slot,
    roff_slot_stride,
    max_slot_base,
    slot_ok,
    block_size: gl.constexpr,
    slot_byte_stride=0,
    has_row_offsets: gl.constexpr = True,
    check_bounds: gl.constexpr = True,
    load_boff: gl.constexpr = True,
):
    """Load 3-D uniform or 1-D variable-row slot base with 8B (``bs=256``) / 4B alignment check."""
    if has_row_offsets:
        slot_align_mask: gl.constexpr = 7 if block_size == 256 else 3
        sob = slot * roff_slot_stride
        raw_sb = gl.load(slot_offsets_ptr + slot).to(gl.int64)
        boff = gl.load(row_offsets_ptr + sob).to(gl.int64) if load_boff else (slot.to(gl.int64) * 0)
        vbase = (raw_sb >= 0) & ((raw_sb & slot_align_mask) == 0) & slot_ok
        if check_bounds:
            vbase = vbase & (raw_sb <= max_slot_base)
        sbase = gl.where(vbase, raw_sb, 0)
        return sob, boff, vbase, sbase
    s64 = slot.to(gl.int64)
    z64 = s64 * 0
    return z64, z64, slot_ok, gl.where(slot_ok, s64 * (z64 + slot_byte_stride), 0)


@gluon.jit
def load_row_offset_span(
    row_offsets_ptr,
    sob,
    r64,
    base_off,
    sbase,
    has_slot: gl.constexpr = False,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Load or synthesize ``(rel, wb)`` (relative per-block offset & byte width) for one row."""
    if has_row_offsets:
        off_ptr = (row_offsets_ptr + sob + r64) if has_slot else (row_offsets_ptr + r64)
        off_lo = gl.load(off_ptr).to(gl.int64)
        off_hi = gl.load(off_ptr + 1).to(gl.int64)
        return off_lo - base_off, (off_hi - off_lo).to(gl.int32)
    z_off = ((sbase * 0) + (r64 * 0)) if has_slot else (r64 * 0)
    ub64 = z_off + uniform_bpb
    return r64 * ub64, ub64.to(gl.int32)


@gluon.jit
def load_validated_row_meta(
    row_offsets_ptr,
    sob,
    row_safe,
    boff,
    sbase,
    valid_in,
    bpr64,
    block_size: gl.constexpr,
    has_slot: gl.constexpr = False,
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Load validated per-row Trellis bitstream base, width, and effective ``step_bits``."""
    num_steps: gl.constexpr = block_size // 2
    rel, wb = load_row_offset_span(
        row_offsets_ptr,
        sob,
        row_safe,
        boff,
        sbase,
        has_slot=has_slot,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    if has_row_offsets:
        ne = valid_in & (rel >= 0) & (wb > 0)
        rel_bytes = gl.maximum(rel, 0) * bpr64
        row_base = (sbase + rel_bytes) if has_slot else rel_bytes
        eff_sb = gl.minimum(gl.maximum(wb, 0) * 8, num_steps * 12) // num_steps
    else:
        ne = valid_in
        row_base = (sbase + rel * bpr64) if has_slot else (rel * bpr64)
        eff_sb = ((wb.to(gl.uint32) << 3) // num_steps).to(gl.int32)
    return ne, row_base, wb, eff_sb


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
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Load clamped 2-D/3-D per-warp ``b64`` row metadata with separate ``rw`` and ``loff``."""
    ok = row_idx < out_features
    r64 = gl.minimum(row_idx, out_features - 1).to(gl.int64)
    rel, wb = load_row_offset_span(
        row_offsets_ptr,
        sob,
        r64,
        base_off,
        sbase,
        has_slot=has_slot,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    valid_in = (vbase & ok) if has_slot else ok
    ne, rw, wpb, sb, loff = prep_b64_row_2d(
        rel, wb, sbase, valid_in, bpr, t_2d, z_i32, z_i64, has_slot, has_row_offsets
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
    uniform_bpb=0,
    has_row_offsets: gl.constexpr = True,
):
    """Load 2-D dense per-warp ``b64`` row metadata with combined ``rw + loff`` base."""
    rok, rsafe, rne, rw, loff, rwpb, rwpb64, rsb = load_b64_row_meta(
        row_offsets_ptr,
        0,
        rn,
        out_features,
        base_off,
        0,
        True,
        bpr,
        t_2d,
        z_i32,
        z_i64,
        False,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    return rok, rsafe, rne, rwpb, rwpb64, rsb, rw + loff


@gluon.jit
def prefetch_row_bscales_and_3blks(
    row_offsets_ptr,
    bscale_u8_ptr,
    bscale_u32_ptr,
    bs_u32_ptr,
    base_off,
    rn,
    out_features,
    t_2d,
    z_i32,
    z_i64,
    bpr: gl.constexpr,
    uniform_bpb=0,
    bscale_mode: gl.constexpr = 2,
    has_row_offsets: gl.constexpr = True,
):
    """Load 2-D row metadata, then FIFO-ordered ``block_scales`` BEFORE 3-block weight prefetch."""
    n_halves: gl.constexpr = 2 if bpr > 16 else 1
    half_b: gl.constexpr = 16 if bpr > 16 else bpr
    rem_b: gl.constexpr = bpr - half_b

    rok, rsafe, rne, rwpb, rwpb64, rsb, rbase = load_row_meta_2d(
        row_offsets_ptr,
        base_off,
        rn,
        out_features,
        t_2d,
        z_i32,
        z_i64,
        bpr,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    max_u32_idx = ((out_features.to(gl.int64) * bpr) >> 2) - 1
    bs_row_off = rsafe * bpr
    bs_a0, bs_a1, bs_a2, bs_a3 = load_bscales_chunk(
        bscale_u8_ptr, bscale_u32_ptr, bs_row_off, max_u32_idx, half_b, bscale_mode
    )
    if n_halves == 2:
        bs_b0, bs_b1, bs_b2, bs_b3 = load_bscales_chunk(
            bscale_u8_ptr, bscale_u32_ptr, bs_row_off + 16, max_u32_idx, rem_b, bscale_mode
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
    xs,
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
    accs,
    active_m: gl.constexpr,
):
    """Decode one 256-weight ``b64`` block and accumulate ``v_dot4_i32_i8`` for ``active_m``."""
    pa, pb = decode_b64_pair(w01, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b)
    out = ()
    for mi in gl.static_range(active_m):
        x = xs[mi]
        a = gluon_dot4_i32_i8(pa, x.to(gl.uint32), accs[mi])
        a = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), a)
        out += (a,)
    return out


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
    accs,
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
    reset_smem_kb: gl.constexpr = False,
    clamp_prefetch: gl.constexpr = False,
    smem_kb_off: gl.constexpr = -1,
):
    """Decode ``n_blks`` (<=16) LDS-cached blocks for any ``block_m`` with 3-block prefetch."""
    smem_base: gl.constexpr = (
        smem_kb_off if smem_kb_off >= 0 else (0 if reset_smem_kb else kb_offset)
    )
    for kb in gl.static_range(n_blks):
        if clamp_prefetch:
            pk = gl.minimum(kb_offset + kb + 3, bpr - 1).to(gl.int64)
            wn = load_b64_evict(bs_u32, rbase + pk * rwpb64)
        else:
            wn = (
                load_b64_evict(bs_u32, rbase + (kb_offset + kb + 3) * rwpb64)
                if kb_offset + kb + 3 < bpr
                else w0
            )
        sc = extract_u8(bs0, bs1, bs2, bs3, kb)[:, None] + z_u8
        pa, pb = decode_b64_pair(
            w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
        )
        next_accs = ()
        for mi in gl.static_range(block_m):
            x = smem_xq.slice(mi * smem_bpr + smem_base + kb, 1, dim=0).load(acc_layout) + z_u64
            a = gluon_dot4_i32_i8(pa, x.to(gl.uint32), accs[mi])
            a = gluon_dot4_i32_i8(pb, (x >> 32).to(gl.uint32), a)
            next_accs += (a,)
        accs = next_accs
        if ((kb + 1) % fence_every == 0) and (clamp_prefetch or (kb_offset + kb < bpr - 1)):
            if fence_all_m:
                accs = fence_accs(accs, block_m)
            else:
                fenced = (fence_i32(accs[0]),)
                for mi in gl.static_range(1, block_m):
                    fenced += (accs[mi],)
                accs = fenced
        w0, w1, w2 = w1, w2, wn
    return w0, w1, w2, accs


__all__ = [
    "decode_b64_dot4_m",
    "decode_b64_pair",
    "decode_lds_half",
    "extract_u8",
    "load_b64_evict",
    "load_b64_row_meta",
    "load_bscales_chunk",
    "load_bscales_packed",
    "load_bscales_u32_4",
    "load_row_base_off",
    "load_row_meta_2d",
    "load_row_offset_span",
    "load_validated_row_meta",
    "load_validated_slot_base",
    "prefetch_row_bscales_and_3blks",
    "prep_b64_row_2d",
]
