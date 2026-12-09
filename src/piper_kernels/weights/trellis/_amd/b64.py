"""Shared RDNA4 ``block_size == 256`` branchless ``b64`` Trellis v4 Gluon helpers.

Single L1 owner for the cold-DRAM ``global_load_b64`` weight stream, FIFO-ordered ``uint32``
block-scale preloads, slice-invariant row metadata clamping (2-D dense and 3-D slotted),
VGPR scheduling fences, cooperative LDS ``x_q`` staging, LDS-cached ``v_dot4_i32_i8`` block
decode, gfx1201 wave-cliff grid dodging, and offline RDNA4 LDS Gluon compilation shared across
dense Trellis ``linear`` and ``moe_ffn``.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from collections.abc import Mapping

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile

from .gemv_int8 import gluon_decode_row_groups
from .isa import gluon_dot4_i32_i8

_GFX1201_WAVE_GRID_PERIOD = 2048
_GFX1201_WAVE_GRID_CLIFF_LO = 2033


def dodge_rdna4_wave_cliff(
    ctas: int,
    waves_per_cta: int,
    *,
    pad_ctas: int | None = None,
) -> int:
    """Pad ``ctas`` past gfx1201's 2048-wave occupancy-multiple stall cliffs."""
    waves = ctas * waves_per_cta
    lead = _GFX1201_WAVE_GRID_PERIOD - _GFX1201_WAVE_GRID_CLIFF_LO
    shifted = waves + lead
    pad = max(2, (32 + waves_per_cta - 1) // waves_per_cta) if pad_ctas is None else pad_ctas
    if waves >= _GFX1201_WAVE_GRID_CLIFF_LO and (
        shifted % _GFX1201_WAVE_GRID_PERIOD < lead + pad * waves_per_cta
    ):
        cliff_waves = (shifted // _GFX1201_WAVE_GRID_PERIOD) * _GFX1201_WAVE_GRID_PERIOD
        return (cliff_waves + waves_per_cta - 1) // waves_per_cta + pad
    return ctas


@gluon.jit
def gluon_wave32_basis(nw: gl.constexpr):
    """Return shared ``(nw, 32)`` wave32 coordinates and zero tensors."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=acc_layout)
    z_u64 = gl.zeros((nw, 32), dtype=gl.uint64, layout=acc_layout)
    t_1d = gl.arange(0, 32, layout=t_layout)
    w_ids = gl.arange(0, nw, layout=w_layout)
    return t_1d, t_1d[None, :] + z_i32, w_ids, w_ids[:, None] + z_i32, z_i32, z_i64, z_u8, z_u64


@gluon.jit
def fence_i32(acc):
    """Zero-instruction scheduling barrier bounding VGPR live ranges across K-blocks."""
    return gl.inline_asm_elementwise(
        asm="; fence",
        constraints="=v,0",
        args=[acc],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def fence_accs(acc0, acc1, acc2, acc3, block_m: gl.constexpr):
    """Apply scheduling fences across active batch accumulators to bound VGPR lifetimes."""
    acc0 = fence_i32(acc0)
    if block_m >= 2:
        acc1 = fence_i32(acc1)
    if block_m >= 3:
        acc2 = fence_i32(acc2)
    if block_m >= 4:
        acc3 = fence_i32(acc3)
    return acc0, acc1, acc2, acc3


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
def _store_xq_smem_lane(
    smem_xq,
    xq_u64,
    m_i,
    off_t,
    dst_row: gl.constexpr,
    nw: gl.constexpr,
    k_u64: gl.constexpr,
):
    val = gl.load(xq_u64 + m_i.to(gl.int64) * k_u64 + off_t)
    smem_xq.slice(dst_row, nw, dim=0).store(val)


@gluon.jit
def load_xq_smem_m(
    smem_xq,
    xq_u64,
    m0,
    m1,
    m2,
    m3,
    w_2d,
    t_2d,
    bpr: gl.constexpr,
    smem_bpr: gl.constexpr,
    nw: gl.constexpr,
    active_m: gl.constexpr,
):
    """Cooperatively stage ``active_m`` rows of quantized ``x_q`` (uint64) into compact LDS."""
    k_u64: gl.constexpr = bpr * 32
    b_passes: gl.constexpr = (bpr + nw - 1) // nw
    needs_clamp: gl.constexpr = (bpr % nw) != 0
    for bp in gl.static_range(b_passes):
        xb_raw = bp * nw + w_2d
        xb = gl.minimum(xb_raw, bpr - 1).to(gl.int64) if needs_clamp else xb_raw.to(gl.int64)
        off_t = xb * 32 + t_2d.to(gl.int64)
        _store_xq_smem_lane(smem_xq, xq_u64, m0, off_t, bp * nw, nw, k_u64)
        if active_m >= 2:
            _store_xq_smem_lane(smem_xq, xq_u64, m1, off_t, smem_bpr + bp * nw, nw, k_u64)
        if active_m >= 3:
            _store_xq_smem_lane(smem_xq, xq_u64, m2, off_t, 2 * smem_bpr + bp * nw, nw, k_u64)
        if active_m >= 4:
            _store_xq_smem_lane(smem_xq, xq_u64, m3, off_t, 3 * smem_bpr + bp * nw, nw, k_u64)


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
    pa, pb = gluon_decode_row_groups(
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
    """Decode ``n_blks`` (<=16) LDS-cached blocks from ``kb_offset`` with 3-block prefetch."""
    for kb in gl.static_range(n_blks):
        kb_abs = kb_offset + kb
        wn = load_b64_evict(bs_u32, rbase + (kb_abs + 3) * rwpb64) if kb_abs + 3 < bpr else w0
        sc = extract_u8(bs0, bs1, bs2, bs3, kb)[:, None] + z_u8
        x0 = smem_xq.slice(kb_offset + kb, 1, dim=0).load(acc_layout) + z_u64
        x1 = (
            smem_xq.slice(smem_bpr + kb_offset + kb, 1, dim=0).load(acc_layout) + z_u64
            if block_m >= 2
            else x0
        )
        x2 = (
            smem_xq.slice(2 * smem_bpr + kb_offset + kb, 1, dim=0).load(acc_layout) + z_u64
            if block_m >= 3
            else x0
        )
        x3 = (
            smem_xq.slice(3 * smem_bpr + kb_offset + kb, 1, dim=0).load(acc_layout) + z_u64
            if block_m >= 4
            else x0
        )
        acc0, acc1, acc2, acc3 = decode_b64_dot4_m(
            w0, sc, x0, x1, x2, x3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            acc0, acc1, acc2, acc3,
            block_m,
        )  # fmt: skip
        if ((kb + 1) % fence_every == 0) and (kb_abs < bpr - 1):
            if fence_all_m:
                acc0, acc1, acc2, acc3 = fence_accs(acc0, acc1, acc2, acc3, block_m)
            else:
                acc0 = fence_i32(acc0)
        w0, w1, w2 = w1, w2, wn
    return w0, w1, w2, acc0, acc1, acc2, acc3


def compile_rdna4_lds_gluon_kernel(
    kernel: object,
    target: GPUTarget,
    signature: Mapping[str, str],
    constexprs: Mapping[str, object],
    *,
    num_warps: int,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile an RDNA4 LDS Gluon kernel offline with pointer divisibility and LDS-only fences."""
    arg_names = kernel.arg_names  # type: ignore[attr-defined]
    attrs = {
        (arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    options: dict[str, object] = {
        "num_warps": num_warps,
        **lds_only_fence_options(True),
    }
    return compile_fn(
        GluonASTSource(kernel, dict(signature), constexprs=dict(constexprs), attrs=attrs),
        target,
        options,
    )


__all__ = [
    "compile_rdna4_lds_gluon_kernel",
    "decode_b64_dot4_m",
    "decode_lds_half",
    "dodge_rdna4_wave_cliff",
    "extract_u8",
    "fence_accs",
    "fence_i32",
    "gluon_wave32_basis",
    "load_b64_evict",
    "load_b64_row_meta",
    "load_bscales_u32_4",
    "load_row_meta_2d",
    "load_xq_smem_m",
    "prefetch_row_bscales_and_3blks",
    "prep_b64_row_2d",
]
