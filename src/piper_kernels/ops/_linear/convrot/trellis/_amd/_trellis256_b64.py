"""Shared RDNA4 ``block_size == 256`` branchless ``b64`` Trellis v4 Gluon helpers.

Single owner for the cold-DRAM ``global_load_b64`` weight stream, FIFO-ordered ``uint32``
block-scale preloads, slice-invariant row metadata clamping, VGPR scheduling fences,
LDS-cached ``v_dot4_i32_i8`` block decode, and offline Gluon compilation shared by
``fused_rotquant_gemv.py`` and ``gemv_multiwarp.py``.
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
from piper_kernels.weights.trellis._amd.gemv_int8 import gluon_decode_row_groups
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8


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
    """Coalesced 64-bit cold-DRAM Trellis block load covering all 2..6 bpw rates."""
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
    """Load slice-invariant per-warp row metadata with empty-row memory-safety clamping."""
    rok = rn < out_features
    rsafe = gl.minimum(rn, out_features - 1).to(gl.int64)
    roff = gl.load(row_offsets_ptr + rsafe).to(gl.int64)
    rnext = gl.load(row_offsets_ptr + rsafe + 1).to(gl.int64)
    rrel = roff - base_off
    rwb = (rnext - roff).to(gl.int32)
    rne = rok & (rrel >= 0) & (rwb > 0)
    rrw = gl.where(rne, (gl.maximum(rrel, 0) * bpr) >> 2, 0)[:, None] + z_i64
    rwpb = gl.where(rne, (rwb >> 2).to(gl.int32), 0)[:, None] + z_i32
    rwpb64 = rwpb.to(gl.int64)
    rsb = (gl.minimum(gl.maximum(rwb, 0) * 8, 128 * 12) // 128)[:, None] + z_i32
    rloff = gl.minimum(t_2d << 1, (gl.maximum(rwpb - 1, 0) >> 1) << 1)
    return rok, rsafe, rne, rwpb, rwpb64, rsb, rrw + rloff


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
    """Load row metadata, then FIFO-ordered ``block_scales`` BEFORE 3-block weight prefetch."""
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
def decode_1blk_m(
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
    block_m: gl.constexpr,
):
    """Decode one 256-weight Trellis block and accumulate ``v_dot4_i32_i8`` for ``block_m`` rows."""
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
    if block_m >= 2:
        acc1 = gluon_dot4_i32_i8(pa, x1.to(gl.uint32), acc1)
        acc1 = gluon_dot4_i32_i8(pb, (x1 >> 32).to(gl.uint32), acc1)
    if block_m >= 3:
        acc2 = gluon_dot4_i32_i8(pa, x2.to(gl.uint32), acc2)
        acc2 = gluon_dot4_i32_i8(pb, (x2 >> 32).to(gl.uint32), acc2)
    if block_m >= 4:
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
        acc0, acc1, acc2, acc3 = decode_1blk_m(
            w0, sc, x0, x1, x2, x3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            acc0, acc1, acc2, acc3,
            block_m,
        )  # fmt: skip
        if ((kb + 1) % fence_every == 0) and (kb_abs < bpr - 1):
            acc0, acc1, acc2, acc3 = fence_accs(acc0, acc1, acc2, acc3, block_m)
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
    "decode_1blk_m",
    "decode_lds_half",
    "extract_u8",
    "fence_accs",
    "fence_i32",
    "load_b64_evict",
    "load_bscales_u32_4",
    "load_row_meta_2d",
    "prefetch_row_bscales_and_3blks",
]
