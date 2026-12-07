"""RDNA4 multi-warp prepared Trellis v4 W8A8 GEMV (intra-CTA Split-K & LDS ``x_q``).

Accelerates ``linear_prepared`` and ``linear_projections`` on RDNA4 (``gfx1200``/``gfx1201``)
for ``block_size == 256`` and ``M = 1..4`` while preserving bit-exact ``ConvRotInt8`` parity:

- **Intra-CTA Split-K** (``trellis_int8_dot4_splitk_gemv_kernel``): launches 1 output row
  per CTA across ``warps_k in (2, 4, 8, 16)`` K-warps with preloaded VGPR ``x_q``/``block_scales``
  and a 1-barrier LDS epilogue so tiny-N deep-K shapes saturate all CUs without global partials.
- **Multi-warp LDS ``x_q``** (``trellis_int8_dot4_lds_gemv_kernel`` &
  ``trellis_int8_dot4_multi_lds_gemv_kernel``): shares one compact LDS copy of quantized
  ``x_q`` across ``num_warps * rows_per_warp`` rows per CTA with FIFO-ordered ``block_scales``
  and 3-block cold-DRAM weight prefetching overlapped with the LDS barrier.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._amd.gemv_int8 import gluon_step_bits_v2_2

from .._policy import MAX_MULTI_GEMV_PROJS, GluonW8A8Launch, TrellisMultiGemvSlots
from ._trellis256_b64 import (
    compile_rdna4_lds_gluon_kernel,
    decode_1blk_m,
    decode_lds_half,
    fence_accs,
    load_b64_evict,
    prefetch_row_bscales_and_3blks,
)
from .policy import Rdna4MultiWarpGemvSchedule, dodge_rdna4_wave_cliff


@gluon.jit
def _run_lds_gemv_cta(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    cta_n0,
    rows,
    out_features,
    has_bias_active,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    rows_per_warp: gl.constexpr,
    bpr: gl.constexpr,
    has_bias: gl.constexpr,
):
    """Shared RDNA4 multi-warp LDS-cached ``x_q`` GEMV body for single and sibling projections."""
    # Single-row CTAs keep VGPRs <=31 (32 waves/CU); 2-row CTAs fence every 4 blocks for ILP.
    fence_every: gl.constexpr = 4 if rows_per_warp > 1 else 1
    n_halves: gl.constexpr = 2 if bpr > 16 else 1
    half_b: gl.constexpr = 16 if bpr > 16 else bpr
    rem_b: gl.constexpr = bpr - half_b
    smem_bpr: gl.constexpr = 4 if bpr <= 4 else (8 if bpr <= 8 else (16 if bpr <= 16 else 32))
    n_x_passes: gl.constexpr = 1 if nw >= smem_bpr else (smem_bpr // nw)

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=acc_layout)
    z_u64 = gl.zeros((nw, 32), dtype=gl.uint64, layout=acc_layout)

    w_ids = gl.arange(0, nw, layout=w_layout)
    w_2d = w_ids[:, None] + z_i32
    t_2d = gl.arange(0, 32, layout=t_layout)[None, :] + z_i32

    bs_u32 = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))
    base_off = gl.load(row_offsets_ptr).to(gl.int64)

    # Overlap row-0 block_scales + 3-block cold-DRAM weight prefetch with the LDS x_q fill.
    (
        r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
        r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3,
        r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3,
        p_w0, p_w1, p_w2,
    ) = prefetch_row_bscales_and_3blks(
        row_offsets_ptr, bscale_u32, bs_u32, base_off,
        cta_n0 + w_ids, out_features, t_2d, z_i32, z_i64, bpr,
    )  # fmt: skip

    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [block_m * smem_bpr, 32], smem_lay)
    m1_safe = gl.minimum(1, rows - 1).to(gl.int64)
    m2_safe = gl.minimum(2, rows - 1).to(gl.int64)
    m3_safe = gl.minimum(3, rows - 1).to(gl.int64)
    x_row_stride_u64: gl.constexpr = bpr * 32
    out_stride = out_features.to(gl.int64)

    for mi in gl.static_range(block_m):
        m_row = 0 if mi == 0 else (m1_safe if mi == 1 else (m2_safe if mi == 2 else m3_safe))
        x_row_ptr = xq_u64 + m_row * x_row_stride_u64
        for xp in gl.static_range(n_x_passes):
            xb = gl.minimum(xp * nw + w_2d, bpr - 1).to(gl.int64)
            xv = gl.load(x_row_ptr + xb * 32 + t_2d.to(gl.int64))
            smem_xq.slice(mi * smem_bpr + xp * nw, nw, dim=0).store(xv)
    gl.barrier()

    xs0 = gl.load(x_scale_ptr).to(gl.float32)
    xs1 = gl.load(x_scale_ptr + m1_safe).to(gl.float32) if block_m >= 2 else xs0
    xs2 = gl.load(x_scale_ptr + m2_safe).to(gl.float32) if block_m >= 3 else xs0
    xs3 = gl.load(x_scale_ptr + m3_safe).to(gl.float32) if block_m >= 4 else xs0

    for ri in gl.static_range(rows_per_warp):
        if ri == 0:
            rok, rsafe, rne, rwpb, rwpb64, rsb, rbase = (
                r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
            )  # fmt: skip
            bs_a0, bs_a1, bs_a2, bs_a3 = r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3
            bs_b0, bs_b1, bs_b2, bs_b3 = r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3
            w0, w1, w2 = p_w0, p_w1, p_w2
        else:
            (
                rok, rsafe, rne, rwpb, rwpb64, rsb, rbase,
                bs_a0, bs_a1, bs_a2, bs_a3,
                bs_b0, bs_b1, bs_b2, bs_b3,
                w0, w1, w2,
            ) = prefetch_row_bscales_and_3blks(
                row_offsets_ptr, bscale_u32, bs_u32, base_off,
                cta_n0 + ri * nw + w_ids, out_features, t_2d, z_i32, z_i64, bpr,
            )  # fmt: skip

        le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, rsb, rwpb, 256, True, False)
        le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
            t_2d * 4 + 2, rsb, rwpb, 256, True, False
        )
        acc0, acc1, acc2, acc3 = z_i32, z_i32, z_i32, z_i32

        w0, w1, w2, acc0, acc1, acc2, acc3 = decode_lds_half(
            bs_u32, rbase, rwpb64, smem_xq,
            w0, w1, w2, bs_a0, bs_a1, bs_a2, bs_a3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            acc0, acc1, acc2, acc3, z_u8, z_u64,
            acc_layout, smem_bpr, 0, half_b, bpr, block_m, fence_every,
        )  # fmt: skip
        if n_halves == 2:
            w0, w1, w2, acc0, acc1, acc2, acc3 = decode_lds_half(
                bs_u32, rbase, rwpb64, smem_xq,
                w0, w1, w2, bs_b0, bs_b1, bs_b2, bs_b3,
                le_a, lo_a, odd_a, r0_a, d1_a,
                le_b, lo_b, odd_b, r0_b, d1_b,
                acc0, acc1, acc2, acc3, z_u8, z_u64,
                acc_layout, smem_bpr, 16, rem_b, bpr, block_m, fence_every,
            )  # fmt: skip

        rs = gl.load(rscale_ptr + rsafe).to(gl.float32)
        if has_bias:
            bi = gl.load(bias_ptr + rsafe, mask=rok & has_bias_active, other=0.0).to(gl.float32)
        else:
            bi = gl.zeros_like(rs)
        for mi in gl.static_range(block_m):
            acc = acc0 if mi == 0 else (acc1 if mi == 1 else (acc2 if mi == 2 else acc3))
            xs = xs0 if mi == 0 else (xs1 if mi == 1 else (xs2 if mi == 2 else xs3))
            tot = gl.where(rne, gl.sum(acc, axis=1), 0)
            val = (tot.to(gl.float32) * xs) * rs + bi
            gl.store(
                out_ptr + mi * out_stride + rsafe,
                val.to(out_ptr.dtype.element_ty),
                mask=rok & (mi < rows),
            )


@gluon.jit(do_not_specialize=["rows", "out_features"])
def trellis_int8_dot4_splitk_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    warps_k: gl.constexpr,
    bpw_k: gl.constexpr,
    block_m: gl.constexpr,
    has_bias: gl.constexpr,
):
    """RDNA4 intra-CTA Split-K Trellis v4 GEMV (1 row/CTA x ``warps_k`` K-warps, VGPR ``x_q``)."""
    pid_n = gl.program_id(0)
    if pid_n >= out_features:
        return

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [warps_k, 1], [1, 0])
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    z_i32 = gl.zeros((warps_k, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((warps_k, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((warps_k, 32), dtype=gl.uint8, layout=acc_layout)

    wk_ids = gl.arange(0, warps_k, layout=w_layout)
    t_1d = gl.arange(0, 32, layout=t_layout)
    t_2d = t_1d[None, :] + z_i32

    n64 = pid_n.to(gl.int64)
    bpr: gl.constexpr = warps_k * bpw_k
    base_off = gl.load(row_offsets_ptr).to(gl.int64)
    row_off = gl.load(row_offsets_ptr + n64).to(gl.int64)
    row_next = gl.load(row_offsets_ptr + n64 + 1).to(gl.int64)
    rel_off = row_off - base_off
    wb = (row_next - row_off).to(gl.int32)
    ne = (rel_off >= 0) & (wb > 0)

    rw_s = gl.where(ne, (gl.maximum(rel_off, 0) * bpr) >> 2, 0)
    wpb_s = gl.where(ne, (wb >> 2).to(gl.int32), 0)
    wpb64_s = wpb_s.to(gl.int64)
    sb_s = gl.minimum(gl.maximum(wb, 0) * 8, 128 * 12) // 128

    wpb_2d = wpb_s + z_i32
    sb_2d = sb_s + z_i32
    loff = gl.minimum(t_2d << 1, (gl.maximum(wpb_2d - 1, 0) >> 1) << 1)

    bs_u32 = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))

    k0_1d = wk_ids.to(gl.int64) * bpw_k
    k0_2d = k0_1d[:, None] + z_i64
    base = rw_s + loff.to(gl.int64) + k0_2d * wpb64_s
    xq_base = k0_2d * 32 + t_2d.to(gl.int64)

    # Preload block scales & row-0 x_q BEFORE 3-block cold-DRAM weight prefetch.
    if bpw_k == 4:
        bs_w = gl.load(bscale_u32 + ((n64 * bpr + k0_1d) >> 2))
    elif bpw_k == 3:
        bs_w = (
            gl.load(bscale_u8_ptr + n64 * bpr + k0_1d).to(gl.uint32)
            | (gl.load(bscale_u8_ptr + n64 * bpr + k0_1d + 1).to(gl.uint32) << 8)
            | (gl.load(bscale_u8_ptr + n64 * bpr + k0_1d + 2).to(gl.uint32) << 16)
        )
    else:
        bs_w = gl.load(bscale_u8_ptr + n64 * bpr + k0_1d).to(gl.uint32) | (
            gl.load(bscale_u8_ptr + n64 * bpr + k0_1d + 1).to(gl.uint32) << 8
        )

    x0 = gl.load(xq_u64 + xq_base)
    x1 = gl.load(xq_u64 + xq_base + 32)
    x2 = gl.load(xq_u64 + xq_base + 64) if bpw_k >= 3 else x0
    x3 = gl.load(xq_u64 + xq_base + 96) if bpw_k >= 4 else x0

    w0 = load_b64_evict(bs_u32, base)
    w1 = load_b64_evict(bs_u32, base + wpb64_s)
    w2 = load_b64_evict(bs_u32, base + 2 * wpb64_s) if bpw_k >= 3 else w0

    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb_2d, wpb_2d, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
        t_2d * 4 + 2, sb_2d, wpb_2d, 256, True, False
    )

    acc0, acc1, acc2, acc3 = z_i32, z_i32, z_i32, z_i32
    m1_safe = gl.minimum(1, rows - 1).to(gl.int64)
    m2_safe = gl.minimum(2, rows - 1).to(gl.int64)
    m3_safe = gl.minimum(3, rows - 1).to(gl.int64)
    x_row_stride_u64: gl.constexpr = bpr * 32

    for kb in gl.static_range(bpw_k):
        wn = load_b64_evict(bs_u32, base + (kb + 3) * wpb64_s) if kb + 3 < bpw_k else w0
        sc = (((bs_w >> (kb * 8)) & 0xFF).to(gl.uint8))[:, None] + z_u8
        xm0 = x0 if kb == 0 else (x1 if kb == 1 else (x2 if kb == 2 else x3))
        xm1 = (
            gl.load(xq_u64 + m1_safe * x_row_stride_u64 + xq_base + kb * 32)
            if block_m >= 2
            else xm0
        )
        xm2 = (
            gl.load(xq_u64 + m2_safe * x_row_stride_u64 + xq_base + kb * 32)
            if block_m >= 3
            else xm0
        )
        xm3 = (
            gl.load(xq_u64 + m3_safe * x_row_stride_u64 + xq_base + kb * 32)
            if block_m >= 4
            else xm0
        )
        acc0, acc1, acc2, acc3 = decode_1blk_m(
            w0, sc, xm0, xm1, xm2, xm3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            acc0, acc1, acc2, acc3,
            block_m,
        )  # fmt: skip
        if kb < bpw_k - 1:
            acc0, acc1, acc2, acc3 = fence_accs(acc0, acc1, acc2, acc3, block_m)
        w0, w1, w2 = w1, w2, wn

    # 1-barrier LDS reduction across warps_k K-warps; only warp 0 writes the output scalar.
    smem_red_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_red = gl.allocate_shared_memory(gl.int32, [block_m * 32], smem_red_lay)
    for mi in gl.static_range(block_m):
        acc = acc0 if mi == 0 else (acc1 if mi == 1 else (acc2 if mi == 2 else acc3))
        w_sum = gl.where(ne, gl.sum(acc, axis=1), 0)
        smem_red.slice(mi * 32, warps_k, dim=0).store(w_sum)
    gl.barrier()

    rs = gl.load(rscale_ptr + n64).to(gl.float32)
    bi = gl.load(bias_ptr + n64).to(gl.float32) if has_bias else gl.full((), 0.0, gl.float32)
    out_stride = out_features.to(gl.int64)
    in_wk = t_1d < warps_k
    n_1d = n64 + gl.zeros((warps_k,), dtype=gl.int64, layout=w_layout)
    z_f32_w = gl.zeros((warps_k,), dtype=gl.float32, layout=w_layout)
    for mi in gl.static_range(block_m):
        if mi < rows:
            vals = smem_red.slice(mi * 32, 32, dim=0).load(t_layout)
            tot = gl.sum(gl.where(in_wk, vals, 0))
            xs = gl.load(x_scale_ptr + mi).to(gl.float32)
            val = ((tot.to(gl.float32) * xs) * rs + bi) + z_f32_w
            gl.store(
                out_ptr + mi * out_stride + n_1d,
                val.to(out_ptr.dtype.element_ty),
                mask=wk_ids == 0,
            )


@gluon.jit(do_not_specialize=["rows", "out_features"])
def trellis_int8_dot4_lds_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    rows_per_warp: gl.constexpr,
    bpr: gl.constexpr,
    has_bias: gl.constexpr,
):
    """RDNA4 multi-warp LDS-cached ``x_q`` Trellis v4 W8A8 GEMV."""
    pid_n = gl.program_id(0)
    cta_n0 = pid_n * (nw * rows_per_warp)
    if cta_n0 >= out_features:
        return
    _run_lds_gemv_cta(
        xq_u32_ptr, x_scale_ptr, bs_u8_ptr, bscale_u8_ptr, rscale_ptr, bias_ptr,
        row_offsets_ptr, out_ptr, cta_n0, rows, out_features, True,
        nw=nw, block_m=block_m, rows_per_warp=rows_per_warp, bpr=bpr, has_bias=has_bias,
    )  # fmt: skip


@gluon.jit(do_not_specialize=["rows", "n0", "n1", "n2", "n3"])
def trellis_int8_dot4_multi_lds_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs0_ptr, bscale0_ptr, rscale0_ptr, bias0_ptr, roff0_ptr, out0_ptr, n0,
    bs1_ptr, bscale1_ptr, rscale1_ptr, bias1_ptr, roff1_ptr, out1_ptr, n1,
    bs2_ptr, bscale2_ptr, rscale2_ptr, bias2_ptr, roff2_ptr, out2_ptr, n2,
    bs3_ptr, bscale3_ptr, rscale3_ptr, bias3_ptr, roff3_ptr, out3_ptr, n3,
    rows,
    num_projs: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    rows_per_warp: gl.constexpr,
    bpr: gl.constexpr,
    bias_mask: gl.constexpr,
):  # fmt: skip
    """RDNA4 multi-warp LDS-cached ``x_q`` GEMV across 2..4 sibling Trellis projections."""
    cta_n: gl.constexpr = nw * rows_per_warp
    pid = gl.program_id(0)
    g0 = (n0 + cta_n - 1) // cta_n
    g1 = (n1 + cta_n - 1) // cta_n
    g2 = (n2 + cta_n - 1) // cta_n if num_projs >= 3 else 0
    g3 = (n3 + cta_n - 1) // cta_n if num_projs >= 4 else 0
    g01 = g0 + g1
    g012 = g01 + g2
    if pid >= g012 + g3:
        return

    if num_projs >= 4 and pid >= g012:
        local_pid, out_n, hb = pid - g012, n3, (bias_mask & 8) != 0
        bs_ptr, bscale_ptr, rscale_ptr, bias_ptr, roff_ptr, out_ptr = (
            bs3_ptr, bscale3_ptr, rscale3_ptr, bias3_ptr, roff3_ptr, out3_ptr,
        )  # fmt: skip
    elif num_projs >= 3 and pid >= g01:
        local_pid, out_n, hb = pid - g01, n2, (bias_mask & 4) != 0
        bs_ptr, bscale_ptr, rscale_ptr, bias_ptr, roff_ptr, out_ptr = (
            bs2_ptr, bscale2_ptr, rscale2_ptr, bias2_ptr, roff2_ptr, out2_ptr,
        )  # fmt: skip
    elif pid >= g0:
        local_pid, out_n, hb = pid - g0, n1, (bias_mask & 2) != 0
        bs_ptr, bscale_ptr, rscale_ptr, bias_ptr, roff_ptr, out_ptr = (
            bs1_ptr, bscale1_ptr, rscale1_ptr, bias1_ptr, roff1_ptr, out1_ptr,
        )  # fmt: skip
    else:
        local_pid, out_n, hb = pid, n0, (bias_mask & 1) != 0
        bs_ptr, bscale_ptr, rscale_ptr, bias_ptr, roff_ptr, out_ptr = (
            bs0_ptr, bscale0_ptr, rscale0_ptr, bias0_ptr, roff0_ptr, out0_ptr,
        )  # fmt: skip

    _run_lds_gemv_cta(
        xq_u32_ptr, x_scale_ptr, bs_ptr, bscale_ptr, rscale_ptr, bias_ptr,
        roff_ptr, out_ptr, local_pid * cta_n, rows, out_n, hb,
        nw=nw, block_m=block_m, rows_per_warp=rows_per_warp, bpr=bpr, has_bias=(bias_mask != 0),
    )  # fmt: skip


def _is_b64_proj_aligned(
    bitstreams: torch.Tensor, block_scales: torch.Tensor, *, need_bscale_u32: bool
) -> bool:
    """Return True when one Trellis projection satisfies 64-bit bitstream & scale alignment."""
    return (
        bitstreams.data_ptr() % 8 == 0
        and bitstreams.numel() >= 8
        and bitstreams.numel() % 8 == 0
        and (not need_bscale_u32 or block_scales.data_ptr() % 4 == 0)
    )


def launch_w8a8_multiwarp_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    launch: GluonW8A8Launch,
    schedule: Rdna4MultiWarpGemvSchedule,
) -> bool:
    """Launch RDNA4 multi-warp prepared Trellis GEMV (Split-K or LDS) if pointer-aligned."""
    need_bscale_u32 = schedule.mode == "lds" or schedule.bpw_k == 4
    if input_qdata.data_ptr() % 8 != 0 or not _is_b64_proj_aligned(
        bitstreams, block_scales, need_bscale_u32=need_bscale_u32
    ):
        return False

    bias_arg = bias if bias is not None else output
    fence_opts = lds_only_fence_options(True)
    with device_context(input_qdata.device):
        if schedule.mode == "splitk":
            grid_n = dodge_rdna4_wave_cliff(launch.n, schedule.num_warps)
            trellis_int8_dot4_splitk_gemv_kernel[(grid_n,)](
                input_qdata.view(torch.uint32),
                input_scale.reshape(-1),
                bitstreams.view(-1),
                block_scales,
                scale.reshape(-1),
                bias_arg,
                row_offsets,
                output,
                launch.m,
                launch.n,
                warps_k=schedule.num_warps,
                bpw_k=schedule.bpw_k,
                block_m=schedule.block_m,
                has_bias=launch.has_bias,
                num_warps=schedule.num_warps,
                **fence_opts,
            )
            return True

        cta_n = schedule.num_warps * schedule.rows_per_warp
        grid_n = dodge_rdna4_wave_cliff(triton.cdiv(launch.n, cta_n), schedule.num_warps)
        trellis_int8_dot4_lds_gemv_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            scale.reshape(-1),
            bias_arg,
            row_offsets,
            output,
            launch.m,
            launch.n,
            nw=schedule.num_warps,
            block_m=schedule.block_m,
            rows_per_warp=schedule.rows_per_warp,
            bpr=launch.blocks_per_row,
            has_bias=launch.has_bias,
            num_warps=schedule.num_warps,
            **fence_opts,
        )
    return True


def launch_w8a8_multi_lds_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    schedule: Rdna4MultiWarpGemvSchedule,
) -> bool:
    """Launch RDNA4 multi-warp LDS-cached ``x_q`` GEMV across 2..4 sibling projections."""
    if (
        schedule.mode != "lds"
        or input_qdata.data_ptr() % 8 != 0
        or not all(
            _is_b64_proj_aligned(slots.bitstreams[i], slots.block_scales[i], need_bscale_u32=True)
            for i in range(slots.num_projs)
        )
    ):
        return False

    cta_n = schedule.num_warps * schedule.rows_per_warp
    total_ctas = sum(triton.cdiv(slots.ns[i], cta_n) for i in range(slots.num_projs))
    grid_n = dodge_rdna4_wave_cliff(total_ctas, schedule.num_warps)
    proj_args = [
        arg
        for i in range(MAX_MULTI_GEMV_PROJS)
        for arg in (
            slots.bitstreams[i],
            slots.block_scales[i],
            slots.scales[i],
            slots.biases[i],
            slots.row_offsets[i],
            slots.outputs[i],
            slots.ns[i],
        )
    ]
    fence_opts = lds_only_fence_options(True)
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_lds_gemv_kernel[(grid_n,)](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *proj_args,
            slots.m,
            num_projs=slots.num_projs,
            nw=schedule.num_warps,
            block_m=schedule.block_m,
            rows_per_warp=schedule.rows_per_warp,
            bpr=slots.blocks_per_row,
            bias_mask=slots.bias_mask,
            num_warps=schedule.num_warps,
            **fence_opts,
        )
    return True


def compile_int8_multiwarp_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4MultiWarpGemvSchedule,
    blocks_per_row: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 multi-warp prepared Trellis GEMV kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    signature = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        "bias_ptr": bias_ty,
        "row_offsets_ptr": "*i32",
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
    }
    if schedule.mode == "splitk":
        kernel: object = trellis_int8_dot4_splitk_gemv_kernel
        constexprs: dict[str, object] = {
            "warps_k": schedule.num_warps,
            "bpw_k": schedule.bpw_k,
            "block_m": schedule.block_m,
            "has_bias": bias_dtype is not None,
        }
    else:
        kernel = trellis_int8_dot4_lds_gemv_kernel
        constexprs = {
            "nw": schedule.num_warps,
            "block_m": schedule.block_m,
            "rows_per_warp": schedule.rows_per_warp,
            "bpr": blocks_per_row,
            "has_bias": bias_dtype is not None,
        }
    return compile_rdna4_lds_gluon_kernel(
        kernel,
        target,
        signature,
        constexprs,
        num_warps=schedule.num_warps,
        compile_fn=compile_fn,
    )


def compile_int8_multi_lds_gemv(
    target: GPUTarget,
    *,
    num_projs: int,
    schedule: Rdna4MultiWarpGemvSchedule,
    blocks_per_row: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 multi-warp LDS sibling-projection GEMV kernel offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    signature: dict[str, str] = {"xq_u32_ptr": "*u32", "x_scale_ptr": "*fp32"}
    for i in range(MAX_MULTI_GEMV_PROJS):
        signature.update(
            {
                f"bs{i}_ptr": "*u8",
                f"bscale{i}_ptr": "*u8",
                f"rscale{i}_ptr": "*fp32",
                f"bias{i}_ptr": bias_ty,
                f"roff{i}_ptr": "*i32",
                f"out{i}_ptr": out_ty,
                f"n{i}": "i32",
            }
        )
    signature["rows"] = "i32"
    constexprs: dict[str, object] = {
        "num_projs": num_projs,
        "nw": schedule.num_warps,
        "block_m": schedule.block_m,
        "rows_per_warp": schedule.rows_per_warp,
        "bpr": blocks_per_row,
        "bias_mask": ((1 << num_projs) - 1) if bias_dtype is not None else 0,
    }
    return compile_rdna4_lds_gluon_kernel(
        trellis_int8_dot4_multi_lds_gemv_kernel,
        target,
        signature,
        constexprs,
        num_warps=schedule.num_warps,
        compile_fn=compile_fn,
    )


__all__ = [
    "compile_int8_multi_lds_gemv",
    "compile_int8_multiwarp_gemv",
    "launch_w8a8_multi_lds_gemv",
    "launch_w8a8_multiwarp_gemv",
    "trellis_int8_dot4_lds_gemv_kernel",
    "trellis_int8_dot4_multi_lds_gemv_kernel",
    "trellis_int8_dot4_splitk_gemv_kernel",
]
