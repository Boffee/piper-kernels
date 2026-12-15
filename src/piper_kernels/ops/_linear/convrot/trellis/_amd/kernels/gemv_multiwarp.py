"""RDNA4 multi-warp prepared Trellis v4 W8A8 GEMV (intra-CTA Split-K & LDS ``x_q``).

Accelerates ``linear`` and ``linear_projections`` on RDNA4 (``gfx1200``/``gfx1201``)
for ``block_size == 256`` and ``M = 1..8`` while preserving bit-exact ``ConvRotInt8`` parity:

- **Intra-CTA Split-K** (``trellis_int8_dot4_splitk_gemv_amd_kernel``): launches 1 output row
  per CTA across ``warps_k in (2, 4, 8, 16)`` K-warps with preloaded VGPR ``x_q``/``block_scales``
  and a 1-barrier LDS epilogue so tiny-N deep-K shapes saturate all CUs without global partials.
- **Multi-warp LDS ``x_q``** (``trellis_int8_dot4_lds_gemv_amd_kernel`` &
  ``trellis_int8_dot4_multi_lds_gemv_amd_kernel``): shares one compact LDS copy of quantized
  ``x_q`` across ``num_warps * rows_per_warp`` rows per CTA with FIFO-ordered ``block_scales``
  and 3-block cold-DRAM weight prefetching overlapped with the LDS barrier.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton._amd.gluon_wave32 import (
    fence_accs,
    gluon_wave32_basis,
    load_xq_smem_m,
)
from piper_kernels.weights.trellis._amd.b64 import (
    decode_b64_pair,
    decode_lds_half_m8,
    load_b64_evict,
    prefetch_row_bscales_and_3blks,
)
from piper_kernels.weights.trellis._amd.gemv_int8 import gluon_step_bits_v2_2
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8


@gluon.jit
def _lds_gemv_row(
    ri,
    r0_ok,
    r0_safe,
    r0_ne,
    r0_wpb,
    r0_wpb64,
    r0_sb,
    r0_base,
    r0_bs_a0,
    r0_bs_a1,
    r0_bs_a2,
    r0_bs_a3,
    r0_bs_b0,
    r0_bs_b1,
    r0_bs_b2,
    r0_bs_b3,
    p_w0,
    p_w1,
    p_w2,
    row_offsets_ptr,
    bscale_u32,
    bs_u32,
    rscale_ptr,
    bias_ptr,
    out_ptr,
    base_off,
    cta_n0,
    rows,
    out_features,
    out_stride,
    has_bias_active,
    smem_xq,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    w_ids,
    t_2d,
    z_i32,
    z_i64,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    bpr: gl.constexpr,
    smem_bpr: gl.constexpr,
    n_halves: gl.constexpr,
    half_b: gl.constexpr,
    rem_b: gl.constexpr,
    fence_every: gl.constexpr,
    has_bias: gl.constexpr,
):
    """Decode and store one warp-owned output row from LDS-cached ``smem_xq``."""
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
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, rsb, rwpb, 256, True, False)
    acc0, acc1, acc2, acc3 = z_i32, z_i32, z_i32, z_i32
    acc4, acc5, acc6, acc7 = z_i32, z_i32, z_i32, z_i32

    w0, w1, w2, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = decode_lds_half_m8(
        bs_u32, rbase, rwpb64, smem_xq,
        w0, w1, w2, bs_a0, bs_a1, bs_a2, bs_a3,
        le_a, lo_a, odd_a, r0_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, z_u8, z_u64,
        acc_layout, smem_bpr, 0, half_b, bpr, block_m, fence_every,
    )  # fmt: skip
    if n_halves == 2:
        w0, w1, w2, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = decode_lds_half_m8(
            bs_u32, rbase, rwpb64, smem_xq,
            w0, w1, w2, bs_b0, bs_b1, bs_b2, bs_b3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, z_u8, z_u64,
            acc_layout, smem_bpr, 16, rem_b, bpr, block_m, fence_every,
        )  # fmt: skip

    rs = gl.load(rscale_ptr + rsafe).to(gl.float32)
    if has_bias:
        bi = gl.load(bias_ptr + rsafe, mask=rok & has_bias_active, other=0.0).to(gl.float32)
    else:
        bi = gl.zeros_like(rs)
    for mi in gl.static_range(block_m):
        acc = (
            acc0 if mi == 0 else acc1 if mi == 1 else acc2 if mi == 2 else acc3 if mi == 3
            else acc4 if mi == 4 else acc5 if mi == 5 else acc6 if mi == 6 else acc7
        )  # fmt: skip
        xs = (
            xs0 if mi == 0 else xs1 if mi == 1 else xs2 if mi == 2 else xs3 if mi == 3
            else xs4 if mi == 4 else xs5 if mi == 5 else xs6 if mi == 6 else xs7
        )  # fmt: skip
        tot = gl.where(rne, gl.sum(acc, axis=1), 0)
        val = (tot.to(gl.float32) * xs) * rs + bi
        gl.store(
            out_ptr + mi * out_stride + rsafe,
            val.to(out_ptr.dtype.element_ty),
            mask=rok & (mi < rows),
        )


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
    # Single-row or wide-M CTAs fence every block to keep VGPRs spill-free; 2-row M<=4 uses 4.
    fence_every: gl.constexpr = 4 if (rows_per_warp > 1 and block_m <= 4) else 1
    n_halves: gl.constexpr = 2 if bpr > 16 else 1
    half_b: gl.constexpr = 16 if bpr > 16 else bpr
    rem_b: gl.constexpr = bpr - half_b
    smem_bpr: gl.constexpr = 4 if bpr <= 4 else (8 if bpr <= 8 else (16 if bpr <= 16 else 32))
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )
    lo_m: gl.constexpr = 4 if block_m >= 4 else block_m
    hi_m: gl.constexpr = block_m - 4 if block_m > 4 else 0

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    _, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = gluon_wave32_basis(nw)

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
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_m * smem_bpr, 32], smem_lay)
    m0_safe = gl.full((), 0, gl.int64)
    m1_safe = gl.minimum(1, rows - 1).to(gl.int64)
    m2_safe = gl.minimum(2, rows - 1).to(gl.int64)
    m3_safe = gl.minimum(3, rows - 1).to(gl.int64)
    m4_safe = gl.minimum(4, rows - 1).to(gl.int64)
    m5_safe = gl.minimum(5, rows - 1).to(gl.int64)
    m6_safe = gl.minimum(6, rows - 1).to(gl.int64)
    m7_safe = gl.minimum(7, rows - 1).to(gl.int64)
    out_stride = out_features.to(gl.int64)

    load_xq_smem_m(
        smem_xq, xq_u64, m0_safe, m1_safe, m2_safe, m3_safe, w_2d, t_2d, bpr, smem_bpr, nw, lo_m, 0
    )
    if hi_m > 0:
        load_xq_smem_m(
            smem_xq,
            xq_u64,
            m4_safe,
            m5_safe,
            m6_safe,
            m7_safe,
            w_2d,
            t_2d,
            bpr,
            smem_bpr,
            nw,
            hi_m,
            4,
        )
    gl.barrier()

    xs0 = gl.load(x_scale_ptr).to(gl.float32)
    xs1 = gl.load(x_scale_ptr + m1_safe).to(gl.float32) if block_m >= 2 else xs0
    xs2 = gl.load(x_scale_ptr + m2_safe).to(gl.float32) if block_m >= 3 else xs0
    xs3 = gl.load(x_scale_ptr + m3_safe).to(gl.float32) if block_m >= 4 else xs0
    xs4 = gl.load(x_scale_ptr + m4_safe).to(gl.float32) if block_m >= 5 else xs0
    xs5 = gl.load(x_scale_ptr + m5_safe).to(gl.float32) if block_m >= 6 else xs0
    xs6 = gl.load(x_scale_ptr + m6_safe).to(gl.float32) if block_m >= 7 else xs0
    xs7 = gl.load(x_scale_ptr + m7_safe).to(gl.float32) if block_m >= 8 else xs0

    if block_m <= 4:
        for ri in gl.static_range(rows_per_warp):
            _lds_gemv_row(
                ri, r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
                r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3,
                r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3,
                p_w0, p_w1, p_w2, row_offsets_ptr, bscale_u32, bs_u32, rscale_ptr,
                bias_ptr, out_ptr, base_off, cta_n0, rows, out_features, out_stride,
                has_bias_active, smem_xq, xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7,
                w_ids, t_2d, z_i32, z_i64, z_u8, z_u64, acc_layout, nw, block_m, bpr,
                smem_bpr, n_halves, half_b, rem_b, fence_every, has_bias,
            )  # fmt: skip
    else:
        for ri in range(rows_per_warp):
            _lds_gemv_row(
                ri, r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
                r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3,
                r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3,
                p_w0, p_w1, p_w2, row_offsets_ptr, bscale_u32, bs_u32, rscale_ptr,
                bias_ptr, out_ptr, base_off, cta_n0, rows, out_features, out_stride,
                has_bias_active, smem_xq, xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7,
                w_ids, t_2d, z_i32, z_i64, z_u8, z_u64, acc_layout, nw, block_m, bpr,
                smem_bpr, n_halves, half_b, rem_b, fence_every, has_bias,
            )  # fmt: skip


@gluon.jit(do_not_specialize=["rows", "out_features"])
def trellis_int8_dot4_splitk_gemv_amd_kernel(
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
    t_1d, t_2d, wk_ids, _, z_i32, z_i64, z_u8, _ = gluon_wave32_basis(warps_k)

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
    acc4, acc5, acc6, acc7 = z_i32, z_i32, z_i32, z_i32
    m1_safe = gl.minimum(1, rows - 1).to(gl.int64)
    m2_safe = gl.minimum(2, rows - 1).to(gl.int64)
    m3_safe = gl.minimum(3, rows - 1).to(gl.int64)
    m4_safe = gl.minimum(4, rows - 1).to(gl.int64)
    m5_safe = gl.minimum(5, rows - 1).to(gl.int64)
    m6_safe = gl.minimum(6, rows - 1).to(gl.int64)
    m7_safe = gl.minimum(7, rows - 1).to(gl.int64)
    x_row_stride_u64: gl.constexpr = bpr * 32
    lo_m: gl.constexpr = 4 if block_m >= 4 else block_m
    hi_m: gl.constexpr = block_m - 4 if block_m > 4 else 0

    for kb in gl.static_range(bpw_k):
        wn = load_b64_evict(bs_u32, base + (kb + 3) * wpb64_s) if kb + 3 < bpw_k else w0
        sc = (((bs_w >> (kb * 8)) & 0xFF).to(gl.uint8))[:, None] + z_u8
        pa, pb = decode_b64_pair(
            w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
        )
        xm0 = x0 if kb == 0 else (x1 if kb == 1 else (x2 if kb == 2 else x3))
        acc0 = gluon_dot4_i32_i8(pa, xm0.to(gl.uint32), acc0)
        acc0 = gluon_dot4_i32_i8(pb, (xm0 >> 32).to(gl.uint32), acc0)
        if block_m >= 2:
            xm1 = gl.load(xq_u64 + m1_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc1 = gluon_dot4_i32_i8(pa, xm1.to(gl.uint32), acc1)
            acc1 = gluon_dot4_i32_i8(pb, (xm1 >> 32).to(gl.uint32), acc1)
        if block_m >= 3:
            xm2 = gl.load(xq_u64 + m2_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc2 = gluon_dot4_i32_i8(pa, xm2.to(gl.uint32), acc2)
            acc2 = gluon_dot4_i32_i8(pb, (xm2 >> 32).to(gl.uint32), acc2)
        if block_m >= 4:
            xm3 = gl.load(xq_u64 + m3_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc3 = gluon_dot4_i32_i8(pa, xm3.to(gl.uint32), acc3)
            acc3 = gluon_dot4_i32_i8(pb, (xm3 >> 32).to(gl.uint32), acc3)
        if block_m >= 5:
            xm4 = gl.load(xq_u64 + m4_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc4 = gluon_dot4_i32_i8(pa, xm4.to(gl.uint32), acc4)
            acc4 = gluon_dot4_i32_i8(pb, (xm4 >> 32).to(gl.uint32), acc4)
        if block_m >= 6:
            xm5 = gl.load(xq_u64 + m5_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc5 = gluon_dot4_i32_i8(pa, xm5.to(gl.uint32), acc5)
            acc5 = gluon_dot4_i32_i8(pb, (xm5 >> 32).to(gl.uint32), acc5)
        if block_m >= 7:
            xm6 = gl.load(xq_u64 + m6_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc6 = gluon_dot4_i32_i8(pa, xm6.to(gl.uint32), acc6)
            acc6 = gluon_dot4_i32_i8(pb, (xm6 >> 32).to(gl.uint32), acc6)
        if block_m >= 8:
            xm7 = gl.load(xq_u64 + m7_safe * x_row_stride_u64 + xq_base + kb * 32)
            acc7 = gluon_dot4_i32_i8(pa, xm7.to(gl.uint32), acc7)
            acc7 = gluon_dot4_i32_i8(pb, (xm7 >> 32).to(gl.uint32), acc7)
        if kb < bpw_k - 1:
            acc0, acc1, acc2, acc3 = fence_accs(acc0, acc1, acc2, acc3, lo_m)
            if hi_m > 0:
                acc4, acc5, acc6, acc7 = fence_accs(acc4, acc5, acc6, acc7, hi_m)
        w0, w1, w2 = w1, w2, wn

    # 1-barrier LDS reduction across warps_k K-warps; only warp 0 writes the output scalar.
    smem_red_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )
    smem_red = gl.allocate_shared_memory(gl.int32, [smem_m * 32], smem_red_lay)
    for mi in gl.static_range(block_m):
        acc = (
            acc0 if mi == 0 else acc1 if mi == 1 else acc2 if mi == 2 else acc3 if mi == 3
            else acc4 if mi == 4 else acc5 if mi == 5 else acc6 if mi == 6 else acc7
        )  # fmt: skip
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
def trellis_int8_dot4_lds_gemv_amd_kernel(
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
def trellis_int8_dot4_multi_lds_gemv_amd_kernel(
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


__all__ = [
    "trellis_int8_dot4_lds_gemv_amd_kernel",
    "trellis_int8_dot4_multi_lds_gemv_amd_kernel",
    "trellis_int8_dot4_splitk_gemv_amd_kernel",
]
