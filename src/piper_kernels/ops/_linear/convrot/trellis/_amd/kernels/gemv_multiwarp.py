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
    decode_lds_half,
    load_b64_evict,
    load_row_base_off,
    load_validated_row_meta,
    prefetch_row_bscales_and_3blks,
)
from piper_kernels.weights.trellis._amd.gemv_int8 import gluon_step_bits_v2_2
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from .gemv import _select_amd_multi_proj


@gluon.jit
def _decode_store_lds_row(
    rok,
    rsafe,
    rne,
    rwpb,
    rwpb64,
    rsb,
    rbase,
    bs_a,
    bs_b,
    w0,
    w1,
    w2,
    bs_u32,
    rscale_ptr,
    bias_ptr,
    out_ptr,
    rows,
    out_stride,
    has_bias_active,
    smem_xq,
    xs,
    t_2d,
    z_i32,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    block_m: gl.constexpr,
    bpr: gl.constexpr,
    smem_bpr: gl.constexpr,
    n_halves: gl.constexpr,
    half_b: gl.constexpr,
    rem_b: gl.constexpr,
    fence_every: gl.constexpr,
    has_bias: gl.constexpr,
):
    """Decode and store one prefetched warp-owned output row from LDS-cached ``smem_xq``."""
    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, rsb, rwpb, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(t_2d * 4 + 2, rsb, rwpb, 256, True, False)
    accs = ()
    for _ in gl.static_range(block_m):
        accs += (z_i32,)

    w0, w1, w2, accs = decode_lds_half(
        bs_u32, rbase, rwpb64, smem_xq,
        w0, w1, w2, bs_a[0], bs_a[1], bs_a[2], bs_a[3],
        le_a, lo_a, odd_a, r0_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        accs, z_u8, z_u64,
        acc_layout, smem_bpr, 0, half_b, bpr, block_m, fence_every,
    )  # fmt: skip
    if n_halves == 2:
        w0, w1, w2, accs = decode_lds_half(
            bs_u32, rbase, rwpb64, smem_xq,
            w0, w1, w2, bs_b[0], bs_b[1], bs_b[2], bs_b[3],
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            accs, z_u8, z_u64,
            acc_layout, smem_bpr, 16, rem_b, bpr, block_m, fence_every,
        )  # fmt: skip

    rs = gl.load(rscale_ptr + rsafe).to(gl.float32)
    if has_bias:
        bi = gl.load(bias_ptr + rsafe, mask=rok & has_bias_active, other=0.0).to(gl.float32)
    else:
        bi = gl.zeros_like(rs)
    for mi in gl.static_range(block_m):
        tot = gl.where(rne, gl.sum(accs[mi], axis=1), 0)
        val = (tot.to(gl.float32) * xs[mi]) * rs + bi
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
    rows_per_warp,
    uniform_bpb,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr: gl.constexpr,
    has_bias: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Shared RDNA4 multi-warp LDS-cached ``x_q`` GEMV body for single and sibling projections."""
    # Single-row or wide-M CTAs fence every block to keep VGPRs spill-free; 2-row M<=4 uses 4.
    fence_every: gl.constexpr = 4 if (multi_row and block_m <= 4) else 1
    n_halves: gl.constexpr = 2 if bpr > 16 else 1
    half_b: gl.constexpr = 16 if bpr > 16 else bpr
    rem_b: gl.constexpr = bpr - half_b
    smem_bpr: gl.constexpr = 4 if bpr <= 4 else (8 if bpr <= 8 else (16 if bpr <= 16 else 32))
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )

    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    _, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = gluon_wave32_basis(nw)

    bs_u32 = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))
    base_off = load_row_base_off(row_offsets_ptr, has_row_offsets)

    # Overlap row-0 block_scales + 3-block cold-DRAM weight prefetch with the LDS x_q fill.
    (
        r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
        r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3,
        r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3,
        p_w0, p_w1, p_w2,
    ) = prefetch_row_bscales_and_3blks(
        row_offsets_ptr, bscale_u32, bs_u32, base_off,
        cta_n0 + w_ids, out_features, t_2d, z_i32, z_i64, bpr,
        uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
    )  # fmt: skip

    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_m * smem_bpr, 32], smem_lay)
    m_safes = ()
    for mi in gl.static_range(block_m):
        m_safes += (gl.full((), 0, gl.int64) if mi == 0 else gl.minimum(mi, rows - 1).to(gl.int64),)
    out_stride = out_features.to(gl.int64)

    load_xq_smem_m(smem_xq, xq_u64, m_safes, w_2d, t_2d, bpr, smem_bpr, nw, block_m)
    gl.barrier()

    xs = ()
    for mi in gl.static_range(block_m):
        xs += (gl.load(x_scale_ptr + m_safes[mi]).to(gl.float32),)

    # Peel row 0 straight-line so pre-barrier prefetches die before any subsequent row loop.
    _decode_store_lds_row(
        r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
        (r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3),
        (r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3),
        p_w0, p_w1, p_w2, bs_u32, rscale_ptr, bias_ptr, out_ptr, rows, out_stride,
        has_bias_active, smem_xq, xs, t_2d, z_i32, z_u8, z_u64,
        acc_layout, block_m, bpr, smem_bpr, n_halves, half_b, rem_b, fence_every, has_bias,
    )  # fmt: skip
    if multi_row:
        for ri in range(1, rows_per_warp):
            (
                rok, rsafe, rne, rwpb, rwpb64, rsb, rbase,
                bs_a0, bs_a1, bs_a2, bs_a3,
                bs_b0, bs_b1, bs_b2, bs_b3,
                w0, w1, w2,
            ) = prefetch_row_bscales_and_3blks(
                row_offsets_ptr, bscale_u32, bs_u32, base_off,
                cta_n0 + ri * nw + w_ids, out_features, t_2d, z_i32, z_i64, bpr,
                uniform_bpb=uniform_bpb, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            _decode_store_lds_row(
                rok, rsafe, rne, rwpb, rwpb64, rsb, rbase,
                (bs_a0, bs_a1, bs_a2, bs_a3),
                (bs_b0, bs_b1, bs_b2, bs_b3),
                w0, w1, w2, bs_u32, rscale_ptr, bias_ptr, out_ptr, rows, out_stride,
                has_bias_active, smem_xq, xs, t_2d, z_i32, z_u8, z_u64,
                acc_layout, block_m, bpr, smem_bpr, n_halves, half_b, rem_b, fence_every, has_bias,
            )  # fmt: skip


@gluon.jit(do_not_specialize=["rows", "out_features", "uniform_bpb"])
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
    uniform_bpb,
    warps_k: gl.constexpr,
    bpw_k: gl.constexpr,
    block_m: gl.constexpr,
    has_bias: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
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
    base_off = load_row_base_off(row_offsets_ptr, has_row_offsets)
    ne, row_base_bytes, wb, sb_s = load_validated_row_meta(
        row_offsets_ptr,
        0,
        n64,
        base_off,
        0,
        True,
        bpr,
        block_size=256,
        has_slot=False,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    rw_s = gl.where(ne, row_base_bytes >> 2, 0)
    wpb_s = gl.where(ne, (wb >> 2).to(gl.int32), 0)
    wpb64_s = wpb_s.to(gl.int64)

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

    accs = ()
    m_safes = ()
    for mi in gl.static_range(block_m):
        accs += (z_i32,)
        m_safes += (gl.full((), 0, gl.int64) if mi == 0 else gl.minimum(mi, rows - 1).to(gl.int64),)
    x_row_stride_u64: gl.constexpr = bpr * 32

    for kb in gl.static_range(bpw_k):
        wn = load_b64_evict(bs_u32, base + (kb + 3) * wpb64_s) if kb + 3 < bpw_k else w0
        sc = (((bs_w >> (kb * 8)) & 0xFF).to(gl.uint8))[:, None] + z_u8
        pa, pb = decode_b64_pair(
            w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
        )
        xm0 = x0 if kb == 0 else (x1 if kb == 1 else (x2 if kb == 2 else x3))
        a0 = gluon_dot4_i32_i8(pa, xm0.to(gl.uint32), accs[0])
        a0 = gluon_dot4_i32_i8(pb, (xm0 >> 32).to(gl.uint32), a0)
        next_accs = (a0,)
        for mi in gl.static_range(1, block_m):
            xm = gl.load(xq_u64 + m_safes[mi] * x_row_stride_u64 + xq_base + kb * 32)
            a = gluon_dot4_i32_i8(pa, xm.to(gl.uint32), accs[mi])
            a = gluon_dot4_i32_i8(pb, (xm >> 32).to(gl.uint32), a)
            next_accs += (a,)
        accs = next_accs
        if kb < bpw_k - 1:
            accs = fence_accs(accs, block_m)
        w0, w1, w2 = w1, w2, wn

    # 1-barrier LDS reduction across warps_k K-warps; only warp 0 writes the output scalar.
    smem_red_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )
    smem_red = gl.allocate_shared_memory(gl.int32, [smem_m * 32], smem_red_lay)
    for mi in gl.static_range(block_m):
        w_sum = gl.where(ne, gl.sum(accs[mi], axis=1), 0)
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


@gluon.jit(do_not_specialize=["rows", "out_features", "rows_per_warp", "uniform_bpb"])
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
    rows_per_warp,
    uniform_bpb,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr: gl.constexpr,
    has_bias: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """RDNA4 multi-warp LDS-cached ``x_q`` Trellis v4 W8A8 GEMV."""
    pid_n = gl.program_id(0)
    cta_n0 = pid_n * (nw * rows_per_warp)
    if cta_n0 >= out_features:
        return
    _run_lds_gemv_cta(
        xq_u32_ptr, x_scale_ptr, bs_u8_ptr, bscale_u8_ptr, rscale_ptr, bias_ptr,
        row_offsets_ptr, out_ptr, cta_n0, rows, out_features, True, rows_per_warp,
        uniform_bpb,
        nw=nw, block_m=block_m, multi_row=multi_row, bpr=bpr, has_bias=has_bias,
        has_row_offsets=has_row_offsets,
    )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "rows",
        "n0",
        "ubpb0",
        "n1",
        "ubpb1",
        "n2",
        "ubpb2",
        "n3",
        "ubpb3",
        "rows_per_warp",
    ]
)
def trellis_int8_dot4_multi_lds_gemv_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs0_ptr, bscale0_ptr, rscale0_ptr, bias0_ptr, roff0_ptr, out0_ptr, n0, ubpb0,
    bs1_ptr, bscale1_ptr, rscale1_ptr, bias1_ptr, roff1_ptr, out1_ptr, n1, ubpb1,
    bs2_ptr, bscale2_ptr, rscale2_ptr, bias2_ptr, roff2_ptr, out2_ptr, n2, ubpb2,
    bs3_ptr, bscale3_ptr, rscale3_ptr, bias3_ptr, roff3_ptr, out3_ptr, n3, ubpb3,
    rows,
    rows_per_warp,
    num_projs: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr: gl.constexpr,
    bias_mask: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):  # fmt: skip
    """RDNA4 multi-warp LDS-cached ``x_q`` GEMV across 2..4 sibling Trellis projections."""
    cta_n = nw * rows_per_warp
    pid = gl.program_id(0)
    total_ctas = (
        (n0 + cta_n - 1) // cta_n
        + (n1 + cta_n - 1) // cta_n
        + ((n2 + cta_n - 1) // cta_n if num_projs >= 3 else 0)
        + ((n3 + cta_n - 1) // cta_n if num_projs >= 4 else 0)
    )
    if pid >= total_ctas:
        return
    (
        local_pid, out_n, bs_ptr, bscale_ptr, rscale_ptr, bias_ptr, roff_ptr, out_ptr, ubpb_p, hb,
    ) = _select_amd_multi_proj(
        pid, cta_n,
        bs0_ptr, bscale0_ptr, rscale0_ptr, bias0_ptr, roff0_ptr, out0_ptr, n0, ubpb0,
        bs1_ptr, bscale1_ptr, rscale1_ptr, bias1_ptr, roff1_ptr, out1_ptr, n1, ubpb1,
        bs2_ptr, bscale2_ptr, rscale2_ptr, bias2_ptr, roff2_ptr, out2_ptr, n2, ubpb2,
        bs3_ptr, bscale3_ptr, rscale3_ptr, bias3_ptr, roff3_ptr, out3_ptr, n3, ubpb3,
        num_projs=num_projs, bias_mask=bias_mask, is_cta_tiled=True,
    )  # fmt: skip

    _run_lds_gemv_cta(
        xq_u32_ptr, x_scale_ptr, bs_ptr, bscale_ptr, rscale_ptr, bias_ptr,
        roff_ptr, out_ptr, local_pid * cta_n, rows, out_n, hb, rows_per_warp,
        ubpb_p,
        nw=nw, block_m=block_m, multi_row=multi_row, bpr=bpr, has_bias=(bias_mask != 0),
        has_row_offsets=has_row_offsets,
    )  # fmt: skip


__all__ = [
    "trellis_int8_dot4_lds_gemv_amd_kernel",
    "trellis_int8_dot4_multi_lds_gemv_amd_kernel",
    "trellis_int8_dot4_splitk_gemv_amd_kernel",
]
