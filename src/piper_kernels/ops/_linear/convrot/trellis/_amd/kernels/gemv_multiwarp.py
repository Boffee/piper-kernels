"""RDNA4 multi-warp prepared Trellis v4 W8A8 GEMV (intra-CTA Split-K & LDS ``x_q``).

Accelerates ``linear`` and ``linear_projections`` on RDNA4 (``gfx1200``/``gfx1201``)
for ``block_size == 256``, ``M = 1..8``, arbitrary ``blocks_per_row >= 3``, and arbitrary
``out_features`` while preserving bit-exact ``ConvRotInt8`` parity:

- **Intra-CTA Split-K** (``trellis_int8_dot4_splitk_gemv_amd_kernel``): launches 1 output row
  per CTA across ``warps_k in (2, 4, 8, 16)`` K-warps with a 1-barrier LDS epilogue so
  tiny-N deep-K shapes saturate all CUs without global partials. Exact small-K multiples use
  preloaded VGPR ``x_q``/``block_scales`` (``bpw_k in (2, 3, 4)``); arbitrary ``bpr`` uses a
  contiguous per-warp FIFO-pipelined K-loop (``bpw_k == 0``).
- **Multi-warp LDS ``x_q``** (``trellis_int8_dot4_lds_gemv_amd_kernel`` &
  ``trellis_int8_dot4_multi_lds_gemv_amd_kernel``): shares one compact LDS copy of quantized
  ``x_q`` across ``num_warps * rows_per_warp`` rows per CTA with FIFO-ordered ``block_scales``
  and 3-block cold-DRAM weight prefetching overlapped with the LDS barrier. Uses single-stage
  whole-``x_q`` LDS (``tile_b == 0``) when ``x_q`` fits in ``<= 32 KiB`` and K-tiled streaming
  LDS (``tile_b in (16, 32)``) for deep-K workloads.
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
    fence_i32,
    gluon_wave32_basis,
    load_xq_smem_m,
)
from piper_kernels.weights.trellis._amd.b64 import (
    decode_b64_pair,
    decode_lds_half,
    load_b64_evict,
    load_bscales_chunk,
    load_bscales_packed,
    load_row_base_off,
    load_row_meta_2d,
    load_validated_row_meta,
    prefetch_row_bscales_and_3blks,
)
from piper_kernels.weights.trellis._amd.gemv_int8 import gluon_step_bits_v2_2
from piper_kernels.weights.trellis._amd.isa import gluon_dot4_i32_i8

from .gemv import _select_amd_multi_proj


@gluon.jit
def _fence_u64(v):
    """Scheduling barrier on a ``uint64`` value bounding simultaneous ``x_q`` loads."""
    lo = fence_i32(v.to(gl.int32)).to(gl.uint32).to(gl.uint64)
    hi = fence_i32((v >> 32).to(gl.int32)).to(gl.uint32).to(gl.uint64)
    return lo | (hi << 32)


@gluon.jit
def _load_xq_tile(
    smem_xq,
    xq_u64,
    m_safes,
    w_2d,
    t_2d,
    bpr64,
    kb_start,
    tile_b: gl.constexpr,
    nw: gl.constexpr,
    active_m: gl.constexpr,
    clamp_bpr: gl.constexpr,
    fence_step: gl.constexpr,
):
    """Cooperatively stage a ``tile_b``-block activation chunk starting at ``kb_start`` into LDS."""
    k_u64 = bpr64 * 32
    b_passes: gl.constexpr = tile_b // nw
    for bp in gl.static_range(b_passes):
        xb_raw = kb_start + bp * nw + w_2d
        xb = gl.minimum(xb_raw.to(gl.int64), bpr64 - 1) if clamp_bpr else xb_raw.to(gl.int64)
        off_t = xb * 32 + t_2d.to(gl.int64)
        for mi in gl.static_range(active_m):
            val = gl.load(xq_u64 + m_safes[mi] * k_u64 + off_t)
            if fence_step > 0 and ((mi + 1) % fence_step == 0):
                val = _fence_u64(val)
            smem_xq.slice(mi * tile_b + bp * nw, nw, dim=0).store(val)


@gluon.jit
def _run_lds_tile_stage(
    smem_xq,
    xq_u64,
    bs_u32,
    bscale_u8_ptr,
    bscale_u32,
    m_safes,
    w_2d,
    t_2d,
    bpr,
    bpr64,
    rbase,
    rwpb64,
    bs_row_base,
    max_u32_idx,
    k_off,
    ws,
    step_a,
    step_b,
    accs,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    tile_b: gl.constexpr,
    stage_b: gl.constexpr,
    bscale_mode: gl.constexpr,
    clamp_bpr: gl.constexpr,
    fence_step: gl.constexpr,
):
    """Stage one ``tile_b`` LDS chunk and decode ``stage_b`` (<=32) blocks across 1..2 halves."""
    h1: gl.constexpr = 16 if stage_b > 16 else stage_b
    h2: gl.constexpr = stage_b - h1
    w0, w1, w2 = ws
    le_a, lo_a, odd_a, r0_a, d1_a = step_a
    le_b, lo_b, odd_b, r0_b, d1_b = step_b
    bs0, bs1, bs2, bs3 = load_bscales_chunk(
        bscale_u8_ptr, bscale_u32, bs_row_base + k_off, max_u32_idx, h1, bscale_mode
    )
    _load_xq_tile(
        smem_xq, xq_u64, m_safes, w_2d, t_2d, bpr64, k_off,
        tile_b, nw, block_m, clamp_bpr, fence_step,
    )  # fmt: skip
    gl.barrier()
    w0, w1, w2, accs = decode_lds_half(
        bs_u32, rbase, rwpb64, smem_xq,
        w0, w1, w2, bs0, bs1, bs2, bs3,
        le_a, lo_a, odd_a, r0_a, d1_a,
        le_b, lo_b, odd_b, r0_b, d1_b,
        accs, z_u8, z_u64,
        acc_layout, tile_b, k_off, h1, bpr, block_m, 1,
        clamp_prefetch=True, smem_kb_off=0,
    )  # fmt: skip
    if h2 > 0:
        bs0, bs1, bs2, bs3 = load_bscales_chunk(
            bscale_u8_ptr, bscale_u32, bs_row_base + k_off + 16, max_u32_idx, h2, bscale_mode
        )
        w0, w1, w2, accs = decode_lds_half(
            bs_u32, rbase, rwpb64, smem_xq,
            w0, w1, w2, bs0, bs1, bs2, bs3,
            le_a, lo_a, odd_a, r0_a, d1_a,
            le_b, lo_b, odd_b, r0_b, d1_b,
            accs, z_u8, z_u64,
            acc_layout, tile_b, k_off + 16, h2, bpr, block_m, 1,
            clamp_prefetch=True, smem_kb_off=16,
        )  # fmt: skip
    return (w0, w1, w2), accs


@gluon.jit
def _splitk_dot4_m(
    pa,
    pb,
    xm0,
    xq_u64,
    m_safes,
    x_row_stride_u64,
    xq_col_off,
    accs,
    block_m: gl.constexpr,
):
    """Accumulate ``v_dot4_i32_i8`` for preloaded row-0 ``xm0`` and remaining ``1..block_m``."""
    a0 = gluon_dot4_i32_i8(pa, xm0.to(gl.uint32), accs[0])
    a0 = gluon_dot4_i32_i8(pb, (xm0 >> 32).to(gl.uint32), a0)
    next_accs = (a0,)
    for mi in gl.static_range(1, block_m):
        xm = gl.load(xq_u64 + m_safes[mi] * x_row_stride_u64 + xq_col_off)
        a = gluon_dot4_i32_i8(pa, xm.to(gl.uint32), accs[mi])
        a = gluon_dot4_i32_i8(pb, (xm >> 32).to(gl.uint32), a)
        next_accs += (a,)
    return next_accs


@gluon.jit
def _store_lds_row_outputs(
    rok,
    rsafe,
    rne,
    accs,
    rscale_ptr,
    bias_ptr,
    out_ptr,
    rows,
    out_stride,
    has_bias_active,
    xs,
    block_m: gl.constexpr,
    has_bias: gl.constexpr,
):
    """Finalize and store ``block_m`` output scalars for one warp-owned row."""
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
    """Decode and store one prefetched warp-owned output row from whole-LDS ``smem_xq``."""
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

    _store_lds_row_outputs(
        rok, rsafe, rne, accs, rscale_ptr, bias_ptr, out_ptr,
        rows, out_stride, has_bias_active, xs, block_m, has_bias,
    )  # fmt: skip


@gluon.jit
def _run_lds_tiled_cta(
    xq_u64,
    x_scale_ptr,
    bs_u32,
    bscale_u8_ptr,
    bscale_u32,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    base_off,
    cta_n0,
    rows,
    out_features,
    bpr,
    has_bias_active,
    uniform_bpb,
    t_2d,
    w_ids,
    w_2d,
    z_i32,
    z_i64,
    z_u8,
    z_u64,
    acc_layout: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    tile_b: gl.constexpr,
    rem_b: gl.constexpr,
    bscale_mode: gl.constexpr,
    has_bias: gl.constexpr,
    has_row_offsets: gl.constexpr,
):
    """K-tiled streaming LDS GEMV body for arbitrary runtime ``bpr`` (<=32 KiB LDS, <=64 VGPR)."""
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )
    fence_step: gl.constexpr = 4 if block_m > 4 else 0

    bpr64 = bpr.to(gl.int64)
    max_u32_idx = ((out_features.to(gl.int64) * bpr64) >> 2) - 1

    rok, rsafe, rne, rwpb, rwpb64, rsb, rbase = load_row_meta_2d(
        row_offsets_ptr,
        base_off,
        cta_n0 + w_ids,
        out_features,
        t_2d,
        z_i32,
        z_i64,
        bpr64,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    bs_row_base = rsafe * bpr64
    full_chunks = bpr // tile_b

    ws = (
        load_b64_evict(bs_u32, rbase),
        load_b64_evict(bs_u32, rbase + rwpb64),
        load_b64_evict(bs_u32, rbase + 2 * rwpb64),
    )

    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_m * tile_b, 32], smem_lay)
    m_safes = ()
    for mi in gl.static_range(block_m):
        m_safes += (gl.full((), 0, gl.int64) if mi == 0 else gl.minimum(mi, rows - 1).to(gl.int64),)

    step_a = gluon_step_bits_v2_2(t_2d * 4, rsb, rwpb, 256, True, False)
    step_b = gluon_step_bits_v2_2(t_2d * 4 + 2, rsb, rwpb, 256, True, False)
    accs = ()
    for _ in gl.static_range(block_m):
        accs += (z_i32,)

    for c in range(full_chunks):
        if c > 0:
            gl.barrier()
        ws, accs = _run_lds_tile_stage(
            smem_xq, xq_u64, bs_u32, bscale_u8_ptr, bscale_u32,
            m_safes, w_2d, t_2d, bpr, bpr64, rbase, rwpb64, bs_row_base, max_u32_idx,
            c * tile_b, ws, step_a, step_b, accs, z_u8, z_u64,
            acc_layout, nw, block_m, tile_b, tile_b, bscale_mode, False, fence_step,
        )  # fmt: skip

    if rem_b > 0:
        if full_chunks > 0:
            gl.barrier()
        ws, accs = _run_lds_tile_stage(
            smem_xq, xq_u64, bs_u32, bscale_u8_ptr, bscale_u32,
            m_safes, w_2d, t_2d, bpr, bpr64, rbase, rwpb64, bs_row_base, max_u32_idx,
            full_chunks * tile_b, ws, step_a, step_b, accs, z_u8, z_u64,
            acc_layout, nw, block_m, tile_b, rem_b, bscale_mode, True, fence_step,
        )  # fmt: skip

    xs = ()
    for mi in gl.static_range(block_m):
        xs += (gl.load(x_scale_ptr + m_safes[mi]).to(gl.float32),)
    _store_lds_row_outputs(
        rok, rsafe, rne, accs, rscale_ptr, bias_ptr, out_ptr,
        rows, out_features.to(gl.int64), has_bias_active, xs, block_m, has_bias,
    )  # fmt: skip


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
    bpr_rt,
    has_bias_active,
    rows_per_warp,
    uniform_bpb,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr_static: gl.constexpr,
    tile_b: gl.constexpr,
    rem_b: gl.constexpr,
    bscale_mode: gl.constexpr,
    has_bias: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Shared RDNA4 multi-warp LDS-cached ``x_q`` GEMV body for single and sibling projections."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    _, t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64 = gluon_wave32_basis(nw)

    bs_u32 = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))
    base_off = load_row_base_off(row_offsets_ptr, has_row_offsets)

    if tile_b > 0:
        _run_lds_tiled_cta(
            xq_u64, x_scale_ptr, bs_u32, bscale_u8_ptr, bscale_u32,
            rscale_ptr, bias_ptr, row_offsets_ptr, out_ptr, base_off,
            cta_n0, rows, out_features, bpr_rt, has_bias_active, uniform_bpb,
            t_2d, w_ids, w_2d, z_i32, z_i64, z_u8, z_u64,
            acc_layout, nw, block_m, tile_b, rem_b, bscale_mode, has_bias, has_row_offsets,
        )  # fmt: skip
        return

    # Single-stage whole-x_q LDS (bpr_static in 3..32, <= 32 KiB LDS).
    # M=1 always stays <= 64 VGPR with fence_every=4; M=2..4 at bpr>16 uses 1 to stay <= 64 VGPR.
    fence_every: gl.constexpr = (
        4 if (block_m == 1 or (multi_row and block_m <= 4 and bpr_static <= 16)) else 1
    )
    n_halves: gl.constexpr = 2 if bpr_static > 16 else 1
    half_b: gl.constexpr = 16 if bpr_static > 16 else bpr_static
    rem_half: gl.constexpr = bpr_static - half_b
    smem_bpr: gl.constexpr = (
        4 if bpr_static <= 4 else (8 if bpr_static <= 8 else (16 if bpr_static <= 16 else 32))
    )
    smem_m: gl.constexpr = (
        1 if block_m == 1 else (2 if block_m == 2 else (4 if block_m <= 4 else 8))
    )

    # Overlap row-0 block_scales + 3-block cold-DRAM weight prefetch with the LDS x_q fill.
    (
        r0_ok, r0_safe, r0_ne, r0_wpb, r0_wpb64, r0_sb, r0_base,
        r0_bs_a0, r0_bs_a1, r0_bs_a2, r0_bs_a3,
        r0_bs_b0, r0_bs_b1, r0_bs_b2, r0_bs_b3,
        p_w0, p_w1, p_w2,
    ) = prefetch_row_bscales_and_3blks(
        row_offsets_ptr, bscale_u8_ptr, bscale_u32, bs_u32, base_off,
        cta_n0 + w_ids, out_features, t_2d, z_i32, z_i64, bpr_static,
        uniform_bpb=uniform_bpb, bscale_mode=bscale_mode, has_row_offsets=has_row_offsets,
    )  # fmt: skip

    smem_lay: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem_xq = gl.allocate_shared_memory(gl.uint64, [smem_m * smem_bpr, 32], smem_lay)
    m_safes = ()
    for mi in gl.static_range(block_m):
        m_safes += (gl.full((), 0, gl.int64) if mi == 0 else gl.minimum(mi, rows - 1).to(gl.int64),)
    out_stride = out_features.to(gl.int64)

    load_xq_smem_m(smem_xq, xq_u64, m_safes, w_2d, t_2d, bpr_static, smem_bpr, nw, block_m)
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
        acc_layout, block_m, bpr_static, smem_bpr, n_halves, half_b, rem_half,
        fence_every, has_bias,
    )  # fmt: skip
    if multi_row:
        for ri in range(1, rows_per_warp):
            (
                rok, rsafe, rne, rwpb, rwpb64, rsb, rbase,
                bs_a0, bs_a1, bs_a2, bs_a3,
                bs_b0, bs_b1, bs_b2, bs_b3,
                w0, w1, w2,
            ) = prefetch_row_bscales_and_3blks(
                row_offsets_ptr, bscale_u8_ptr, bscale_u32, bs_u32, base_off,
                cta_n0 + ri * nw + w_ids, out_features, t_2d, z_i32, z_i64, bpr_static,
                uniform_bpb=uniform_bpb, bscale_mode=bscale_mode, has_row_offsets=has_row_offsets,
            )  # fmt: skip
            _decode_store_lds_row(
                rok, rsafe, rne, rwpb, rwpb64, rsb, rbase,
                (bs_a0, bs_a1, bs_a2, bs_a3),
                (bs_b0, bs_b1, bs_b2, bs_b3),
                w0, w1, w2, bs_u32, rscale_ptr, bias_ptr, out_ptr, rows, out_stride,
                has_bias_active, smem_xq, xs, t_2d, z_i32, z_u8, z_u64,
                acc_layout, block_m, bpr_static, smem_bpr, n_halves, half_b, rem_half,
                fence_every, has_bias,
            )  # fmt: skip


@gluon.jit(do_not_specialize=["rows", "out_features", "bpr_rt", "uniform_bpb"])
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
    bpr_rt,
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
    bpr64 = gl.full((), warps_k * bpw_k, gl.int64) if bpw_k > 0 else bpr_rt.to(gl.int64)
    base_off = load_row_base_off(row_offsets_ptr, has_row_offsets)
    ne, row_base_bytes, wb, sb_s = load_validated_row_meta(
        row_offsets_ptr,
        0,
        n64,
        base_off,
        0,
        True,
        bpr64,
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
    row_base = rw_s + loff.to(gl.int64)

    bs_u32 = bs_u8_ptr.to(gl.pointer_type(gl.uint32))
    xq_u64 = xq_u32_ptr.to(gl.pointer_type(gl.uint64))
    bscale_u32 = bscale_u8_ptr.to(gl.pointer_type(gl.uint32))

    accs = ()
    m_safes = ()
    for mi in gl.static_range(block_m):
        accs += (z_i32,)
        m_safes += (gl.full((), 0, gl.int64) if mi == 0 else gl.minimum(mi, rows - 1).to(gl.int64),)

    le_a, lo_a, odd_a, r0_a, d1_a = gluon_step_bits_v2_2(t_2d * 4, sb_2d, wpb_2d, 256, True, False)
    le_b, lo_b, odd_b, r0_b, d1_b = gluon_step_bits_v2_2(
        t_2d * 4 + 2, sb_2d, wpb_2d, 256, True, False
    )

    if bpw_k > 0:
        bpr: gl.constexpr = warps_k * bpw_k
        k0_1d = wk_ids.to(gl.int64) * bpw_k
        k0_2d = k0_1d[:, None] + z_i64
        base = row_base + k0_2d * wpb64_s
        xq_base = k0_2d * 32 + t_2d.to(gl.int64)

        # Preload block scales & row-0 x_q BEFORE 3-block cold-DRAM weight prefetch.
        bs_w, _, _, _ = load_bscales_packed(bscale_u8_ptr, bscale_u32, n64 * bpr + k0_1d, bpw_k)

        x0 = gl.load(xq_u64 + xq_base)
        x1 = gl.load(xq_u64 + xq_base + 32)
        x2 = gl.load(xq_u64 + xq_base + 64) if bpw_k >= 3 else x0
        x3 = gl.load(xq_u64 + xq_base + 96) if bpw_k >= 4 else x0

        w0 = load_b64_evict(bs_u32, base)
        w1 = load_b64_evict(bs_u32, base + wpb64_s)
        w2 = load_b64_evict(bs_u32, base + 2 * wpb64_s) if bpw_k >= 3 else w0
        x_row_stride_u64: gl.constexpr = bpr * 32

        for kb in gl.static_range(bpw_k):
            wn = load_b64_evict(bs_u32, base + (kb + 3) * wpb64_s) if kb + 3 < bpw_k else w0
            sc = (((bs_w >> (kb * 8)) & 0xFF).to(gl.uint8))[:, None] + z_u8
            pa, pb = decode_b64_pair(
                w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
            )
            xm0 = x0 if kb == 0 else (x1 if kb == 1 else (x2 if kb == 2 else x3))
            accs = _splitk_dot4_m(
                pa, pb, xm0, xq_u64, m_safes, x_row_stride_u64, xq_base + kb * 32, accs, block_m
            )
            if kb < bpw_k - 1:
                accs = fence_accs(accs, block_m)
            w0, w1, w2 = w1, w2, wn
    else:
        # Contiguous per-warp slice with 3-block FIFO pipeline for arbitrary bpr >= 2*warps_k.
        base_bpw = bpr_rt // warps_k
        rem = bpr_rt - base_bpw * warps_k
        k_start = wk_ids.to(gl.int64) * base_bpw + gl.minimum(wk_ids, rem).to(gl.int64)
        my_bpw = base_bpw + gl.where(wk_ids < rem, 1, 0)
        k_end_m1 = k_start + my_bpw.to(gl.int64) - 1
        t64_2d = t_2d.to(gl.int64)
        bs_row_base = n64 * bpr64
        x_row_stride_u64 = bpr64 * 32

        k0_1d = k_start
        k1_1d = k_start + 1
        k2_1d = gl.minimum(k_start + 2, k_end_m1)
        s0 = gl.load(bscale_u8_ptr + bs_row_base + k0_1d)
        s1 = gl.load(bscale_u8_ptr + bs_row_base + k1_1d)
        s2 = gl.load(bscale_u8_ptr + bs_row_base + k2_1d)

        k0_2d = k0_1d[:, None] + z_i64
        k1_2d = k1_1d[:, None] + z_i64
        k2_2d = k2_1d[:, None] + z_i64
        x0 = gl.load(xq_u64 + k0_2d * 32 + t64_2d)
        x1 = gl.load(xq_u64 + k1_2d * 32 + t64_2d)
        x2 = gl.load(xq_u64 + k2_2d * 32 + t64_2d)

        w0 = load_b64_evict(bs_u32, row_base + k0_2d * wpb64_s)
        w1 = load_b64_evict(bs_u32, row_base + k1_2d * wpb64_s)
        w2 = load_b64_evict(bs_u32, row_base + k2_2d * wpb64_s)

        n_steps = (bpr_rt + warps_k - 1) // warps_k
        for step in range(n_steps):
            valid_1d = step < my_bpw
            kb_safe_2d = gl.minimum(k_start + step, k_end_m1)[:, None] + z_i64
            kn_1d = gl.minimum(k_start + step + 3, k_end_m1)
            kn_2d = kn_1d[:, None] + z_i64
            sn = gl.load(bscale_u8_ptr + bs_row_base + kn_1d)
            xn = gl.load(xq_u64 + kn_2d * 32 + t64_2d)
            wn = load_b64_evict(bs_u32, row_base + kn_2d * wpb64_s)

            sc = s0[:, None] + z_u8
            pa, pb = decode_b64_pair(
                w0, sc, le_a, lo_a, odd_a, r0_a, d1_a, le_b, lo_b, odd_b, r0_b, d1_b
            )
            valid_2d = valid_1d[:, None] + (z_i32 != 0)
            pa = gl.where(valid_2d, pa, 0)
            pb = gl.where(valid_2d, pb, 0)

            accs = _splitk_dot4_m(
                pa, pb, x0, xq_u64, m_safes, x_row_stride_u64, kb_safe_2d * 32 + t64_2d,
                accs, block_m,
            )  # fmt: skip
            accs = fence_accs(accs, block_m)
            s0, s1, s2 = s1, s2, sn
            x0, x1, x2 = x1, x2, xn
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


@gluon.jit(do_not_specialize=["rows", "out_features", "bpr_rt", "rows_per_warp", "uniform_bpb"])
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
    bpr_rt,
    rows_per_warp,
    uniform_bpb,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr_static: gl.constexpr,
    tile_b: gl.constexpr,
    rem_b: gl.constexpr,
    bscale_mode: gl.constexpr,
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
        row_offsets_ptr, out_ptr, cta_n0, rows, out_features, bpr_rt, True, rows_per_warp,
        uniform_bpb,
        nw=nw, block_m=block_m, multi_row=multi_row, bpr_static=bpr_static,
        tile_b=tile_b, rem_b=rem_b, bscale_mode=bscale_mode, has_bias=has_bias,
        has_row_offsets=has_row_offsets,
    )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "rows",
        "bpr_rt",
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
    bpr_rt,
    rows_per_warp,
    num_projs: gl.constexpr,
    nw: gl.constexpr,
    block_m: gl.constexpr,
    multi_row: gl.constexpr,
    bpr_static: gl.constexpr,
    tile_b: gl.constexpr,
    rem_b: gl.constexpr,
    bscale_mode: gl.constexpr,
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
        roff_ptr, out_ptr, local_pid * cta_n, rows, out_n, bpr_rt, hb, rows_per_warp,
        ubpb_p,
        nw=nw, block_m=block_m, multi_row=multi_row, bpr_static=bpr_static,
        tile_b=tile_b, rem_b=rem_b, bscale_mode=bscale_mode, has_bias=(bias_mask != 0),
        has_row_offsets=has_row_offsets,
    )  # fmt: skip


__all__ = [
    "trellis_int8_dot4_lds_gemv_amd_kernel",
    "trellis_int8_dot4_multi_lds_gemv_amd_kernel",
    "trellis_int8_dot4_splitk_gemv_amd_kernel",
]
