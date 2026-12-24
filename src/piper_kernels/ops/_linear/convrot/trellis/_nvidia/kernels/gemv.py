"""Pure NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV GPU kernels for Trellis v4."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import arrive_last_cta, gdc_wait
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate
from piper_kernels.weights.trellis._nvidia.isa import (
    gluon_cta_rows_win64,
    gluon_decode_row_bounds,
)


@gluon.jit
def _reduce_w8a8_row(
    acc_2d,
    rows_per_warp: gl.constexpr,
    warps_k: gl.constexpr,
    red_layout: gl.constexpr,
):
    acc_1d = gl.sum(acc_2d, axis=1)
    if warps_k > 1:
        acc_red = gl.convert_layout(gl.reshape(acc_1d, (warps_k, rows_per_warp)), red_layout)
        return gl.sum(acc_red, axis=0)
    else:
        return acc_1d


@gluon.jit
def _store_w8a8_row(
    acc_2d,
    m_idx: gl.constexpr,
    n,
    out_rn,
    out_n_mask,
    x_scale_ptr,
    r_sc,
    bias_val,
    out_ptr,
    rows_per_warp: gl.constexpr,
    warps_k: gl.constexpr,
    red_layout: gl.constexpr,
    has_bias: gl.constexpr,
):
    acc_out = _reduce_w8a8_row(acc_2d, rows_per_warp, warps_k, red_layout)
    a_sc = gl.load(x_scale_ptr + m_idx)
    row_scaled = acc_out.to(gl.float32) * a_sc
    out = gl.fma(row_scaled, r_sc, bias_val) if has_bias else (row_scaled * r_sc)
    out_row = gl.full((), m_idx, gl.int64) * n + out_rn.to(gl.int64)
    gl.store(out_ptr + out_row, out.to(out_ptr.dtype.element_ty), mask=out_n_mask)


@gluon.jit
def _run_w8a8_gemv_tile(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    partial_ptr,
    done_cnt_ptr,
    local_pid_n,
    m,
    n,
    blocks_per_row,
    bitstreams_bytes,
    pid_k,
    split_k,
    b_start,
    b_end,
    has_bias_active,
    uniform_bpb,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    warps_k: gl.constexpr = 1,
    pdl_wait: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Shared SM80+ Gluon ``dp4a`` W8A8 tile accumulate (with optional intra-CTA ``warps_k``)."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert((warps_k == 1) | (num_warps_cfg == warps_k))

    block_u32: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32
    total_rows_cta: gl.constexpr = rows_per_warp * num_warps_cfg
    block_n: gl.constexpr = rows_per_warp if warps_k > 1 else total_rows_cta

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    red_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, b_layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, red_layout) if warps_k > 1 else row_layout
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    accs = ()
    for _ in gl.static_range(block_m):
        accs += (gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout),)

    flat_id = gl.arange(0, total_rows_cta, layout=row_layout)
    rn = local_pid_n * block_n + (flat_id % rows_per_warp if warps_k > 1 else flat_id)
    n_mask = rn < n

    if b_start < b_end:
        rn_safe = gl.minimum(rn, n - 1)
        bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
        zero_b = gl.zeros([total_rows_cta, k_u32], gl.uint32, layout=b_layout)
        k_u32_stride = blocks_per_row.to(gl.int64) * block_u32

        eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb = gluon_decode_row_bounds(
            row_offsets_ptr,
            rn_safe,
            n_mask,
            blocks_per_row,
            bitstreams_bytes,
            block_size=block_size,
            uniform_bpb=uniform_bpb,
            has_row_offsets=has_row_offsets,
        )
        cta_win64 = (
            gluon_cta_rows_win64(
                row_offsets_ptr,
                local_pid_n * block_n,
                n,
                block_n,
                uniform_bpb=uniform_bpb,
                has_row_offsets=has_row_offsets,
            )
            if block_size == 256
            else False
        )

        if warps_k > 1:
            # Host and Split-K grid guarantee (b_end - b_start) is an exact multiple of warps_k.
            q = (b_end - b_start) // warps_k
            blk_off = b_start + (flat_id // rows_per_warp) * q
            row_wb = gl.where(row_safe_2d, row_wb + blk_off[:, None] * wpb, 0)
            row_bscale_base = row_bscale_base + gl.where(row_safe_1d, blk_off.to(gl.int64), 0)
            if rows_per_warp > 1:
                b3_layout: gl.constexpr = gl.BlockedLayout(
                    [1, rows_per_warp, 1], [1, 1, k_u32], [num_warps_cfg, 1, 1], [2, 1, 0]
                )
                w_row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(1, b3_layout))
                w_blk_off = b_start + gl.arange(0, warps_k, layout=w_row_layout) * q
                x_base = (w_blk_off.to(gl.int64) * block_u32)[:, None]
            else:
                x_base = (blk_off.to(gl.int64) * block_u32)[:, None]
            k_start, k_end = gl.full((), 0, gl.int32), q
        else:
            x_base = 0
            k_start, k_end = b_start, b_end
        accs = dp4a_w8a8_gemv_accumulate(
            accs,
            bs_u32_ptr, b_scale_ptr, x_u32_ptr,
            row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
            eff_step_bits, zero_b, (x_base,),
            k_start, k_end,
            block_size=block_size,
            block_m=block_m,
            cta_win64=cta_win64,
            pdl_wait=pdl_wait,
            x_row_stride=k_u32_stride,
        )  # fmt: skip
    else:
        gdc_wait(pdl_wait)

    out_rn = local_pid_n * block_n + gl.arange(0, block_n, layout=out_layout) if warps_k > 1 else rn
    out_n_mask = out_rn < n
    if is_splitk:
        split_stride = m.to(gl.int64) * n.to(gl.int64)
        split_base = partial_ptr + pid_k.to(gl.int64) * split_stride
        for mi in gl.static_range(block_m):
            acc_out = _reduce_w8a8_row(accs[mi], rows_per_warp, warps_k, red_layout)
            row_off = gl.full((), mi, gl.int64) * n + out_rn.to(gl.int64)
            gl.store(split_base + row_off, acc_out, mask=out_n_mask, cache_modifier=".cg")
        if arrive_last_cta(done_cnt_ptr + local_pid_n, split_k, "cuda", reset_on_last=True):
            # Accumulate all block_m rows inside one split_k loop so L2 partial loads
            # overlap across rows without introducing a second layout or extra registers.
            acc_sums = ()
            for _ in gl.static_range(block_m):
                acc_sums += (gl.zeros([block_n], gl.int32, layout=out_layout),)
            p_base = partial_ptr
            for _split in range(split_k):
                next_sums = ()
                for mi in gl.static_range(block_m):
                    row_off = gl.full((), mi, gl.int64) * n + out_rn.to(gl.int64)
                    next_sums += (
                        acc_sums[mi]
                        + gl.load(p_base + row_off, mask=out_n_mask, other=0, cache_modifier=".cg"),
                    )
                acc_sums = next_sums
                p_base += split_stride
            r_sc = gl.load(r_scale_ptr + out_rn, mask=out_n_mask, other=0.0).to(gl.float32)
            bias_val = (
                gl.load(bias_ptr + out_rn, mask=out_n_mask & has_bias_active, other=0.0).to(
                    gl.float32
                )
                if has_bias
                else gl.zeros([block_n], gl.float32, layout=out_layout)
            )
            for mi in gl.static_range(block_m):
                a_sc = gl.load(x_scale_ptr + mi)
                row_scaled = acc_sums[mi].to(gl.float32) * a_sc
                out = gl.fma(row_scaled, r_sc, bias_val) if has_bias else (row_scaled * r_sc)
                row_off = gl.full((), mi, gl.int64) * n + out_rn.to(gl.int64)
                gl.store(out_ptr + row_off, out.to(out_ptr.dtype.element_ty), mask=out_n_mask)
    else:
        r_sc = gl.load(r_scale_ptr + out_rn, mask=out_n_mask, other=0.0).to(gl.float32)
        bias_val = (
            gl.load(bias_ptr + out_rn, mask=out_n_mask & has_bias_active, other=0.0).to(gl.float32)
            if has_bias
            else gl.zeros([block_n], gl.float32, layout=out_layout)
        )
        for mi in gl.static_range(block_m):
            _store_w8a8_row(
                accs[mi], mi, n, out_rn, out_n_mask, x_scale_ptr, r_sc, bias_val, out_ptr,
                rows_per_warp, warps_k, red_layout, has_bias,
            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bitstreams_bytes",
        "split_k",
        "uniform_bpb",
    ]
)
def trellis_dp4a_w8a8_gemv_nvidia_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    partial_ptr,
    done_cnt_ptr,
    m,
    n,
    blocks_per_row,
    bitstreams_bytes,
    split_k,
    uniform_bpb,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    warps_k: gl.constexpr = 1,
    pdl_wait: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Fused SM80+ Gluon ``dp4a`` W8A8 Split-K / intra-CTA ``warps_k`` GEMV for Trellis v4."""
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0
    # Split in units of warps_k blocks so every split has an exact multiple of warps_k blocks.
    k_groups = blocks_per_row // warps_k if warps_k > 1 else blocks_per_row
    b_per_split = ((k_groups + split_k - 1) // split_k) * warps_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else gl.full((), 0, gl.int32)
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row
    _run_w8a8_gemv_tile(
        x_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        partial_ptr,
        done_cnt_ptr,
        pid_n,
        m,
        n,
        blocks_per_row,
        bitstreams_bytes,
        pid_k,
        split_k,
        b_start,
        b_end,
        True,
        uniform_bpb,
        block_m=block_m,
        block_k=block_k,
        block_size=block_size,
        rows_per_warp=rows_per_warp,
        num_warps_cfg=num_warps_cfg,
        has_bias=has_bias,
        is_splitk=is_splitk,
        warps_k=warps_k,
        pdl_wait=pdl_wait,
        has_row_offsets=has_row_offsets,
    )


@gluon.jit
def _select_nvidia_multi_proj(
    pid_n,
    bs0_ptr,
    b_scale0_ptr,
    r_scale0_ptr,
    row_offsets0_ptr,
    bias0_ptr,
    out0_ptr,
    n0,
    bs0_bytes,
    ubpb0,
    bs1_ptr,
    b_scale1_ptr,
    r_scale1_ptr,
    row_offsets1_ptr,
    bias1_ptr,
    out1_ptr,
    n1,
    bs1_bytes,
    ubpb1,
    bs2_ptr,
    b_scale2_ptr,
    r_scale2_ptr,
    row_offsets2_ptr,
    bias2_ptr,
    out2_ptr,
    n2,
    bs2_bytes,
    ubpb2,
    bs3_ptr,
    b_scale3_ptr,
    r_scale3_ptr,
    row_offsets3_ptr,
    bias3_ptr,
    out3_ptr,
    n3,
    bs3_bytes,
    ubpb3,
    block_n: gl.constexpr,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
):
    """Tile-aligned uniform scalar projection selection for NVIDIA multi-projection GEMV."""
    t0 = (n0 + block_n - 1) // block_n
    t01 = t0 + (n1 + block_n - 1) // block_n
    t012 = t01 + ((n2 + block_n - 1) // block_n if num_projs >= 3 else 0)
    if num_projs >= 4 and pid_n >= t012:
        return (
            pid_n - t012,
            bs3_ptr,
            b_scale3_ptr,
            r_scale3_ptr,
            row_offsets3_ptr,
            bias3_ptr,
            out3_ptr,
            n3,
            bs3_bytes,
            ubpb3,
            (bias_mask & 8) != 0,
        )
    if num_projs >= 3 and pid_n >= t01:
        return (
            pid_n - t01,
            bs2_ptr,
            b_scale2_ptr,
            r_scale2_ptr,
            row_offsets2_ptr,
            bias2_ptr,
            out2_ptr,
            n2,
            bs2_bytes,
            ubpb2,
            (bias_mask & 4) != 0,
        )
    if pid_n >= t0:
        return (
            pid_n - t0,
            bs1_ptr,
            b_scale1_ptr,
            r_scale1_ptr,
            row_offsets1_ptr,
            bias1_ptr,
            out1_ptr,
            n1,
            bs1_bytes,
            ubpb1,
            (bias_mask & 2) != 0,
        )
    return (
        pid_n,
        bs0_ptr,
        b_scale0_ptr,
        r_scale0_ptr,
        row_offsets0_ptr,
        bias0_ptr,
        out0_ptr,
        n0,
        bs0_bytes,
        ubpb0,
        (bias_mask & 1) != 0,
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n0",
        "bs0_bytes",
        "ubpb0",
        "n1",
        "bs1_bytes",
        "ubpb1",
        "n2",
        "bs2_bytes",
        "ubpb2",
        "n3",
        "bs3_bytes",
        "ubpb3",
        "blocks_per_row",
    ]
)
def trellis_dp4a_w8a8_multi_gemv_nvidia_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs0_ptr,
    b_scale0_ptr,
    r_scale0_ptr,
    row_offsets0_ptr,
    bias0_ptr,
    out0_ptr,
    n0,
    bs0_bytes,
    ubpb0,
    bs1_ptr,
    b_scale1_ptr,
    r_scale1_ptr,
    row_offsets1_ptr,
    bias1_ptr,
    out1_ptr,
    n1,
    bs1_bytes,
    ubpb1,
    bs2_ptr,
    b_scale2_ptr,
    r_scale2_ptr,
    row_offsets2_ptr,
    bias2_ptr,
    out2_ptr,
    n2,
    bs2_bytes,
    ubpb2,
    bs3_ptr,
    b_scale3_ptr,
    r_scale3_ptr,
    row_offsets3_ptr,
    bias3_ptr,
    out3_ptr,
    n3,
    bs3_bytes,
    ubpb3,
    m,
    blocks_per_row,
    num_projs: gl.constexpr,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    bias_mask: gl.constexpr,
    warps_k: gl.constexpr = 1,
    pdl_wait: gl.constexpr = False,
    has_row_offsets: gl.constexpr = True,
):
    """Fused SM80+ Gluon ``dp4a`` W8A8 GEMV across 2..4 sibling Trellis weights."""
    gl.static_assert((num_projs >= 2) & (num_projs <= 4))
    gl.static_assert((warps_k == 1) | (num_warps_cfg == warps_k))
    block_n: gl.constexpr = rows_per_warp if warps_k > 1 else rows_per_warp * num_warps_cfg

    (
        local_pid_n,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        n,
        bitstreams_bytes,
        ubpb_p,
        has_bias_p,
    ) = _select_nvidia_multi_proj(
        gl.program_id(0),
        bs0_ptr,
        b_scale0_ptr,
        r_scale0_ptr,
        row_offsets0_ptr,
        bias0_ptr,
        out0_ptr,
        n0,
        bs0_bytes,
        ubpb0,
        bs1_ptr,
        b_scale1_ptr,
        r_scale1_ptr,
        row_offsets1_ptr,
        bias1_ptr,
        out1_ptr,
        n1,
        bs1_bytes,
        ubpb1,
        bs2_ptr,
        b_scale2_ptr,
        r_scale2_ptr,
        row_offsets2_ptr,
        bias2_ptr,
        out2_ptr,
        n2,
        bs2_bytes,
        ubpb2,
        bs3_ptr,
        b_scale3_ptr,
        r_scale3_ptr,
        row_offsets3_ptr,
        bias3_ptr,
        out3_ptr,
        n3,
        bs3_bytes,
        ubpb3,
        block_n=block_n,
        num_projs=num_projs,
        bias_mask=bias_mask,
    )
    _run_w8a8_gemv_tile(
        x_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        None,
        None,
        local_pid_n,
        m,
        n,
        blocks_per_row,
        bitstreams_bytes,
        0,
        1,
        gl.full((), 0, gl.int32),
        blocks_per_row,
        has_bias_p,
        ubpb_p,
        block_m=block_m,
        block_k=block_k,
        block_size=block_size,
        rows_per_warp=rows_per_warp,
        num_warps_cfg=num_warps_cfg,
        has_bias=(bias_mask != 0),
        is_splitk=False,
        warps_k=warps_k,
        pdl_wait=pdl_wait,
        has_row_offsets=has_row_offsets,
    )


__all__ = [
    "trellis_dp4a_w8a8_gemv_nvidia_kernel",
    "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel",
]
