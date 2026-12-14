"""RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` W8A8 Linear GEMV."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import arrive_last_cta
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_int8_dot4_gemv_accumulate_k_blocks,
)


@gluon.jit
def _store_int8_row(
    acc,
    x_scale_ptr,
    out_ptr,
    rscale,
    bias_val,
    row_m,
    rows,
    out_features,
    col_n,
):
    """Finalize one linear output scalar for ``(row_m, col_n)``."""
    total_i32 = gl.sum(acc, axis=0)
    m_in = row_m < rows
    xs = gl.load(x_scale_ptr + row_m, mask=m_in, other=0.0)
    val = (total_i32.to(gl.float32) * xs) * rscale + bias_val
    off = row_m.to(gl.int64) * out_features + col_n
    gl.store(out_ptr + off, val.to(out_ptr.dtype.element_ty), mask=m_in)


@gluon.jit
def _run_int8_gemv_row(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    partial_ptr,
    done_cnt_ptr,
    local_n,
    out_features,
    pid_m,
    pid_k,
    rows,
    blocks_per_row,
    split_k,
    has_bias_active,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr,
):
    """Shared RDNA4 wave32 row decode, ``v_dot4_i32_i8`` K-loop, and epilogue store."""
    bpr64 = blocks_per_row.to(gl.int64)
    row0_blk = local_n.to(gl.int64) * bpr64
    num_steps: gl.constexpr = block_size // 2

    base_off = gl.load(row_offsets_ptr).to(gl.int64)
    row_off = gl.load(row_offsets_ptr + local_n).to(gl.int64)
    row_next = gl.load(row_offsets_ptr + local_n + 1).to(gl.int64)
    rel_off = row_off - base_off
    width_bytes = (row_next - row_off).to(gl.int32)
    row0_base = gl.maximum(rel_off, 0) * bpr64
    eff_code_bits = gl.minimum(gl.maximum(width_bytes, 0) * 8, num_steps * 12)
    eff_sb = eff_code_bits // num_steps
    ne0 = (rel_off >= 0) & (width_bytes > 0)

    m0 = pid_m * block_m
    m0_safe = gl.minimum(m0, rows - 1).to(gl.int64)
    m1_safe = gl.minimum(m0 + 1, rows - 1).to(gl.int64) if block_m >= 2 else m0_safe
    m2_safe = gl.minimum(m0 + 2, rows - 1).to(gl.int64) if block_m >= 3 else m0_safe
    m3_safe = gl.minimum(m0 + 3, rows - 1).to(gl.int64) if block_m >= 4 else m0_safe
    m4_safe = gl.minimum(m0 + 4, rows - 1).to(gl.int64) if block_m >= 5 else m0_safe
    m5_safe = gl.minimum(m0 + 5, rows - 1).to(gl.int64) if block_m >= 6 else m0_safe
    m6_safe = gl.minimum(m0 + 6, rows - 1).to(gl.int64) if block_m >= 7 else m0_safe
    m7_safe = gl.minimum(m0 + 7, rows - 1).to(gl.int64) if block_m >= 8 else m0_safe

    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bs_u8_ptr,
        bscale_u8_ptr,
        row0_blk,
        row0_base,
        width_bytes,
        eff_sb,
        ne0,
        m0_safe,
        m1_safe,
        m2_safe,
        m3_safe,
        m4_safe,
        m5_safe,
        m6_safe,
        m7_safe,
        pid_k,
        blocks_per_row,
        split_k,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )

    if is_splitk:
        split_stride = rows.to(gl.int64) * out_features.to(gl.int64)
        split_base = partial_ptr + pid_k.to(gl.int64) * split_stride
        for mi in gl.static_range(block_m):
            acc0 = (
                a0_0 if mi == 0 else a0_1 if mi == 1 else a0_2 if mi == 2 else a0_3 if mi == 3 else
                a0_4 if mi == 4 else a0_5 if mi == 5 else a0_6 if mi == 6 else a0_7
            )  # fmt: skip
            total_i32 = gl.sum(acc0, axis=0)
            row_m = m0 + mi
            m_in = row_m < rows
            row_off = row_m.to(gl.int64) * out_features + local_n
            gl.store(split_base + row_off, total_i32, mask=m_in, cache_modifier=".cg")
        tile_id = pid_m.to(gl.int64) * out_features + local_n
        if arrive_last_cta(done_cnt_ptr + tile_id, split_k, "hip", reset_on_last=True):
            rs0 = gl.load(rscale_ptr + local_n)
            if has_bias:
                bi0 = gl.load(bias_ptr + local_n, mask=has_bias_active, other=0.0).to(gl.float32)
            else:
                bi0 = 0.0
            for mi in gl.static_range(block_m):
                row_m = m0 + mi
                m_in = row_m < rows
                row_off = row_m.to(gl.int64) * out_features + local_n
                p_base = partial_ptr
                acc_sum = gl.full((), 0, gl.int32)
                for _ in range(split_k):
                    acc_sum += gl.load(p_base + row_off, mask=m_in, other=0, cache_modifier=".cg")
                    p_base += split_stride
                xs = gl.load(x_scale_ptr + row_m, mask=m_in, other=0.0)
                val = (acc_sum.to(gl.float32) * xs) * rs0 + bi0
                gl.store(out_ptr + row_off, val.to(out_ptr.dtype.element_ty), mask=m_in)
    else:
        rs0 = gl.load(rscale_ptr + local_n)
        if has_bias:
            bi0 = gl.load(bias_ptr + local_n, mask=has_bias_active, other=0.0).to(gl.float32)
        else:
            bi0 = 0.0
        for mi in gl.static_range(block_m):
            acc0 = (
                a0_0 if mi == 0 else a0_1 if mi == 1 else a0_2 if mi == 2 else a0_3 if mi == 3 else
                a0_4 if mi == 4 else a0_5 if mi == 5 else a0_6 if mi == 6 else a0_7
            )  # fmt: skip
            _store_int8_row(
                acc0, x_scale_ptr, out_ptr, rs0, bi0, m0 + mi, rows, out_features, local_n
            )


@gluon.jit(
    do_not_specialize=[
        "rows",
        "out_features",
        "blocks_per_row",
        "split_k",
    ]
)
def trellis_int8_dot4_gemv_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    partial_ptr,
    done_cnt_ptr,
    rows,
    out_features,
    blocks_per_row,
    split_k,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
):
    """Fused RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Split-K W8A8 Linear GEMV."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    pid_n = gl.program_id(0)
    if pid_n >= out_features:
        return
    pid_m = gl.program_id(1)
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    _run_int8_gemv_row(
        xq_u32_ptr,
        x_scale_ptr,
        bs_u8_ptr,
        bscale_u8_ptr,
        rscale_ptr,
        bias_ptr,
        row_offsets_ptr,
        out_ptr,
        partial_ptr,
        done_cnt_ptr,
        pid_n,
        out_features,
        pid_m,
        pid_k,
        rows,
        blocks_per_row,
        split_k,
        True,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        has_bias=has_bias,
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )


@gluon.jit
def _select_amd_multi_proj(
    pid_n,
    bs0_ptr,
    bscale0_ptr,
    rscale0_ptr,
    bias0_ptr,
    roff0_ptr,
    out0_ptr,
    n0,
    bs1_ptr,
    bscale1_ptr,
    rscale1_ptr,
    bias1_ptr,
    roff1_ptr,
    out1_ptr,
    n1,
    bs2_ptr,
    bscale2_ptr,
    rscale2_ptr,
    bias2_ptr,
    roff2_ptr,
    out2_ptr,
    n2,
    bs3_ptr,
    bscale3_ptr,
    rscale3_ptr,
    bias3_ptr,
    roff3_ptr,
    out3_ptr,
    n3,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
):
    """Uniform scalar SGPR projection pointer selection for RDNA4 multi-projection GEMV."""
    c01 = n0 + n1
    c012 = c01 + n2
    if num_projs >= 4 and pid_n >= c012:
        return (
            pid_n - c012,
            n3,
            bs3_ptr,
            bscale3_ptr,
            rscale3_ptr,
            bias3_ptr,
            roff3_ptr,
            out3_ptr,
            (bias_mask & 8) != 0,
        )
    if num_projs >= 3 and pid_n >= c01:
        return (
            pid_n - c01,
            n2,
            bs2_ptr,
            bscale2_ptr,
            rscale2_ptr,
            bias2_ptr,
            roff2_ptr,
            out2_ptr,
            (bias_mask & 4) != 0,
        )
    if pid_n >= n0:
        return (
            pid_n - n0,
            n1,
            bs1_ptr,
            bscale1_ptr,
            rscale1_ptr,
            bias1_ptr,
            roff1_ptr,
            out1_ptr,
            (bias_mask & 2) != 0,
        )
    return (
        pid_n,
        n0,
        bs0_ptr,
        bscale0_ptr,
        rscale0_ptr,
        bias0_ptr,
        roff0_ptr,
        out0_ptr,
        (bias_mask & 1) != 0,
    )


@gluon.jit(
    do_not_specialize=[
        "rows",
        "n0",
        "n1",
        "n2",
        "n3",
        "blocks_per_row",
    ]
)
def trellis_int8_dot4_multi_gemv_amd_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs0_ptr,
    bscale0_ptr,
    rscale0_ptr,
    bias0_ptr,
    roff0_ptr,
    out0_ptr,
    n0,
    bs1_ptr,
    bscale1_ptr,
    rscale1_ptr,
    bias1_ptr,
    roff1_ptr,
    out1_ptr,
    n1,
    bs2_ptr,
    bscale2_ptr,
    rscale2_ptr,
    bias2_ptr,
    roff2_ptr,
    out2_ptr,
    n2,
    bs3_ptr,
    bscale3_ptr,
    rscale3_ptr,
    bias3_ptr,
    roff3_ptr,
    out3_ptr,
    n3,
    rows,
    blocks_per_row,
    num_projs: gl.constexpr,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    bias_mask: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
):
    """Fused RDNA4 wave32 ``v_dot4_i32_i8`` GEMV across 2..4 sibling Trellis weights."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert((num_projs >= 2) & (num_projs <= 4))

    pid_n = gl.program_id(0)
    total_n = n0 + n1 + (n2 if num_projs >= 3 else 0) + (n3 if num_projs >= 4 else 0)
    if pid_n >= total_n:
        return
    pid_m = gl.program_id(1)
    (
        local_n,
        out_n,
        bs_ptr,
        bscale_ptr,
        rscale_ptr,
        bias_ptr,
        roff_ptr,
        out_ptr,
        has_bias_p,
    ) = _select_amd_multi_proj(
        pid_n,
        bs0_ptr,
        bscale0_ptr,
        rscale0_ptr,
        bias0_ptr,
        roff0_ptr,
        out0_ptr,
        n0,
        bs1_ptr,
        bscale1_ptr,
        rscale1_ptr,
        bias1_ptr,
        roff1_ptr,
        out1_ptr,
        n1,
        bs2_ptr,
        bscale2_ptr,
        rscale2_ptr,
        bias2_ptr,
        roff2_ptr,
        out2_ptr,
        n2,
        bs3_ptr,
        bscale3_ptr,
        rscale3_ptr,
        bias3_ptr,
        roff3_ptr,
        out3_ptr,
        n3,
        num_projs=num_projs,
        bias_mask=bias_mask,
    )

    _run_int8_gemv_row(
        xq_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        bscale_ptr,
        rscale_ptr,
        bias_ptr,
        roff_ptr,
        out_ptr,
        None,
        None,
        local_n,
        out_n,
        pid_m,
        gl.full((), 0, gl.int32),
        rows,
        blocks_per_row,
        1,
        has_bias_p,
        block_size=block_size,
        block_m=block_m,
        is_splitk=False,
        has_bias=(bias_mask != 0),
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )


__all__ = [
    "trellis_int8_dot4_gemv_amd_kernel",
    "trellis_int8_dot4_multi_gemv_amd_kernel",
]
