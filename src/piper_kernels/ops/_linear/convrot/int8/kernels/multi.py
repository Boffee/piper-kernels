"""Pure Triton fused multi-projection decode GEMV and small-batch matmul GPU kernels."""

from __future__ import annotations

import triton
import triton.language as tl

from .gemm import _accumulate_int8_tile


@triton.jit(do_not_specialize=["n0", "n1", "n2", "n3"])
def int8_multi_gemv_kernel(
    x_ptr,
    x_scale_ptr,
    w0_ptr,
    s0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    w1_ptr,
    s1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    w2_ptr,
    s2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    w3_ptr,
    s3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    k,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    bias_mask: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
):
    """Zero-LDS INT8 GEMV across 2..4 sibling ConvRot INT8 weights for ``M in (1, 2)``."""
    pid_n = tl.program_id(0)
    c01 = n0 + n1
    c012 = c01 + n2

    if num_projs >= 4 and pid_n >= c012:
        local_n = (pid_n - c012).to(tl.int64)
        out_n = n3.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w3_ptr, s3_ptr, b3_ptr, o3_ptr
        has_b = (bias_mask & 8) != 0
    elif num_projs >= 3 and pid_n >= c01:
        local_n = (pid_n - c01).to(tl.int64)
        out_n = n2.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w2_ptr, s2_ptr, b2_ptr, o2_ptr
        has_b = (bias_mask & 4) != 0
    elif pid_n >= n0:
        local_n = (pid_n - n0).to(tl.int64)
        out_n = n1.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w1_ptr, s1_ptr, b1_ptr, o1_ptr
        has_b = (bias_mask & 2) != 0
    else:
        local_n = pid_n.to(tl.int64)
        out_n = n0.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w0_ptr, s0_ptr, b0_ptr, o0_ptr
        has_b = (bias_mask & 1) != 0

    offs_m = tl.arange(0, block_m).to(tl.int64)
    k64 = k.to(tl.int64)
    acc = tl.zeros([block_m], dtype=tl.int32)

    for k0 in range(0, k, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < k
        w_vec = tl.load(w_ptr + local_n * k64 + offs_k, mask=mask_k, other=0).to(tl.int32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * k64 + offs_k[None, :],
            mask=mask_k[None, :],
            other=0,
        ).to(tl.int32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)

    in_scale = tl.load(x_scale_ptr + offs_m)
    w_scale = tl.load(s_ptr + local_n)
    row_scaled = acc.to(tl.float32) * in_scale
    if bias_mask != 0:
        bias_val = tl.load(b_ptr + local_n, mask=has_b, other=0.0).to(tl.float32)
        if explicit_bias_fma:
            res = tl.fma(row_scaled, w_scale, bias_val)
        else:
            res = row_scaled * w_scale + bias_val
    else:
        res = row_scaled * w_scale

    tl.store(o_ptr + offs_m * out_n + local_n, res.to(o_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["m"])
def int8_multi_gemm_kernel(
    x_ptr,
    x_scale_ptr,
    w0_ptr,
    s0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    w1_ptr,
    s1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    w2_ptr,
    s2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    w3_ptr,
    s3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    m,
    k,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    bias_mask: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    accumulator_seed: tl.constexpr,
):
    """Tile-aligned INT8 ``tl.dot`` matmul across 2..4 sibling ConvRot INT8 weights."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    t0 = tl.cdiv(n0, block_n)
    t01 = t0 + tl.cdiv(n1, block_n)
    t012 = t01 + (tl.cdiv(n2, block_n) if num_projs >= 3 else 0)

    is_p3 = (num_projs >= 4) & (pid_n >= t012)
    is_p2 = (num_projs >= 3) & (pid_n >= t01) & (~is_p3)
    is_p1 = (pid_n >= t0) & (~is_p2) & (~is_p3)

    local_pid_n = tl.where(
        is_p3,
        pid_n - t012,
        tl.where(is_p2, pid_n - t01, tl.where(is_p1, pid_n - t0, pid_n)),
    )
    n = tl.where(is_p3, n3, tl.where(is_p2, n2, tl.where(is_p1, n1, n0)))
    w_ptr = tl.where(is_p3, w3_ptr, tl.where(is_p2, w2_ptr, tl.where(is_p1, w1_ptr, w0_ptr)))
    s_ptr = tl.where(is_p3, s3_ptr, tl.where(is_p2, s2_ptr, tl.where(is_p1, s1_ptr, s0_ptr)))
    b_ptr = tl.where(is_p3, b3_ptr, tl.where(is_p2, b2_ptr, tl.where(is_p1, b1_ptr, b0_ptr)))
    o_ptr = tl.where(is_p3, o3_ptr, tl.where(is_p2, o2_ptr, tl.where(is_p1, o1_ptr, o0_ptr)))
    has_b = tl.where(
        is_p3,
        (bias_mask & 8) != 0,
        tl.where(
            is_p2,
            (bias_mask & 4) != 0,
            tl.where(is_p1, (bias_mask & 2) != 0, (bias_mask & 1) != 0),
        ),
    )

    offsets_m = pid_m * block_m + tl.arange(0, block_m)
    offsets_n = local_pid_n * block_n + tl.arange(0, block_n)
    acc = _accumulate_int8_tile(
        x_ptr,
        w_ptr,
        offsets_m,
        offsets_n,
        m,
        n,
        k,
        0,
        tl.cdiv(k, block_k),
        block_m,
        block_n,
        block_k,
        aligned_m,
        aligned_nk,
        accumulator_seed,
    )

    m_mask = offsets_m < m
    n_mask = offsets_n < n
    in_scale = tl.load(x_scale_ptr + offsets_m, mask=m_mask, other=0.0)
    w_scale = tl.load(s_ptr + offsets_n, mask=n_mask, other=0.0)
    row_scaled = (acc - accumulator_seed).to(tl.float32) * in_scale[:, None]
    if bias_mask != 0:
        bias_val = tl.load(b_ptr + offsets_n, mask=n_mask & has_b, other=0.0).to(tl.float32)
        if explicit_bias_fma:
            res = tl.fma(row_scaled, w_scale[None, :], bias_val[None, :])
        else:
            res = row_scaled * w_scale[None, :] + bias_val[None, :]
    else:
        res = row_scaled * w_scale[None, :]

    out_offs = offsets_m.to(tl.int64)[:, None] * n.to(tl.int64) + offsets_n.to(tl.int64)[None, :]
    tl.store(
        o_ptr + out_offs,
        res.to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )
