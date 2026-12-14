"""Pure Triton JIT kernels for floating-point multi-projection GEMV."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "rows",
        "hidden_size",
        "n0",
        "n1",
        "n2",
        "n3",
    ]
)
def linear_unquantized_multi_gemv_kernel(
    x_ptr,
    w0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    s_w0e,
    s_w0k,
    s_b0,
    w1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    s_w1e,
    s_w1k,
    s_b1,
    w2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    s_w2e,
    s_w2k,
    s_b2,
    w3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    s_w3e,
    s_w3k,
    s_b3,
    rows,
    hidden_size,
    stride_xm,
    stride_xk,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    bias_mask: tl.constexpr,
):
    """Fused FP32-accumulating small-batch GEMV across 1..4 sibling floating-point weights."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    c01 = n0 + n1
    c012 = c01 + n2

    if num_projs >= 4 and pid_n >= c012:
        local_n = (pid_n - c012).to(tl.int64)
        out_n = n3.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w3_ptr, b3_ptr, o3_ptr
        s_we, s_wk, s_b = s_w3e, s_w3k, s_b3
        has_b = (bias_mask & 8) != 0
    elif num_projs >= 3 and pid_n >= c01:
        local_n = (pid_n - c01).to(tl.int64)
        out_n = n2.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w2_ptr, b2_ptr, o2_ptr
        s_we, s_wk, s_b = s_w2e, s_w2k, s_b2
        has_b = (bias_mask & 4) != 0
    elif num_projs >= 2 and pid_n >= n0:
        local_n = (pid_n - n0).to(tl.int64)
        out_n = n1.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w1_ptr, b1_ptr, o1_ptr
        s_we, s_wk, s_b = s_w1e, s_w1k, s_b1
        has_b = (bias_mask & 2) != 0
    else:
        local_n = pid_n.to(tl.int64)
        out_n = n0.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w0_ptr, b0_ptr, o0_ptr
        s_we, s_wk, s_b = s_w0e, s_w0k, s_b0
        has_b = (bias_mask & 1) != 0

    offs_m = (pid_m * block_m + tl.arange(0, block_m)).to(tl.int64)
    mask_m = offs_m < rows
    acc = tl.zeros([block_m], dtype=tl.float32)

    for k0 in range(0, hidden_size, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < hidden_size
        w_vec = tl.load(
            w_ptr + local_n * s_we + offs_k * s_wk,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)

    if bias_mask != 0:
        b_val = tl.load(b_ptr + local_n * s_b, mask=has_b, other=0.0).to(tl.float32)
        acc = acc + b_val

    tl.store(
        o_ptr + offs_m * out_n + local_n,
        acc.to(o_ptr.dtype.element_ty),
        mask=mask_m,
    )


__all__ = ["linear_unquantized_multi_gemv_kernel"]
