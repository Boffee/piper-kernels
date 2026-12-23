"""Pure GPU NVIDIA Triton fused SwiGLU INT8 GEMM kernels (TMA descriptor and plain)."""

# Triton specializes Python literals as constexpr arguments inside JIT functions.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._input_activations.kernels import swiglu as triton_swiglu


@triton.jit
def _swiglu_tile_coords(
    m,
    n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    group_m: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(n, block_n)
    if group_m > 0:
        num_pid_m = tl.cdiv(m, block_m)
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = tl.minimum(num_pid_m - first_pid_m, group_m)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + pid_in_group % group_size_m
        pid_n = pid_in_group // group_size_m
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    return pid_m * block_m, pid_n * block_n


@triton.jit
def _dequantize_16(
    acc,
    input_scale,
    weight_scale_ptr,
    bias_ptr,
    offs_n,
    n,
    has_bias: tl.constexpr,
    out_dtype: tl.constexpr,
):
    weight_scale = tl.load(weight_scale_ptr + offs_n, mask=offs_n < n, other=0.0).to(tl.float32)
    row_scaled = acc.to(tl.float32) * input_scale[:, None]
    if has_bias:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < n, other=0.0).to(tl.float32)
        result = tl.fma(row_scaled, weight_scale[None, :], bias[None, :])
    else:
        result = row_scaled * weight_scale[None, :]
    return result.to(out_dtype)


@triton.jit
def _store_swiglu_tile(
    acc_u,
    acc_g,
    input_scale_ptr,
    up_scale_ptr,
    up_bias_ptr,
    gate_scale_ptr,
    gate_bias_ptr,
    row0,
    col0,
    m,
    n,
    output_ptr,
    output_row_stride,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    has_up_bias: tl.constexpr,
    has_gate_bias: tl.constexpr,
    is_clamped: tl.constexpr,
    has_affine: tl.constexpr,
):
    """Dequantize paired INT32 tiles, round through 16-bit, apply SwiGLU, and store."""
    offs_m = row0 + tl.arange(0, block_m)
    offs_n = col0 + tl.arange(0, block_n)
    out_dtype = output_ptr.dtype.element_ty
    xs = tl.load(input_scale_ptr + offs_m, mask=offs_m < m, other=0.0).to(tl.float32)
    # Round up to 16-bit before dequantizing gate to match unfused rounding and halve live
    # epilogue register pressure.
    up_16 = _dequantize_16(acc_u, xs, up_scale_ptr, up_bias_ptr, offs_n, n, has_up_bias, out_dtype)
    gate_16 = _dequantize_16(
        acc_g, xs, gate_scale_ptr, gate_bias_ptr, offs_n, n, has_gate_bias, out_dtype
    )
    activated = triton_swiglu(
        up_16.to(tl.float32),
        gate_16.to(tl.float32),
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        is_clamped,
        has_affine,
    ).to(out_dtype)
    out_ptrs = (
        output_ptr + offs_m.to(tl.int64)[:, None] * output_row_stride + offs_n.to(tl.int64)[None, :]
    )
    tl.store(out_ptrs, activated, mask=(offs_m[:, None] < m) & (offs_n[None, :] < n))


@triton.jit(do_not_specialize=["m", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def int8_descriptor_swiglu_gemm_nvidia_kernel(
    input_desc,
    up_weight_desc,
    gate_weight_desc,
    output_ptr,
    input_scale_ptr,
    up_scale_ptr,
    up_bias_ptr,
    gate_scale_ptr,
    gate_bias_ptr,
    m,
    n,
    k,
    output_row_stride,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    has_up_bias: tl.constexpr,
    has_gate_bias: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
):
    """Project paired host-TMA-loaded INT8 tiles and fuse 16-bit SwiGLU without spills."""
    row0, col0 = _swiglu_tile_coords(m, n, block_m, block_n, group_m)
    acc_u = tl.zeros((block_m, block_n), dtype=tl.int32)
    acc_g = tl.zeros((block_m, block_n), dtype=tl.int32)
    for k_offset in range(0, k, block_k):
        a = input_desc.load([row0, k_offset])
        bu = up_weight_desc.load([col0, k_offset])
        acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)
        bg = gate_weight_desc.load([col0, k_offset])
        acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)

    _store_swiglu_tile(
        acc_u,
        acc_g,
        input_scale_ptr,
        up_scale_ptr,
        up_bias_ptr,
        gate_scale_ptr,
        gate_bias_ptr,
        row0,
        col0,
        m,
        n,
        output_ptr,
        output_row_stride,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        block_m,
        block_n,
        has_up_bias,
        has_gate_bias,
        is_clamped,
        has_affine,
    )


@triton.jit(do_not_specialize=["m", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def int8_swiglu_gemm_nvidia_kernel(
    input_ptr,
    up_weight_ptr,
    gate_weight_ptr,
    output_ptr,
    input_scale_ptr,
    up_scale_ptr,
    up_bias_ptr,
    gate_scale_ptr,
    gate_bias_ptr,
    m,
    n,
    k,
    output_row_stride,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    has_up_bias: tl.constexpr,
    has_gate_bias: tl.constexpr,
    aligned_nk: tl.constexpr,
    is_clamped: tl.constexpr = False,
    has_affine: tl.constexpr = False,
):
    """Project paired contiguous-K INT8 tiles and fuse 16-bit SwiGLU without spills."""
    row0, col0 = _swiglu_tile_coords(m, n, block_m, block_n, group_m)
    offs_m = row0 + tl.arange(0, block_m)
    offs_n = col0 + tl.arange(0, block_n)
    offs_k = tl.arange(0, block_k)
    k_stride = tl.full((), k, tl.int64)

    # Load weights contiguous along K ([block_n, block_k]) so cp.async vectorizes to 128-bit.
    x_ptrs = input_ptr + offs_m.to(tl.int64)[:, None] * k_stride + offs_k[None, :]
    wu_ptrs = up_weight_ptr + offs_n.to(tl.int64)[:, None] * k_stride + offs_k[None, :]
    wg_ptrs = gate_weight_ptr + offs_n.to(tl.int64)[:, None] * k_stride + offs_k[None, :]

    acc_u = tl.zeros((block_m, block_n), dtype=tl.int32)
    acc_g = tl.zeros((block_m, block_n), dtype=tl.int32)
    m_mask = offs_m[:, None] < m
    n_mask = offs_n[:, None] < n
    num_k_tiles = tl.cdiv(k, block_k)
    for k_tile in range(num_k_tiles):
        if aligned_nk:
            a = tl.load(x_ptrs, mask=m_mask, other=0)
            bu = tl.load(wu_ptrs)
            acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)
            bg = tl.load(wg_ptrs)
            acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
        else:
            rem_k = k - k_tile * block_k
            k_mask = offs_k[None, :] < rem_k
            a = tl.load(x_ptrs, mask=m_mask & k_mask, other=0)
            wk_mask = n_mask & k_mask
            bu = tl.load(wu_ptrs, mask=wk_mask, other=0)
            acc_u = tl.dot(a, tl.trans(bu), acc_u, out_dtype=tl.int32)
            bg = tl.load(wg_ptrs, mask=wk_mask, other=0)
            acc_g = tl.dot(a, tl.trans(bg), acc_g, out_dtype=tl.int32)
        x_ptrs += block_k
        wu_ptrs += block_k
        wg_ptrs += block_k

    _store_swiglu_tile(
        acc_u,
        acc_g,
        input_scale_ptr,
        up_scale_ptr,
        up_bias_ptr,
        gate_scale_ptr,
        gate_bias_ptr,
        row0,
        col0,
        m,
        n,
        output_ptr,
        output_row_stride,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        block_m,
        block_n,
        has_up_bias,
        has_gate_bias,
        is_clamped,
        has_affine,
    )


__all__ = [
    "int8_descriptor_swiglu_gemm_nvidia_kernel",
    "int8_swiglu_gemm_nvidia_kernel",
]
