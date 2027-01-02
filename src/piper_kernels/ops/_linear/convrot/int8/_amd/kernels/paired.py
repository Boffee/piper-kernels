"""Pure GPU AMD RDNA4 paired dual-accumulator and fused SwiGLU INT8 GEMM kernel."""

# pyright: reportCallIssue=false

from __future__ import annotations

import triton
import triton.language as tl

LOG2E_FLOAT = 1.4426950408889634
_LOG2E = tl.constexpr(LOG2E_FLOAT)
_FALSE = tl.constexpr(False)


@triton.jit
def _fence_register_value(value):
    """Sequence AMDGPU register scheduling to bound VGPR pressure in wide epilogues."""
    return tl.inline_asm_elementwise(
        ";;", "=v,0", [value], dtype=value.dtype, is_pure=False, pack=1
    )


@triton.jit
def _amd_rcp_f32(value):
    """Compute single-instruction hardware FP32 reciprocal on AMDGPU."""
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [value], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _amd_fast_swiglu(
    up,
    gate,
    gate_bound=0.0,
    up_bound=0.0,
    gate_alpha_log2e=1.4426950408889634,
    up_bias=0.0,
    is_clamped: tl.constexpr = _FALSE,
    has_affine: tl.constexpr = _FALSE,
):
    """Apply parameterized SwiGLU via ``exp2`` + ``v_rcp_f32``."""
    if is_clamped:
        gate = tl.minimum(gate, gate_bound)
        up = tl.clamp(up, -up_bound, up_bound)
    if has_affine:
        return (up + up_bias) * (gate * _amd_rcp_f32(1.0 + tl.exp2(-gate * gate_alpha_log2e)))
    return up * (gate * _amd_rcp_f32(1.0 + tl.exp2(-gate * _LOG2E)))


@triton.jit
def _swizzle_2d_pid(pid, row_tiles, col_tiles: tl.constexpr, group_m: tl.constexpr):
    """Map linear program ID to ``(pid_m, pid_n)`` with optional ``group_m`` L2 swizzle."""
    if group_m > 0:
        num_pid_in_group = group_m * col_tiles
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * group_m
        actual_group_m = tl.minimum(row_tiles - first_pid_m, group_m)
        return first_pid_m + pid_in_group % actual_group_m, pid_in_group // actual_group_m
    return pid // col_tiles, pid % col_tiles


@triton.jit(do_not_specialize=["m", "gate_bound", "up_bound", "gate_alpha_log2e", "up_bias"])
def int8_paired_gemm_amd_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_weight_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    output_row_stride,
    gate_bound,
    up_bound,
    gate_alpha_log2e,
    up_bias,
    n: tl.constexpr,
    k: tl.constexpr,
    block_m: tl.constexpr,
    half_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    has_bias: tl.constexpr,
    second_has_bias: tl.constexpr,
    full_rows: tl.constexpr,
    accumulator_seed: tl.constexpr,
    fuse_swiglu: tl.constexpr,
    is_clamped: tl.constexpr = _FALSE,
    has_affine: tl.constexpr = _FALSE,
):
    """Project one prepared input into two adjacent ``half_n``-column-tiled weights."""
    # Caller validates that 32-bit element indexing fits inputs, weights, and outputs.
    pid_m, pid_n = _swizzle_2d_pid(tl.program_id(0), tl.cdiv(m, block_m), n // half_n, group_m)
    rows = pid_m * block_m + tl.arange(0, block_m)
    cols = pid_n * half_n + tl.arange(0, half_n)
    # Repeat the final valid input row on partial tiles; stores mask out-of-range rows.
    source_rows = rows if full_rows else tl.minimum(rows, m - 1)
    offsets_k = tl.arange(0, block_k)
    activation_pointers = input_ptr + source_rows[:, None] * k + offsets_k[None, :]
    weight_offsets = cols[None, :] * k + offsets_k[:, None]
    first_weight_pointers = weight_ptr + weight_offsets
    second_weight_pointers = second_weight_ptr + weight_offsets
    first_accumulator = tl.full((block_m, half_n), accumulator_seed, tl.int32)
    second_accumulator = tl.full((block_m, half_n), accumulator_seed, tl.int32)
    for _ in range(k // block_k):
        activation = tl.load(activation_pointers)
        first_weight = tl.load(first_weight_pointers)
        second_weight = tl.load(second_weight_pointers)
        first_accumulator = tl.dot(activation, first_weight, first_accumulator)
        second_accumulator = tl.dot(activation, second_weight, second_accumulator)
        activation_pointers += block_k
        first_weight_pointers += block_k
        second_weight_pointers += block_k
    row_scale = tl.load(input_scale_ptr + source_rows)
    first_result = (
        (first_accumulator - accumulator_seed).to(tl.float32)
        * row_scale[:, None]
        * tl.load(weight_scale_ptr + cols)[None, :]
    )
    if has_bias:
        first_result += tl.load(bias_ptr + cols).to(tl.float32)[None, :]
    dest = output_ptr + rows[:, None] * output_row_stride + cols[None, :]
    valid_rows = True if full_rows else rows[:, None] < m
    if fuse_swiglu:
        # Round to 16-bit and fence before dequantizing the gate tile so FP16
        # bias kernels stay at 232 VGPRs with zero spills.
        first_rounded = _fence_register_value(first_result.to(output_ptr.dtype.element_ty))
    else:
        tl.store(dest, first_result, mask=valid_rows)
    second_result = (
        (second_accumulator - accumulator_seed).to(tl.float32)
        * row_scale[:, None]
        * tl.load(second_scale_ptr + cols)[None, :]
    )
    if second_has_bias:
        second_result += tl.load(second_bias_ptr + cols).to(tl.float32)[None, :]
    if fuse_swiglu:
        second_rounded = _fence_register_value(second_result.to(output_ptr.dtype.element_ty))
        activated = _amd_fast_swiglu(
            first_rounded.to(tl.float32),  # pyright: ignore[reportPossiblyUnboundVariable]
            second_rounded.to(tl.float32),
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha_log2e=gate_alpha_log2e,
            up_bias=up_bias,
            is_clamped=is_clamped,
            has_affine=has_affine,
        )
        tl.store(dest, activated, mask=valid_rows)
    else:
        tl.store(dest + n, second_result, mask=valid_rows)


__all__ = [
    "LOG2E_FLOAT",
    "int8_paired_gemm_amd_kernel",
]
