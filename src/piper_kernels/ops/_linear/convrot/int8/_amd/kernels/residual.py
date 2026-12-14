"""Pure GPU AMD RDNA4 fused residual INT8 GEMM kernel."""

# pyright: reportCallIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._residual.kernels import add_residual

from .paired import _fence_register_value


@triton.jit
def _store_amd_residual_half(
    centered_accumulator,
    cols,
    barrier_before_residual: tl.constexpr,
    row_scale,
    weight_scale_ptr,
    bias_ptr,
    base_ptr,
    output_ptr,
    gate_ptr,
    reusable_gate_ptr,
    indices_ptr,
    rows,
    valid_rows,
    n: tl.constexpr,
    row_offset,
    gate_row_stride: tl.constexpr,
    gate_rows,
    reusable_gate_row_stride: tl.constexpr,
    reusable_gate_rows,
    has_bias: tl.constexpr,
    has_reusable_update: tl.constexpr,
    python_indexing: tl.constexpr,
):
    """Dequantize, round, add gated residual, and store one 128-column half."""
    result = (
        centered_accumulator.to(tl.float32)
        * row_scale[:, None]
        * tl.load(weight_scale_ptr + cols)[None, :]
    )
    if has_bias:
        result += tl.load(bias_ptr + cols).to(tl.float32)[None, :]
    # Round to the logical dtype in registers before FP32 residual math.
    rounded = _fence_register_value(result.to(output_ptr.dtype.element_ty))
    if barrier_before_residual:
        tl.debug_barrier()
    output = add_residual(
        rounded.to(tl.float32),
        base_ptr,
        output_ptr,
        gate_ptr,
        reusable_gate_ptr,
        indices_ptr,
        rows[:, None],
        cols[None, :],
        valid_rows,
        valid_rows,
        n,
        row_offset,
        gate_row_stride,
        gate_rows,
        reusable_gate_row_stride,
        reusable_gate_rows,
        has_reusable_update,
        python_indexing,
    )
    tl.store(
        output_ptr + rows.to(tl.int64)[:, None] * n + cols[None, :],
        output,
        mask=valid_rows,
    )


@triton.jit(do_not_specialize=["m", "row_offset", "gate_rows", "reusable_gate_rows"])
def int8_residual_gemm_amd_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    base_ptr,
    gate_ptr,
    reusable_gate_ptr,
    indices_ptr,
    row_offset,
    gate_rows,
    reusable_gate_rows,
    m,
    n: tl.constexpr,
    k: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    full_rows: tl.constexpr,
    gate_row_stride: tl.constexpr,
    reusable_gate_row_stride: tl.constexpr,
    has_reusable_update: tl.constexpr,
    python_indexing: tl.constexpr,
    accumulator_seed: tl.constexpr,
):
    """Project and fuse a gated residual update across one or two 128-column halves."""
    pid = tl.program_id(0)
    num_pid_n: tl.constexpr = n // block_n
    row_block_count = tl.num_programs(0) // num_pid_n
    group_id = pid // (8 * num_pid_n)
    pid_in_group = pid % (8 * num_pid_n)
    first_pid_m = group_id * 8
    actual_group_m = tl.minimum(row_block_count - first_pid_m, 8)
    pid_m = first_pid_m + pid_in_group % actual_group_m
    pid_n = pid_in_group // actual_group_m

    rows = pid_m * 128 + tl.arange(0, 128)
    source_rows = rows if full_rows else tl.minimum(rows, m - 1)
    first_cols = pid_n * block_n + tl.arange(0, 128)
    offsets_k = tl.arange(0, block_k)
    activation_pointers = input_ptr + source_rows[:, None] * k + offsets_k[None, :]
    first_weight_pointers = weight_ptr + first_cols[None, :] * k + offsets_k[:, None]
    first_accumulator = tl.full((128, 128), accumulator_seed, tl.int32)
    split_n: tl.constexpr = tl.constexpr(block_n == 256)
    second_cols = first_cols + 128
    second_weight_pointers = weight_ptr + second_cols[None, :] * k + offsets_k[:, None]
    second_accumulator = tl.full((128, 128), accumulator_seed, tl.int32)
    for _ in range(k // block_k):
        activation = tl.load(activation_pointers)
        first_accumulator = tl.dot(activation, tl.load(first_weight_pointers), first_accumulator)
        if split_n:
            second_accumulator = tl.dot(
                activation, tl.load(second_weight_pointers), second_accumulator
            )
            second_weight_pointers += block_k
        activation_pointers += block_k
        first_weight_pointers += block_k

    row_scale = tl.load(input_scale_ptr + source_rows)
    valid_rows = True if full_rows else rows[:, None] < m
    epilogue_args = (
        row_scale,
        weight_scale_ptr,
        bias_ptr,
        base_ptr,
        output_ptr,
        gate_ptr,
        reusable_gate_ptr,
        indices_ptr,
        rows,
        valid_rows,
        n,
        row_offset,
        gate_row_stride,
        gate_rows,
        reusable_gate_row_stride,
        reusable_gate_rows,
        has_bias,
        has_reusable_update,
        python_indexing,
    )
    _store_amd_residual_half(
        first_accumulator - accumulator_seed,
        first_cols,
        split_n,
        *epilogue_args,
    )
    if split_n:
        tl.debug_barrier()
        _store_amd_residual_half(
            _fence_register_value(second_accumulator - accumulator_seed),
            second_cols,
            tl.constexpr(False),
            *epilogue_args,
        )


__all__ = ["int8_residual_gemm_amd_kernel"]
