"""Pure Triton in-place weight update and LoRA merge kernels for ConvRot INT8."""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and its
# launcher accepts compile-time options outside its Python signature.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._stochastic_quantization.kernels import stochastic_round_to_int
from piper_kernels._triton.primitives import int8_scale_from_max
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups

from .quantize import quantize_int8

# Shared conservative schedule for fused addmm_; only block_n varies with group_size.
ADDMM_BLOCK_M = 16
ADDMM_BLOCK_K = 32
ADDMM_NUM_WARPS = 4
ADDMM_NUM_STAGES = 1


@triton.jit
def convrot_int8_requantize_update_rows_kernel(
    q_ptr,
    scale_ptr,
    update_ptr,
    row_width,
    stride_q_row,
    stride_q_col,
    stride_scale_row,
    stride_update_row,
    stride_update_col,
    beta,
    alpha,
    rounding_seed,
    start_row,
    block_size: tl.constexpr,
    has_base: tl.constexpr,
    has_update: tl.constexpr,
    stochastic: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
):
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    offsets = tl.arange(0, block_size)
    offsets_i64 = offsets.to(tl.int64)
    mask = offsets < row_width
    if has_base:
        quantized = tl.load(
            q_ptr + row_i64 * stride_q_row + offsets_i64 * stride_q_col,
            mask=mask,
            other=0,
        )
        old_scale = tl.load(scale_ptr + row_i64 * stride_scale_row)
        values = beta * quantized.to(tl.float32) * old_scale
    else:
        values = tl.zeros((block_size,), dtype=tl.float32)
    if has_update:
        update = tl.load(
            update_ptr + row_i64 * stride_update_row + offsets_i64 * stride_update_col,
            mask=mask,
            other=0.0,
        )
        values += alpha * update.to(tl.float32)
    scale = tl.maximum(
        int8_scale_from_max(tl.max(tl.abs(values).to(tl.float32), axis=0), reciprocal_scale),
        1e-30,
    )
    quantized = quantize_int8(values, scale)
    if stochastic:
        stochastic_scaled = values.to(tl.float32) / scale
        logical_offsets = (row_i64 + start_row) * row_width + offsets_i64
        quantized = stochastic_round_to_int(
            stochastic_scaled,
            quantized,
            rounding_seed,
            logical_offsets,
            -128,
            127,
        ).to(tl.int8)
    tl.store(
        q_ptr + row_i64 * stride_q_row + offsets_i64 * stride_q_col,
        quantized,
        mask=mask,
    )
    tl.store(scale_ptr + row_i64 * stride_scale_row, scale)


@triton.jit
def convrot_int8_merge_lora_tiles_kernel(
    q_ptr,
    scale_ptr,
    new_scale_ptr,
    mat1_ptr,
    mat2_ptr,
    maxima_ptr,
    rows_count,
    row_width: tl.constexpr,
    rank: tl.constexpr,
    stride_a_row: tl.constexpr,
    stride_a_col: tl.constexpr,
    stride_b_row: tl.constexpr,
    stride_b_col: tl.constexpr,
    beta,
    alpha,
    rounding_seed,
    group_size: tl.constexpr,
    matmul_dtype: tl.constexpr,
    has_base: tl.constexpr,
    stochastic: tl.constexpr,
    write_maxima: tl.constexpr,
    single_tile: tl.constexpr,
    accelerator_backend: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Rotate, multiply, and merge a tile; retain only maxima between passes."""
    rows = (tl.program_id(0) * block_m + tl.arange(0, block_m)).to(tl.int64)
    tile = tl.program_id(1)
    columns = (tile * block_n + tl.arange(0, block_n)).to(tl.int64)
    valid = (rows[:, None] < rows_count) & (columns[None, :] < row_width)
    reduction = tl.arange(0, block_k)
    product = tl.full((block_m, block_n), 0.0, tl.float32)
    logical_dtype: tl.constexpr = mat2_ptr.dtype.element_ty
    for start in range(tl.cdiv(rank, block_k)):
        k = (start * block_k + reduction).to(tl.int64)
        left = tl.load(
            mat1_ptr + rows[:, None] * stride_a_row + k[None, :] * stride_a_col,
            (rows[:, None] < rows_count) & (k[None, :] < rank),
            0.0,
        ).to(matmul_dtype)
        right = tl.load(
            mat2_ptr + k[:, None] * stride_b_row + columns[None, :] * stride_b_col,
            (k[:, None] < rank) & (columns[None, :] < row_width),
            0.0,
        ).to(tl.float32)
        rotated = rotate_hadamard_groups(
            tl.reshape(right, (block_k * block_n,)), block_k * block_n, group_size
        )
        right = tl.reshape(rotated * (group_size**-0.5), (block_k, block_n))
        # Match materialized rotation, autocast, and GEMM-result rounding.
        right = right.to(logical_dtype).to(matmul_dtype)
        product = tl.dot(
            left,
            right,
            product,
            input_precision="tf32x3" if accelerator_backend == "cuda" else "ieee",
        )
    update = product.to(matmul_dtype).to(tl.float32)
    values = tl.full((block_m, block_n), 0.0, tl.float32)
    if has_base:
        base = tl.load(q_ptr + rows[:, None] * row_width + columns[None, :], valid, 0)
        old_scale = tl.load(scale_ptr + rows, rows < rows_count, 0.0)
        values = beta * base.to(tl.float32) * old_scale[:, None]
    values += alpha * update
    values = tl.where(valid, values, 0.0)
    if write_maxima:
        maximum = tl.max(tl.abs(values), axis=1)
        tl.store(
            maxima_ptr + rows * tl.cdiv(row_width, block_n) + tile,
            maximum,
            rows < rows_count,
        )
    else:
        if single_tile:
            scale = tl.maximum(
                int8_scale_from_max(tl.max(tl.abs(values), axis=1), accelerator_backend == "hip"),
                1e-30,
            )
        else:
            scale = tl.load(new_scale_ptr + rows, rows < rows_count, 1.0)
        quantized = quantize_int8(values, scale[:, None])
        if stochastic:
            quantized = stochastic_round_to_int(
                values / scale[:, None],
                quantized,
                rounding_seed,
                rows[:, None] * row_width + columns[None, :],
                -128,
                127,
            ).to(tl.int8)
        tl.store(q_ptr + rows[:, None] * row_width + columns[None, :], quantized, valid)
        if single_tile:
            tl.store(scale_ptr + rows, scale, rows < rows_count)


__all__ = [
    "ADDMM_BLOCK_K",
    "ADDMM_BLOCK_M",
    "ADDMM_NUM_STAGES",
    "ADDMM_NUM_WARPS",
    "convrot_int8_merge_lora_tiles_kernel",
    "convrot_int8_requantize_update_rows_kernel",
]
