"""Pure Triton INT8 GEMM, residual, and Split-K GPU compute kernels."""

# Triton specializes Python literals as constexpr arguments inside JIT functions.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._residual.kernels import add_residual
from piper_kernels._triton.primitives import arrive_last_cta, splitk_tile_bounds

INT8_SPLITK_REDUCE_BLOCK_N = 256


@triton.jit
def _accumulate_int8_tile(
    input_ptr,
    weight_ptr,
    offsets_m,
    offsets_n,
    m,
    n,
    k,
    k_start,
    k_end,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
):
    """Accumulate an INT32 matmul tile across K-blocks ``[k_start, k_end)``."""
    offsets_k = tl.arange(0, block_k)
    offsets_m_i64 = offsets_m.to(tl.int64)
    offsets_n_i64 = offsets_n.to(tl.int64)
    offsets_k_i64 = offsets_k.to(tl.int64)
    k_stride = tl.full((), k, tl.int64)
    k_start_i64 = tl.full((), k_start, tl.int64) * block_k
    input_pointers = (
        input_ptr + offsets_m_i64[:, None] * k_stride + (k_start_i64 + offsets_k_i64)[None, :]
    )
    weight_pointers = (
        weight_ptr + offsets_n_i64[None, :] * k_stride + (k_start_i64 + offsets_k_i64)[:, None]
    )
    accumulator = tl.full((block_m, block_n), accumulator_seed, tl.int32)

    for k_offset in range(k_start, k_end):
        if aligned_m and aligned_nk:
            input_values = tl.load(input_pointers)
            weight = tl.load(weight_pointers)
        elif aligned_nk:
            input_values = tl.load(input_pointers, mask=offsets_m[:, None] < m, other=0)
            weight = tl.load(weight_pointers)
        else:
            remaining_k = k - k_offset * block_k
            input_mask = (
                offsets_k[None, :] < remaining_k
                if aligned_m
                else (offsets_m[:, None] < m) & (offsets_k[None, :] < remaining_k)
            )
            input_values = tl.load(input_pointers, mask=input_mask, other=0)
            weight = tl.load(
                weight_pointers,
                mask=(offsets_n[None, :] < n) & (offsets_k[:, None] < remaining_k),
                other=0,
            )
        if accumulator_seed:
            accumulator = tl.dot(input_values, weight, accumulator)
        else:
            accumulator += tl.dot(input_values, weight)
        input_pointers += block_k
        weight_pointers += block_k
    return accumulator


@triton.jit
def _row_scaled_int8_matmul(
    input_ptr,
    weight_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    offsets_m,
    offsets_n,
    m,
    n,
    k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    aligned_tiles: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
):
    """Return the exact INT32 tile product scaled by input rows, and the weight scales."""
    accumulator = _accumulate_int8_tile(
        input_ptr,
        weight_ptr,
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
        aligned_tiles,
        aligned_tiles,
        accumulator_seed,
    )

    if aligned_tiles:
        input_scale = tl.load(input_scale_ptr + offsets_m)
        weight_scale = tl.load(weight_scale_ptr + offsets_n)
    else:
        input_scale = tl.load(
            input_scale_ptr + offsets_m,
            mask=offsets_m < m,
            other=0.0,
        )
        weight_scale = tl.load(
            weight_scale_ptr + offsets_n,
            mask=offsets_n < n,
            other=0.0,
        )
    return (accumulator - accumulator_seed).to(tl.float32) * input_scale[:, None], weight_scale


@triton.jit
def scaled_int8_matmul(
    input_ptr,
    weight_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    offsets_m,
    offsets_n,
    m,
    n,
    k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    aligned_tiles: tl.constexpr,
):
    """Return one FP32 ConvRot projection tile before its output epilogue.

    Inputs are the prepared rowwise-INT8 activation and the rotated rowwise-INT8
    weight. Their FP32 scales are applied after the exact INT32 dot product. The
    caller owns bias handling, logical-dtype rounding, and the final store so the
    same projection can feed either the ordinary linear epilogue or a fused
    attention epilogue.
    """
    row_scaled, weight_scale = _row_scaled_int8_matmul(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        offsets_m,
        offsets_n,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        aligned_tiles,
    )
    return row_scaled * weight_scale[None, :]


@triton.jit
def _add_bias(result, row_scaled, scaled_weight, scaled_bias, explicit_bias_fma: tl.constexpr):
    if explicit_bias_fma:
        # Per-tile branches can let the compiler sink an identical bias add below the
        # branch, away from its scale multiply, which would round twice.
        return tl.fma(row_scaled, scaled_weight, scaled_bias.to(tl.float32))
    return result + scaled_bias


@triton.jit
def _scale_and_add_bias(
    row_scaled,
    weight_scale,
    bias_ptr,
    second_bias_ptr,
    offsets_n,
    second,
    n,
    block_n: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    aligned_n: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    broadcast_row: tl.constexpr,
):
    scaled_weight = weight_scale[None, :] if broadcast_row else weight_scale
    result = row_scaled * scaled_weight
    if paired and (has_bias or second_has_bias):
        # Select FP32 values rather than pointers: biases may have different dtypes.
        bias = tl.full((block_n,), 0, tl.float32)
        second_bias = tl.full((block_n,), 0, tl.float32)
        if has_bias:
            bias = tl.load(bias_ptr + offsets_n, (offsets_n < n) & ~second, other=0.0).to(
                tl.float32
            )
        if second_has_bias:
            second_bias = tl.load(
                second_bias_ptr + offsets_n, (offsets_n < n) & second, other=0.0
            ).to(tl.float32)
        bias = tl.where(second, second_bias, bias)
        scaled_bias = bias[None, :] if broadcast_row else bias
        result = _add_bias(result, row_scaled, scaled_weight, scaled_bias, explicit_bias_fma)
    elif has_bias:
        if aligned_n:
            bias = tl.load(bias_ptr + offsets_n)
        else:
            bias = tl.load(bias_ptr + offsets_n, mask=offsets_n < n, other=0.0)
        scaled_bias = bias[None, :] if broadcast_row else bias
        result = _add_bias(result, row_scaled, scaled_weight, scaled_bias, explicit_bias_fma)
    return result


@triton.jit
def _int8_matmul_with_bias(
    input_ptr,
    weight_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_bias_ptr,
    offsets_m,
    offsets_n,
    second,
    m,
    n,
    k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    aligned_tiles: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    accumulator_seed: tl.constexpr,
):
    # Keep scaling and bias together in each branch to preserve FMA rounding.
    row_scaled, weight_scale = _row_scaled_int8_matmul(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        offsets_m,
        offsets_n,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        aligned_tiles,
        accumulator_seed,
    )
    return _scale_and_add_bias(
        row_scaled,
        weight_scale,
        bias_ptr,
        second_bias_ptr,
        offsets_n,
        second,
        n,
        block_n,
        has_bias,
        paired,
        second_has_bias,
        aligned_tiles,
        explicit_bias_fma,
        True,
    )


@triton.jit
def _project_tile(
    input_ptr,
    weight_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_weight_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    group_m: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    per_tile_tail: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
):
    if group_m:
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(n, block_n) * (2 if paired else 1)
        row_block_count = tl.num_programs(0) // num_pid_n
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        pid_in_group = pid % num_pid_in_group
        first_pid_m = group_id * group_m
        actual_group_m = tl.minimum(row_block_count - first_pid_m, group_m)
        pid_m = first_pid_m + pid_in_group % actual_group_m
        pid_n = pid_in_group // actual_group_m
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    second = pid_n >= tl.cdiv(n, block_n)
    if paired:
        pid_n %= tl.cdiv(n, block_n)
        weight_ptr = tl.where(second, second_weight_ptr, weight_ptr)
        weight_scale_ptr = tl.where(second, second_scale_ptr, weight_scale_ptr)
    offsets_m = pid_m * block_m + tl.arange(0, block_m)
    offsets_n = pid_n * block_n + tl.arange(0, block_n)
    tile_args = (
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        second_bias_ptr,
        offsets_m,
        offsets_n,
        second,
        m,
        n,
        k,
    )
    # Large tiles share one launch. With aligned N/K, complete M tiles take an
    # unmasked branch around the entire projection. Other widths use the masked
    # loop in the same launch; branching for those widths can regress performance.
    if per_tile_tail and aligned_nk:
        tile_aligned = aligned_m or (pid_m + 1) * block_m <= m
    else:
        tile_aligned = aligned_m and aligned_nk
    if tile_aligned:
        result = _int8_matmul_with_bias(
            *tile_args,
            block_m,
            block_n,
            block_k,
            has_bias,
            paired,
            second_has_bias,
            True,
            explicit_bias_fma,
            accumulator_seed,
        )
    else:
        result = _int8_matmul_with_bias(
            *tile_args,
            block_m,
            block_n,
            block_k,
            has_bias,
            paired,
            second_has_bias,
            False,
            explicit_bias_fma,
            accumulator_seed,
        )
    return result, offsets_m, offsets_n, second, tile_aligned


@triton.jit
def _store_tile(
    output_ptr,
    result,
    offsets_m,
    offsets_n,
    m,
    n,
    output_row_stride,
    second,
    paired: tl.constexpr,
    tile_aligned,
):
    output_pointers = (
        output_ptr
        + offsets_m.to(tl.int64)[:, None] * output_row_stride
        + offsets_n.to(tl.int64)[None, :]
    )
    if paired:
        output_pointers += second * n
    if tile_aligned:
        tl.store(output_pointers, result)
    else:
        tl.store(
            output_pointers,
            result,
            mask=(offsets_m[:, None] < m) & (offsets_n[None, :] < n),
        )


@triton.jit
def int8_gemm_kernel(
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
    n,
    k,
    output_row_stride,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    group_m: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    per_tile_tail: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
):
    """Project to a logical-dtype tensor without residual launch arguments."""
    result, offsets_m, offsets_n, second, tile_aligned = _project_tile(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        second_weight_ptr,
        second_scale_ptr,
        second_bias_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        has_bias,
        paired,
        second_has_bias,
        aligned_m,
        aligned_nk,
        group_m,
        explicit_bias_fma,
        per_tile_tail,
        accumulator_seed,
    )
    _store_tile(
        output_ptr,
        result,
        offsets_m,
        offsets_n,
        m,
        n,
        output_row_stride,
        second,
        paired,
        tile_aligned,
    )


# A runtime M and per-tile tail branch keep one compiled kernel per schedule.
int8_dynamic_m_gemm_kernel = triton.jit(do_not_specialize=["m"])(int8_gemm_kernel.fn)


@triton.jit
def int8_residual_gemm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    m,
    n,
    k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    group_m: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    per_tile_tail: tl.constexpr,
    residual_base_ptr,
    residual_gate_ptr,
    residual_indices_ptr,
    residual_reusable_gate_ptr,
    residual_row_offset,
    residual_gate_row_stride: tl.constexpr,
    residual_gate_rows,
    residual_reusable_gate_row_stride: tl.constexpr,
    residual_reusable_gate_rows,
    residual_has_reusable_update: tl.constexpr,
    residual_python_indexing: tl.constexpr,
):
    """Project and add a validated residual without a materialized projection.

    Rounds the projection to its logical 16-bit dtype before FP32 residual
    arithmetic, preserving the materialized projection's rounding boundary while
    keeping the tile compact before residual loads. On RTX 5090 (SM120),
    retaining FP32 in the 128x256 Triton tile spilled registers and regressed
    attention blocks by up to ~1.6% and FFNs by 1-5% (splitting the Triton
    epilogue removed spills but stayed slower); keep this rounding unless a
    different schedule demonstrates a measured win across workloads.
    """
    result, offsets_m, offsets_n, _, tile_aligned = _project_tile(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        weight_ptr,
        weight_scale_ptr,
        bias_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        has_bias,
        False,
        False,
        aligned_m,
        aligned_nk,
        group_m,
        explicit_bias_fma,
        per_tile_tail,
    )
    # Preserve materialized-projection rounding. On SM120 this also lets the
    # compiler pack the tile before residual loads; retaining FP32 spills.
    result = result.to(output_ptr.dtype.element_ty).to(tl.float32)
    result = add_residual(
        result,
        residual_base_ptr,
        output_ptr,
        residual_gate_ptr,
        residual_reusable_gate_ptr,
        residual_indices_ptr,
        offsets_m[:, None],
        offsets_n[None, :],
        (offsets_m[:, None] < m) & (offsets_n[None, :] < n),
        offsets_m[:, None] < m,
        n,
        residual_row_offset,
        residual_gate_row_stride,
        residual_gate_rows,
        residual_reusable_gate_row_stride,
        residual_reusable_gate_rows,
        residual_has_reusable_update,
        residual_python_indexing,
    )
    _store_tile(
        output_ptr,
        result,
        offsets_m,
        offsets_n,
        m,
        n,
        n,
        0,
        False,
        tile_aligned,
    )


@triton.jit(do_not_specialize=["m", "split_k"])
def int8_gemm_splitk_kernel(
    input_ptr,
    weight_ptr,
    second_weight_ptr,
    partial_ptr,
    done_cnt_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    output_ptr,
    m,
    n,
    k,
    split_k,
    output_row_stride,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    aligned_nk: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    accelerator_backend: tl.constexpr,
    accumulator_seed: tl.constexpr = 0,
):
    """Accumulate K-sliced INT32 partials and deterministically reduce on the last CTA."""
    pid_m = tl.program_id(0)
    pid_n_raw = tl.program_id(1)
    pid_k = tl.program_id(2)
    n_tiles = tl.cdiv(n, block_n)
    total_n_tiles = n_tiles * (2 if paired else 1)
    second = pid_n_raw >= n_tiles
    pid_n = pid_n_raw % n_tiles if paired else pid_n_raw
    if paired:
        weight_ptr = tl.where(second, second_weight_ptr, weight_ptr)
        weight_scale_ptr = tl.where(second, second_scale_ptr, weight_scale_ptr)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)

    k_start, k_end = splitk_tile_bounds(tl.cdiv(k, block_k), pid_k, split_k)

    acc = _accumulate_int8_tile(
        input_ptr,
        weight_ptr,
        offs_m,
        offs_n,
        m,
        n,
        k,
        k_start,
        k_end,
        block_m,
        block_n,
        block_k,
        False,
        aligned_nk,
        accumulator_seed,
    )

    m_i64 = offs_m.to(tl.int64)
    n_i64 = offs_n.to(tl.int64)
    tile_mask = (offs_m[:, None] < m) & (offs_n[None, :] < n)
    out_cols = tl.full((), n, tl.int64) * (2 if paired else 1)
    col_offs = n_i64 + (second.to(tl.int64) * n if paired else 0)
    tile_base = m_i64[:, None] * out_cols + col_offs[None, :]
    split_stride = tl.full((), m, tl.int64) * out_cols
    tl.store(
        partial_ptr + pid_k.to(tl.int64) * split_stride + tile_base,
        acc - accumulator_seed,
        mask=tile_mask,
        cache_modifier=".cg",
    )

    tile_id = pid_m * total_n_tiles + pid_n_raw
    if arrive_last_cta(done_cnt_ptr + tile_id, split_k, accelerator_backend, reset_on_last=True):
        total_acc = tl.zeros((block_m, block_n), tl.int32)
        partial_tile_ptr = partial_ptr + tile_base
        for _ in range(split_k):
            total_acc += tl.load(partial_tile_ptr, mask=tile_mask, other=0, cache_modifier=".cg")
            partial_tile_ptr += split_stride

        input_scale = tl.load(input_scale_ptr + m_i64, mask=offs_m < m, other=0.0)
        weight_scale = tl.load(weight_scale_ptr + n_i64, mask=offs_n < n, other=0.0)
        row_scaled = total_acc.to(tl.float32) * input_scale[:, None]
        result = _scale_and_add_bias(
            row_scaled,
            weight_scale,
            bias_ptr,
            second_bias_ptr,
            offs_n,
            second,
            n,
            block_n,
            has_bias,
            paired,
            second_has_bias,
            aligned_nk,
            explicit_bias_fma,
            True,
        )
        _store_tile(
            output_ptr,
            result,
            offs_m,
            offs_n,
            m,
            n,
            output_row_stride,
            second,
            paired,
            False,
        )


@triton.jit(do_not_specialize=["m", "split_k"])
def int8_splitk_reduce_kernel(
    partial_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    output_ptr,
    m,
    n,
    split_k,
    output_row_stride,
    block_n: tl.constexpr,
    has_bias: tl.constexpr,
    paired: tl.constexpr,
    second_has_bias: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
):
    """Deterministically reduce INT32 Split-K partials and apply scale/bias epilogue."""
    pid_n = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    n_tiles = tl.cdiv(n, block_n)
    second = pid_n >= n_tiles
    if paired:
        pid_n %= n_tiles
        weight_scale_ptr = tl.where(second, second_scale_ptr, weight_scale_ptr)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_n_i64 = offs_n.to(tl.int64)
    n_valid = offs_n < n
    out_cols = tl.full((), n, tl.int64) * (2 if paired else 1)
    col_offs_i64 = offs_n_i64 + (second.to(tl.int64) * n if paired else 0)

    acc = tl.zeros((block_n,), tl.int32)
    split_stride = tl.full((), m, tl.int64) * out_cols
    partial_tile_ptr = partial_ptr + row * out_cols + col_offs_i64
    for _ in range(split_k):
        acc += tl.load(partial_tile_ptr, mask=n_valid, other=0)
        partial_tile_ptr += split_stride

    input_scale = tl.load(input_scale_ptr + row)
    weight_scale = tl.load(weight_scale_ptr + offs_n_i64, mask=n_valid, other=0.0)
    row_scaled = acc.to(tl.float32) * input_scale
    result = _scale_and_add_bias(
        row_scaled,
        weight_scale,
        bias_ptr,
        second_bias_ptr,
        offs_n,
        second,
        n,
        block_n,
        has_bias,
        paired,
        second_has_bias,
        False,
        explicit_bias_fma,
        False,
    )

    tl.store(output_ptr + row * output_row_stride + col_offs_i64, result, mask=n_valid)
