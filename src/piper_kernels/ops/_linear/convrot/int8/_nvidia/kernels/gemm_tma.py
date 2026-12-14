"""Pure GPU NVIDIA SM120 Gluon TMA GEMM and fused SwiGLU/residual kernels."""

# Gluon exposes low-level signatures that are not fully modeled by type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton._nvidia.gluon_int8 import _accumulate_tma, _accumulate_tma_pair

from .gemm_async_copy import (
    _cta_tile_coordinates,
    _dequantize_paired_tile,
    _store_dequantized_tile,
    _store_residual_epilogue,
    _store_swiglu_epilogue,
)

TMA_BLOCK_M = 128
TMA_BLOCK_N = 256
TMA_BLOCK_K = 64
_MMA_K = 64
TMA_SWIGLU_BLOCK_N = 128
_SWIGLU_MMA_K = 32
_WARPS_M = 2
_WARPS_N = 4
TMA_NUM_WARPS = _WARPS_M * _WARPS_N
TMA_MAX_STAGES = 3

_GL_BLOCK_M = gl.constexpr(TMA_BLOCK_M)
_GL_BLOCK_N = gl.constexpr(TMA_BLOCK_N)
_GL_BLOCK_K = gl.constexpr(TMA_BLOCK_K)
_GL_MMA_K = gl.constexpr(_MMA_K)
_GL_SWIGLU_BLOCK_N = gl.constexpr(TMA_SWIGLU_BLOCK_N)
_GL_SWIGLU_MMA_K = gl.constexpr(_SWIGLU_MMA_K)
_GL_MAX_STAGES = gl.constexpr(TMA_MAX_STAGES)
_GL_WARPS_M = gl.constexpr(_WARPS_M)
_GL_WARPS_N = gl.constexpr(_WARPS_N)
_GL_NUM_WARPS = gl.constexpr(TMA_NUM_WARPS)


@gluon.jit
def _project_tma_tile(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    full_groups,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    group_m: gl.constexpr,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    output_dtype: gl.constexpr,
):
    """Project and dequantize one cache-grouped 128x256 output tile."""
    pid_m, pid_n, column_tiles = _cta_tile_coordinates(
        m, n, _GL_BLOCK_M, _GL_BLOCK_N, group_m, paired
    )
    second = pid_n >= column_tiles
    if paired:
        pid_n %= column_tiles
        weight_scale_ptr = gl.where(second, second_scale_ptr, weight_scale_ptr)

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[_GL_WARPS_M, _GL_WARPS_N], instr_shape=[16, 8]
    )
    accumulator = _accumulate_tma(
        input_descriptor,
        weight_descriptor,
        second_weight_descriptor,
        pid_m * _GL_BLOCK_M,
        pid_n * _GL_BLOCK_N,
        full_groups,
        mma_layout,
        stages,
        tail_refills,
        paired,
        second,
        _GL_BLOCK_N,
        _GL_MMA_K,
    )
    result = _dequantize_paired_tile(
        accumulator,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        second_bias_ptr,
        pid_m,
        pid_n,
        m,
        n,
        second,
        mma_layout,
        _GL_BLOCK_M,
        _GL_BLOCK_N,
        has_bias,
        paired,
        second_has_bias,
        output_dtype,
    )
    return pid_m, pid_n, second, result


@gluon.jit(do_not_specialize=["m"])
def int8_tma_gemm_nvidia_kernel(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    output_row_stride,
    full_groups,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    group_m: gl.constexpr,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
):
    """Project one TMA-loaded INT8 tile to a logical-dtype output without residual fusion."""
    pid_m, pid_n, second, result = _project_tma_tile(
        input_descriptor,
        weight_descriptor,
        second_weight_descriptor,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        second_scale_ptr,
        second_bias_ptr,
        m,
        n,
        full_groups,
        stages,
        tail_refills,
        group_m,
        has_bias,
        paired,
        second_has_bias,
        output_ptr.dtype.element_ty,
    )
    _store_dequantized_tile(
        result,
        output_ptr,
        pid_m,
        pid_n,
        m,
        n,
        output_row_stride,
        second,
        _GL_BLOCK_M,
        _GL_BLOCK_N,
        _GL_NUM_WARPS,
        paired,
    )


@gluon.jit(do_not_specialize=["m", "residual_row_offset"])
def int8_tma_residual_gemm_nvidia_kernel(
    input_descriptor,
    weight_descriptor,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    m,
    n,
    full_groups,
    residual_base_ptr,
    residual_gate_ptr,
    residual_indices_ptr,
    residual_reusable_gate_ptr,
    residual_row_offset,
    residual_gate_rows,
    residual_reusable_gate_rows,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    group_m: gl.constexpr,
    has_bias: gl.constexpr,
    residual_gate_row_stride: gl.constexpr,
    residual_reusable_gate_row_stride: gl.constexpr,
    residual_has_reusable_update: gl.constexpr,
    residual_python_indexing: gl.constexpr,
):
    """Project one 16-bit TMA-loaded INT8 tile and add a validated residual update."""
    pid_m, pid_n, _, projection = _project_tma_tile(
        input_descriptor,
        weight_descriptor,
        weight_descriptor,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        weight_scale_ptr,
        bias_ptr,
        m,
        n,
        full_groups,
        stages,
        tail_refills,
        group_m,
        has_bias,
        False,
        False,
        output_ptr.dtype.element_ty,
    )
    _store_residual_epilogue(
        projection,
        output_ptr,
        residual_base_ptr,
        residual_gate_ptr,
        residual_indices_ptr,
        residual_reusable_gate_ptr,
        residual_row_offset,
        residual_gate_rows,
        residual_reusable_gate_rows,
        pid_m,
        pid_n,
        m,
        n,
        _GL_BLOCK_M,
        _GL_BLOCK_N,
        _GL_NUM_WARPS,
        residual_gate_row_stride,
        residual_reusable_gate_row_stride,
        residual_has_reusable_update,
        residual_python_indexing,
    )


@gluon.jit(do_not_specialize=["m", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def int8_tma_swiglu_gemm_nvidia_kernel(
    input_descriptor,
    weight_descriptor,
    second_weight_descriptor,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    output_row_stride,
    full_groups,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    stages: gl.constexpr,
    tail_refills: gl.constexpr,
    group_m: gl.constexpr,
    has_bias: gl.constexpr,
    second_has_bias: gl.constexpr,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
):
    """Project paired TMA-loaded INT8 weights and fuse 16-bit SwiGLU without spills."""
    pid_m, pid_n, _ = _cta_tile_coordinates(m, n, _GL_BLOCK_M, _GL_SWIGLU_BLOCK_N, group_m, False)
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[_GL_WARPS_M, _GL_WARPS_N], instr_shape=[16, 8]
    )
    up_accumulator, gate_accumulator = _accumulate_tma_pair(
        input_descriptor,
        weight_descriptor,
        second_weight_descriptor,
        pid_m * _GL_BLOCK_M,
        pid_n * _GL_SWIGLU_BLOCK_N,
        full_groups,
        mma_layout,
        stages,
        tail_refills,
        False,
        False,
        _GL_SWIGLU_BLOCK_N,
        _GL_SWIGLU_MMA_K,
        True,
    )
    _store_swiglu_epilogue(
        up_accumulator,
        gate_accumulator,
        output_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        bias_ptr,
        second_scale_ptr,
        second_bias_ptr,
        pid_m,
        pid_n,
        m,
        n,
        output_row_stride,
        gate_bound,
        up_bound,
        gate_alpha,
        up_bias,
        mma_layout,
        _GL_BLOCK_M,
        _GL_SWIGLU_BLOCK_N,
        _GL_NUM_WARPS,
        has_bias,
        second_has_bias,
        is_clamped=is_clamped,
        has_affine=has_affine,
    )


__all__ = [
    "TMA_BLOCK_K",
    "TMA_BLOCK_M",
    "TMA_BLOCK_N",
    "TMA_MAX_STAGES",
    "TMA_NUM_WARPS",
    "TMA_SWIGLU_BLOCK_N",
    "int8_tma_gemm_nvidia_kernel",
    "int8_tma_residual_gemm_nvidia_kernel",
    "int8_tma_swiglu_gemm_nvidia_kernel",
]
