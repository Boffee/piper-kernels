"""NVIDIA async-copy Gluon GEMM for ConvRot INT8 projections.

The kernel follows the CUTLASS SM80 INT8 schedule: 16-byte ``cp.async`` copies into
swizzled shared memory, ``ldmatrix`` operands, and m16n8k32 INT8 MMAs with 64x64 warp tiles.
Each pipeline stage has its own shared-memory allocation and stage indices stay static, so
the barrier analysis inserts one barrier per K tile instead of two. Interior tiles whose K
tiles are whole skip per-element copy masks; edge tiles zero-fill rows and K columns outside the
problem. The kernel does not specialize on M, so one compiled kernel serves every row count.
Accumulation is exact INT32, and the epilogue computes
``(acc * input_scale) * weight_scale`` with bias added through explicit FMAs, which matches
the shared Triton arithmetic bitwise. The implementation runs on SM8x and SM120;
architecture policies choose when to use it.
"""

# Gluon exposes low-level signatures that are not fully modeled by type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._residual import ResidualAdd
from piper_kernels._triton._nvidia_gluon_int8 import (
    _accumulate,
    _accumulate_pair,
)
from piper_kernels._triton.runtime import device_context

from .policy import NvidiaExecutionPlan

# Warp tiles are 64x64, so 128x128 uses 2x2 warps, 256x128 uses 4x2, and 128x256 uses 2x4.
_WARPS_N = 2
# ``cp.async`` moves at most 16 bytes per thread and instruction.
_COPY_BYTES = 16
# Dual-accumulator async-copy SwiGLU splits 128/256 columns into paired 64/128-col halves.
_SWIGLU_BLOCK_N = 64
_SWIGLU_WIDE_BLOCK_N = 128
_SWIGLU_WARPS_M = 4
_SWIGLU_WIDE_WARPS_M = 2
_SWIGLU_WIDE_WARPS_N = 4
_SWIGLU_NUM_WARPS = _SWIGLU_WARPS_M * _WARPS_N
_SWIGLU_MMA_K = 32
_SWIGLU_CHUNK_M = 32
# Stage rounded 16-bit projections in 32-row SMEM chunks so residual epilogues stay spill-free.
_RESIDUAL_CHUNK_M = 32

_GL_WARPS_N = gl.constexpr(_WARPS_N)
_GL_COPY_BYTES = gl.constexpr(_COPY_BYTES)
_GL_SWIGLU_BLOCK_N = gl.constexpr(_SWIGLU_BLOCK_N)
_GL_SWIGLU_WARPS_M = gl.constexpr(_SWIGLU_WARPS_M)
_GL_SWIGLU_MMA_K = gl.constexpr(_SWIGLU_MMA_K)
_GL_SWIGLU_CHUNK_M = gl.constexpr(_SWIGLU_CHUNK_M)
_GL_RESIDUAL_CHUNK_M = gl.constexpr(_RESIDUAL_CHUNK_M)


@gluon.jit
def _cta_tile_coordinates(
    m,
    n,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    group_m: gl.constexpr,
    paired: gl.constexpr,
):
    column_tiles = gl.cdiv(n, block_n)
    num_pid_n = column_tiles * (2 if paired else 1)
    # Without grouping (group_m == 0), each group holds a single row of tiles.
    group_rows: gl.constexpr = group_m if group_m else 1
    group_size = group_rows * num_pid_n
    pid = gl.program_id(0)
    first_m = (pid // group_size) * group_rows
    rows_in_group = gl.minimum(gl.cdiv(m, block_m) - first_m, group_rows)
    pid_m = first_m + (pid % group_size) % rows_in_group
    pid_n = (pid % group_size) // rows_in_group
    return pid_m, pid_n, column_tiles


@gluon.jit
def _dequantize_tile(
    accumulator,
    input_scale,
    weight_scale_ptr,
    bias_ptr,
    offsets_n,
    n,
    has_bias: gl.constexpr,
    output_dtype: gl.constexpr,
):
    weight_scale = gl.load(weight_scale_ptr + offsets_n, mask=offsets_n < n, other=0.0)
    row_scaled = accumulator.to(gl.float32) * input_scale[:, None]
    if has_bias:
        bias = gl.load(bias_ptr + offsets_n, mask=offsets_n < n, other=0.0).to(gl.float32)
        result = gl.fma(row_scaled, weight_scale[None, :], bias[None, :])
    else:
        result = row_scaled * weight_scale[None, :]
    return result.to(output_dtype)


@gluon.jit
def _dequantize_paired_tile(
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
    mma_layout: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    output_dtype: gl.constexpr,
):
    """Dequantize one output tile, selecting unpaired or paired biases safely."""
    offsets_m = pid_m * block_m + gl.arange(0, block_m, gl.SliceLayout(1, mma_layout))
    offsets_n = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(0, mma_layout))
    input_scale = gl.load(input_scale_ptr + offsets_m, mask=offsets_m < m, other=0.0)
    if paired and (has_bias or second_has_bias):
        weight_scale = gl.load(weight_scale_ptr + offsets_n, mask=offsets_n < n, other=0.0)
        row_scaled = accumulator.to(gl.float32) * input_scale[:, None]
        # Select FP32 values rather than pointers: biases may have different dtypes.
        bias = gl.full([block_n], 0, gl.float32, gl.SliceLayout(0, mma_layout))
        second_bias = gl.full([block_n], 0, gl.float32, gl.SliceLayout(0, mma_layout))
        if has_bias:
            bias = gl.load(bias_ptr + offsets_n, mask=(offsets_n < n) & ~second, other=0.0).to(
                gl.float32
            )
        if second_has_bias:
            second_bias = gl.load(
                second_bias_ptr + offsets_n, mask=(offsets_n < n) & second, other=0.0
            ).to(gl.float32)
        return gl.fma(
            row_scaled, weight_scale[None, :], gl.where(second, second_bias, bias)[None, :]
        ).to(output_dtype)
    return _dequantize_tile(
        accumulator,
        input_scale,
        weight_scale_ptr,
        bias_ptr,
        offsets_n,
        n,
        has_bias,
        output_dtype,
    )


@gluon.jit
def _build_copy_layout(block_k: gl.constexpr, num_warps: gl.constexpr):
    """Return a row-major 16-byte vectorized async-copy layout for ``block_k`` columns."""
    return gl.BlockedLayout(
        [1, _GL_COPY_BYTES],
        [32 // (block_k // _GL_COPY_BYTES), block_k // _GL_COPY_BYTES],
        [num_warps, 1],
        [1, 0],
    )


@gluon.jit
def _build_store_layout(
    element_bitwidth: gl.constexpr,
    block_n: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Return a row-major 16-byte vectorized store layout for ``block_n``-column tiles."""
    store_width: gl.constexpr = 8 * _GL_COPY_BYTES // element_bitwidth
    threads_n: gl.constexpr = block_n // store_width
    # Clamp warp width along N to 32 threads (needed for 32-bit outputs across wide tiles).
    warp_threads_n: gl.constexpr = 32 if threads_n > 32 else threads_n
    warp_threads_m: gl.constexpr = 32 // warp_threads_n
    return gl.BlockedLayout(
        [1, store_width],
        [warp_threads_m, warp_threads_n],
        [num_warps, 1],
        [1, 0],
    )


@gluon.jit
def _store_dequantized_tile(
    result,
    output_ptr,
    pid_m,
    pid_n,
    m,
    n,
    output_row_stride,
    second,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    num_warps: gl.constexpr,
    paired: gl.constexpr,
):
    """Store a dequantized output tile through a 16-byte vectorized row-major layout."""
    store_layout: gl.constexpr = _build_store_layout(
        output_ptr.dtype.element_ty.primitive_bitwidth, block_n, num_warps
    )
    result = gl.convert_layout(result, store_layout)
    offsets_m = pid_m * block_m + gl.arange(0, block_m, gl.SliceLayout(1, store_layout))
    offsets_n = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(0, store_layout))
    output_pointers = (
        output_ptr + offsets_m.to(gl.int64)[:, None] * output_row_stride + offsets_n[None, :]
    )
    if paired:
        output_pointers += second.to(gl.int64) * n
    gl.store(output_pointers, result, mask=(offsets_m[:, None] < m) & (offsets_n[None, :] < n))


@gluon.jit
def _store_swiglu_epilogue(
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
    mma_layout: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    num_warps: gl.constexpr,
    has_bias: gl.constexpr,
    second_has_bias: gl.constexpr,
    chunk_m: gl.constexpr = _GL_SWIGLU_CHUNK_M,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
):
    """Stage 16-bit up/gate projections in SMEM and store fused SwiGLU in row chunks."""
    offsets_m = pid_m * block_m + gl.arange(0, block_m, gl.SliceLayout(1, mma_layout))
    offsets_n = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(0, mma_layout))
    input_scale = gl.load(input_scale_ptr + offsets_m, mask=offsets_m < m, other=0.0)
    # Store up before dequantizing gate so only one FP32 tile is live at a time.
    projection_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=8, order=[1, 0]
    )
    up_shared = gl.allocate_shared_memory(
        output_ptr.dtype.element_ty, [block_m, block_n], projection_shared_layout
    )
    gate_shared = gl.allocate_shared_memory(
        output_ptr.dtype.element_ty, [block_m, block_n], projection_shared_layout
    )
    up_shared.store(
        _dequantize_tile(
            up_accumulator,
            input_scale,
            weight_scale_ptr,
            bias_ptr,
            offsets_n,
            n,
            has_bias,
            output_ptr.dtype.element_ty,
        )
    )
    gate_shared.store(
        _dequantize_tile(
            gate_accumulator,
            input_scale,
            second_scale_ptr,
            second_bias_ptr,
            offsets_n,
            n,
            second_has_bias,
            output_ptr.dtype.element_ty,
        )
    )
    gl.barrier()

    chunk_layout: gl.constexpr = _build_store_layout(
        output_ptr.dtype.element_ty.primitive_bitwidth, block_n, num_warps
    )
    columns = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(0, chunk_layout))
    column_valid = columns < n
    for chunk_row in gl.static_range(0, block_m, chunk_m):
        up_chunk = up_shared.slice(chunk_row, chunk_m, dim=0).load(chunk_layout).to(gl.float32)
        gate_chunk = gate_shared.slice(chunk_row, chunk_m, dim=0).load(chunk_layout).to(gl.float32)
        if is_clamped:
            gate_chunk = gl.minimum(gate_chunk, gate_bound)
            up_chunk = gl.maximum(gl.minimum(up_chunk, up_bound), -up_bound)
        if has_affine:
            activated_fp32 = (up_chunk + up_bias) * (
                gate_chunk / (1.0 + gl.exp(-(gate_alpha * gate_chunk)))
            )
        else:
            activated_fp32 = up_chunk * (gate_chunk / (1.0 + gl.exp(-gate_chunk)))
        activated = activated_fp32.to(output_ptr.dtype.element_ty)
        rows = pid_m * block_m + chunk_row + gl.arange(0, chunk_m, gl.SliceLayout(1, chunk_layout))
        output_pointers = (
            output_ptr + rows.to(gl.int64)[:, None] * output_row_stride + columns[None, :]
        )
        gl.store(output_pointers, activated, mask=(rows[:, None] < m) & column_valid[None, :])


@gluon.jit
def _load_gate(
    gate_ptr,
    indices,
    columns,
    valid,
    gate_row_stride: gl.constexpr,
    gate_rows,
    python_indexing: gl.constexpr,
):
    if python_indexing:
        indices = gl.where(indices < 0, indices + gate_rows, indices)
    return gl.load(
        gate_ptr + indices[:, None] * gate_row_stride + columns[None, :],
        mask=valid,
        other=0.0,
    ).to(gl.float32)


@gluon.jit
def _store_residual_epilogue(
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
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    num_warps: gl.constexpr,
    residual_gate_row_stride: gl.constexpr,
    residual_reusable_gate_row_stride: gl.constexpr,
    residual_has_reusable_update: gl.constexpr,
    residual_python_indexing: gl.constexpr,
    chunk_m: gl.constexpr = _GL_RESIDUAL_CHUNK_M,
):
    """Stage rounded 16-bit projection in SMEM and fuse gated/two-update residual add."""
    projection_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=1, max_phase=8, order=[1, 0]
    )
    projection_shared = gl.allocate_shared_memory(
        output_ptr.dtype.element_ty, [block_m, block_n], projection_shared_layout
    )
    projection_shared.store(projection)
    gl.barrier()

    chunk_layout: gl.constexpr = _build_store_layout(
        output_ptr.dtype.element_ty.primitive_bitwidth, block_n, num_warps
    )
    columns = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(0, chunk_layout))
    column_valid = columns < n
    for chunk_row in gl.static_range(0, block_m, chunk_m):
        chunk_projection = projection_shared.slice(chunk_row, chunk_m, dim=0).load(chunk_layout)
        rows = pid_m * block_m + chunk_row + gl.arange(0, chunk_m, gl.SliceLayout(1, chunk_layout))
        row_valid = rows < m
        valid = row_valid[:, None] & column_valid[None, :]
        offsets = rows.to(gl.int64)[:, None] * n + columns.to(gl.int64)[None, :]
        indices = gl.load(
            residual_indices_ptr + residual_row_offset + rows,
            mask=row_valid,
            other=0,
        ).to(gl.int64)
        hidden = gl.load(residual_base_ptr + offsets, mask=valid, other=0.0).to(gl.float32)
        if residual_has_reusable_update:
            reusable_update = gl.load(output_ptr + offsets, mask=valid, other=0.0).to(gl.float32)
            reusable_gate = _load_gate(
                residual_reusable_gate_ptr,
                indices,
                columns,
                valid,
                residual_reusable_gate_row_stride,
                residual_reusable_gate_rows,
                residual_python_indexing,
            )
            hidden = hidden + reusable_gate * reusable_update
        gate = _load_gate(
            residual_gate_ptr,
            indices,
            columns,
            valid,
            residual_gate_row_stride,
            residual_gate_rows,
            residual_python_indexing,
        )
        final = (hidden + gate * chunk_projection.to(gl.float32)).to(output_ptr.dtype.element_ty)
        gl.store(output_ptr + offsets, final, mask=valid)


@gluon.jit
def _project_async_copy_tile(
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
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    group_m: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    whole_k_tiles: gl.constexpr,
    output_dtype: gl.constexpr,
    mma_k: gl.constexpr = 64,
):
    """Project and dequantize one cache-grouped async-copy INT8 output tile."""
    # Gluon has no ``in`` operator for constexpr tuples.
    three_or_four: gl.constexpr = stages == 3 or stages == 4  # noqa: PLR1714
    gl.static_assert(three_or_four, "Async-copy GEMM uses three or four stages")
    num_warps: gl.constexpr = warps_m * warps_n
    pid_m, pid_n, column_tiles = _cta_tile_coordinates(m, n, block_m, block_n, group_m, paired)
    second = pid_n >= column_tiles
    if paired:
        pid_n %= column_tiles
        weight_ptr = gl.where(second, second_weight_ptr, weight_ptr)
        weight_scale_ptr = gl.where(second, second_scale_ptr, weight_scale_ptr)

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[warps_m, warps_n], instr_shape=[16, 8]
    )
    input_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    weight_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)
    copy_layout: gl.constexpr = _build_copy_layout(block_k, num_warps)
    input_rows = pid_m * block_m + gl.arange(0, block_m, gl.SliceLayout(1, copy_layout))
    weight_rows = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(1, copy_layout))
    columns = gl.arange(0, block_k, gl.SliceLayout(0, copy_layout))
    input_pointers = input_ptr + input_rows.to(gl.int64)[:, None] * k + columns[None, :]
    weight_pointers = weight_ptr + weight_rows.to(gl.int64)[:, None] * k + columns[None, :]
    num_k = gl.cdiv(k, block_k)
    accumulator = gl.zeros([block_m, block_n], gl.int32, mma_layout)
    # Unmasked interior tiles keep the unrolled loop within the register budget.
    interior = ((pid_m + 1) * block_m <= m) & ((pid_n + 1) * block_n <= n)
    if whole_k_tiles and interior:
        accumulator = _accumulate(
            input_pointers,
            weight_pointers,
            input_rows < m,
            weight_rows < n,
            columns,
            k,
            num_k,
            accumulator,
            block_k,
            stages,
            input_layout,
            weight_layout,
            False,
            mma_k,
        )
    else:
        accumulator = _accumulate(
            input_pointers,
            weight_pointers,
            input_rows < m,
            weight_rows < n,
            columns,
            k,
            num_k,
            accumulator,
            block_k,
            stages,
            input_layout,
            weight_layout,
            True,
            mma_k,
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
        block_m,
        block_n,
        has_bias,
        paired,
        second_has_bias,
        output_dtype,
    )
    return pid_m, pid_n, second, result


@gluon.jit(do_not_specialize=["m"])
def _int8_matmul_kernel(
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
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    group_m: gl.constexpr,
    warps_m: gl.constexpr,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    whole_k_tiles: gl.constexpr,
    warps_n: gl.constexpr = _GL_WARPS_N,
):
    num_warps: gl.constexpr = warps_m * warps_n
    pid_m, pid_n, second, result = _project_async_copy_tile(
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
        stages,
        group_m,
        warps_m,
        warps_n,
        has_bias,
        paired,
        second_has_bias,
        whole_k_tiles,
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
        block_m,
        block_n,
        num_warps,
        paired,
    )


@gluon.jit(do_not_specialize=["m", "residual_row_offset"])
def _int8_residual_matmul_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    m,
    n,
    k,
    residual_base_ptr,
    residual_gate_ptr,
    residual_indices_ptr,
    residual_reusable_gate_ptr,
    residual_row_offset,
    residual_gate_rows,
    residual_reusable_gate_rows,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    group_m: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    has_bias: gl.constexpr,
    whole_k_tiles: gl.constexpr,
    residual_gate_row_stride: gl.constexpr,
    residual_reusable_gate_row_stride: gl.constexpr,
    residual_has_reusable_update: gl.constexpr,
    residual_python_indexing: gl.constexpr,
):
    """Project one 16-bit async-copy INT8 tile and add a validated residual update."""
    num_warps: gl.constexpr = warps_m * warps_n
    pid_m, pid_n, _, projection = _project_async_copy_tile(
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
        stages,
        group_m,
        warps_m,
        warps_n,
        has_bias,
        False,
        False,
        whole_k_tiles,
        output_ptr.dtype.element_ty,
        _GL_SWIGLU_MMA_K,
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
        block_m,
        block_n,
        num_warps,
        residual_gate_row_stride,
        residual_reusable_gate_row_stride,
        residual_has_reusable_update,
        residual_python_indexing,
        chunk_m=16,
    )


@gluon.jit(do_not_specialize=["m", "gate_bound", "up_bound", "gate_alpha", "up_bias"])
def _int8_swiglu_matmul_kernel(
    input_ptr,
    weight_ptr,
    second_weight_ptr,
    output_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    bias_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    k,
    output_row_stride,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    stages: gl.constexpr,
    group_m: gl.constexpr,
    has_bias: gl.constexpr,
    second_has_bias: gl.constexpr,
    whole_k_tiles: gl.constexpr,
    is_clamped: gl.constexpr = False,
    has_affine: gl.constexpr = False,
    block_n: gl.constexpr = _GL_SWIGLU_BLOCK_N,
    warps_m: gl.constexpr = _GL_SWIGLU_WARPS_M,
    warps_n: gl.constexpr = _GL_WARPS_N,
):
    """Project paired async-copy INT8 weights and fuse 16-bit SwiGLU without spills.

    Uses 8 warps and K32 MMA slices so 128x64, 256x64, and 128x128 schedules stay
    spill-free across SM80/SM86/SM89/SM120 while reusing pipeline shared memory
    across 32-row SwiGLU chunks and preserving the 16-bit rounding boundary.
    """
    three_or_four: gl.constexpr = stages == 3 or stages == 4  # noqa: PLR1714
    gl.static_assert(three_or_four, "Async-copy GEMM uses three or four stages")
    gl.static_assert(
        output_ptr.dtype.element_ty.primitive_bitwidth == 16,
        "Async-copy SwiGLU epilogue supports 16-bit outputs",
    )
    num_warps: gl.constexpr = warps_m * warps_n
    pid_m, pid_n, _ = _cta_tile_coordinates(m, n, block_m, block_n, group_m, False)
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[warps_m, warps_n], instr_shape=[16, 8]
    )
    input_layout: gl.constexpr = gl.DotOperandLayout(0, mma_layout, k_width=4)
    weight_layout: gl.constexpr = gl.DotOperandLayout(1, mma_layout, k_width=4)
    copy_layout: gl.constexpr = _build_copy_layout(block_k, num_warps)
    input_rows = pid_m * block_m + gl.arange(0, block_m, gl.SliceLayout(1, copy_layout))
    weight_rows = pid_n * block_n + gl.arange(0, block_n, gl.SliceLayout(1, copy_layout))
    columns = gl.arange(0, block_k, gl.SliceLayout(0, copy_layout))
    input_pointers = input_ptr + input_rows.to(gl.int64)[:, None] * k + columns[None, :]
    weight_pointers = weight_ptr + weight_rows.to(gl.int64)[:, None] * k + columns[None, :]
    second_weight_pointers = (
        second_weight_ptr + weight_rows.to(gl.int64)[:, None] * k + columns[None, :]
    )
    num_k = gl.cdiv(k, block_k)
    up_accumulator = gl.zeros([block_m, block_n], gl.int32, mma_layout)
    gate_accumulator = gl.zeros([block_m, block_n], gl.int32, mma_layout)
    interior = ((pid_m + 1) * block_m <= m) & ((pid_n + 1) * block_n <= n)
    if whole_k_tiles and interior:
        up_accumulator, gate_accumulator = _accumulate_pair(
            input_pointers,
            weight_pointers,
            second_weight_pointers,
            input_rows < m,
            weight_rows < n,
            columns,
            k,
            num_k,
            up_accumulator,
            gate_accumulator,
            block_k,
            stages,
            input_layout,
            weight_layout,
            False,
            _GL_SWIGLU_MMA_K,
            True,
        )
    else:
        up_accumulator, gate_accumulator = _accumulate_pair(
            input_pointers,
            weight_pointers,
            second_weight_pointers,
            input_rows < m,
            weight_rows < n,
            columns,
            k,
            num_k,
            up_accumulator,
            gate_accumulator,
            block_k,
            stages,
            input_layout,
            weight_layout,
            True,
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
        block_m,
        block_n,
        num_warps,
        has_bias,
        second_has_bias,
        is_clamped=is_clamped,
        has_affine=has_affine,
    )


def launch_int8_matmul(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    second_weight: torch.Tensor,
    second_scale: torch.Tensor,
    second_bias: torch.Tensor | None,
    *,
    paired: bool,
    execution_plan: NvidiaExecutionPlan,
) -> None:
    """Launch one Gluon GEMM over ``[m, k]`` inputs and ``[n, k]`` weights."""
    plan = execution_plan
    m, k = input_qdata.shape
    n = weight_qdata.shape[0]
    block_m, block_n, block_k = plan.matmul_block_m, plan.matmul_block_n, plan.matmul_block_k
    warps_m, warps_n = block_m // 64, block_n // 64
    num_warps = plan.matmul_num_warps
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n) * (2 if paired else 1),)
    with device_context(input_qdata.device):
        _int8_matmul_kernel[grid](
            input_qdata,
            weight_qdata,
            output,
            input_scale,
            weight_scale,
            bias if bias is not None else output,
            second_weight,
            second_scale,
            second_bias if second_bias is not None else output,
            m,
            n,
            k,
            output.stride(0),
            block_m,
            block_n,
            block_k,
            plan.matmul_num_stages,
            plan.matmul_group_m,
            warps_m,
            bias is not None,
            paired,
            second_bias is not None,
            k % block_k == 0,
            warps_n,
            num_warps=num_warps,
        )


def launch_int8_residual_matmul(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    residual_add: ResidualAdd,
    *,
    row_offset: int,
    execution_plan: NvidiaExecutionPlan,
) -> None:
    """Launch one 16-bit async-copy Gluon GEMM with fused residual epilogue."""
    plan = execution_plan
    m, k = input_qdata.shape
    n = weight_qdata.shape[0]
    block_m, block_n, block_k = plan.matmul_block_m, plan.matmul_block_n, plan.matmul_block_k
    warps_m, warps_n = block_m // 64, block_n // 64
    num_warps = plan.matmul_num_warps
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = None if reusable is None else reusable.gate
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with device_context(input_qdata.device):
        _int8_residual_matmul_kernel[grid](
            input_qdata,
            weight_qdata,
            output,
            input_scale,
            weight_scale,
            bias if bias is not None else output,
            m,
            n,
            k,
            residual_add.base.view(-1, n)[row_offset:],
            gate,
            residual_add.gate_indices,
            reusable_gate if reusable_gate is not None else gate,
            row_offset,
            gate.shape[0],
            0 if reusable_gate is None else reusable_gate.shape[0],
            block_m,
            block_n,
            block_k,
            plan.matmul_num_stages,
            plan.matmul_group_m,
            warps_m,
            warps_n,
            bias is not None,
            k % block_k == 0,
            gate.stride(0),
            0 if reusable_gate is None else reusable_gate.stride(0),
            reusable is not None,
            residual_add.python_indexing,
            num_warps=num_warps,
        )


def launch_int8_swiglu_matmul(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    second_weight: torch.Tensor,
    second_scale: torch.Tensor,
    second_bias: torch.Tensor | None,
    *,
    activation_spec: ActivationSpec | None = None,
    execution_plan: NvidiaExecutionPlan,
) -> None:
    """Launch one dual-accumulator async-copy Gluon GEMM with fused 16-bit SwiGLU."""
    plan = execution_plan
    spec = ActivationSpec(activation_fn="swiglu") if activation_spec is None else activation_spec
    m, k = input_qdata.shape
    n = weight_qdata.shape[0]
    block_m, block_k = plan.matmul_block_m, plan.matmul_block_k
    wide_n = plan.matmul_block_n == 256
    block_n = _SWIGLU_WIDE_BLOCK_N if wide_n else _SWIGLU_BLOCK_N
    warps_m = _SWIGLU_WIDE_WARPS_M if wide_n else _SWIGLU_WARPS_M
    warps_n = _SWIGLU_WIDE_WARPS_N if wide_n else _WARPS_N
    # 128x128 dual-accumulator SwiGLU uses 72 KiB at 3 stages (fits SM86/SM89 99 KiB SMEM).
    stages = min(plan.matmul_num_stages, 3) if wide_n else plan.matmul_num_stages
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with device_context(input_qdata.device):
        _int8_swiglu_matmul_kernel[grid](
            input_qdata,
            weight_qdata,
            second_weight,
            output,
            input_scale,
            weight_scale,
            bias if bias is not None else output,
            second_scale,
            second_bias if second_bias is not None else output,
            m,
            n,
            k,
            output.stride(0),
            spec.gate_bound_value,
            spec.up_bound_value,
            spec.gate_alpha_value,
            spec.up_bias_value,
            block_m,
            block_k,
            stages,
            plan.matmul_group_m,
            bias is not None,
            second_bias is not None,
            k % block_k == 0,
            spec.is_clamped,
            spec.has_affine,
            block_n,
            warps_m,
            warps_n,
            num_warps=_SWIGLU_NUM_WARPS,
        )
