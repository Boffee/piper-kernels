"""Residual arithmetic shared by GEMM epilogues and standalone residual updates."""

import triton
import triton.language as tl


@triton.jit
def _load_gate(
    gate_ptr,
    indices,
    columns,
    valid,
    gate_row_stride: tl.constexpr,
    gate_rows,
    python_indexing: tl.constexpr,
):
    if python_indexing:
        indices = tl.where(indices < 0, indices + gate_rows, indices)
    return tl.load(
        gate_ptr + indices * gate_row_stride + columns,
        mask=valid,
        other=0.0,
    ).to(tl.float32)


@triton.jit
def add_residual(
    projection,
    base_ptr,
    output_ptr,
    gate_ptr,
    reusable_gate_ptr,
    gate_indices_ptr,
    rows,
    columns,
    valid,
    row_valid,
    features,
    row_offset,
    gate_row_stride: tl.constexpr,
    gate_rows,
    reusable_gate_row_stride: tl.constexpr,
    reusable_gate_rows,
    has_reusable_update: tl.constexpr,
    python_indexing: tl.constexpr,
):
    """Add a gated projection tile to residual rows, with an optional reusable update.

    ``rows``/``columns`` may describe a vector or a matrix tile. The output pointer
    addresses this chunk; with a reusable update it initially holds that update.
    """
    offsets = rows.to(tl.int64) * features + columns.to(tl.int64)
    indices = tl.load(gate_indices_ptr + row_offset + rows, mask=row_valid, other=0).to(tl.int64)
    hidden = tl.load(base_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    if has_reusable_update:
        reusable_update = tl.load(output_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        reusable_gate = _load_gate(
            reusable_gate_ptr,
            indices,
            columns,
            valid,
            reusable_gate_row_stride,
            reusable_gate_rows,
            python_indexing,
        )
        hidden = hidden + reusable_gate * reusable_update
    gate = _load_gate(
        gate_ptr,
        indices,
        columns,
        valid,
        gate_row_stride,
        gate_rows,
        python_indexing,
    )
    return hidden + gate * projection.to(tl.float32)


@triton.jit
def residual_add_kernel(
    projection_ptr,
    base_ptr,
    output_ptr,
    reusable_gate_ptr,
    gate_ptr,
    gate_indices_ptr,
    elements,
    row_offset,
    features: tl.constexpr,
    projection_row_stride: tl.constexpr,
    reusable_gate_row_stride: tl.constexpr,
    gate_row_stride: tl.constexpr,
    reusable_gate_rows,
    gate_rows,
    has_reusable_update: tl.constexpr,
    python_indexing: tl.constexpr,
    block_size: tl.constexpr,
):
    """Add the projection's gated update, and an optional reusable update, to ``base``.

    With a reusable update, ``output_ptr`` holds that update and receives the result;
    without one, it is ``base_ptr``. Each element is read before it is written.
    """
    offsets = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    valid = offsets < elements
    rows = offsets // features
    columns = offsets % features
    projection = tl.load(
        projection_ptr + rows * projection_row_stride + columns,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    result = add_residual(
        projection,
        base_ptr,
        output_ptr,
        gate_ptr,
        reusable_gate_ptr,
        gate_indices_ptr,
        rows,
        columns,
        valid,
        valid,
        features,
        row_offset,
        gate_row_stride,
        gate_rows,
        reusable_gate_row_stride,
        reusable_gate_rows,
        has_reusable_update,
        python_indexing,
    )
    tl.store(output_ptr + offsets, result, mask=valid)


__all__ = ["add_residual", "residual_add_kernel"]
