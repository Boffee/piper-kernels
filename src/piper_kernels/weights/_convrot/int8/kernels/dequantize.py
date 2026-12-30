"""Pure Triton grouped ConvRot INT8 weight dequantization kernel."""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit(
    do_not_specialize=[
        "row_width",
        "rows_per_slot",
        "tiles_per_row",
        "q_slot_stride",
        "s_slot_stride",
    ]
)
def convrot_int8_dequantize_groups_kernel(
    qdata_ptr,
    scale_ptr,
    output_ptr,
    row_width: tl.int64,
    rows_per_slot: tl.int64,
    tiles_per_row: tl.int64,
    q_slot_stride: tl.int64,
    s_slot_stride: tl.int64,
    tile_cols: tl.constexpr,
    group_size: tl.constexpr,
    spatial_size: tl.constexpr,
):
    """Dequantize and inverse-rotate 2-D, 3-D (including strided slabs), or 5-D ConvRot INT8."""
    tile_id = tl.program_id(0).to(tl.int64)
    tile_in_row = tile_id % tiles_per_row
    flat_row = tile_id // tiles_per_row
    col_base = tile_in_row * tile_cols
    offsets = tl.arange(0, tile_cols).to(tl.int64)

    if spatial_size == 1:
        slot = flat_row // rows_per_slot
        row_in_slot = flat_row - slot * rows_per_slot
        q_row_off = slot * q_slot_stride + row_in_slot * row_width
        s_off = slot * s_slot_stride + row_in_slot
        out_ptrs = output_ptr + flat_row * row_width + col_base + offsets
    else:
        out_ch = flat_row // spatial_size
        spatial_idx = flat_row - out_ch * spatial_size
        q_row_off = flat_row * row_width
        s_off = out_ch
        out_ptrs = (
            output_ptr + (out_ch * row_width + col_base + offsets) * spatial_size + spatial_idx
        )

    q_vals = tl.load(qdata_ptr + q_row_off + col_base + offsets).to(tl.float32)
    scale_val = tl.load(scale_ptr + s_off).to(tl.float32)
    values = rotate_hadamard_groups(q_vals * scale_val, tile_cols, group_size, normalize=True)
    tl.store(out_ptrs, values.to(output_ptr.dtype.element_ty))


__all__ = ["convrot_int8_dequantize_groups_kernel"]
