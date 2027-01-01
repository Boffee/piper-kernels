"""Pure Triton grouped ConvRot INT8 weight dequantization kernel."""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportInvalidTypeForm=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit(do_not_specialize=["rows_per_slot", "s_slot_stride"])
def convrot_int8_dequantize_groups_kernel(
    qdata_ptr,
    scale_ptr,
    output_ptr,
    row_width,
    rows_per_slot: tl.int64,
    q_slot_stride: tl.int64,
    s_slot_stride: tl.int64,
    tile_cols: tl.constexpr,
    group_size: tl.constexpr,
    spatial_size: tl.constexpr,
    use_warp32: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Dequantize and inverse-rotate 2-D, 3-D (including strided slabs), or 5-D ConvRot INT8."""
    pid_row = tl.program_id(0).to(tl.int64)
    pid_tile = tl.program_id(1)
    pid_z = tl.program_id(2).to(tl.int64)

    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    width_i64 = aligned_width.to(tl.int64)
    offs = pid_tile * tile_cols + tl.arange(0, tile_cols)
    col_mask = offs < aligned_width

    if spatial_size == 1:
        flat_row = pid_z * rows_per_slot + pid_row
        q_row_off = pid_z * q_slot_stride + pid_row * width_i64
        s_off = pid_z * s_slot_stride + pid_row
    else:
        flat_row = pid_row * spatial_size + pid_z
        q_row_off = flat_row * width_i64
        s_off = pid_row

    q_vals = tl.load(qdata_ptr + q_row_off + offs, mask=col_mask, other=0).to(tl.float32)
    scale_val = tl.load(scale_ptr + s_off).to(tl.float32)
    values = rotate_hadamard_groups(
        q_vals * scale_val,
        tile_cols,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    out_vals = values.to(output_ptr.dtype.element_ty)

    if spatial_size == 1:
        tl.store(output_ptr + flat_row * width_i64 + offs, out_vals, mask=col_mask)
    else:
        out_base = output_ptr + (pid_row * width_i64) * spatial_size + pid_z
        tl.store(out_base + offs.to(tl.int64) * spatial_size, out_vals, mask=col_mask)


__all__ = ["convrot_int8_dequantize_groups_kernel"]
