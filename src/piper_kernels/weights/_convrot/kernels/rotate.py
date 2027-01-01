"""Pure Triton standalone grouped ConvRot Hadamard rotation kernel."""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from ._hadamard import rotate_hadamard_groups


@triton.jit(do_not_specialize=["tiles_per_row"])
def convrot_rotate_groups_kernel(
    input_ptr,
    output_ptr,
    row_width,
    tiles_per_row,
    tile_cols: tl.constexpr,
    group_size: tl.constexpr,
    use_warp32: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Apply grouped ConvRot Hadamard rotation over 2-D row tiles."""
    pid = tl.program_id(0).to(tl.uint32)
    tiles_u32 = tiles_per_row.to(tl.uint32)
    row_u32 = pid // tiles_u32
    tile = (pid - row_u32 * tiles_u32).to(tl.int32)
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    row_off = row_u32.to(tl.int64) * aligned_width.to(tl.int64)
    offs = tile * tile_cols + tl.arange(0, tile_cols)
    col_mask = offs < aligned_width
    values = tl.load(input_ptr + row_off + offs, mask=col_mask, other=0.0).to(tl.float32)
    values = rotate_hadamard_groups(
        values,
        tile_cols,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    tl.store(
        output_ptr + row_off + offs,
        values.to(output_ptr.dtype.element_ty),
        mask=col_mask,
    )


__all__ = ["convrot_rotate_groups_kernel"]
