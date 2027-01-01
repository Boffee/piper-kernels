"""Pure Triton ConvRot H4 Hadamard rotation device primitives.

The portable contract is in ``_rotation``. Standalone rotation, weight
dequantization, and activation preparation share these H4 building blocks.
"""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.warp32 import rotate_hadamard_warp32


@triton.jit
def rotate_hadamard_stage(
    values,
    block_size: tl.constexpr,
    stride: tl.constexpr,
    normalize: tl.constexpr = False,
):
    """Apply one H4 factor with eight additions per independent quartet."""
    if normalize:
        values = values * 0.5
    outer: tl.constexpr = block_size // (4 * stride)
    grouped = tl.reshape(values, (outer, 4, stride))
    quartets = tl.permute(grouped, (0, 2, 1))
    paired = tl.reshape(quartets, (outer, stride, 2, 2))
    ac, bd = tl.split(paired)
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    y0 = p + s
    y1 = p - s
    y2 = q + r
    y3 = r - q
    y02 = tl.join(y0, y2)
    y13 = tl.join(y1, y3)
    transformed = tl.reshape(tl.join(y02, y13), (outer, stride, 4))
    transformed = tl.permute(transformed, (0, 2, 1))
    return tl.reshape(transformed, (block_size,))


@triton.jit
def rotate_hadamard_groups(
    values,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Apply every H4 factor within independent ConvRot groups."""
    if use_warp32:
        return rotate_hadamard_warp32(
            values, block_size, group_size, normalize, accelerator_backend
        )
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(1), normalize)
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(4), normalize)
    if group_size >= 64:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(16), normalize)
    if group_size >= 256:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(64), normalize)
    return values


__all__ = [
    "rotate_hadamard_groups",
    "rotate_hadamard_stage",
]
