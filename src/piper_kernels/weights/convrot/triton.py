"""ConvRot rotation in Triton and the row loaders that feed it.

The portable contract is in ``_rotation``. ConvRot INT8 and NVFP4 weight
conversion and activation preparation share these primitives.
"""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._input_activations.triton import gelu_tanh, swiglu
from piper_kernels._triton.runtime import device_context
from piper_kernels.gguf import triton as gguf_triton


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
):
    """Apply every H4 factor within independent ConvRot groups."""
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(1), normalize)
    values = rotate_hadamard_stage(values, block_size, tl.constexpr(4), normalize)
    if group_size >= 64:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(16), normalize)
    if group_size >= 256:
        values = rotate_hadamard_stage(values, block_size, tl.constexpr(64), normalize)
    return values


@triton.jit
def load_activated_rotated_chunk(
    input_ptr,
    input_row_offset,
    row_width,
    chunk_start,
    chunk_offsets,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    inverse_sqrt_group: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    up_first: tl.constexpr = False,
    normalize_per_stage: tl.constexpr = False,
):
    """Load, optionally activate, and rotate one group-aligned row slice."""
    offsets = chunk_start + chunk_offsets
    mask = offsets < row_width
    if activation_fn == "swiglu":
        first = tl.load(
            input_ptr + input_row_offset + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        second = tl.load(
            input_ptr + input_row_offset + row_width + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        values = first if up_first else second
        gate = second if up_first else first
    else:
        values = tl.load(
            input_ptr + input_row_offset + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        gate = values

    if activation_fn == "swiglu":
        values = swiglu(values, gate)
    elif activation_fn == "gelu_tanh":
        values = gelu_tanh(values, accelerator_backend)

    values = rotate_hadamard_groups(values, chunk_size, group_size, normalize=normalize_per_stage)
    if not normalize_per_stage:
        values *= inverse_sqrt_group
    return values


@triton.jit
def load_gguf_rotated_chunk(
    data_ptr,
    row_byte_offset,
    row_width,
    chunk_start: tl.constexpr,
    chunk_offsets,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    inverse_sqrt_group: tl.constexpr,
    quant_type: tl.constexpr,
):
    """Decode and rotate one group-aligned packed GGUF row slice without dense storage."""
    offsets = chunk_start + chunk_offsets
    mask = offsets < row_width
    values = gguf_triton.load_values(
        data_ptr,
        row_byte_offset,
        offsets,
        mask,
        quant_type,
    )
    values = rotate_hadamard_groups(values, chunk_size, group_size)
    values *= inverse_sqrt_group
    return values


@triton.jit
def load_rotated_chunk(
    input_ptr,
    input_row_offset,
    packed_row_offset,
    row_width,
    chunk_start,
    chunk_offsets,
    chunk_size: tl.constexpr,
    group_size: tl.constexpr,
    inverse_sqrt_group: tl.constexpr,
    activation_fn: tl.constexpr,
    accelerator_backend: tl.constexpr,
    gguf_quant_type: tl.constexpr,
    up_first: tl.constexpr = False,
):
    """Load one group-aligned dense/activated or packed GGUF slice and rotate it."""
    if gguf_quant_type >= 0:
        return load_gguf_rotated_chunk(
            input_ptr,
            packed_row_offset,
            row_width,
            chunk_start,
            chunk_offsets,
            chunk_size,
            group_size,
            inverse_sqrt_group,
            gguf_quant_type,
        )
    return load_activated_rotated_chunk(
        input_ptr,
        input_row_offset,
        row_width,
        chunk_start,
        chunk_offsets,
        chunk_size,
        group_size,
        inverse_sqrt_group,
        activation_fn,
        accelerator_backend,
        up_first,
    )


@triton.jit
def rotate_groups_kernel(
    input_ptr,
    output_ptr,
    row_width,
    groups_per_row,
    group_size: tl.constexpr,
    inverse_sqrt_group: tl.constexpr = 1.0,  # noqa: ARG001 - retained for ABI compatibility
):
    group_id = tl.program_id(0)
    row = group_id // groups_per_row
    group = group_id % groups_per_row
    offsets = tl.arange(0, group_size)
    row_offset = row.to(tl.int64) * row_width
    pointers = input_ptr + row_offset + group * group_size + offsets
    values = tl.load(pointers).to(tl.float32)
    values = rotate_hadamard_groups(values, group_size, group_size, normalize=True)
    tl.store(output_ptr + row_offset + group * group_size + offsets, values)


def rotate_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    rotated: torch.Tensor,
    group_size: int,
    *,
    num_warps: int,
) -> None:
    """Materialize a grouped ConvRot transform into caller-owned storage."""
    rows, features = input.shape
    groups_per_row = features // group_size
    with device_context(input.device):
        rotate_groups_kernel[(rows * groups_per_row,)](
            input,
            rotated,
            features,
            groups_per_row,
            group_size=group_size,
            inverse_sqrt_group=group_size**-0.5,
            num_warps=num_warps,
        )


__all__ = [
    "load_activated_rotated_chunk",
    "load_gguf_rotated_chunk",
    "load_rotated_chunk",
    "rotate_groups_kernel",
    "rotate_hadamard_groups",
    "rotate_hadamard_stage",
    "rotate_input",
]
