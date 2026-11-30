"""Triton kernels for NVFP4 activation preparation and projection."""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels import _input_activations as input_activations
from piper_kernels._input_activations import triton as triton_input_activations
from piper_kernels._triton.runtime import device_context
from piper_kernels.linear.nvfp4._storage import prepare_activation_storage
from piper_kernels.weights.nvfp4 import _layout
from piper_kernels.weights.nvfp4.triton import dynamic_scale as _weights_dynamic_scale
from piper_kernels.weights.nvfp4.triton import (
    encode_nvfp4_blocks,
    pack_e2m1_pairs,
    swizzled_scale_offsets,
)

from ._w4a16_compile import compile_w4a16_kernels

_NVFP4_BLOCK_SIZE = _layout.BLOCK_SIZE
_NVFP4_QDATA_BLOCK_SIZE = _layout.QDATA_BLOCK_SIZE
_NVFP4_BLOCK_SIZE_TL = tl.constexpr(_NVFP4_BLOCK_SIZE)
_NVFP4_QDATA_BLOCK_SIZE_TL = tl.constexpr(_NVFP4_QDATA_BLOCK_SIZE)
_ACTIVATION_AMAX_BLOCK_SIZE = 4_096
_PREPARE_BLOCKS = 32
_BIAS_BLOCK_SIZE = 1_024


@triton.jit
def _prepare_static_kernel(
    input_ptr,
    per_tensor_scale_ptr,
    qdata_ptr,
    scale_ptr,
    global_scale_out_ptr,
    block_count,
    row_count,
    input_features: tl.constexpr,
    output_features: tl.constexpr,
    scale_column_blocks: tl.constexpr,
    activation_fn: tl.constexpr,
    blocks_per_program: tl.constexpr,
    high_first: tl.constexpr,
    up_first: tl.constexpr = False,
):
    """Quantize static-scale activations directly into both hardware layouts."""
    block_offsets = tl.program_id(0) * blocks_per_program + tl.arange(0, blocks_per_program)
    scale_columns = block_offsets % (scale_column_blocks * 4)
    rows = block_offsets // (scale_column_blocks * 4)
    valid_blocks = (rows < row_count) & (scale_columns < output_features // _NVFP4_BLOCK_SIZE_TL)
    encoded_scale = tl.full((blocks_per_program,), 0, tl.float8e4nv)
    # Whole padding programs only write zeros, especially for short wide inputs.
    if tl.sum(valid_blocks.to(tl.int32), 0) > 0:  # pyright: ignore[reportOperatorIssue]
        element_offsets = tl.arange(0, _NVFP4_BLOCK_SIZE_TL)
        input_offsets = (
            rows[:, None] * input_features
            + scale_columns[:, None] * _NVFP4_BLOCK_SIZE_TL
            + element_offsets[None, :]
        )
        first = tl.load(
            input_ptr + input_offsets,
            mask=valid_blocks[:, None],
            other=0.0,
        ).to(tl.float32)
        if activation_fn == "swiglu":
            second = tl.load(
                input_ptr + input_offsets + output_features,
                mask=valid_blocks[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            up = first if up_first else second
            gate = second if up_first else first
            values = triton_input_activations.swiglu(up, gate)
        elif activation_fn == "gelu_tanh":
            values = triton_input_activations.gelu_tanh(
                first,
                "cuda",  # pyright: ignore[reportArgumentType]
            )
        else:
            values = first

        per_tensor_scale = 1.0
        if per_tensor_scale_ptr is not None:
            per_tensor_scale = tl.load(per_tensor_scale_ptr).to(tl.float32)
        if global_scale_out_ptr is not None:  # noqa: SIM102 - specialize the optional output pointer
            if tl.program_id(0) == 0:
                tl.store(global_scale_out_ptr, per_tensor_scale)
        packed, encoded_scale = encode_nvfp4_blocks(  # pyright: ignore[reportGeneralTypeIssues]
            values,
            per_tensor_scale,
            blocks_per_program,
            high_first,
        )
        qdata_offsets = (
            rows[:, None] * (output_features // 2)
            + scale_columns[:, None] * _NVFP4_QDATA_BLOCK_SIZE_TL
            + tl.arange(0, _NVFP4_QDATA_BLOCK_SIZE_TL)[None, :]
        )
        tl.store(qdata_ptr + qdata_offsets, packed, mask=valid_blocks[:, None])
    scale_offsets = swizzled_scale_offsets(
        rows,
        scale_columns,
        scale_column_blocks,
    )
    # The launch covers complete scale tiles, so masked input lanes also
    # initialize row/column padding without a separate zero-fill kernel.
    tl.store(scale_ptr + scale_offsets, encoded_scale, mask=block_offsets < block_count)


@triton.jit
def _add_bias_kernel(
    input_ptr,
    bias_ptr,
    output_ptr,
    elements,
    features: tl.constexpr,
    input_row_stride: tl.constexpr,
    bias_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
    valid = offsets < elements
    rows = offsets // features
    columns = offsets % features
    values = tl.load(
        input_ptr + rows * input_row_stride + columns,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    values += tl.load(bias_ptr + columns * bias_stride, mask=valid, other=0.0).to(tl.float32)
    tl.store(output_ptr + rows * output_row_stride + columns, values, mask=valid)


def _prepare_static_storage(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    per_tensor_scale: torch.Tensor | None,
    *,
    activation_fn: str | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    high_first: bool = False,
    up_first: bool = False,
    global_scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_activations.validate_up_first(up_first)
    contiguous_input = input.contiguous()
    input_features = int(contiguous_input.shape[-1])
    output_features = input_features // input_activations.input_activation_width(activation_fn)
    rows = int(contiguous_input.numel() // input_features)
    qdata, scale = prepare_activation_storage(
        input, rows, output_features, out, initialize_padding=False
    )
    block_count = scale.numel()
    with device_context(input.device):
        _prepare_static_kernel[(triton.cdiv(block_count, _PREPARE_BLOCKS),)](
            contiguous_input,
            per_tensor_scale,
            qdata,
            scale,
            global_scale_out,
            block_count,
            rows,
            input_features=input_features,
            output_features=output_features,
            scale_column_blocks=(output_features + _layout.SCALE_COLUMN_TILE - 1)
            // _layout.SCALE_COLUMN_TILE,
            activation_fn=activation_fn,
            blocks_per_program=_PREPARE_BLOCKS,
            high_first=high_first,
            up_first=up_first,
            num_warps=2,
        )
        return qdata, scale


def prepare_static(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    per_tensor_scale: torch.Tensor | None,
    activation_fn: str | None = None,
    high_first: bool = False,
    *,
    up_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare nonempty static NVFP4 storage and an owned global scale; None means unit."""
    global_scale = torch.empty((), device=input.device, dtype=torch.float32)
    qdata, scale = _prepare_static_storage(
        input,
        per_tensor_scale,
        activation_fn=activation_fn,
        high_first=high_first,
        up_first=up_first,
        global_scale_out=global_scale,
    )
    return qdata, scale, global_scale


def prepare_static_out(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    per_tensor_scale: torch.Tensor,
    out: tuple[torch.Tensor, torch.Tensor],
    high_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare static NVFP4 storage into reusable caller-owned buffers."""
    return _prepare_static_storage(
        input,
        per_tensor_scale,
        activation_fn=None,
        out=out,
        high_first=high_first,
    )


@triton.jit
def _activation_amax_partial_kernel(
    input_ptr,
    partial_ptr,
    elements,
    output_features: tl.constexpr,
    activation_fn: tl.constexpr,
    block_size: tl.constexpr,
    up_first: tl.constexpr = False,
):
    """Reduce one tile of activated values into a block-level FP32 amax."""
    offsets = tl.program_id(0).to(tl.int64) * block_size + tl.arange(0, block_size)
    valid = offsets < elements
    if activation_fn == "swiglu":
        input_offsets = (offsets // output_features) * (2 * output_features) + (
            offsets % output_features
        )
        first = tl.load(input_ptr + input_offsets, mask=valid, other=0.0).to(tl.float32)
        second = tl.load(input_ptr + input_offsets + output_features, mask=valid, other=0.0).to(
            tl.float32
        )
        up = first if up_first else second
        gate = second if up_first else first
        values = triton_input_activations.swiglu(up, gate)
    else:
        values = tl.load(input_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
        values = triton_input_activations.gelu_tanh(
            values,
            "cuda",  # pyright: ignore[reportArgumentType]
        )
    values = tl.where(valid, values, 0.0)
    tl.store(partial_ptr + tl.program_id(0), tl.max(tl.abs(values), axis=0))


def _validate_activated_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    activation_fn: str | None,
) -> tuple[int, int]:
    if input.ndim == 0 or input.numel() < 1:
        raise ValueError("dynamic NVFP4 scale requires a nonempty tensor")
    if not input.is_floating_point():
        raise ValueError("dynamic NVFP4 scale requires a floating tensor")
    if input.device.type != "cuda":
        raise ValueError("NVFP4 Triton preparation requires CUDA")
    width = input_activations.input_activation_width(activation_fn)
    input_features = int(input.shape[-1])
    if input_features < 1 or input_features % width:
        raise ValueError("NVFP4 input activation requires equal feature partitions")
    output_features = input_features // width
    rows = int(input.numel() // input_features)
    return rows, output_features


def dynamic_scale(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    *,
    activation_fn: str | None = None,
    up_first: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce a logical or activated tensor to its exact NVFP4 global scale."""
    input_activations.validate_input_activation(activation_fn)
    input_activations.validate_up_first(up_first)
    if activation_fn is None:
        return _weights_dynamic_scale(input, out=out)
    rows, output_features = _validate_activated_input(input, activation_fn)
    if out is not None and (
        out.shape != ()
        or out.dtype is not torch.float32
        or out.device != input.device
        or not out.is_contiguous()
    ):
        raise ValueError("dynamic NVFP4 scale output must be a contiguous FP32 scalar")
    contiguous_input = input.contiguous()
    elements = rows * output_features
    partial_count = int(triton.cdiv(elements, _ACTIVATION_AMAX_BLOCK_SIZE))
    partial = torch.empty(partial_count, device=contiguous_input.device, dtype=torch.float32)
    with device_context(contiguous_input.device):
        _activation_amax_partial_kernel[(partial_count,)](
            contiguous_input,
            partial,
            elements,
            output_features=output_features,
            activation_fn=activation_fn,
            block_size=_ACTIVATION_AMAX_BLOCK_SIZE,
            up_first=up_first,
            num_warps=8,
        )
        return _weights_dynamic_scale(partial, out=out)


def prepare_dynamic(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    activation_fn: str | None = None,
    *,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    high_first: bool = False,
    up_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply an optional activation, then prepare exact dynamic NVFP4 storage."""
    input_activations.validate_input_activation(activation_fn)
    input_activations.validate_up_first(up_first)
    rows, output_features = _validate_activated_input(input, activation_fn)
    if output_features < _NVFP4_BLOCK_SIZE or output_features % _NVFP4_BLOCK_SIZE:
        raise ValueError(
            f"NVFP4 dynamic preparation requires output features divisible by {_NVFP4_BLOCK_SIZE}"
        )
    output_storage = (
        None
        if out is None
        else prepare_activation_storage(
            input,
            rows,
            output_features,
            out,
            initialize_padding=False,
        )
    )
    contiguous_input = input.contiguous()
    per_tensor_scale = dynamic_scale(
        contiguous_input,
        activation_fn=activation_fn,
        up_first=up_first,
    )
    qdata, scale = _prepare_static_storage(
        contiguous_input,
        per_tensor_scale,
        activation_fn=activation_fn,
        out=output_storage,
        high_first=high_first,
        up_first=up_first,
    )
    return qdata, scale, per_tensor_scale


def add_bias_out(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bias: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Add bias in FP32 and cast into caller-owned storage, which may alias input."""
    if (
        input.ndim != 2
        or output.shape != input.shape
        or input.stride(1) != 1
        or output.stride(1) != 1
        or bias.ndim != 1
        or bias.shape[0] != input.shape[1]
    ):
        raise ValueError("NVFP4 bias addition requires matching row-major matrices and bias width")
    elements = input.numel()
    with device_context(input.device):
        _add_bias_kernel[(triton.cdiv(elements, _BIAS_BLOCK_SIZE),)](
            input,
            bias,
            output,
            elements,
            features=input.shape[-1],
            input_row_stride=input.stride(0),
            bias_stride=bias.stride(0),
            output_row_stride=output.stride(0),
            block_size=_BIAS_BLOCK_SIZE,
            num_warps=4,
        )


__all__ = [
    "add_bias_out",
    "compile_w4a16_kernels",
    "dynamic_scale",
    "encode_nvfp4_blocks",
    "pack_e2m1_pairs",
    "prepare_dynamic",
    "prepare_static",
    "prepare_static_out",
    "swizzled_scale_offsets",
]
