"""Bounded-workspace standard and ConvRot NVFP4 FFN runner and custom ops.

This module imports without Triton or ConvRot. Standard NVFP4 calls
(``group_size=None``) never import ConvRot linear packages or register ConvRot
ops; ConvRot calls import rotation validation or kernels lazily.
"""

# Explicit custom-op schemas take flat tensor arguments required by torch.library.
# ruff: noqa: PLR0913, PLR0917

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch

from piper_kernels._input_activations import (
    InputActivation,
    input_activation_width,
    parse_input_activation,
    validate_up_first,
)
from piper_kernels._residual import ResidualAdd, validate_residual_add
from piper_kernels.linear.nvfp4 import _validation as nvfp4_validation
from piper_kernels.weights.nvfp4 import _layout as nvfp4_layout

DEFAULT_CHUNK_ROWS = 1_536
_WORKSPACE_LIMIT_BYTES = 256 * 1_024 * 1_024
_CHUNK_ROW_GRANULARITY = 128


@dataclass(frozen=True, slots=True)
class LinearOperands:
    """Canonical storage, scaling, and optional rotation operands for one NVFP4 projection."""

    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    weight_per_tensor_scale: torch.Tensor | None
    activation_per_tensor_scale: torch.Tensor | None
    bias: torch.Tensor | None
    dynamic_activation_scale: bool
    group_size: int | None
    high_first: bool


def _prepared_bytes_per_row(features: int) -> int:
    """Return exact packed-data and padded-scale storage for an aligned row tile."""
    tile_rows = nvfp4_layout.SCALE_ROW_TILE
    qdata_shape = cast(tuple[int, int], nvfp4_layout.qdata_shape(tile_rows, features))
    scale_shape = cast(tuple[int, int], nvfp4_layout.scale_shape(tile_rows, features))
    return (math.prod(qdata_shape) + math.prod(scale_shape)) // tile_rows


def default_chunk_rows(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    down_weight_qdata: torch.Tensor,
    activation_fn: InputActivation,
    *,
    adds_residual: bool,
) -> int:
    """Return bounded row chunk size for standard and ConvRot NVFP4 FFNs.

    Bounds reusable workspace (shared source/activated NVFP4 buffers, gate/up
    projection scratch, and standalone residual scratch when wider than the
    gate/up workspace) to 256 MiB across both ``gelu_tanh`` and ``swiglu``.
    Falls back to ``DEFAULT_CHUNK_ROWS`` when feature widths are symbolic.
    """
    activation_width = input_activation_width(activation_fn)
    input_features = 2 * gate_up_weight_qdata.shape[1]
    projection_features = gate_up_weight_qdata.shape[0]
    output_features = down_weight_qdata.shape[0]
    if not all(
        isinstance(features, int)
        for features in (input_features, projection_features, output_features)
    ):
        return DEFAULT_CHUNK_ROWS
    intermediate_features = projection_features // activation_width
    preparation_bytes = max(
        _prepared_bytes_per_row(input_features),
        _prepared_bytes_per_row(intermediate_features),
    )
    projection_bytes = projection_features * input.element_size()
    projected_output_bytes = (
        output_features * input.element_size()
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = preparation_bytes + projection_bytes + projected_output_bytes
    rows = _WORKSPACE_LIMIT_BYTES // bytes_per_row
    return max(_CHUNK_ROW_GRANULARITY, rows // _CHUNK_ROW_GRANULARITY * _CHUNK_ROW_GRANULARITY)


def _validate_rotation_group(
    features: int | torch.SymInt,
    group_size: int | None,
    name: str,
) -> None:
    if group_size is None:
        return
    from piper_kernels.weights.convrot._rotation import validate_group_size  # noqa: PLC0415

    validate_group_size(group_size)
    if isinstance(features, int) and features % group_size:
        raise ValueError(
            f"ConvRot NVFP4 FFN {name} features {features} must be divisible "
            f"by group size {group_size}"
        )


def _build_operands(
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_weight_per_tensor_scale: torch.Tensor | None,
    gate_up_activation_per_tensor_scale: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    gate_up_dynamic_activation_scale: bool,
    gate_up_group_size: int | None,
    gate_up_high_first: bool,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_weight_per_tensor_scale: torch.Tensor | None,
    down_activation_per_tensor_scale: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    down_dynamic_activation_scale: bool,
    down_group_size: int | None,
    down_high_first: bool,
    activation_fn: str,
    up_first: bool,
) -> tuple[InputActivation, LinearOperands, LinearOperands]:
    validate_up_first(up_first)
    activation = parse_input_activation(activation_fn, name="NVFP4 FFN")
    gate_up = LinearOperands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_weight_per_tensor_scale,
        gate_up_activation_per_tensor_scale,
        gate_up_bias,
        gate_up_dynamic_activation_scale,
        gate_up_group_size,
        gate_up_high_first,
    )
    down = LinearOperands(
        down_weight_qdata,
        down_weight_scale,
        down_weight_per_tensor_scale,
        down_activation_per_tensor_scale,
        down_bias,
        down_dynamic_activation_scale,
        down_group_size,
        down_high_first,
    )
    return activation, gate_up, down


def validate_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    down: LinearOperands,
    activation_fn: InputActivation,
    chunk_rows: int,
    *,
    up_first: bool = False,
) -> tuple[int | torch.SymInt, int | torch.SymInt, int | torch.SymInt]:
    """Validate bounded NVFP4 FFN metadata and return its logical dimensions."""
    validate_up_first(up_first)
    if input.ndim == 0 or input.layout is not torch.strided or not input.is_contiguous():
        raise ValueError("NVFP4 FFN input must be a non-scalar contiguous strided tensor")
    shape = nvfp4_validation.validate_semantic_linear(
        input,
        gate_up.weight_qdata,
        gate_up.weight_scale,
        gate_up.weight_per_tensor_scale,
        gate_up.activation_per_tensor_scale,
        gate_up.bias,
        gate_up.dynamic_activation_scale,
        "NVFP4 FFN gate_up projection",
    )
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("NVFP4 FFN requires FP16 or BF16 activations")
    if (
        isinstance(chunk_rows, bool)
        or not isinstance(chunk_rows, (int, torch.SymInt))
        or chunk_rows < 1
    ):
        raise ValueError("NVFP4 FFN chunk_rows must be a positive integer")

    activation_width = input_activation_width(activation_fn)
    projection_features = shape.output_features
    if isinstance(projection_features, int) and projection_features % activation_width:
        raise ValueError(
            f"NVFP4 {activation_fn} FFN gate_up output features {projection_features} "
            f"must be divisible by {activation_width}"
        )
    intermediate_features = projection_features // activation_width
    _validate_rotation_group(shape.input_features, gate_up.group_size, "source")
    _validate_rotation_group(intermediate_features, down.group_size, "activated")
    nvfp4_validation.validate_activation_scale(
        down.activation_per_tensor_scale,
        down.dynamic_activation_scale,
        input.device,
        "NVFP4 FFN down projection",
    )
    output_features = nvfp4_validation.validate_weight(
        down.weight_qdata,
        down.weight_scale,
        down.weight_per_tensor_scale,
        down.bias,
        input_features=intermediate_features,
        device=input.device,
        name="NVFP4 FFN down projection",
    )
    linears = (gate_up, down)
    differentiable_tensors = (
        input,
        *(linear.weight_scale for linear in linears),
        *(
            tensor
            for linear in linears
            for tensor in (
                linear.weight_per_tensor_scale,
                linear.activation_per_tensor_scale,
                linear.bias,
            )
            if tensor is not None
        ),
    )
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in differentiable_tensors):
        raise RuntimeError("NVFP4 FFN is inference-only and does not support autograd")
    return shape.rows, intermediate_features, output_features


def _source_per_tensor_scale(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
) -> torch.Tensor:
    if gate_up.dynamic_activation_scale:
        if gate_up.group_size is None:
            from piper_kernels.weights.nvfp4 import triton as nvfp4_primitives  # noqa: PLC0415

            return nvfp4_primitives.dynamic_scale(input)
        from piper_kernels.linear.convrot.nvfp4 import triton as convrot_backend  # noqa: PLC0415

        return convrot_backend.dynamic_scale(input, gate_up.group_size)
    if gate_up.activation_per_tensor_scale is not None:
        return gate_up.activation_per_tensor_scale
    return input.new_ones((), dtype=torch.float32)


def _prepare_source_chunk(
    input_chunk: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    group_size: int | None,
    out: tuple[torch.Tensor, torch.Tensor],
    *,
    high_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if group_size is None:
        from piper_kernels.linear.nvfp4 import triton as nvfp4_backend  # noqa: PLC0415

        return nvfp4_backend.prepare_static_out(
            input_chunk,
            per_tensor_scale,
            out,
            high_first=high_first,
        )
    from piper_kernels.linear.convrot.nvfp4 import triton as convrot_backend  # noqa: PLC0415

    return convrot_backend.prepare_static_out(
        input_chunk,
        per_tensor_scale,
        group_size,
        out,
        high_first=high_first,
    )


def _prepare_activated_chunk(
    projections: torch.Tensor,
    activation_fn: InputActivation,
    activation_per_tensor_scale: torch.Tensor | None,
    dynamic_activation_scale: bool,
    group_size: int | None,
    out: tuple[torch.Tensor, torch.Tensor],
    *,
    high_first: bool,
    up_first: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if group_size is None:
        from piper_kernels.linear.nvfp4 import triton as nvfp4_backend  # noqa: PLC0415

        if dynamic_activation_scale:
            return nvfp4_backend.prepare_dynamic(
                projections,
                activation_fn,
                out=out,
                high_first=high_first,
                up_first=up_first,
            )
        assert activation_per_tensor_scale is not None
        qdata, scale = nvfp4_backend._prepare_static_storage(
            projections,
            activation_per_tensor_scale,
            activation_fn=activation_fn,
            out=out,
            high_first=high_first,
            up_first=up_first,
        )
        return qdata, scale, activation_per_tensor_scale

    from piper_kernels.linear.convrot.nvfp4 import triton as convrot_backend  # noqa: PLC0415

    if dynamic_activation_scale:
        return convrot_backend.prepare_dynamic(
            projections,
            group_size,
            activation_fn,
            out=out,
            high_first=high_first,
            up_first=up_first,
        )
    assert activation_per_tensor_scale is not None
    qdata, scale = convrot_backend.prepare_static_out(
        projections,
        activation_per_tensor_scale,
        group_size,
        out,
        high_first=high_first,
        activation_fn=activation_fn,
        up_first=up_first,
    )
    return qdata, scale, activation_per_tensor_scale


def _project_affine_chunk(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    input_per_tensor_scale: torch.Tensor,
    linear: LinearOperands,
    rows: int,
    output: torch.Tensor,
) -> None:
    from piper_kernels.linear.nvfp4 import _projection as nvfp4_projection  # noqa: PLC0415

    nvfp4_projection.matmul_prepared_chunk_affine_out(
        input_qdata,
        input_scale,
        input_per_tensor_scale,
        linear.weight_qdata,
        linear.weight_scale,
        linear.weight_per_tensor_scale,
        linear.bias,
        0,
        rows,
        output,
    )


def _allocate_workspaces(
    *,
    device: torch.device,
    dtype: torch.dtype,
    workspace_rows: int,
    input_features: int,
    intermediate_features: int,
    projection_features: int,
    output_features: int,
    adds_residual: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
]:
    qdata_buffer = torch.empty(
        workspace_rows * (max(input_features, intermediate_features) // 2),
        device=device,
        dtype=torch.uint8,
    )
    source_scale_elements = math.prod(
        cast(tuple[int, int], nvfp4_layout.scale_shape(workspace_rows, input_features))
    )
    activated_scale_elements = math.prod(
        cast(tuple[int, int], nvfp4_layout.scale_shape(workspace_rows, intermediate_features))
    )
    scale_buffer = torch.empty(
        max(source_scale_elements, activated_scale_elements),
        device=device,
        dtype=torch.float8_e4m3fn,
    )
    source_storage = (
        qdata_buffer[: workspace_rows * (input_features // 2)].view(
            workspace_rows, input_features // 2
        ),
        scale_buffer,
    )
    activated_storage = (
        qdata_buffer[: workspace_rows * (intermediate_features // 2)].view(
            workspace_rows, intermediate_features // 2
        ),
        scale_buffer,
    )
    projection_workspace = torch.empty(
        (workspace_rows, projection_features),
        device=device,
        dtype=dtype,
    )
    projected_workspace = None
    if adds_residual:
        projected_workspace = (
            projection_workspace[:, :output_features]
            if output_features <= projection_features
            else torch.empty((workspace_rows, output_features), device=device, dtype=dtype)
        )
    return source_storage, activated_storage, projection_workspace, projected_workspace


def _validate_prepared_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    prepared_qdata: torch.Tensor | None,
    prepared_scale: torch.Tensor | None,
    prepared_per_tensor_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    present = [
        tensor is not None for tensor in (prepared_qdata, prepared_scale, prepared_per_tensor_scale)
    ]
    if any(present) and not all(present):
        raise ValueError(
            "NVFP4 FFN prepared_qdata, prepared_scale, and prepared_per_tensor_scale "
            "must all be provided or all omitted"
        )
    if prepared_qdata is None:
        return None
    assert prepared_scale is not None
    assert prepared_per_tensor_scale is not None
    rows = math.prod(input.shape[:-1])
    input_features = input.shape[-1]
    expected_qshape = nvfp4_layout.qdata_shape(rows, input_features)
    expected_sshape = nvfp4_layout.scale_shape(rows, input_features)
    if (
        prepared_qdata.dtype is not torch.uint8
        or prepared_qdata.device != input.device
        or prepared_qdata.layout is not torch.strided
        or not prepared_qdata.is_contiguous()
        or tuple(prepared_qdata.shape) != tuple(expected_qshape)
    ):
        raise ValueError("NVFP4 FFN prepared_qdata must be contiguous uint8 matching input shape")
    if (
        prepared_scale.dtype is not torch.float8_e4m3fn
        or prepared_scale.device != input.device
        or prepared_scale.layout is not torch.strided
        or not prepared_scale.is_contiguous()
        or tuple(prepared_scale.shape) != tuple(expected_sshape)
    ):
        raise ValueError("NVFP4 FFN prepared_scale must be contiguous float8_e4m3fn matching input")
    if (
        prepared_per_tensor_scale.dtype is not torch.float32
        or prepared_per_tensor_scale.device != input.device
        or prepared_per_tensor_scale.layout is not torch.strided
        or prepared_per_tensor_scale.ndim != 0
    ):
        raise ValueError("NVFP4 FFN prepared_per_tensor_scale must be a scalar FP32 tensor")
    if torch.is_grad_enabled() and prepared_per_tensor_scale.requires_grad:
        raise RuntimeError("NVFP4 FFN is inference-only and does not support autograd")
    return prepared_qdata, prepared_scale, prepared_per_tensor_scale


def _resolve_output_tensor(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    leading_shape: tuple[int, ...],
    output_features: int,
    residual_add: ResidualAdd | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if residual_add is not None:
        return residual_add.output
    if out is None:
        return torch.empty(
            (*leading_shape, output_features), device=input.device, dtype=input.dtype
        )
    expected_shape = (*leading_shape, output_features)
    if (
        out.shape != expected_shape
        or out.dtype is not input.dtype
        or out.device != input.device
        or out.layout is not torch.strided
        or not out.is_contiguous()
    ):
        raise ValueError(
            "NVFP4 FFN out must be a contiguous strided tensor matching "
            f"shape {expected_shape}, dtype {input.dtype}, and device {input.device}"
        )
    return out


def _resolve_source_state(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    rows: int,
    chunk_rows: int,
    prepared_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, int]:
    validated_prepared = (
        None
        if prepared_input is None
        else _validate_prepared_input(
            input, prepared_input[0], prepared_input[1], prepared_input[2]
        )
    )
    if validated_prepared is None:
        return None, None, _source_per_tensor_scale(input, gate_up), chunk_rows
    prepared_qdata, prepared_scale, source_scale = validated_prepared
    tile = nvfp4_layout.SCALE_ROW_TILE
    if rows > chunk_rows and chunk_rows % tile != 0:
        chunk_rows = max(tile, (chunk_rows // tile) * tile)
    return prepared_qdata, prepared_scale, source_scale, chunk_rows


def run_chunked_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    down: LinearOperands,
    activation_fn: InputActivation,
    chunk_rows: int,
    *,
    up_first: bool = False,
    residual_add: ResidualAdd | None = None,
    out: torch.Tensor | None = None,
    prepared_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Project, activate, and down-project row chunks with topology-sized workspaces."""
    dimensions = validate_ffn(input, gate_up, down, activation_fn, chunk_rows, up_first=up_first)
    if any(not isinstance(dimension, int) for dimension in dimensions):
        raise ValueError("NVFP4 FFN execution requires concrete dimensions")
    rows, intermediate_features, output_features = cast(tuple[int, int, int], dimensions)
    if residual_add is not None:
        validate_residual_add(input, residual_add, output_features)

    leading_shape = tuple(input.shape[:-1])
    input_features = input.shape[-1]
    input_2d = input.view(rows, input_features)
    prepared_source_qdata, prepared_source_scale, source_scale, chunk_rows = _resolve_source_state(
        input, gate_up, rows, chunk_rows, prepared_input
    )
    down_activation_scale = (
        input.new_ones((), dtype=torch.float32)
        if not down.dynamic_activation_scale and down.activation_per_tensor_scale is None
        else down.activation_per_tensor_scale
    )
    output = _resolve_output_tensor(input, leading_shape, output_features, residual_add, out)
    output_2d = output.view(rows, output_features)
    source_storage, activated_storage, projection_workspace, projected_workspace = (
        _allocate_workspaces(
            device=input.device,
            dtype=input.dtype,
            workspace_rows=min(rows, chunk_rows),
            input_features=input_features,
            intermediate_features=intermediate_features,
            projection_features=gate_up.weight_qdata.shape[0],
            output_features=output_features,
            adds_residual=residual_add is not None,
        )
    )
    apply_residual = None
    if residual_add is not None:
        from piper_kernels._residual.triton import apply_residual_add  # noqa: PLC0415

        apply_residual = apply_residual_add

    slice_prepared = None
    if prepared_source_qdata is not None:
        from piper_kernels.linear.nvfp4 import _projection as nvfp4_projection  # noqa: PLC0415

        slice_prepared = nvfp4_projection.prepared_input_chunk

    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk_row_count = stop - start
        projections = projection_workspace[:chunk_row_count]
        if prepared_source_qdata is not None:
            assert prepared_source_scale is not None
            assert slice_prepared is not None
            prepared_qdata, prepared_scale = slice_prepared(
                prepared_source_qdata,
                prepared_source_scale,
                start,
                stop,
            )
        else:
            prepared_qdata, prepared_scale = _prepare_source_chunk(
                input_2d[start:stop],
                source_scale,
                gate_up.group_size,
                source_storage,
                high_first=gate_up.high_first,
            )
        _project_affine_chunk(
            prepared_qdata,
            prepared_scale,
            source_scale,
            gate_up,
            chunk_row_count,
            projections,
        )
        down_qdata, down_scale, down_per_tensor_scale = _prepare_activated_chunk(
            projections,
            activation_fn,
            down_activation_scale,
            down.dynamic_activation_scale,
            down.group_size,
            activated_storage,
            high_first=down.high_first,
            up_first=up_first,
        )
        if residual_add is None:
            down_target = output_2d[start:stop]
        else:
            assert projected_workspace is not None
            down_target = projected_workspace[:chunk_row_count]
        _project_affine_chunk(
            down_qdata,
            down_scale,
            down_per_tensor_scale,
            down,
            chunk_row_count,
            down_target,
        )
        if residual_add is not None:
            assert apply_residual is not None
            apply_residual(down_target, residual_add, start)
    return output


@torch.library.custom_op("piper_kernels::nvfp4_ffn", mutates_args=())
def nvfp4_ffn_op(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_weight_per_tensor_scale: torch.Tensor | None,
    gate_up_activation_per_tensor_scale: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    gate_up_dynamic_activation_scale: bool,
    gate_up_group_size: int | None,
    gate_up_high_first: bool,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_weight_per_tensor_scale: torch.Tensor | None,
    down_activation_per_tensor_scale: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    down_dynamic_activation_scale: bool,
    down_group_size: int | None,
    down_high_first: bool,
    activation_fn: str,
    chunk_rows: int,
    up_first: bool = False,
    prepared_qdata: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    prepared_per_tensor_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a bounded-workspace standard or ConvRot NVFP4 GELU-tanh or SwiGLU FFN."""
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_weight_per_tensor_scale,
        gate_up_activation_per_tensor_scale,
        gate_up_bias,
        gate_up_dynamic_activation_scale,
        gate_up_group_size,
        gate_up_high_first,
        down_weight_qdata,
        down_weight_scale,
        down_weight_per_tensor_scale,
        down_activation_per_tensor_scale,
        down_bias,
        down_dynamic_activation_scale,
        down_group_size,
        down_high_first,
        activation_fn,
        up_first,
    )
    prepared = _validate_prepared_input(
        input, prepared_qdata, prepared_scale, prepared_per_tensor_scale
    )
    return run_chunked_ffn(
        input,
        gate_up,
        down,
        activation,
        chunk_rows,
        up_first=up_first,
        prepared_input=prepared,
    )


@nvfp4_ffn_op.register_fake
def _nvfp4_ffn_op_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_weight_per_tensor_scale: torch.Tensor | None,
    gate_up_activation_per_tensor_scale: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    gate_up_dynamic_activation_scale: bool,
    gate_up_group_size: int | None,
    gate_up_high_first: bool,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_weight_per_tensor_scale: torch.Tensor | None,
    down_activation_per_tensor_scale: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    down_dynamic_activation_scale: bool,
    down_group_size: int | None,
    down_high_first: bool,
    activation_fn: str,
    chunk_rows: int,
    up_first: bool = False,
    prepared_qdata: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    prepared_per_tensor_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_weight_per_tensor_scale,
        gate_up_activation_per_tensor_scale,
        gate_up_bias,
        gate_up_dynamic_activation_scale,
        gate_up_group_size,
        gate_up_high_first,
        down_weight_qdata,
        down_weight_scale,
        down_weight_per_tensor_scale,
        down_activation_per_tensor_scale,
        down_bias,
        down_dynamic_activation_scale,
        down_group_size,
        down_high_first,
        activation_fn,
        up_first,
    )
    output_features = validate_ffn(input, gate_up, down, activation, chunk_rows, up_first=up_first)[
        2
    ]
    _validate_prepared_input(input, prepared_qdata, prepared_scale, prepared_per_tensor_scale)
    return input.new_empty((*input.shape[:-1], output_features))


@torch.library.custom_op(
    "piper_kernels::nvfp4_ffn_update_",
    mutates_args=("output",),
)
def nvfp4_ffn_update_op(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_weight_per_tensor_scale: torch.Tensor | None,
    gate_up_activation_per_tensor_scale: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    gate_up_dynamic_activation_scale: bool,
    gate_up_group_size: int | None,
    gate_up_high_first: bool,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_weight_per_tensor_scale: torch.Tensor | None,
    down_activation_per_tensor_scale: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    down_dynamic_activation_scale: bool,
    down_group_size: int | None,
    down_high_first: bool,
    activation_fn: str,
    output: torch.Tensor,
    ffn_gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    chunk_rows: int,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_qdata: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    prepared_per_tensor_scale: torch.Tensor | None = None,
) -> None:
    """Update ``output`` in place with a gated NVFP4/ConvRot-NVFP4 FFN residual sum."""
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_weight_per_tensor_scale,
        gate_up_activation_per_tensor_scale,
        gate_up_bias,
        gate_up_dynamic_activation_scale,
        gate_up_group_size,
        gate_up_high_first,
        down_weight_qdata,
        down_weight_scale,
        down_weight_per_tensor_scale,
        down_activation_per_tensor_scale,
        down_bias,
        down_dynamic_activation_scale,
        down_group_size,
        down_high_first,
        activation_fn,
        up_first,
    )
    prepared = _validate_prepared_input(
        input, prepared_qdata, prepared_scale, prepared_per_tensor_scale
    )
    residual_add = ResidualAdd.from_update(
        output,
        base,
        update_gate,
        ffn_gate,
        gate_indices,
        python_indexing,
        name="NVFP4 FFN",
    )
    run_chunked_ffn(
        input,
        gate_up,
        down,
        activation,
        chunk_rows,
        up_first=up_first,
        residual_add=residual_add,
        prepared_input=prepared,
    )


@nvfp4_ffn_update_op.register_fake
def _nvfp4_ffn_update_op_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_weight_per_tensor_scale: torch.Tensor | None,
    gate_up_activation_per_tensor_scale: torch.Tensor | None,
    gate_up_bias: torch.Tensor | None,
    gate_up_dynamic_activation_scale: bool,
    gate_up_group_size: int | None,
    gate_up_high_first: bool,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_weight_per_tensor_scale: torch.Tensor | None,
    down_activation_per_tensor_scale: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    down_dynamic_activation_scale: bool,
    down_group_size: int | None,
    down_high_first: bool,
    activation_fn: str,
    output: torch.Tensor,
    ffn_gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    chunk_rows: int,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_qdata: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    prepared_per_tensor_scale: torch.Tensor | None = None,
) -> None:
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_weight_per_tensor_scale,
        gate_up_activation_per_tensor_scale,
        gate_up_bias,
        gate_up_dynamic_activation_scale,
        gate_up_group_size,
        gate_up_high_first,
        down_weight_qdata,
        down_weight_scale,
        down_weight_per_tensor_scale,
        down_activation_per_tensor_scale,
        down_bias,
        down_dynamic_activation_scale,
        down_group_size,
        down_high_first,
        activation_fn,
        up_first,
    )
    output_features = validate_ffn(input, gate_up, down, activation, chunk_rows, up_first=up_first)[
        2
    ]
    _validate_prepared_input(input, prepared_qdata, prepared_scale, prepared_per_tensor_scale)
    residual_add = ResidualAdd.from_update(
        output,
        base,
        update_gate,
        ffn_gate,
        gate_indices,
        python_indexing,
        name="NVFP4 FFN",
    )
    validate_residual_add(input, residual_add, output_features)


__all__ = [
    "DEFAULT_CHUNK_ROWS",
    "LinearOperands",
    "default_chunk_rows",
    "nvfp4_ffn_op",
    "nvfp4_ffn_update_op",
    "run_chunked_ffn",
    "validate_ffn",
]
