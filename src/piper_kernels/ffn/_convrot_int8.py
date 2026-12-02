"""Bounded-workspace ConvRot INT8 feed-forward network runner and custom ops.

This module imports without Triton or NVFP4. Runtime dispatch selects the active
ConvRot INT8 linear backend once per call and reuses chunk workspaces across
both ``gelu_tanh`` and ``swiglu`` (with ``up_first`` ordering) on a single fused
``gate_up`` weight.
"""

# Explicit custom-op schemas take flat tensor arguments required by torch.library.
# ruff: noqa: PLR0913, PLR0917

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from piper_kernels._input_activations import (
    InputActivation,
    input_activation_width,
    parse_input_activation,
    validate_up_first,
)
from piper_kernels._residual import ResidualAdd, validate_residual_add
from piper_kernels.linear import _bias
from piper_kernels.linear.convrot.int8 import _backend
from piper_kernels.weights.convrot.int8._quantization import (
    validate_activation_scale,
    validate_storage,
)

DEFAULT_CHUNK_ROWS = 4_096
_WORKSPACE_LIMIT_BYTES = 512 * 1_024 * 1_024
_CHUNK_ROW_GRANULARITY = 128


@dataclass(frozen=True, slots=True)
class LinearOperands:
    """Storage, affine, and preparation operands for one ConvRot INT8 projection."""

    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    group_size: int
    input_scale: torch.Tensor | None


def default_chunk_rows(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    down_weight_qdata: torch.Tensor,
    activation_fn: InputActivation,
    *,
    adds_residual: bool,
) -> int:
    """Return bounded row chunk size for ConvRot INT8 FFNs.

    Bounds reusable workspace to 512 MiB across both ``gelu_tanh`` and
    ``swiglu`` while amortizing per-chunk launches and accounting for standalone
    residual scratch when the output is wider than the gate/up workspace.
    Falls back to ``DEFAULT_CHUNK_ROWS`` when feature widths are symbolic.
    """
    activation_width = input_activation_width(activation_fn)
    input_features = gate_up_weight_qdata.shape[1]
    projection_features = gate_up_weight_qdata.shape[0]
    output_features = down_weight_qdata.shape[0]
    if not all(
        isinstance(features, int)
        for features in (input_features, projection_features, output_features)
    ):
        return DEFAULT_CHUNK_ROWS
    intermediate_features = projection_features // activation_width
    projection_bytes = projection_features * input.element_size()
    preparation_bytes = max(input_features, intermediate_features) * torch.int8.itemsize
    scale_bytes = torch.float32.itemsize
    projected_output_bytes = (
        output_features * input.element_size()
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = projection_bytes + preparation_bytes + scale_bytes + projected_output_bytes
    rows = _WORKSPACE_LIMIT_BYTES // bytes_per_row
    return max(_CHUNK_ROW_GRANULARITY, rows // _CHUNK_ROW_GRANULARITY * _CHUNK_ROW_GRANULARITY)


def _validate_bias(
    bias: torch.Tensor | None,
    *,
    features: int,
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    name: str,
) -> None:
    if bias is None:
        return
    if (
        bias.shape != (features,)
        or bias.device != input.device
        or bias.layout is not torch.strided
        or not bias.is_contiguous()
    ):
        raise ValueError(
            f"chunked ConvRot INT8 {name} bias must be a contiguous strided tensor "
            f"with shape ({features},) on {input.device}"
        )
    _bias.validate_dtype(bias, f"chunked ConvRot INT8 {name}")


def _build_operands(
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation_fn: str,
    gate_up_input_scale: torch.Tensor | None,
    down_input_scale: torch.Tensor | None,
    up_first: bool,
) -> tuple[InputActivation, LinearOperands, LinearOperands]:
    validate_up_first(up_first)
    activation = parse_input_activation(activation_fn, name="ConvRot INT8 FFN")
    gate_up = LinearOperands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_bias,
        gate_up_group_size,
        gate_up_input_scale,
    )
    down = LinearOperands(
        down_weight_qdata,
        down_weight_scale,
        down_bias,
        down_group_size,
        down_input_scale,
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
) -> tuple[int, int, int]:
    """Validate bounded ConvRot INT8 FFN metadata and return its logical dimensions."""
    validate_up_first(up_first)
    if input.ndim == 0 or input.layout is not torch.strided or not input.is_contiguous():
        raise ValueError("ConvRot INT8 FFN input must be a non-scalar contiguous strided tensor")
    rows = math.prod(input.shape[:-1])
    if isinstance(rows, int) and rows < 1:
        raise ValueError("ConvRot INT8 FFN requires at least one input row")
    if (
        isinstance(chunk_rows, bool)
        or not isinstance(chunk_rows, (int, torch.SymInt))
        or chunk_rows < 1
    ):
        raise ValueError("ConvRot INT8 FFN chunk_rows must be a positive integer")

    for linear in (gate_up, down):
        validate_storage(
            linear.weight_qdata,
            linear.weight_scale,
            linear.group_size,
            input.dtype,
        )
        if linear.weight_qdata.device != input.device or linear.weight_scale.device != input.device:
            raise ValueError("ConvRot INT8 FFN operands must share a device")
        validate_activation_scale(linear.input_scale, input.device)

    activation_width = input_activation_width(activation_fn)
    input_features = gate_up.weight_qdata.shape[1]
    projection_features = gate_up.weight_qdata.shape[0]
    intermediate_features = down.weight_qdata.shape[1]
    output_features = down.weight_qdata.shape[0]
    if input.shape[-1] != input_features:
        raise ValueError(
            f"ConvRot INT8 FFN input has {input.shape[-1]} features, expected {input_features}"
        )
    if projection_features != activation_width * intermediate_features:
        raise ValueError(
            f"ConvRot INT8 {activation_fn} FFN gate_up weight has {projection_features} output "
            f"features, expected {activation_width * intermediate_features}"
        )
    _validate_bias(
        gate_up.bias,
        features=projection_features,
        input=input,
        name="gate_up",
    )
    _validate_bias(down.bias, features=output_features, input=input, name="down")
    differentiable = (
        input,
        gate_up.weight_scale,
        down.weight_scale,
        *(bias for bias in (gate_up.bias, down.bias) if bias is not None),
    )
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in differentiable):
        raise RuntimeError("ConvRot INT8 FFN is inference-only and does not support autograd")
    return input_features, intermediate_features, output_features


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
) -> torch.Tensor:
    """Project, activate, and down-project row chunks with topology-sized workspaces."""
    input_features, intermediate_features, output_features = validate_ffn(
        input,
        gate_up,
        down,
        activation_fn,
        chunk_rows,
        up_first=up_first,
    )
    if residual_add is not None:
        validate_residual_add(input, residual_add, output_features)
    backend = _backend.require_linear_backend(input)
    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)
    capacity = min(rows, chunk_rows)
    input_2d = input.view(rows, input_features)
    if residual_add is not None:
        output = residual_add.output
    elif out is not None:
        expected_shape = (*leading_shape, output_features)
        if (
            out.shape != expected_shape
            or out.dtype is not input.dtype
            or out.device != input.device
            or out.layout is not torch.strided
            or not out.is_contiguous()
        ):
            raise ValueError(
                "ConvRot INT8 FFN out must be a contiguous strided tensor matching "
                f"shape {expected_shape}, dtype {input.dtype}, and device {input.device}"
            )
        output = out
    else:
        output = torch.empty(
            (*leading_shape, output_features), device=input.device, dtype=input.dtype
        )
    output_2d = output.view(rows, output_features)

    # For SwiGLU, split contiguous [0:I] / [I:2*I] halves zero-copy to probe the fused
    # prepared-SwiGLU kernel (which halves the projection workspace from 2*I to I).
    up_half: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
    gate_half: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
    fused_swiglu = False
    if activation_fn == "swiglu":
        first = (
            gate_up.weight_qdata[:intermediate_features],
            gate_up.weight_scale[:intermediate_features],
            None if gate_up.bias is None else gate_up.bias[:intermediate_features],
        )
        second = (
            gate_up.weight_qdata[intermediate_features:],
            gate_up.weight_scale[intermediate_features:],
            None if gate_up.bias is None else gate_up.bias[intermediate_features:],
        )
        up_half, gate_half = (first, second) if up_first else (second, first)
        fused_swiglu = backend.supports_prepared_swiglu(
            up_half[0],
            gate_half[0],
            input.dtype,
            rows=capacity,
        )

    projection_features = intermediate_features if fused_swiglu else gate_up.weight_qdata.shape[0]
    projection_workspace = torch.empty(
        (capacity, projection_features),
        device=input.device,
        dtype=input.dtype,
    )
    # Reuse dead gate/up projection storage if the backend needs a materialized down
    # projection. A fused residual epilogue ignores this view and allocates none.
    projection_scratch = (
        projection_workspace.view(-1)[: capacity * output_features].view(capacity, output_features)
        if residual_add is not None and output_features <= projection_features
        else None
    )
    prepared_storage = torch.empty(
        capacity * max(input_features, intermediate_features),
        device=input.device,
        dtype=torch.int8,
    )
    scale_storage = torch.empty(capacity, device=input.device, dtype=torch.float32)

    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk_row_count = stop - start
        prepared_input = prepared_storage[: chunk_row_count * input_features].view(
            chunk_row_count,
            input_features,
        )
        prepared_scale = scale_storage[:chunk_row_count]
        projections = projection_workspace[:chunk_row_count]

        backend.prepare_input(
            input_2d[start:stop],
            gate_up.group_size,
            input_scale=gate_up.input_scale,
            out=(prepared_input, prepared_scale),
        )
        if fused_swiglu:
            assert up_half is not None
            assert gate_half is not None
            backend.linear_prepared_swiglu(
                prepared_input,
                prepared_scale,
                up_half[0],
                up_half[1],
                up_half[2],
                gate_half,
                input.dtype,
                out=projections,
            )
        else:
            backend.linear_prepared(
                prepared_input,
                prepared_scale,
                gate_up.weight_qdata,
                gate_up.weight_scale,
                gate_up.bias,
                input.dtype,
                out=projections,
            )

        prepared_activation = prepared_storage[: chunk_row_count * intermediate_features].view(
            chunk_row_count,
            intermediate_features,
        )
        backend.prepare_input(
            projections,
            down.group_size,
            activation_fn=None if fused_swiglu else activation_fn,
            input_scale=down.input_scale,
            up_first=up_first,
            out=(prepared_activation, prepared_scale),
        )
        if residual_add is None:
            backend.linear_prepared(
                prepared_activation,
                prepared_scale,
                down.weight_qdata,
                down.weight_scale,
                down.bias,
                input.dtype,
                out=output_2d[start:stop],
            )
        else:
            backend.linear_prepared_residual(
                prepared_activation,
                prepared_scale,
                down.weight_qdata,
                down.weight_scale,
                down.bias,
                residual_add,
                row_offset=start,
                projection_scratch=None
                if projection_scratch is None
                else projection_scratch[:chunk_row_count],
            )
    return output


@torch.library.custom_op("piper_kernels::convrot_int8_ffn", mutates_args=())
def convrot_int8_ffn_op(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation_fn: str,
    chunk_rows: int,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> torch.Tensor:
    """Run a bounded-workspace ConvRot INT8 GELU-tanh or SwiGLU FFN."""
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_bias,
        gate_up_group_size,
        down_weight_qdata,
        down_weight_scale,
        down_bias,
        down_group_size,
        activation_fn,
        gate_up_input_scale,
        down_input_scale,
        up_first,
    )
    return run_chunked_ffn(input, gate_up, down, activation, chunk_rows, up_first=up_first)


@convrot_int8_ffn_op.register_fake
def _convrot_int8_ffn_op_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation_fn: str,
    chunk_rows: int,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> torch.Tensor:
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_bias,
        gate_up_group_size,
        down_weight_qdata,
        down_weight_scale,
        down_bias,
        down_group_size,
        activation_fn,
        gate_up_input_scale,
        down_input_scale,
        up_first,
    )
    output_features = validate_ffn(input, gate_up, down, activation, chunk_rows, up_first=up_first)[
        2
    ]
    return input.new_empty((*input.shape[:-1], output_features))


@torch.library.custom_op(
    "piper_kernels::convrot_int8_ffn_update_",
    mutates_args=("output",),
)
def convrot_int8_ffn_update_op(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation_fn: str,
    output: torch.Tensor,
    ffn_gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    chunk_rows: int,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> None:
    """Update ``output`` in place with a gated ConvRot INT8 FFN residual sum."""
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_bias,
        gate_up_group_size,
        down_weight_qdata,
        down_weight_scale,
        down_bias,
        down_group_size,
        activation_fn,
        gate_up_input_scale,
        down_input_scale,
        up_first,
    )
    residual_add = ResidualAdd.from_update(
        output,
        base,
        update_gate,
        ffn_gate,
        gate_indices,
        python_indexing,
        name="ConvRot INT8 FFN",
    )
    run_chunked_ffn(
        input,
        gate_up,
        down,
        activation,
        chunk_rows,
        up_first=up_first,
        residual_add=residual_add,
    )


@convrot_int8_ffn_update_op.register_fake
def _convrot_int8_ffn_update_op_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation_fn: str,
    output: torch.Tensor,
    ffn_gate: torch.Tensor,
    gate_indices: torch.Tensor,
    python_indexing: bool,
    chunk_rows: int,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> None:
    activation, gate_up, down = _build_operands(
        gate_up_weight_qdata,
        gate_up_weight_scale,
        gate_up_bias,
        gate_up_group_size,
        down_weight_qdata,
        down_weight_scale,
        down_bias,
        down_group_size,
        activation_fn,
        gate_up_input_scale,
        down_input_scale,
        up_first,
    )
    output_features = validate_ffn(input, gate_up, down, activation, chunk_rows, up_first=up_first)[
        2
    ]
    residual_add = ResidualAdd.from_update(
        output,
        base,
        update_gate,
        ffn_gate,
        gate_indices,
        python_indexing,
        name="ConvRot INT8 FFN",
    )
    validate_residual_add(input, residual_add, output_features)


__all__ = [
    "DEFAULT_CHUNK_ROWS",
    "LinearOperands",
    "convrot_int8_ffn_op",
    "convrot_int8_ffn_update_op",
    "default_chunk_rows",
    "run_chunked_ffn",
    "validate_ffn",
]
