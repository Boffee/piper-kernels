"""Public ``ffn`` front door and ``piper_kernels::convrot_int8_ffn*`` custom ops."""

from __future__ import annotations

import torch

from piper_kernels._input_activations import ActivationSpec, InputActivation, PreparedActivation
from piper_kernels._residual import ResidualAdd, validate_residual_add

from . import dispatch
from .validation import (
    LinearOperands,
    build_convrot_int8_operands,
    cast_dtype,
    is_convrot_int8,
    resolve_logical_dtype,
    validate_convrot_int8_ffn,
    validate_ffn,
)


@torch.library.custom_op("piper_kernels::convrot_int8_ffn", mutates_args=())
def convrot_int8_ffn_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation: str,
    chunk_rows: int,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run a bounded-workspace ConvRot INT8 GELU-tanh or SwiGLU FFN."""
    act, gate_up, down = build_convrot_int8_operands(
        gate_up_weight_qdata=gate_up_weight_qdata,
        gate_up_weight_scale=gate_up_weight_scale,
        gate_up_bias=gate_up_bias,
        gate_up_group_size=gate_up_group_size,
        down_weight_qdata=down_weight_qdata,
        down_weight_scale=down_weight_scale,
        down_bias=down_bias,
        down_group_size=down_group_size,
        activation_fn=activation,
        gate_up_input_scale=gate_up_input_scale,
        down_input_scale=down_input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    return dispatch.run_chunked_ffn(
        input,
        gate_up,
        down,
        act,
        chunk_rows,
        prepared_scale=prepared_scale,
        logical_dtype=logical_dtype,
    )


@convrot_int8_ffn_op.register_fake
def _convrot_int8_ffn_op_fake(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation: str,
    chunk_rows: int,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    act, gate_up, down = build_convrot_int8_operands(
        gate_up_weight_qdata=gate_up_weight_qdata,
        gate_up_weight_scale=gate_up_weight_scale,
        gate_up_bias=gate_up_bias,
        gate_up_group_size=gate_up_group_size,
        down_weight_qdata=down_weight_qdata,
        down_weight_scale=down_weight_scale,
        down_bias=down_bias,
        down_group_size=down_group_size,
        activation_fn=activation,
        gate_up_input_scale=gate_up_input_scale,
        down_input_scale=down_input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    resolved_dtype = resolve_logical_dtype(
        input, logical_dtype, has_prepared=prepared_scale is not None
    )
    output_features = validate_convrot_int8_ffn(
        input,
        gate_up,
        down,
        act,
        chunk_rows,
        prepared_scale=prepared_scale,
        logical_dtype=resolved_dtype,
    )[2]
    return input.new_empty((*input.shape[:-1], output_features), dtype=resolved_dtype)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_ffn_update_",
    mutates_args=("output",),
)
def convrot_int8_ffn_update_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation: str,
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
    prepared_scale: torch.Tensor | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    logical_dtype: torch.dtype | None = None,
) -> None:
    """Update ``output`` in place with a gated ConvRot INT8 FFN residual sum."""
    act, gate_up, down = build_convrot_int8_operands(
        gate_up_weight_qdata=gate_up_weight_qdata,
        gate_up_weight_scale=gate_up_weight_scale,
        gate_up_bias=gate_up_bias,
        gate_up_group_size=gate_up_group_size,
        down_weight_qdata=down_weight_qdata,
        down_weight_scale=down_weight_scale,
        down_bias=down_bias,
        down_group_size=down_group_size,
        activation_fn=activation,
        gate_up_input_scale=gate_up_input_scale,
        down_input_scale=down_input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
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
    dispatch.run_chunked_ffn(
        input,
        gate_up,
        down,
        act,
        chunk_rows,
        residual_add=residual_add,
        prepared_scale=prepared_scale,
        logical_dtype=logical_dtype,
    )


@convrot_int8_ffn_update_op.register_fake
def _convrot_int8_ffn_update_op_fake(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    gate_up_weight_scale: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    gate_up_group_size: int,
    down_weight_qdata: torch.Tensor,
    down_weight_scale: torch.Tensor,
    down_bias: torch.Tensor | None,
    down_group_size: int,
    activation: str,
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
    prepared_scale: torch.Tensor | None = None,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    logical_dtype: torch.dtype | None = None,
) -> None:
    act, gate_up, down = build_convrot_int8_operands(
        gate_up_weight_qdata=gate_up_weight_qdata,
        gate_up_weight_scale=gate_up_weight_scale,
        gate_up_bias=gate_up_bias,
        gate_up_group_size=gate_up_group_size,
        down_weight_qdata=down_weight_qdata,
        down_weight_scale=down_weight_scale,
        down_bias=down_bias,
        down_group_size=down_group_size,
        activation_fn=activation,
        gate_up_input_scale=gate_up_input_scale,
        down_input_scale=down_input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    resolved_dtype = resolve_logical_dtype(
        input, logical_dtype, has_prepared=prepared_scale is not None
    )
    output_features = validate_convrot_int8_ffn(
        input,
        gate_up,
        down,
        act,
        chunk_rows,
        prepared_scale=prepared_scale,
        logical_dtype=resolved_dtype,
    )[2]
    residual_add = ResidualAdd.from_update(
        output,
        base,
        update_gate,
        ffn_gate,
        gate_indices,
        python_indexing,
        name="ConvRot INT8 FFN",
    )
    validate_residual_add(input, residual_add, output_features, dtype=resolved_dtype)


def _call_convrot_int8_ffn_compiled(
    contiguous_input: torch.Tensor,
    gate_up: LinearOperands,
    down: LinearOperands,
    activation_spec: ActivationSpec,
    chunk_rows: int,
    prepared_scale: torch.Tensor | None,
    logical_dtype: torch.dtype | None,
) -> torch.Tensor:
    assert activation_spec.activation_fn is not None
    return convrot_int8_ffn_op(
        contiguous_input,
        gate_up.weight_qdata,
        gate_up.weight_scale,
        gate_up.bias,
        gate_up.group_size,
        down.weight_qdata,
        down.weight_scale,
        down.bias,
        down.group_size,
        activation_spec.activation_fn,
        chunk_rows,
        gate_up.input_scale,
        down.input_scale,
        activation_spec.up_first,
        prepared_scale,
        activation_spec.gate_bound,
        activation_spec.up_bound,
        activation_spec.gate_alpha,
        activation_spec.up_bias,
        logical_dtype,
    )


def _call_convrot_int8_ffn_update_compiled(
    contiguous_input: torch.Tensor,
    gate_up: LinearOperands,
    down: LinearOperands,
    activation_spec: ActivationSpec,
    target: torch.Tensor,
    fused: ResidualAdd,
    chunk_rows: int,
    prepared_scale: torch.Tensor | None,
    logical_dtype: torch.dtype | None,
) -> None:
    assert activation_spec.activation_fn is not None
    convrot_int8_ffn_update_op(
        contiguous_input,
        gate_up.weight_qdata,
        gate_up.weight_scale,
        gate_up.bias,
        gate_up.group_size,
        down.weight_qdata,
        down.weight_scale,
        down.bias,
        down.group_size,
        activation_spec.activation_fn,
        target,
        fused.gate,
        fused.gate_indices,
        fused.python_indexing,
        chunk_rows,
        None,
        None,
        gate_up.input_scale,
        down.input_scale,
        activation_spec.up_first,
        prepared_scale,
        activation_spec.gate_bound,
        activation_spec.up_bound,
        activation_spec.gate_alpha,
        activation_spec.up_bias,
        logical_dtype,
    )


def ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation: InputActivation = "swiglu",
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """Run a dense, quantized, or mixed-format feed-forward network with fused ``gate_up``.

    ``input`` may be a dense floating-point tensor or a :class:`PreparedActivation`
    (from ``piper_kernels.ops.prepare_input`` or a ``prepare_for=`` producer) matching
    ``gate_up_weight``, enabling reuse of one prepared activation snapshot across sibling
    projections, shared experts, and MoE waves.

    Supports dense floating-point weights (with autograd when ``out=None``),
    ``ConvRotInt8Tensor``, and ``ConvRotTrellisTensor``, including mixed
    ``gate_up`` / ``down`` combinations.

    For ``activation="swiglu"`` (default), ``gate_up_weight`` has shape
    ``[2 * I, H]``, ordered as ``[gate | up]`` when ``up_first=False`` (default)
    or ``[up | gate]`` when ``up_first=True``. Optional SwiGLU parameters apply
    in FP32: ``gate_bound`` caps ``gate = min(gate, gate_bound)``, ``up_bound``
    clamps ``up = clamp(up, -up_bound, up_bound)``, ``gate_alpha`` scales the
    sigmoid slope (default ``1.0``), and ``up_bias`` adds a constant offset to
    ``up`` (default ``0.0``), evaluating
    ``(up + up_bias) * (gate * sigmoid(gate_alpha * gate))`` (e.g.
    ``gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0`` for
    GPT-OSS / MAGI-2 SwiGLU). For ``activation="gelu_tanh"``,
    ``gate_up_weight`` has shape ``[I, H]``.

    When ``residual`` is provided, returns ``residual + ffn(input)`` (or
    ``residual + residual_gate * ffn(input)``, optionally indexed per flattened row
    via ``residual_gate_indices``). Pass ``out=residual`` to update ``residual`` in
    place without allocating a full output buffer.
    """
    spec = validate_ffn(
        input,
        gate_up_weight,
        down_weight,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        activation_fn=activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
    )
    dispatch.require_quantized_ffn_backend(spec.device_tensor, gate_up_weight, down_weight)

    is_empty = (isinstance(spec.rows, int) and spec.rows == 0) or (
        isinstance(spec.out_features, int) and spec.out_features == 0
    )
    if not spec.requires_grad and (spec.is_meta_or_fake or is_empty):
        return (
            out
            if out is not None
            else spec.device_tensor.new_empty(
                (*spec.leading_shape, spec.out_features), dtype=spec.input_dtype
            )
        )

    effective_input: torch.Tensor | PreparedActivation = (
        input if isinstance(input, PreparedActivation) else cast_dtype(input, spec.input_dtype)
    )
    converted_gu = cast_dtype(gate_up_weight, spec.gu_dtype)
    converted_down = cast_dtype(down_weight, spec.down_dtype)
    converted_gu_bias = (
        None
        if gate_up_bias is None
        else cast_dtype(
            gate_up_bias,
            spec.gu_bias_dtype if spec.gu_bias_dtype is not None else gate_up_bias.dtype,
        )
    )
    converted_down_bias = (
        None
        if down_bias is None
        else cast_dtype(
            down_bias,
            spec.down_bias_dtype if spec.down_bias_dtype is not None else down_bias.dtype,
        )
    )

    (
        effective_input,
        converted_gu_bias,
        converted_down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
    ) = dispatch.protect_aliased_operands(
        out,
        input=effective_input,
        gate_up_bias=converted_gu_bias,
        down_bias=converted_down_bias,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
    )

    device_tensor = (
        effective_input.data if isinstance(effective_input, PreparedActivation) else effective_input
    )
    if dispatch.can_use_convrot_int8_fast_path(device_tensor, converted_gu, converted_down):
        assert is_convrot_int8(converted_gu)
        assert is_convrot_int8(converted_down)
        return dispatch.run_convrot_int8_fast_path(
            effective_input,
            converted_gu,
            converted_down,
            converted_gu_bias,
            converted_down_bias,
            spec=spec,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            chunk_rows=chunk_rows,
            compiled_plain=_call_convrot_int8_ffn_compiled,
            compiled_update=_call_convrot_int8_ffn_update_compiled,
        )

    return dispatch.run_generic_ffn(
        effective_input,
        converted_gu,
        converted_down,
        converted_gu_bias,
        converted_down_bias,
        spec=spec,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
    )


__all__ = [
    "convrot_int8_ffn_op",
    "convrot_int8_ffn_update_op",
    "ffn",
]
