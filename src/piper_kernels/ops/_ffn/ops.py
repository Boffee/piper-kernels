"""Public ``ffn`` front door and ``piper_kernels::convrot_int8_ffn*`` custom ops."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels._input_activations import (
    DEFAULT_SWIGLU_ACTIVATION,
    Activation,
    PreparedActivation,
)
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import (
    ResidualAdd,
    apply_optional_residual,
    build_fused_residual,
    can_use_fused_residual,
    prepare_residual_target,
    validate_residual_add,
)
from piper_kernels._validation import is_unfused_linear_inputs
from piper_kernels.ops._linear.ops import prepare_input
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import dispatch
from .validation import (
    LinearOperands,
    ValidatedFfn,
    build_convrot_int8_operands,
    cast_dtype,
    cast_optional_dtype,
    is_convrot_int8,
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
    workspace_bytes: int | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    act_params: Sequence[float] | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run a bounded-workspace ConvRot INT8 GELU, GELU-tanh, ReLU², or SwiGLU FFN."""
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
        act_params=act_params,
    )
    return dispatch.run_chunked_ffn(
        input,
        gate_up,
        down,
        act,
        workspace_bytes,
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
    workspace_bytes: int | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    act_params: Sequence[float] | None = None,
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
        act_params=act_params,
    )
    _, _, output_features, resolved_dtype = validate_convrot_int8_ffn(
        input,
        gate_up,
        down,
        act,
        workspace_bytes,
        prepared_scale=prepared_scale,
        logical_dtype=logical_dtype,
    )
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
    workspace_bytes: int | None = None,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    act_params: Sequence[float] | None = None,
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
        act_params=act_params,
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
        workspace_bytes,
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
    workspace_bytes: int | None = None,
    base: torch.Tensor | None = None,
    update_gate: torch.Tensor | None = None,
    gate_up_input_scale: torch.Tensor | None = None,
    down_input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    prepared_scale: torch.Tensor | None = None,
    act_params: Sequence[float] | None = None,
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
        act_params=act_params,
    )
    _, _, output_features, resolved_dtype = validate_convrot_int8_ffn(
        input,
        gate_up,
        down,
        act,
        workspace_bytes,
        prepared_scale=prepared_scale,
        logical_dtype=logical_dtype,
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
    validate_residual_add(input, residual_add, output_features, dtype=resolved_dtype)


def _run_convrot_int8_fast_path(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up: ConvRotInt8Tensor,
    down: ConvRotInt8Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    *,
    spec: ValidatedFfn,
    norm: Norm | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    workspace_bytes: int | None,
) -> torch.Tensor:
    """Execute a ConvRot INT8 FFN via custom_op (compiling) or eager bounded chunks."""
    act = spec.activation
    is_compiling = torch.compiler.is_compiling()
    effective_input: torch.Tensor | PreparedActivation = input
    effective_norm = norm
    if is_compiling and effective_norm is not None:
        assert not isinstance(effective_input, PreparedActivation)
        effective_input = prepare_input(effective_input.contiguous(), gate_up, norm=effective_norm)
        effective_norm = None

    if isinstance(effective_input, PreparedActivation):
        assert effective_input.scale is not None
        contiguous_input = effective_input.data.contiguous()
        prepared_scale: torch.Tensor | None = effective_input.scale
        op_logical_dtype: torch.dtype | None = spec.input_dtype
    else:
        contiguous_input = effective_input.contiguous()
        if spec.flatten_groups:
            contiguous_input = contiguous_input.flatten(-2)
            if effective_norm is not None and effective_norm._gate is not None:
                effective_norm = effective_norm._with_gate(effective_norm._gate.flatten(-2))
        prepared_scale = None
        op_logical_dtype = None
    pre_norm = None if effective_norm is None else (effective_norm, spec.grouped_in_row)

    gu_operands = LinearOperands(
        gate_up.qdata,
        gate_up.scale,
        None if gate_up_bias is None else gate_up_bias.contiguous(),
        gate_up.group_size,
        gate_up.act_per_tensor_scale,
    )
    down_operands = LinearOperands(
        down.qdata,
        down.scale,
        None if down_bias is None else down_bias.contiguous(),
        down.group_size,
        down.act_per_tensor_scale,
    )
    shared_prefix = (
        contiguous_input,
        gu_operands.weight_qdata,
        gu_operands.weight_scale,
        gu_operands.bias,
        gu_operands.group_size,
        down_operands.weight_qdata,
        down_operands.weight_scale,
        down_operands.bias,
        down_operands.group_size,
        act.name,
    )
    shared_suffix = (
        gu_operands.input_scale,
        down_operands.input_scale,
        act._up_first,
        prepared_scale,
        act._pack_op_params(),
        op_logical_dtype,
    )

    if residual is not None and can_use_fused_residual(
        leading_shape=spec.leading_shape,
        out_features=spec.out_features,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        out=out,
    ):
        validate_convrot_int8_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            act,
            workspace_bytes,
            prepared_scale=prepared_scale,
            logical_dtype=spec.input_dtype,
        )
        target = prepare_residual_target(residual, out)
        fused_residual = build_fused_residual(
            target=target,
            leading_shape=spec.leading_shape,
            rows=spec.rows,
            out_features=spec.out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        assert fused_residual is not None
        validate_residual_add(
            contiguous_input, fused_residual, spec.out_features, dtype=spec.input_dtype
        )
        if is_compiling:
            convrot_int8_ffn_update_op(
                *shared_prefix,
                target,
                fused_residual.gate,
                fused_residual.gate_indices,
                fused_residual.python_indexing,
                workspace_bytes,
                None,
                None,
                *shared_suffix,
            )
        else:
            dispatch.run_chunked_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                act,
                workspace_bytes,
                pre_norm=pre_norm,
                residual_add=fused_residual,
                prepared_scale=prepared_scale,
                logical_dtype=op_logical_dtype,
            )
        return target

    direct_out = residual is None and not is_compiling and out is not None and out.is_contiguous()
    if is_compiling:
        projected = convrot_int8_ffn_op(*shared_prefix, workspace_bytes, *shared_suffix)
    else:
        projected = dispatch.run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            act,
            workspace_bytes,
            pre_norm=pre_norm,
            out=out if direct_out else None,
            prepared_scale=prepared_scale,
            logical_dtype=op_logical_dtype,
        )
    if direct_out:
        return projected
    return apply_optional_residual(
        projected,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )


def ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation: Activation = DEFAULT_SWIGLU_ACTIVATION,
    norm: Norm | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    workspace_bytes: int | None = None,
) -> torch.Tensor:
    """Run an unquantized, quantized, or mixed-format feed-forward network with fused ``gate_up``.

    ``input`` may be an unquantized floating-point tensor or a :class:`PreparedActivation`
    (from ``piper_kernels.ops.prepare_input`` or a ``prepare_for=`` producer) matching
    ``gate_up_weight``, enabling reuse of one prepared activation snapshot across sibling
    projections, shared experts, and MoE waves.

    Supports unquantized floating-point weights (with autograd when ``out=None``),
    ``ConvRotInt8Tensor``, and ``ConvRotTrellisTensor``, including mixed
    ``gate_up`` / ``down`` combinations.

    ``activation`` is an :class:`Activation` configuration (default
    ``Activation.swiglu()``). For gated activations (``Activation.swiglu(...)``),
    ``gate_up_weight`` has shape ``[2 * I, H]`` ordered as ``[gate | up]`` by
    default or ``[up | gate]`` when ``up_first=True``. For non-gated activations
    (``Activation.gelu(...)``, ``Activation.gelu_tanh(...)``, ``Activation.relu2(...)``),
    ``gate_up_weight`` has shape ``[I, H]``.

    Optional ``norm`` (:meth:`Norm.rms` or :meth:`Norm.layer`, including 2-D grouped
    ``[G, D]`` parameters accepting ``[..., G, D]`` or flattened ``[..., G * D]``
    inputs, :meth:`Norm.gated`, and :meth:`Norm.modulated` for AdaLN/FiLM; mutually
    exclusive with :class:`PreparedActivation`) normalizes ``input`` before ``gate_up``.
    On GPU, ``norm`` fuses directly into per-chunk ``ConvRot + INT8`` input preparation
    so eager and CUDA-Graph execution never materializes a full-sequence normalized
    activation buffer (under ``torch.compile``, fuses once via ``prepare_input``).

    When ``residual`` is provided, returns ``residual + ffn(input)`` (or
    ``residual + residual_gate * ffn(input)``, optionally indexed per flattened row
    via ``residual_gate_indices``). Pass ``out=residual`` to update ``residual`` in
    place without allocating a full output buffer.

    ``workspace_bytes`` sets an optional positive soft byte cap on ephemeral per-chunk
    scratch buffers (default 512 MiB; clamped to at least one row or per-group tuple;
    excludes caller inputs and the returned output tensor).
    """
    spec = validate_ffn(
        input,
        gate_up_weight,
        down_weight,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        activation=activation,
        norm=norm,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        workspace_bytes=workspace_bytes,
    )
    dispatch.require_ffn_gpu_backend(
        spec.device_tensor,
        gate_up_weight,
        down_weight,
        has_norm=spec.norm is not None,
        requires_grad=spec.requires_grad,
    )

    is_unfused_linear_inputs()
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
    converted_gu_bias = cast_optional_dtype(gate_up_bias, spec.gu_bias_dtype)
    converted_down_bias = cast_optional_dtype(down_bias, spec.down_bias_dtype)

    (
        effective_input,
        effective_norm,
        converted_gu_bias,
        converted_down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
    ) = dispatch.protect_aliased_operands(
        out,
        input=effective_input,
        norm=spec.norm,
        flatten_groups=spec.flatten_groups,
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
        return _run_convrot_int8_fast_path(
            effective_input,
            converted_gu,
            converted_down,
            converted_gu_bias,
            converted_down_bias,
            spec=spec,
            norm=effective_norm,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            workspace_bytes=workspace_bytes,
        )

    return dispatch.run_generic_ffn(
        effective_input,
        converted_gu,
        converted_down,
        converted_gu_bias,
        converted_down_bias,
        spec=spec,
        norm=effective_norm,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        workspace_bytes=workspace_bytes,
    )


__all__ = [
    "convrot_int8_ffn_op",
    "convrot_int8_ffn_update_op",
    "ffn",
]
