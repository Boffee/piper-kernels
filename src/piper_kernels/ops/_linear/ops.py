"""Public front doors and ``custom_op`` registrations for linear operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    parse_activation,
)
from piper_kernels._norm.validation import Norm, NormGateType
from piper_kernels._validation import is_unfused_linear_inputs, reject_autograd
from piper_kernels.collectives import CollectiveMailbox
from piper_kernels.weights._dispatch import QuantizedWeight

from . import _norm_dispatch as norm_dispatch
from . import _prepare_dispatch as prepare_dispatch
from . import dispatch
from ._common import (
    autocast_effective_dtype,
    cast_for_autocast,
    linear_autocast_dtype,
)
from .validation import (
    LinearProjectionSpec,
    ValidatedProjectionSpec,
    check_norm_options,
    normalize_projection,
    parse_norm_spec,
    validate_input_metadata,
    validate_multi_linear,
    validate_prepare_metadata,
    validate_prepared_linear_operands,
    validate_projection_siblings,
    validate_stacked_prepare_weight,
    validate_supported_weight,
    validate_weight_contract,
)


@torch.library.custom_op("piper_kernels::linear_projections", mutates_args=())
def unquantized_linear_projections(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    """Execute sibling floating-point linear projections via fused small-batch GEMV or BLAS."""
    reject_autograd(input, *weights, *biases, operator="linear_projections")
    validate_multi_linear(input, weights, biases)
    return dispatch.dispatch_unquantized_linear_projections(input, weights, biases)


@unquantized_linear_projections.register_fake
def _unquantized_linear_projections_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    reject_autograd(input, *weights, *biases, operator="linear_projections")
    validate_multi_linear(input, weights, biases)
    leading = input.shape[:-1]
    return [input.new_empty((*leading, w.shape[0])) for w in weights]


def prepare_input(  # noqa: PLR0913 - public input-preparation signature
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    *,
    activation: Activation | None = None,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    norm: Norm | None = None,
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> PreparedActivation:
    """Prepare ``input`` once for reuse across compatible linear, FFN, and MoE operators.

    Supports unquantized floating-point 2-D and 3-D weights, ``ConvRotInt8Tensor``
    (2-D and 3-D), and ``ConvRotTrellisTensor`` (2-D and 3-D). 2-D and 3-D
    ``ConvRotTrellisTensor`` weights always emit the exact same rotated INT8
    snapshot as dynamic ``ConvRotInt8Tensor`` with matching ``group_size``,
    enabling a single preparation pass to feed sibling projections, dense FFNs,
    and routed MoE experts.

    When ``residual`` and/or ``norm`` (:meth:`Norm.rms` or :meth:`Norm.layer`,
    optionally chained with :meth:`Norm.gated` or :meth:`Norm.modulated`) is
    provided (mutually exclusive with ``activation`` and ``input_gate``), applies
    optional in-place FP32-accumulated residual addition
    (``residual = (residual + input).to(residual.dtype)``, or
    ``residual = (residual + input_norm(input)).to(residual.dtype)`` when an
    ungated, unmodulated ``input_norm`` is also supplied for sandwich norm)
    and optional generalized normalization before encoding the snapshot.
    Alternatively, optional ``input_gate`` (mutually exclusive with ``norm`` and
    ``activation``) applies ungated ``x * sigmoid(input_gate)``
    (``input_gate_type="sigmoid"``) or ``x * silu(input_gate)``
    (``input_gate_type="silu"``) in FP32 (or FP64 for FP64 unquantized inputs) right
    before encoding, supporting elementwise ``[..., K]`` or per-group scalar
    broadcast ``[..., G]`` (where ``K % G == 0``) gates in a single fused
    ``ConvRot + INT8`` pass on GPU.
    The ``weight`` / ``bias`` passed to :meth:`Norm.rms` or :meth:`Norm.layer` may
    be 1-D ``[H]`` or grouped 2-D ``[G, H]``; grouped affine parameters normalize
    each group independently over ``H`` and compose with both per-group ``[out, H]``
    and flattened ``[out, G * H]`` weights (accepting ``[..., G, H]`` or flattened
    ``[..., G * H]`` inputs). Optional ``norm_out`` (requires ``norm``) writes the
    pre-rotation normalized (and gated/modulated) hidden state into caller-owned
    storage (e.g. to feed an MoE router or Hyper-Connections gate mix while reusing
    the rotated INT8 snapshot for projections/experts). ``residual`` and ``norm_out``
    must have no internal element aliasing and must not overlap weights, biases,
    norm affine/gate/modulation tensors, each other, or partial views of ``input``
    (an identical full alias with ``input`` is allowed; validated eagerly, caller
    precondition under ``torch.compile``). When ``mailbox`` (a
    :class:`~piper_kernels.collectives.CollectiveMailbox`) is provided, performs an
    FP32-accumulated SUM ``all_reduce`` across ranks before input_norm/residual/norm/encoding;
    for decode shapes fitting one mailbox slot with ``rows <= mailbox.specs.max_blocks``
    and ``hidden_dim <= 8192``, ``all_reduce (+ input_norm + residual_add) (+ norm)
    (+ norm_out) + ConvRot + INT8 quantize`` runs as a single fused Triton kernel.
    """
    is_unfused_linear_inputs()
    validated_input = validate_input_metadata(input, "prepare_input")
    validated_activation = parse_activation(activation, name="prepare_input")
    has_norm_or_residual, resolved_norm, resolved_input_norm = check_norm_options(
        activation=validated_activation,
        residual=residual,
        input_norm=input_norm,
        norm=norm,
        norm_out=norm_out,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
        operator="prepare_input",
    )
    is_stacked = isinstance(weight, torch.Tensor) and weight.ndim == 3
    if is_stacked:
        if validated_activation is not None:
            raise ValueError("MoE input preparation does not support activation")
        validate_stacked_prepare_weight(weight)
    else:
        weight = validate_supported_weight(weight)
    autocast_dtype = None if is_stacked else linear_autocast_dtype(validated_input)
    input_dtype = autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    if (
        residual is not None or norm_out is not None or mailbox is not None
    ) and input_dtype is not validated_input.dtype:
        raise ValueError(
            "residual, norm_out, and mailbox cannot be used when autocast casts input from "
            f"{validated_input.dtype} to {input_dtype}"
        )
    weight_dtype = autocast_effective_dtype(weight, validated_input.device.type, autocast_dtype)
    norm_affine = None if resolved_norm is None else resolved_norm._affine_ref
    in_features, leading_shape, grouped_in_row, flatten_groups = validate_prepare_metadata(
        validated_input,
        weight,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        activation=validated_activation,
        norm_weight=norm_affine,
        min_leading_dims=1 if is_stacked else 0,
    )
    if not is_stacked:
        validate_weight_contract(
            validated_input.device,
            weight,
            None,
            weight_dtype=weight_dtype,
        )
    converted_input = cast_for_autocast(validated_input, input_dtype)
    norm_spec = (
        parse_norm_spec(
            converted_input,
            residual=residual,
            input_norm=resolved_input_norm,
            norm=resolved_norm,
            norm_out=norm_out,
            input_gate=input_gate,
            input_gate_type=input_gate_type,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
            reject_autograd=(
                is_stacked
                or isinstance(weight, QuantizedWeight)
                or residual is not None
                or norm_out is not None
                or mailbox is not None
            ),
            operator="MoE input preparation" if is_stacked else "prepare_input",
        )
        if has_norm_or_residual
        else None
    )
    collective_spec = norm_dispatch.parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    converted_weight = weight if is_stacked else cast_for_autocast(weight, weight_dtype)
    return prepare_dispatch.prepare_validated_input(
        converted_input,
        converted_weight,
        leading_shape,
        in_features,
        validated_activation,
        norm_spec,
        collective_spec,
        isolate_snapshot=True,
    )


def linear(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``weight`` (and optional ``bias``) to a tensor or :class:`PreparedActivation`."""
    is_unfused_linear_inputs()
    if isinstance(input, PreparedActivation):
        weight, weight_dtype, bias, bias_dtype = validate_prepared_linear_operands(
            input, weight, bias
        )
        converted_weight = cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if converted_bias is None or not isinstance(converted_weight, QuantizedWeight)
            else converted_bias.contiguous()
        )
        return dispatch.execute_validated_linear_prepared(input, converted_weight, canonical_bias)
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError(
            f"Expected unquantized torch.Tensor or PreparedActivation, got {type(input).__name__}"
        )
    return F.linear(input, weight, bias)


def _run_prepared_linear_projections(
    prepared: PreparedActivation,
    projections: Sequence[LinearProjectionSpec],
) -> tuple[torch.Tensor, ...]:
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    normalized = [normalize_projection(spec) for spec in projections]
    validated_specs: list[ValidatedProjectionSpec] = []
    any_quantized = False
    for weight, bias in normalized:
        if isinstance(weight, QuantizedWeight):
            any_quantized = True
        v_weight, weight_dtype, v_bias, bias_dtype = validate_prepared_linear_operands(
            prepared, weight, bias
        )
        validated_specs.append((v_weight, weight_dtype, v_bias, bias_dtype, prepared.in_features))
    if any_quantized:
        prepare_dispatch.require_quantized_linear_device(prepared.data)
    if not normalized:
        return ()
    prepared_specs, _ = prepare_dispatch.convert_projection_specs(validated_specs)
    prepared_per_spec = [(0, prepared) for _ in prepared_specs]
    return dispatch.execute_batched_projections(
        prepared_specs,
        prepared_per_spec,
        run_unquantized_projections=unquantized_linear_projections,
    )


def linear_projections(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    projections: Sequence[LinearProjectionSpec],
    *,
    activation: Activation | None = None,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    norm: Norm | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run multiple sibling linear projections sharing ``input`` with shared preparation.

    ``input`` may be an unquantized floating-point tensor or an already-prepared
    :class:`PreparedActivation` (mutually exclusive with ``activation``,
    ``residual``, ``input_norm``, ``norm``, ``input_gate``, and ``mailbox``).
    Each element of ``projections`` is either a 2-D weight tensor or a
    ``(weight, bias)`` tuple. Sibling weights sharing the same preparation contract
    (including mixed ``ConvRotInt8Tensor`` and ``ConvRotTrellisTensor`` weights with
    matching ``group_size``) share a single input preparation call.

    Optional ``residual``, ``input_norm`` (ungated, unmodulated :meth:`Norm.rms` or
    :meth:`Norm.layer` requiring ``residual`` for sandwich norm), ``norm``
    (:meth:`Norm.rms` or :meth:`Norm.layer`, including grouped 2-D ``[G, H]``,
    :meth:`Norm.gated`, and :meth:`Norm.modulated`), ``input_gate`` /
    ``input_gate_type``, and ``mailbox`` / ``collective_timeout_ns`` arguments follow
    the same contract as :func:`prepare_input` (including disjoint ``residual``
    storage from sibling weights, biases, and ``input_gate``): when all siblings share
    one preparation descriptor, ``(all_reduce +) (input_norm + residual_add +)
    (norm | input_gate)`` fuses directly into that single preparation pass; when
    siblings span multiple preparation formats, the collective, input norm, residual
    update, and norm/gate still run once (fusing ``norm_out`` into the first
    ``ConvRot`` preparation pass whenever ``norm`` is active) so neither ``mailbox``
    nor ``residual`` is ever applied twice.
    """
    is_unfused_linear_inputs()
    if isinstance(input, PreparedActivation):
        if any(
            opt is not None
            for opt in (
                activation,
                residual,
                input_norm,
                norm,
                input_gate,
                mailbox,
                collective_timeout_ns,
            )
        ):
            raise ValueError(
                "Cannot combine PreparedActivation input with activation, "
                "residual, input_norm, norm, input_gate, or mailbox options"
            )
        return _run_prepared_linear_projections(input, projections)
    validated_input = validate_input_metadata(input, "linear_projections")
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    validated_activation = parse_activation(activation, name="linear_projections")
    has_norm_or_residual, resolved_norm, resolved_input_norm = check_norm_options(
        activation=validated_activation,
        residual=residual,
        input_norm=input_norm,
        norm=norm,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
        operator="linear_projections",
    )
    normalized = [normalize_projection(spec) for spec in projections]
    autocast_dtype = linear_autocast_dtype(validated_input)
    input_dtype = autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    if (residual is not None or mailbox is not None) and input_dtype is not validated_input.dtype:
        raise ValueError(
            "residual and mailbox cannot be used when autocast casts input from "
            f"{validated_input.dtype} to {input_dtype}"
        )

    # Validate all sibling metadata up front before mutating, allocating, or casting any tensor.
    norm_affine = None if resolved_norm is None else resolved_norm._affine_ref
    validated_specs, any_quantized, leading_shape, grouped_in_row, flatten_groups = (
        validate_projection_siblings(
            validated_input,
            normalized,
            autocast_dtype=autocast_dtype,
            input_dtype=input_dtype,
            activation=validated_activation,
            norm_weight=norm_affine,
        )
    )
    converted_input = cast_for_autocast(validated_input, input_dtype)
    norm_spec = (
        parse_norm_spec(
            converted_input,
            residual=residual,
            input_norm=resolved_input_norm,
            norm=resolved_norm,
            input_gate=input_gate,
            input_gate_type=input_gate_type,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
            reject_autograd=any_quantized or residual is not None or mailbox is not None,
            operator="linear_projections",
        )
        if has_norm_or_residual
        else None
    )
    collective_spec = norm_dispatch.parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    if any_quantized:
        prepare_dispatch.require_quantized_linear_device(validated_input)
    if not normalized:
        if collective_spec is not None or (
            norm_spec is not None and norm_spec.residual is not None
        ):
            norm_dispatch.apply_collective_norm_or_residual(
                converted_input, collective_spec, norm_spec, residual_only=True
            )
        return ()

    warmup_only = collective_spec is not None and collective_spec.mailbox._is_warmup_only()
    prepared_specs, num_unique_descriptors = prepare_dispatch.convert_projection_specs(
        validated_specs, warmup_only=warmup_only
    )
    prepared_per_spec = prepare_dispatch.prepare_projection_inputs(
        converted_input,
        prepared_specs,
        num_unique_descriptors,
        leading_shape,
        validated_activation,
        norm_spec,
        collective_spec,
        warmup_only=warmup_only,
    )
    if warmup_only:
        return tuple(
            torch.empty(
                (*leading_shape, w.shape[0]),
                dtype=w.dtype,
                device=converted_input.device,
            )
            for w, _, _, _ in prepared_specs
        )
    return dispatch.execute_batched_projections(
        prepared_specs,
        prepared_per_spec,
        run_unquantized_projections=unquantized_linear_projections,
    )


__all__ = [
    "LinearProjectionSpec",
    "PreparedActivation",
    "linear",
    "linear_projections",
    "prepare_input",
    "unquantized_linear_projections",
]
