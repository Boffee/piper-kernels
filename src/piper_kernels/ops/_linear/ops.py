"""Public front doors and ``custom_op`` registrations for linear operators."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    InputActivation,
    PreparedActivation,
    validate_activation_spec,
)
from piper_kernels._rms_norm import NormGateType
from piper_kernels._validation import reject_autograd
from piper_kernels.collectives import CollectiveMailbox
from piper_kernels.weights._dispatch import QuantizedWeight

from . import dispatch
from ._dispatch import linear_autocast_dtype
from .validation import (
    LinearProjectionSpec,
    NormSpec,
    ValidatedProjectionSpec,
    autocast_effective_dtype,
    cast_for_autocast,
    check_norm_options,
    normalize_projection,
    parse_collective_spec,
    parse_norm_spec,
    validate_input_metadata,
    validate_multi_linear,
    validate_prepare_metadata,
    validate_prepared_compatibility,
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
    leading = input.shape[:-1]
    if input.device.type == "meta":
        return [input.new_empty((*leading, w.shape[0])) for w in weights]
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


def prepare_input(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    *,
    activation: InputActivation | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> PreparedActivation:
    """Prepare ``input`` once for reuse across compatible linear, FFN, and MoE operators.

    Supports dense floating-point 2-D and 3-D weights, ``ConvRotInt8Tensor``
    (2-D and 3-D), and ``ConvRotTrellisTensor`` (2-D and 3-D). 2-D and 3-D
    ``ConvRotTrellisTensor`` weights always emit the exact same rotated INT8
    snapshot as dynamic ``ConvRotInt8Tensor`` with matching ``group_size``,
    enabling a single preparation pass to feed sibling projections, dense FFNs,
    and routed MoE experts.

    When ``residual`` and/or any ``norm_*`` option (``norm_weight``, ``norm_eps``,
    ``norm_weight_offset``, ``norm_gate``) is provided (mutually exclusive with
    ``activation``/``up_first`` and ``input_gate``), applies optional in-place
    FP32-accumulated residual addition (``residual = (residual + input).to(residual.dtype)``,
    inference-only) and optional generalized RMSNorm before encoding the snapshot.
    Alternatively, optional ``input_gate`` (mutually exclusive with ``norm_*`` and
    ``activation``/``up_first``) applies ungated ``x * sigmoid(input_gate)``
    (``input_gate_type="sigmoid"``) or ``x * silu(input_gate)``
    (``input_gate_type="silu"``) in FP32 (or FP64 for FP64 dense inputs) right
    before encoding, supporting elementwise ``[..., K]`` or per-group scalar
    broadcast ``[..., G]`` (where ``K % G == 0``) gates in a single fused
    ``ConvRot + INT8`` pass on GPU.
    ``norm_weight`` may be 1-D ``[H]`` or grouped 2-D ``[G, H]``; grouped weights
    normalize each group independently over ``H`` and compose with both per-group
    ``[out, H]`` and flattened ``[out, G * H]`` weights (accepting ``[..., G, H]``
    or flattened ``[..., G * H]`` inputs). Optional ``norm_out`` (requires at least
    one ``norm_*`` option) writes the pre-rotation normalized hidden state into
    caller-owned storage (e.g. to feed an MoE router or Hyper-Connections gate mix
    while reusing the rotated INT8 snapshot for projections/experts). When ``mailbox``
    (a :class:`~piper_kernels.collectives.CollectiveMailbox`) is provided, performs an
    FP32-accumulated SUM ``all_reduce`` across ranks before residual/norm/encoding;
    for decode shapes fitting one mailbox slot with ``rows <= mailbox.specs.max_blocks``
    and ``hidden_dim <= 8192``, ``all_reduce (+ residual_add) (+ rms_norm) (+ norm_out)
    + ConvRot + INT8 quantize`` runs as a single fused Triton kernel.
    """
    validated_input = validate_input_metadata(input, "prepare_input")
    activation_spec = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    has_norm_or_residual, _ = check_norm_options(
        activation_fn=activation_spec.activation_fn,
        up_first=activation_spec.up_first,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        norm_out=norm_out,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
    )
    is_stacked = isinstance(weight, torch.Tensor) and weight.ndim == 3
    if is_stacked:
        if activation_spec.activation_fn is not None:
            raise ValueError("MoE input preparation does not support activation")
        if activation_spec.up_first:
            raise ValueError("MoE input preparation does not support up_first=True")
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
    in_features, leading_shape, grouped_in_row, flatten_groups = validate_prepare_metadata(
        validated_input,
        weight,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        activation_fn=activation_spec.activation_fn,
        norm_weight=norm_weight,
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
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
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
    collective_spec = parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    converted_weight = weight if is_stacked else cast_for_autocast(weight, weight_dtype)
    return dispatch.prepare_validated_input(
        converted_input,
        converted_weight,
        leading_shape,
        in_features,
        activation_spec,
        norm_spec,
        collective_spec,
    )


def linear(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``weight`` (and optional ``bias``) to a dense tensor or :class:`PreparedActivation`."""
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
            f"Expected dense torch.Tensor or PreparedActivation, got {type(input).__name__}"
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
        dispatch.require_quantized_linear_device(prepared.data)
    if not normalized:
        return ()
    prepared_specs, _ = dispatch.convert_projection_specs(validated_specs)
    prepared_per_spec = [(0, prepared) for _ in prepared_specs]
    return dispatch.execute_batched_projections(
        prepared_specs,
        prepared_per_spec,
        run_unquantized_projections=unquantized_linear_projections,
    )


def linear_projections(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    projections: Sequence[LinearProjectionSpec],
    *,
    activation: InputActivation | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    mailbox: CollectiveMailbox | None = None,
    collective_timeout_ns: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run multiple sibling linear projections sharing ``input`` with shared preparation.

    ``input`` may be a dense floating-point tensor or an already-prepared
    :class:`PreparedActivation` (mutually exclusive with ``activation``,
    ``up_first``, ``residual``, ``norm_*``, ``input_gate``, and ``mailbox``).
    Each element of ``projections`` is either a 2-D weight tensor or a
    ``(weight, bias)`` tuple. Sibling weights sharing the same preparation contract
    (including mixed ``ConvRotInt8Tensor`` and ``ConvRotTrellisTensor`` weights with
    matching ``group_size``) share a single input preparation call.

    Optional ``residual``, ``norm_*`` (including grouped 2-D ``norm_weight: [G, H]``),
    ``input_gate`` / ``input_gate_type``, and ``mailbox`` / ``collective_timeout_ns``
    arguments follow the same contract as :func:`prepare_input` (including disjoint
    ``residual`` storage from sibling weights, biases, and ``input_gate``): when all
    siblings share one preparation descriptor, ``(all_reduce +) (residual_add +)
    (rms_norm | input_gate)`` fuses directly into that single preparation pass; when
    siblings span multiple preparation formats, the collective, residual update, and
    norm/gate still run once (fusing ``norm_out`` into the first ``ConvRot``
    preparation pass whenever ``norm_*`` is active) so neither ``mailbox`` nor
    ``residual`` is ever applied twice.
    """
    if isinstance(input, PreparedActivation):
        if (
            any(
                opt is not None
                for opt in (
                    activation,
                    gate_bound,
                    up_bound,
                    gate_alpha,
                    up_bias,
                    residual,
                    norm_weight,
                    norm_eps,
                    norm_weight_offset,
                    norm_gate,
                    input_gate,
                    mailbox,
                    collective_timeout_ns,
                )
            )
            or up_first
        ):
            raise ValueError(
                "Cannot combine PreparedActivation input with activation, up_first, "
                "residual, norm_*, input_gate, or mailbox options"
            )
        return _run_prepared_linear_projections(input, projections)
    validated_input = validate_input_metadata(input, "linear_projections")
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    activation_spec = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    has_norm_or_residual, _ = check_norm_options(
        activation_fn=activation_spec.activation_fn,
        up_first=activation_spec.up_first,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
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
    validated_specs, any_quantized, leading_shape, grouped_in_row, flatten_groups = (
        validate_projection_siblings(
            validated_input,
            normalized,
            autocast_dtype=autocast_dtype,
            input_dtype=input_dtype,
            activation_fn=activation_spec.activation_fn,
            norm_weight=norm_weight,
        )
    )
    converted_input = cast_for_autocast(validated_input, input_dtype)
    norm_spec = (
        parse_norm_spec(
            converted_input,
            residual=residual,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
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
    collective_spec = parse_collective_spec(
        converted_input,
        mailbox=mailbox,
        collective_timeout_ns=collective_timeout_ns,
        norm_spec=norm_spec,
    )
    if any_quantized:
        dispatch.require_quantized_linear_device(validated_input)
    if not normalized:
        if collective_spec is not None or (
            norm_spec is not None and norm_spec.residual is not None
        ):
            res_only = (
                NormSpec(
                    residual=norm_spec.residual,
                    has_rms_norm=False,
                    weight=None,
                    eps=1e-6,
                    weight_offset=0.0,
                    gate=None,
                    gate_type="silu",
                )
                if (norm_spec is not None and norm_spec.residual is not None)
                else None
            )
            dispatch.apply_collective_norm_or_residual(converted_input, collective_spec, res_only)
        return ()

    warmup_only = collective_spec is not None and collective_spec.mailbox._is_warmup_only()
    prepared_specs, num_unique_descriptors = dispatch.convert_projection_specs(
        validated_specs, warmup_only=warmup_only
    )
    prepared_per_spec = dispatch.prepare_projection_inputs(
        converted_input,
        prepared_specs,
        num_unique_descriptors,
        leading_shape,
        activation_spec,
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
    "validate_prepared_compatibility",
]
