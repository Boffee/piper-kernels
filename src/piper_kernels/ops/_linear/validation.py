"""Pure-Python metadata, layout, and contract validation for linear operators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

import torch

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    activation_width,
)
from piper_kernels._norm.validation import (
    Norm,
    NormGateType,
    unflatten_grouped_in_row,
    validate_input_norm,
    validate_norm,
    validate_norm_instance,
    validate_norm_residual,
)
from piper_kernels._validation import (
    check_tensor_mutability,
    is_unfused_linear_inputs,
    require_strided,
    spans_overlap,
    strided_byte_span,
    tensors_may_overlap,
)
from piper_kernels._validation import reject_autograd as _reject_autograd
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8.validation import (
    FUSED_NORM_SINGLE_PASS_MAX_WIDTH,
    can_fuse_grouped_in_row,
)
from piper_kernels.weights._convrot.int8.validation import (
    validate_storage as validate_int8_storage,
)
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.validation import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._convrot.validation import (
    validate_activation_scale as validate_int8_activation_scale,
)
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import is_slot_contiguous, require_untransposed

from ._common import (
    autocast_effective_dtype,
    linear_autocast_dtype,
    validate_bias_metadata,
)
from ._storage import same_tensor_storage

_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})

type LinearProjectionSpec = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]
type PrepDescriptor = tuple[
    Literal["unquantized", "convrot_int8"], torch.dtype, int, torch.Tensor | None
]
type PreparedSpec = tuple[torch.Tensor, torch.Tensor | None, int | torch.SymInt, PrepDescriptor]
type ValidatedProjectionSpec = tuple[
    torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
]


@dataclass(frozen=True, slots=True)
class NormSpec:
    """Validated optional sandwich-norm, residual-add, norm (RMS/Layer/AdaLN), and input-gate."""

    residual: torch.Tensor | None
    norm: Norm | None
    input_norm: Norm | None = None
    input_gate: torch.Tensor | None = None
    input_gate_type: NormGateType = "sigmoid"
    norm_out: torch.Tensor | None = None
    grouped_in_row: bool = False
    flatten_groups: bool = False
    gate_broadcast_width: int = 1

    @property
    def has_norm(self) -> bool:
        """Whether post-residual normalization is enabled."""
        return self.norm is not None

    @property
    def affine_ref(self) -> torch.Tensor | None:
        """Primary affine tensor (``weight`` if present, else ``bias``) for grouped-shape checks."""
        return None if self.norm is None else self.norm._affine_ref

    @property
    def gate(self) -> torch.Tensor | None:
        """Effective gating tensor (``norm.gate`` when normalizing, else ``input_gate``)."""
        return self.input_gate if self.norm is None else self.norm._gate

    @property
    def gate_type(self) -> NormGateType:
        """Effective gate activation type."""
        return self.input_gate_type if self.norm is None else self.norm._gate_type

    def iter_read_tensors(
        self, *, include_indices: bool = False
    ) -> tuple[tuple[str, torch.Tensor], ...]:
        """Return ``(name, tensor)`` pairs for all read-only norm/gate tensors."""
        return (
            *(
                self.input_norm._iter_tensors(prefix="input_norm.")
                if self.input_norm is not None
                else ()
            ),
            *(
                self.norm._iter_tensors(prefix="norm.", include_indices=include_indices)
                if self.norm is not None
                else ()
            ),
            *(
                (("input_gate", self.input_gate),)
                if (self.norm is None and self.input_gate is not None)
                else ()
            ),
        )


def is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    """Return whether ``weight`` is a :class:`ConvRotInt8Tensor`."""
    return isinstance(weight, ConvRotInt8Tensor)


def is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    """Return whether ``weight`` is a :class:`ConvRotTrellisTensor`."""
    return isinstance(weight, ConvRotTrellisTensor)


def validate_stacked_prepare_weight(weight: torch.Tensor) -> None:
    """Validate a 3-D ``[num_slots, out, in]`` weight for ``prepare_input``."""
    if isinstance(weight, QuantizedWeight):
        if not (is_convrot_int8(weight) or is_convrot_trellis(weight)):
            raise TypeError(
                f"Prepared input does not support quantized weight type {type(weight).__name__}"
            )
        weight._validate_storage_for_export()
        return
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            f"MoE 3-D weight dtype must be float16, bfloat16, or float32, got {weight.dtype}"
        )
    require_strided(weight, name="MoE 3-D weight")
    if not is_slot_contiguous(weight):
        raise ValueError("MoE 3-D weight must be contiguous per expert slot")


def check_norm_options(
    *,
    activation: Activation | None,
    residual: torch.Tensor | None,
    input_norm: Norm | None = None,
    norm: Norm | None,
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: str = "sigmoid",
    operator: str = "prepare_input",
) -> tuple[bool, Norm | None, Norm | None]:
    """Validate mutual-exclusion rules for sandwich norm, residual, norm, and input-gate."""
    if input_gate_type not in _VALID_NORM_GATE_TYPES:
        raise ValueError(
            f"input_gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, "
            f"got {input_gate_type!r}"
        )
    resolved_input_norm = validate_input_norm(
        input_norm, residual, operator=operator, allowed_names=("rms", "layer")
    )
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm,
            operator=operator,
            allowed_names=("rms", "layer"),
            allow_gate=True,
            allow_modulation=True,
        )
    )
    if norm_out is not None and resolved_norm is None:
        raise ValueError("norm_out requires norm to be provided")
    if input_gate is not None and resolved_norm is not None:
        raise ValueError(
            "Cannot combine input_gate with norm; use norm.gated(...) for gated normalization"
        )
    has_any = resolved_norm is not None or residual is not None or input_gate is not None
    if not has_any:
        return False, None, None
    if activation is not None:
        raise ValueError("Cannot combine residual, norm, or input_gate options with activation")
    for name, tensor in (
        ("residual", residual),
        *(
            resolved_input_norm._iter_tensors(prefix="input_norm.")
            if resolved_input_norm is not None
            else ()
        ),
        *(
            resolved_norm._iter_tensors(prefix="norm.", include_indices=True)
            if resolved_norm is not None
            else ()
        ),
        ("norm_out", norm_out),
        ("input_gate", input_gate),
    ):
        if tensor is not None and (
            not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight)
        ):
            raise TypeError(
                f"{name} must be an unquantized torch.Tensor, got {type(tensor).__name__}"
            )
    if (
        resolved_input_norm is not None
        and resolved_norm is not None
        and resolved_norm._affine_ref is not None
        and resolved_norm._affine_ref.ndim == 2
    ):
        raise ValueError("input_norm cannot be combined with 2-D grouped norm weight or bias")
    return True, resolved_norm, resolved_input_norm


def _check_disjoint(
    target_name: str,
    target: torch.Tensor,
    others: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    for other_name, other in others:
        if other is not None and target is other:
            raise ValueError(f"{target_name} must be disjoint from {other_name}")
    if not torch.compiler.is_compiling():
        target_span = strided_byte_span(target)
        for other_name, other in others:
            if other is not None and (
                tensors_may_overlap(target, other)
                or spans_overlap(target_span, strided_byte_span(other))
            ):
                raise ValueError(f"{target_name} must be disjoint from {other_name}")


def _validate_norm_out(
    norm_out: torch.Tensor,
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    input_norm: Norm | None,
    norm: Norm | None,
) -> None:
    require_strided(norm_out, name="norm_out", allow_neg_conj=False)
    if norm_out.device != x.device:
        raise ValueError(f"norm_out must be on {x.device}, got {norm_out.device}")
    if norm_out.dtype is not x.dtype:
        raise ValueError(f"norm_out dtype must match input ({x.dtype}), got {norm_out.dtype}")
    if tuple(norm_out.shape) != tuple(x.shape):
        raise ValueError(
            f"norm_out shape {tuple(norm_out.shape)} must match input shape {tuple(x.shape)}"
        )
    if not torch.compiler.is_compiling():
        check_tensor_mutability(norm_out, name="norm_out")
    if (
        not torch.compiler.is_compiling()
        and not norm_out.is_contiguous()
        and not any(isinstance(d, torch.SymInt) for d in norm_out.shape)
        and not any(isinstance(s, torch.SymInt) for s in norm_out.stride())
        and norm_out.numel() > 0
        and any(
            size > 1 and stride <= 0
            for size, stride in zip(norm_out.shape, norm_out.stride(), strict=True)
        )
    ):
        raise ValueError("norm_out must not use broadcast or negative strides")
    _check_disjoint(
        "norm_out",
        norm_out,
        (
            ("residual", residual),
            *(input_norm._iter_tensors(prefix="input_norm.") if input_norm is not None else ()),
            *(norm._iter_tensors(prefix="norm.", include_indices=True) if norm is not None else ()),
        ),
    )
    if not torch.compiler.is_compiling():
        out_span = strided_byte_span(norm_out)
        in_span = strided_byte_span(x)
        if spans_overlap(in_span, out_span) and in_span != out_span:
            raise ValueError(
                "norm_out must either be disjoint from input or match its exact storage span"
            )


def _validate_input_gate(
    input: torch.Tensor,  # noqa: A002
    input_gate: torch.Tensor,
    *,
    residual: torch.Tensor | None,
) -> int:
    require_strided(input_gate, name="input_gate", allow_neg_conj=True)
    if input_gate.device != input.device:
        raise ValueError(f"input_gate must share device {input.device}, got {input_gate.device}")
    allowed_dtypes = (
        (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if input.dtype is torch.float64
        else (torch.float16, torch.bfloat16, torch.float32)
    )
    if input_gate.dtype not in allowed_dtypes:
        dtype_list = ", ".join(str(dt).removeprefix("torch.") for dt in allowed_dtypes)
        raise ValueError(f"input_gate must use {dtype_list}, got {input_gate.dtype}")
    if input_gate.ndim != input.ndim or tuple(input_gate.shape[:-1]) != tuple(input.shape[:-1]):
        raise ValueError(
            f"input_gate leading shape must match input {tuple(input.shape[:-1])}, "
            f"got {tuple(input_gate.shape)}"
        )
    in_cols = input.shape[-1]
    gate_cols = input_gate.shape[-1]
    if not isinstance(in_cols, torch.SymInt) and in_cols == 0:
        if gate_cols != 0:
            raise ValueError(
                f"input_gate shape {tuple(input_gate.shape)} must match input shape "
                f"{tuple(input.shape)}"
            )
        broadcast_width = 1
    elif gate_cols < 1 or in_cols % gate_cols != 0:
        raise ValueError(
            f"input_gate last dimension ({gate_cols}) must be a positive divisor of "
            f"input features ({in_cols})"
        )
    else:
        broadcast_width = int(in_cols // gate_cols)
    if residual is not None:
        _check_disjoint("residual", residual, (("input_gate", input_gate),))
    return broadcast_width


def parse_norm_spec(  # noqa: PLR0913 - bundles validated prepare_input norm kwargs
    input: torch.Tensor,  # noqa: A002
    *,
    residual: torch.Tensor | None,
    input_norm: Norm | None = None,
    norm: Norm | None,
    norm_out: torch.Tensor | None = None,
    input_gate: torch.Tensor | None = None,
    input_gate_type: NormGateType = "sigmoid",
    grouped_in_row: bool = False,
    flatten_groups: bool = False,
    reject_autograd: bool,
    operator: str,
) -> NormSpec:
    """Validate and bundle optional sandwich-norm, residual, norm, and input-gate options."""
    norm_affine = None if norm is None else norm._affine_ref
    norm_gate = None if norm is None else norm._gate
    if grouped_in_row and not flatten_groups:
        assert norm is not None
        assert norm_affine is not None
        assert norm_affine.ndim == 2
        g, h = norm_affine.shape
        if norm_gate is not None:
            require_strided(norm_gate, name="gate", allow_neg_conj=True)
            if tuple(norm_gate.shape) != tuple(input.shape):
                raise ValueError(
                    f"gate shape {tuple(norm_gate.shape)} must match x shape {tuple(input.shape)}"
                )
        if residual is not None:
            validate_norm_residual(residual, x=input)
        val_x, val_norm = unflatten_grouped_in_row(input, norm)
        val_res = None if residual is None else residual.unflatten(-1, (g, h))
    else:
        val_x, val_res, val_norm = input, residual, norm
    gate_broadcast_width = 1
    if norm is not None or residual is not None:
        validate_norm(
            val_x,
            val_norm,
            residual=val_res,
            input_norm=input_norm,
            operator=operator,
        )
    if norm is None and input_gate is not None:
        gate_broadcast_width = _validate_input_gate(input, input_gate, residual=residual)
    if norm_out is not None:
        _validate_norm_out(
            norm_out,
            x=input,
            residual=residual,
            input_norm=input_norm,
            norm=norm,
        )
    spec = NormSpec(
        residual=residual,
        norm=norm,
        input_norm=input_norm,
        input_gate=input_gate,
        input_gate_type=input_gate_type,
        norm_out=norm_out,
        grouped_in_row=grouped_in_row,
        flatten_groups=flatten_groups,
        gate_broadcast_width=gate_broadcast_width,
    )
    if reject_autograd or residual is not None or norm_out is not None:
        _reject_autograd(
            input,
            *(t for _, t in spec.iter_read_tensors()),
            residual,
            norm_out,
            operator=operator,
        )
    return spec


def validate_supported_weight(weight: object) -> torch.Tensor:
    """Validate that ``weight`` is a supported 2-D unquantized or quantized linear weight."""
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Linear weight must be a torch.Tensor, got {type(weight).__name__}")
    if isinstance(weight, QuantizedWeight):
        if not (is_convrot_int8(weight) or is_convrot_trellis(weight)):
            raise TypeError(
                f"Prepared linear does not support quantized weight type {type(weight).__name__}"
            )
        require_untransposed(weight, "linear")
    if weight.ndim != 2:
        raise ValueError(f"Linear weight must be 2-D, got {weight.ndim}-D")
    return weight


def validate_input_metadata(input: object, caller: str) -> torch.Tensor:  # noqa: A002
    """Validate that ``input`` is a non-scalar strided floating-point unquantized tensor."""
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError(f"{caller} requires an unquantized tensor input")
    if input.ndim == 0 or not input.is_floating_point():
        raise ValueError("Linear input must be a non-scalar floating-point tensor")
    if input.layout is not torch.strided:
        raise ValueError("Linear input must use strided layout")
    return input


def resolve_grouped_norm_layout(
    input: torch.Tensor,  # noqa: A002
    affine_ref: torch.Tensor,
    in_features: int | torch.SymInt,
    *,
    min_leading_dims: int = 0,
    caller: str = "Linear",
) -> tuple[tuple[int | torch.SymInt, ...], bool, bool]:
    """Resolve ``(leading_shape, grouped_in_row, flatten_groups)`` for a 2-D grouped norm."""
    num_groups, group_dim = affine_ref.shape
    if input.ndim >= 2 and input.shape[-2] == num_groups and input.shape[-1] == group_dim:
        if in_features == group_dim and len(input.shape[:-1]) >= min_leading_dims:
            return tuple(input.shape[:-1]), False, False
        if in_features == num_groups * group_dim and len(input.shape[:-2]) >= min_leading_dims:
            return tuple(input.shape[:-2]), True, True
    elif (
        input.shape[-1] == num_groups * group_dim
        and in_features == num_groups * group_dim
        and len(input.shape[:-1]) >= min_leading_dims
    ):
        return tuple(input.shape[:-1]), True, False
    raise ValueError(
        f"{caller} input shape {tuple(input.shape)} with grouped norm affine "
        f"{tuple(affine_ref.shape)} is incompatible with in_features {in_features}"
    )


def _resolve_input_layout(
    input: torch.Tensor,  # noqa: A002
    in_features: int | torch.SymInt,
    *,
    activation: Activation | None,
    norm_weight: torch.Tensor | None,
    min_leading_dims: int = 0,
) -> tuple[tuple[int | torch.SymInt, ...], bool, bool]:
    """Resolve ``(leading_shape, grouped_in_row, flatten_groups)`` for linear/MoE inputs."""
    if norm_weight is not None and norm_weight.ndim == 2:
        return resolve_grouped_norm_layout(
            input,
            norm_weight,
            in_features,
            min_leading_dims=min_leading_dims,
            caller="Linear",
        )
    expected_features = in_features * activation_width(activation)
    if input.shape[-1] != expected_features:
        raise ValueError(
            f"Linear input has {input.shape[-1]} features, expected {expected_features}"
        )
    leading = tuple(input.shape[:-1])
    if len(leading) < min_leading_dims:
        raise ValueError(
            f"MoE input must have shape [..., {in_features}], got {tuple(input.shape)}"
        )
    return leading, False, False


def validate_prepare_metadata(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    activation: Activation | None,
    norm_weight: torch.Tensor | None = None,
    min_leading_dims: int = 0,
) -> tuple[int | torch.SymInt, tuple[int | torch.SymInt, ...], bool, bool]:
    """Validate input/weight layout, device, dtype, and autograd compatibility for preparation."""
    in_features = weight.shape[-1]
    leading_shape, grouped_in_row, flatten_groups = _resolve_input_layout(
        input,
        in_features,
        activation=activation,
        norm_weight=norm_weight,
        min_leading_dims=min_leading_dims,
    )
    if input.device != weight.device:
        raise ValueError(
            f"Linear input and weight must share a device, got {input.device}/{weight.device}"
        )
    if input_dtype is not weight_dtype:
        raise ValueError(
            f"Linear input must match the weight's logical dtype, got {input_dtype}/{weight_dtype}"
        )
    if weight.ndim == 3 or isinstance(weight, QuantizedWeight):
        _reject_autograd(input, operator="Quantized or MoE input preparation")
    return in_features, leading_shape, grouped_in_row, flatten_groups


def validate_weight_contract(
    device: torch.device,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    weight_dtype: torch.dtype,
) -> None:
    """Validate storage and autograd contracts for quantized linear weights."""
    if is_convrot_int8(weight):
        weight._require_matrix("linear")
        validate_int8_storage(weight.qdata, weight.scale, weight.group_size, weight_dtype)
        validate_int8_activation_scale(weight.act_per_tensor_scale, device)
        _reject_autograd(weight.scale, bias, operator="ConvRot linear")
        return
    if is_convrot_trellis(weight):
        validate_trellis_storage(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            weight.block_size,
            weight.group_size,
            weight_dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
            require_contiguous=True,
        )
        _reject_autograd(weight.scale, weight.block_scales, bias, operator="ConvRot linear")
        return


def _validate_prepared_int8_snapshot(
    prepared: PreparedActivation,
    *,
    group_size: int,
    expected_scale_source: torch.Tensor | None,
    weight_type_name: str,
) -> None:
    if (
        prepared.format != "convrot_int8"
        or prepared.scale is None
        or prepared.data.dtype is not torch.int8
        or prepared.data.layout is not torch.strided
        or not prepared.data.is_contiguous()
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
        or prepared.scale.dtype is not torch.float32
        or prepared.scale.layout is not torch.strided
        or not prepared.scale.is_contiguous()
        or prepared.scale.device != prepared.data.device
        or tuple(prepared.scale.shape) != tuple(prepared.leading_shape)
        or prepared.group_size != group_size
        or not same_tensor_storage(prepared.input_scale_source, expected_scale_source)
    ):
        raise ValueError(f"Prepared activation is incompatible with {weight_type_name} weight")
    _reject_autograd(prepared.scale, operator="ConvRot linear")


def _validate_prepared_unquantized_snapshot(
    prepared: PreparedActivation, *, weight_label: str = "unquantized weight"
) -> None:
    if (
        prepared.format != "unquantized"
        or prepared.scale is not None
        or prepared.group_size != 0
        or prepared.input_scale_source is not None
        or prepared.data.dtype is not prepared.logical_dtype
        or prepared.data.layout is not torch.strided
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
    ):
        raise ValueError(
            f"Prepared activation format {prepared.format!r} is incompatible with {weight_label}"
        )


def validate_prepared_compatibility(
    prepared: PreparedActivation,
    weight: torch.Tensor,
) -> None:
    """Verify ``prepared`` matches the format, group size, and input scale of ``weight``."""
    if is_unfused_linear_inputs() and prepared.format == "unquantized":
        weight_label = (
            f"{type(weight).__name__} weight"
            if isinstance(weight, QuantizedWeight)
            else "unquantized weight"
        )
        _validate_prepared_unquantized_snapshot(prepared, weight_label=weight_label)
        return
    if is_convrot_int8(weight):
        _validate_prepared_int8_snapshot(
            prepared,
            group_size=weight.group_size,
            expected_scale_source=weight.act_per_tensor_scale,
            weight_type_name="ConvRotInt8Tensor",
        )
        return
    if is_convrot_trellis(weight):
        _validate_prepared_int8_snapshot(
            prepared,
            group_size=weight.group_size,
            expected_scale_source=None,
            weight_type_name="ConvRotTrellisTensor",
        )
        return
    _validate_prepared_unquantized_snapshot(prepared)


def validate_prepared_linear_operands(
    prepared: PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None]:
    """Validate ``linear(prepared, weight, bias)`` operands and resolve effective dtypes."""
    weight = validate_supported_weight(weight)
    if bias is not None and (
        not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
    ):
        raise TypeError(
            f"Linear bias must be an unquantized tensor or None, got {type(bias).__name__}"
        )
    autocast_dtype = linear_autocast_dtype(weight)
    weight_dtype = autocast_effective_dtype(weight, prepared.data.device.type, autocast_dtype)
    bias_dtype = (
        None
        if bias is None
        else autocast_effective_dtype(bias, prepared.data.device.type, autocast_dtype)
    )
    if weight.device != prepared.data.device:
        raise ValueError(
            f"Prepared activation and weight must share a device, "
            f"got {prepared.data.device}/{weight.device}"
        )
    if weight.shape[1] != prepared.in_features:
        raise ValueError(
            f"Weight input features {weight.shape[1]} must match prepared activation width "
            f"{prepared.in_features}"
        )
    if weight_dtype is not prepared.logical_dtype:
        raise ValueError(
            f"Weight logical dtype {weight_dtype} must match prepared activation dtype "
            f"{prepared.logical_dtype}"
        )
    validate_prepared_compatibility(prepared, weight)
    validate_bias_metadata(
        bias,
        out_features=weight.shape[0],
        device=weight.device,
        bias_dtype=bias_dtype,
        name="Linear",
        unquantized_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
    )
    validate_weight_contract(prepared.data.device, weight, bias, weight_dtype=weight_dtype)
    return weight, weight_dtype, bias, bias_dtype


def normalize_projection(spec: LinearProjectionSpec) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalize one ``weight`` or ``(weight, bias)`` projection spec and check types."""
    if isinstance(spec, torch.Tensor):
        return validate_supported_weight(spec), None
    if isinstance(spec, tuple) and len(spec) == 2:
        weight, bias = spec
        if bias is not None and (
            not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
        ):
            raise TypeError(
                f"Linear bias must be an unquantized tensor or None, got {type(bias).__name__}"
            )
        return validate_supported_weight(weight), bias
    raise TypeError("Each projection must be a weight tensor or a (weight, bias) pair")


def validate_projection_siblings(
    validated_input: torch.Tensor,
    normalized: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    autocast_dtype: torch.dtype | None,
    input_dtype: torch.dtype,
    activation: Activation | None,
    norm_weight: torch.Tensor | None = None,
) -> tuple[
    list[ValidatedProjectionSpec],
    bool,
    tuple[int | torch.SymInt, ...],
    bool,
    bool,
]:
    """Validate all sibling projections upfront before mutating, allocating, or casting."""
    validated_specs: list[ValidatedProjectionSpec] = []
    any_quantized = False
    leading_shape: tuple[int | torch.SymInt, ...] = tuple(validated_input.shape[:-1])
    grouped_in_row = False
    flatten_groups = False
    expected_in_features: int | torch.SymInt | None = None
    if not normalized and norm_weight is not None and norm_weight.ndim == 2:
        g, h = norm_weight.shape
        if not (
            validated_input.ndim >= 2
            and validated_input.shape[-2] == g
            and validated_input.shape[-1] == h
        ) and (validated_input.shape[-1] == g * h):
            grouped_in_row = True
    for weight, bias in normalized:
        if isinstance(weight, QuantizedWeight):
            any_quantized = True
        weight_dtype = autocast_effective_dtype(weight, validated_input.device.type, autocast_dtype)
        in_features, cur_leading, cur_grouped, cur_flatten = validate_prepare_metadata(
            validated_input,
            weight,
            input_dtype=input_dtype,
            weight_dtype=weight_dtype,
            activation=activation,
            norm_weight=norm_weight,
        )
        if expected_in_features is None:
            expected_in_features = in_features
            leading_shape = cur_leading
            grouped_in_row = cur_grouped
            flatten_groups = cur_flatten
        elif in_features != expected_in_features or cur_flatten != flatten_groups:
            raise ValueError(
                f"All sibling projections must share in_features {expected_in_features}, "
                f"got {in_features}"
            )
        bias_dtype = (
            None
            if bias is None
            else autocast_effective_dtype(bias, validated_input.device.type, autocast_dtype)
        )
        validate_bias_metadata(
            bias,
            out_features=weight.shape[0],
            device=weight.device,
            bias_dtype=bias_dtype,
            name="Linear",
            unquantized_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
        )
        validate_weight_contract(validated_input.device, weight, bias, weight_dtype=weight_dtype)
        validated_specs.append((weight, weight_dtype, bias, bias_dtype, in_features))
    return validated_specs, any_quantized, leading_shape, grouped_in_row, flatten_groups


def validate_multi_linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> None:
    """Validate operands for the floating-point ``piper_kernels::linear_projections`` custom op."""
    if len(weights) != len(biases) or not weights:
        raise ValueError("linear_projections requires non-empty matching weights and biases")
    if input.ndim < 1:
        raise ValueError(f"linear_projections input must be >= 1-D, got {tuple(input.shape)}")
    if input.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"piper_kernels::linear_projections requires a CUDA or ROCm GPU, got {input.device}"
        )
    in_features = input.shape[-1]
    for w, b in zip(weights, biases, strict=True):
        if w.ndim != 2 or w.shape[1] != in_features:
            raise ValueError(
                f"linear_projections weight must be 2-D [out, {in_features}], got {tuple(w.shape)}"
            )
        if w.device != input.device or w.dtype is not input.dtype:
            raise ValueError("linear_projections weights must match input device and dtype")
        if b is not None and (
            b.ndim != 1
            or b.shape[0] != w.shape[0]
            or b.device != input.device
            or b.dtype is not input.dtype
        ):
            raise ValueError("linear_projections bias must be 1-D matching weight shape/dtype")


def can_fuse_convrot_norm_operands(
    in_features: int | torch.SymInt,
    norm: Norm | None,
    group_size: int,
    *,
    grouped_in_row: bool,
    read_tensors: Sequence[torch.Tensor],
    input_norm: Norm | None = None,
    check_neg_conj: bool = True,
) -> bool:
    """Return whether ConvRot INT8 fused norm kernels support the shape and operand views."""
    if isinstance(in_features, torch.SymInt):
        return False
    affine_ref = None if norm is None else norm._affine_ref
    if affine_ref is not None and affine_ref.ndim == 2:
        g_dim, h_dim = affine_ref.shape
        if isinstance(g_dim, torch.SymInt) or isinstance(h_dim, torch.SymInt):
            return False
        if grouped_in_row:
            if not can_fuse_grouped_in_row(g_dim, h_dim, group_size):
                return False
        elif g_dim <= 0 or h_dim <= 0:
            return False
    needs_single_pass = (norm is not None and (norm.name == "layer" or norm.is_modulated)) or (
        input_norm is not None and input_norm.name == "layer"
    )
    if needs_single_pass and int(in_features) > FUSED_NORM_SINGLE_PASS_MAX_WIDTH:
        return False
    return not (check_neg_conj and any(t.is_neg() or t.is_conj() for t in read_tensors))


__all__ = [
    "LinearProjectionSpec",
    "NormSpec",
    "PrepDescriptor",
    "PreparedSpec",
    "ValidatedProjectionSpec",
    "can_fuse_convrot_norm_operands",
    "check_norm_options",
    "is_convrot_int8",
    "is_convrot_trellis",
    "normalize_projection",
    "parse_norm_spec",
    "resolve_grouped_norm_layout",
    "same_tensor_storage",
    "validate_input_metadata",
    "validate_multi_linear",
    "validate_prepare_metadata",
    "validate_prepared_compatibility",
    "validate_prepared_linear_operands",
    "validate_projection_siblings",
    "validate_stacked_prepare_weight",
    "validate_supported_weight",
    "validate_weight_contract",
]
