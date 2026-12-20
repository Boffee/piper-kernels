"""Pure-Python metadata, layout, and contract validation for linear operators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard

import torch

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    activation_width,
)
from piper_kernels._rms_norm import (
    Norm,
    NormGateType,
    validate_input_norm,
    validate_norm_instance,
    validate_rms_norm,
    validate_rms_norm_residual,
    validate_rms_norm_weight,
)
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    require_int_in_range,
    require_strided,
    spans_overlap,
    strided_byte_span,
    tensors_may_overlap,
)
from piper_kernels._validation import reject_autograd as _reject_autograd
from piper_kernels.collectives import CollectiveMailbox
from piper_kernels.weights._convrot._quantization import (
    validate_activation_scale as validate_int8_activation_scale,
)
from piper_kernels.weights._convrot.int8._quantization import (
    validate_storage as validate_int8_storage,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.validation import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._dispatch import (
    QuantizedWeight,
    is_slot_contiguous,
    require_untransposed,
)

from ._storage import same_tensor_storage

SUPPORTED_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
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
    """Validated optional sandwich-norm, residual-add, RMSNorm, and input-gate spec."""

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
    def input_norm_weight(self) -> torch.Tensor | None:
        """Optional pre-residual RMSNorm scale tensor."""
        return None if self.input_norm is None else self.input_norm._weight

    @property
    def has_rms_norm(self) -> bool:
        """Whether RMSNorm is enabled."""
        return self.norm is not None

    @property
    def weight(self) -> torch.Tensor | None:
        """Optional RMSNorm scale tensor."""
        return None if self.norm is None else self.norm._weight

    @property
    def eps(self) -> float:
        """RMSNorm variance stabilization epsilon."""
        return 1e-6 if self.norm is None else self.norm._eps_value

    @property
    def weight_offset(self) -> float:
        """Additive offset applied to ``weight``."""
        return 0.0 if self.norm is None else self.norm._weight_offset_value

    @property
    def gate(self) -> torch.Tensor | None:
        """Effective gating tensor (``norm.gate`` when normalizing, else ``input_gate``)."""
        return self.input_gate if self.norm is None else self.norm._gate

    @property
    def gate_type(self) -> NormGateType:
        """Effective gate activation type."""
        return self.input_gate_type if self.norm is None else self.norm._gate_type

    @property
    def norm_before_gate(self) -> bool:
        """Whether RMSNorm precedes gating."""
        return True if self.norm is None else self.norm._norm_before_gate


@dataclass(frozen=True, slots=True)
class CollectiveSpec:
    """Validated optional all-reduce mailbox specification for input preparation."""

    mailbox: CollectiveMailbox
    timeout_ns: int


def is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    """Return whether ``weight`` is a :class:`ConvRotInt8Tensor`."""
    return isinstance(weight, ConvRotInt8Tensor)


def is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    """Return whether ``weight`` is a :class:`ConvRotTrellisTensor`."""
    return isinstance(weight, ConvRotTrellisTensor)


def autocast_effective_dtype(
    tensor: torch.Tensor,
    device_type: str,
    autocast_dtype: torch.dtype | None,
) -> torch.dtype:
    """Return the effective compute dtype for ``tensor`` under optional autocast."""
    if (
        autocast_dtype is not None
        and tensor.is_floating_point()
        and tensor.device.type == device_type
        and tensor.dtype is not torch.float64
    ):
        return autocast_dtype
    return tensor.dtype


def cast_for_autocast(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast ``tensor`` to ``target_dtype`` when they differ."""
    return tensor if tensor.dtype is target_dtype else tensor.to(dtype=target_dtype)


def can_view_2d(tensor: torch.Tensor, *, flatten_groups: bool = False) -> bool:
    """Return whether ``tensor`` is zero-copy 2-D-viewable with unit last stride."""
    if tensor.ndim < (2 if flatten_groups else 1) or tensor.stride(-1) != 1:
        return False
    if tensor.is_contiguous():
        return True
    if flatten_groups:
        g_dim, h_dim = tensor.shape[-2], tensor.shape[-1]
        if (isinstance(g_dim, torch.SymInt) or g_dim != 1) and tensor.stride(-2) != h_dim:
            return False
        outer_shape, outer_strides = tensor.shape[:-2], tensor.stride()[:-2]
    else:
        if tensor.ndim <= 2:
            return True
        outer_shape, outer_strides = tensor.shape[:-1], tensor.stride()[:-1]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and prev_stride != dim * stride:
            return False
        prev_stride = stride
    return True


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
    """Validate mutual-exclusion rules for sandwich norm, residual, RMSNorm, and input-gate."""
    if input_gate_type not in _VALID_NORM_GATE_TYPES:
        raise ValueError(
            f"input_gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, "
            f"got {input_gate_type!r}"
        )
    resolved_input_norm = validate_input_norm(input_norm, residual, operator=operator)
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(norm, operator=operator, allowed_names=("rms",))
    )
    if norm_out is not None and resolved_norm is None:
        raise ValueError("norm_out requires norm to be provided")
    if input_gate is not None and resolved_norm is not None:
        raise ValueError(
            "Cannot combine input_gate with norm; use Norm.rms(..., gate=...) for gated RMSNorm"
        )
    has_any = resolved_norm is not None or residual is not None or input_gate is not None
    if not has_any:
        return False, None, None
    if activation is not None:
        raise ValueError("Cannot combine residual, norm, or input_gate options with activation")
    input_norm_weight = None if resolved_input_norm is None else resolved_input_norm._weight
    norm_weight = None if resolved_norm is None else resolved_norm._weight
    norm_gate = None if resolved_norm is None else resolved_norm._gate
    for name, tensor in (
        ("residual", residual),
        ("input_norm.weight", input_norm_weight),
        ("norm.weight", norm_weight),
        ("norm.gate", norm_gate),
        ("norm_out", norm_out),
        ("input_gate", input_gate),
    ):
        if tensor is not None and (
            not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight)
        ):
            raise TypeError(
                f"{name} must be an unquantized torch.Tensor, got {type(tensor).__name__}"
            )
    if resolved_input_norm is not None and norm_weight is not None and norm_weight.ndim == 2:
        raise ValueError("input_norm cannot be combined with 2-D grouped norm weight")
    return True, resolved_norm, resolved_input_norm


def _validate_norm_out(
    norm_out: torch.Tensor,
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    input_norm_weight: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_gate: torch.Tensor | None,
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
    disjoint_others = (
        ("residual", residual),
        ("input_norm.weight", input_norm_weight),
        ("norm.weight", norm_weight),
        ("norm.gate", norm_gate),
    )
    for other_name, other in disjoint_others:
        if other is not None and norm_out is other:
            raise ValueError(f"norm_out must be disjoint from {other_name}")
    if not torch.compiler.is_compiling():
        out_span = strided_byte_span(norm_out)
        for other_name, other in disjoint_others:
            if other is not None and (
                tensors_may_overlap(norm_out, other)
                or spans_overlap(out_span, strided_byte_span(other))
            ):
                raise ValueError(f"norm_out must be disjoint from {other_name}")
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
        if residual is input_gate:
            raise ValueError("residual must be disjoint from input_gate")
        if not torch.compiler.is_compiling() and (
            tensors_may_overlap(residual, input_gate)
            or spans_overlap(strided_byte_span(residual), strided_byte_span(input_gate))
        ):
            raise ValueError("residual must be disjoint from input_gate")
    return broadcast_width


def _validate_unnormed_residual(
    input: torch.Tensor,  # noqa: A002
    residual: torch.Tensor,
    input_norm: Norm | None,
) -> None:
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            f"residual add requires float16, bfloat16, or float32 input, got {input.dtype}"
        )
    validate_rms_norm_residual(residual, x=input)
    if input_norm is not None:
        validate_rms_norm_weight(
            input_norm._weight,
            norm_target=input,
            device=input.device,
            dtype=input.dtype,
            resolved_offset=input_norm._weight_offset_value,
            name="input_norm.weight",
            allow_grouped=False,
        )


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
    """Validate and bundle optional sandwich-norm, residual, RMSNorm, and input-gate options."""
    norm_weight = None if norm is None else norm._weight
    norm_gate = None if norm is None else norm._gate
    input_norm_weight = None if input_norm is None else input_norm._weight
    if grouped_in_row and not flatten_groups:
        assert norm_weight is not None
        assert norm_weight.ndim == 2
        g, h = norm_weight.shape
        if norm_gate is not None:
            require_strided(norm_gate, name="gate", allow_neg_conj=True)
            if tuple(norm_gate.shape) != tuple(input.shape):
                raise ValueError(
                    f"gate shape {tuple(norm_gate.shape)} must match x shape {tuple(input.shape)}"
                )
        if residual is not None:
            validate_rms_norm_residual(residual, x=input)
        val_x = input.unflatten(-1, (g, h))
        val_gate = None if norm_gate is None else norm_gate.unflatten(-1, (g, h))
        val_res = None if residual is None else residual.unflatten(-1, (g, h))
    else:
        val_x, val_gate, val_res = input, norm_gate, residual
    gate_broadcast_width = 1
    if norm is not None:
        validate_rms_norm(
            val_x,
            norm._weight,
            val_gate,
            norm._gate_type,
            norm._eps_value,
            norm._weight_offset_value,
            val_res,
            norm_before_gate=norm._norm_before_gate,
            input_norm=input_norm,
        )
    else:
        if residual is not None:
            _validate_unnormed_residual(input, residual, input_norm)
        if input_gate is not None:
            gate_broadcast_width = _validate_input_gate(input, input_gate, residual=residual)
    if norm_out is not None:
        _validate_norm_out(
            norm_out,
            x=input,
            residual=residual,
            input_norm_weight=input_norm_weight,
            norm_weight=norm_weight,
            norm_gate=norm_gate,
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
            spec.weight,
            spec.input_norm_weight,
            spec.gate,
            residual,
            norm_out,
            operator=operator,
        )
    return spec


def _validate_collective_input(input: torch.Tensor, device: torch.device) -> None:  # noqa: A002
    require_strided(input, name="input", allow_neg_conj=False)
    _reject_autograd(input, operator="piper_kernels.collectives")
    if input.device != device:
        raise ValueError(f"input must be on {device}, got {input.device}")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if input.dtype not in supported_dtypes:
        raise ValueError(f"input dtype must be one of {supported_dtypes}, got {input.dtype}")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")


def parse_collective_spec(
    input: torch.Tensor,  # noqa: A002
    *,
    mailbox: CollectiveMailbox | None,
    collective_timeout_ns: int | None,
    norm_spec: NormSpec | None,
) -> CollectiveSpec | None:
    """Validate and bundle optional all-reduce mailbox parameters."""
    if mailbox is None:
        if collective_timeout_ns is not None:
            raise ValueError("collective_timeout_ns requires mailbox to be provided")
        return None
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "mailbox collectives are eager/CUDA-Graph operations and do not support torch.compile"
        )
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    mb = mailbox
    resolved_timeout = (
        mb.timeout_ns
        if collective_timeout_ns is None
        else require_int_in_range(
            collective_timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX
        )
    )
    _validate_collective_input(input, mb.device)
    if norm_spec is not None:
        if norm_spec.input_norm_weight is not None and (
            norm_spec.input_norm_weight.is_neg() or norm_spec.input_norm_weight.is_conj()
        ):
            raise ValueError(
                "input_norm.weight must not use negated or conjugated views with mailbox"
            )
        if norm_spec.weight is not None and (
            norm_spec.weight.is_neg() or norm_spec.weight.is_conj()
        ):
            raise ValueError("norm.weight must not use negated or conjugated views with mailbox")
        if norm_spec.gate is not None and (norm_spec.gate.is_neg() or norm_spec.gate.is_conj()):
            gate_name = "norm.gate" if norm_spec.has_rms_norm else "input_gate"
            raise ValueError(f"{gate_name} must not use negated or conjugated views with mailbox")
        if norm_spec.residual is not None:
            check_tensor_mutability(norm_spec.residual, name="residual")
            if not can_view_2d(norm_spec.residual, flatten_groups=norm_spec.flatten_groups):
                raise ValueError(
                    "residual must be contiguous or 2-D row-strided with unit last stride "
                    "when mailbox is provided"
                )
        if norm_spec.norm_out is not None and not can_view_2d(
            norm_spec.norm_out, flatten_groups=norm_spec.flatten_groups
        ):
            raise ValueError(
                "norm_out must be contiguous or 2-D row-strided with unit last stride "
                "when mailbox is provided"
            )
    return CollectiveSpec(mailbox=mb, timeout_ns=resolved_timeout)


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
        num_groups, group_dim = norm_weight.shape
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
            f"Linear input shape {tuple(input.shape)} with grouped norm_weight "
            f"{tuple(norm_weight.shape)} is incompatible with in_features {in_features}"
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


def validate_bias_dtype(bias: torch.Tensor, name: str) -> None:
    """Require a floating bias dtype supported by every Piper linear epilogue."""
    if bias.dtype not in SUPPORTED_BIAS_DTYPES:
        raise ValueError(f"{name} bias dtype must be FP16, BF16, or FP32, got {bias.dtype}")


def validate_bias_metadata(
    bias: torch.Tensor | None,
    *,
    out_features: int | torch.SymInt,
    device: torch.device,
    bias_dtype: torch.dtype | None,
    name: str,
    unquantized_dtype: torch.dtype | None = None,
) -> None:
    """Validate optional 1-D linear bias metadata against weight shape, device, and dtype."""
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(
            f"{name} bias must be an unquantized tensor or None, got {type(bias).__name__}"
        )
    if tuple(bias.shape) != (out_features,):
        raise ValueError(f"{name} bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    if bias.device != device:
        raise ValueError(f"{name} bias must share device {device}, got {bias.device}")
    effective_dtype = bias.dtype if bias_dtype is None else bias_dtype
    if unquantized_dtype is not None:
        if effective_dtype is not unquantized_dtype:
            raise ValueError(
                f"{name} bias dtype {effective_dtype} must match weight dtype {unquantized_dtype}"
            )
    elif effective_dtype not in SUPPORTED_BIAS_DTYPES:
        validate_bias_dtype(bias, name)
    if bias.layout is not torch.strided:
        raise ValueError(f"{name} bias must use strided layout")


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


def _validate_prepared_unquantized_snapshot(prepared: PreparedActivation) -> None:
    if (
        prepared.format != "unquantized"
        or prepared.data.dtype is not prepared.logical_dtype
        or prepared.data.layout is not torch.strided
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
    ):
        raise ValueError(
            f"Prepared activation format {prepared.format!r} is incompatible with "
            "unquantized weight"
        )


def validate_prepared_compatibility(
    prepared: PreparedActivation,
    weight: torch.Tensor,
) -> None:
    """Verify ``prepared`` matches the format, group size, and input scale of ``weight``."""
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


def bind_linear_arguments(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Bind ``linear(input, weight, bias=None)`` positional and keyword forms."""
    parameter_names = ("input", "weight", "bias")
    if len(args) > len(parameter_names):
        raise TypeError(f"linear() expected at most 3 positional arguments, got {len(args)}")

    bound = dict(zip(parameter_names, args, strict=False))
    for name, value in kwargs.items():
        if name not in parameter_names:
            raise TypeError(f"linear() got an unexpected keyword argument {name!r}")
        if name in bound:
            raise TypeError(f"linear() got multiple values for argument {name!r}")
        bound[name] = value

    missing = [name for name in parameter_names[:2] if name not in bound]
    if missing:
        names = " and ".join(repr(name) for name in missing)
        raise TypeError(f"linear() missing required argument: {names}")
    return bound["input"], bound["weight"], bound.get("bias")


def linear_autocast_dtype(input: torch.Tensor) -> torch.dtype | None:  # noqa: A002
    """Return the active autocast dtype for a linear input, if any."""
    device_type = input.device.type
    if not torch.amp.autocast_mode.is_autocast_available(device_type):
        return None
    if not torch.is_autocast_enabled(device_type):
        return None
    return torch.get_autocast_dtype(device_type)


def apply_linear_autocast(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Apply the active autocast dtype at a semantic linear boundary.

    PyTorch may invoke a public semantic function directly or redispatch ``linear``
    after converting its operands. Quantized wrappers implement ``_to_copy`` so either
    route changes only their logical compute dtype, not their quantized storage dtype.
    """
    dtype = linear_autocast_dtype(input)
    if dtype is None:
        return input, weight, bias
    device_type = input.device.type
    return (
        cast_for_autocast(input, autocast_effective_dtype(input, device_type, dtype)),
        cast_for_autocast(weight, autocast_effective_dtype(weight, device_type, dtype)),
        None
        if bias is None
        else cast_for_autocast(bias, autocast_effective_dtype(bias, device_type, dtype)),
    )


def empty_linear_output(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    out_features: int,
    reduction_units: int,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return an empty or zero-reduction output tensor when a linear projection has no MAC work."""
    leading_shape = input.shape[:-1]
    if math.prod(leading_shape) == 0 or out_features == 0:
        return input.new_empty((*leading_shape, out_features))
    if reduction_units == 0:
        if bias is None:
            return input.new_zeros((*leading_shape, out_features))
        return bias.to(input.dtype).expand(*leading_shape, out_features).clone()
    return None


def validate_linear_operands(
    input: torch.Tensor,  # noqa: A002
    *,
    out_features: int,
    expected_features: int,
    weight_device: torch.device,
    dtype: torch.dtype,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    extra_grad_tensor: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Validate input, bias, and autograd contracts shared by ConvRot linears."""
    if input.ndim == 0 or input.shape[-1] != expected_features:
        actual = 0 if input.ndim == 0 else input.shape[-1]
        raise ValueError(
            f"ConvRot linear input has {actual} features, expected {expected_features}"
        )
    if input.device != weight_device:
        raise ValueError(
            f"ConvRot input and weight must share a device, got {input.device}/{weight_device}"
        )
    if input.dtype is not dtype:
        raise ValueError(
            f"ConvRot input must match the weight's logical dtype, got {input.dtype}/{dtype}"
        )
    if input.layout is not torch.strided:
        raise ValueError("ConvRot input must use strided layout")

    validate_bias_metadata(
        bias,
        out_features=out_features,
        device=input.device,
        bias_dtype=None,
        name="ConvRot linear",
    )

    _reject_autograd(input, scale, extra_grad_tensor, bias, operator="ConvRot linear")
    return None if bias is None else bias.contiguous()


def group_multi_projection_chunks(
    out_tensors: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    *,
    max_projs: int = 4,
) -> list[list[int]]:
    """Partition non-empty projections into chunks of <= ``max_projs`` with matching bias dtype."""
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_bias_dtype: torch.dtype | None = None
    for idx, (tensor, bias) in enumerate(zip(out_tensors, biases, strict=True)):
        if tensor.shape[0] == 0:
            continue
        bias_dtype = None if bias is None else bias.dtype
        conflict = (
            cur_bias_dtype is not None
            and bias_dtype is not None
            and bias_dtype is not cur_bias_dtype
        )
        if len(cur) >= max_projs or conflict:
            chunks.append(cur)
            cur = []
            cur_bias_dtype = None
        cur.append(idx)
        if bias_dtype is not None:
            cur_bias_dtype = bias_dtype
    if cur:
        chunks.append(cur)
    return chunks


__all__ = [
    "SUPPORTED_BIAS_DTYPES",
    "CollectiveSpec",
    "LinearProjectionSpec",
    "NormSpec",
    "PrepDescriptor",
    "PreparedActivation",
    "PreparedSpec",
    "ValidatedProjectionSpec",
    "apply_linear_autocast",
    "autocast_effective_dtype",
    "bind_linear_arguments",
    "can_view_2d",
    "cast_for_autocast",
    "check_norm_options",
    "empty_linear_output",
    "group_multi_projection_chunks",
    "is_convrot_int8",
    "is_convrot_trellis",
    "linear_autocast_dtype",
    "normalize_projection",
    "parse_collective_spec",
    "parse_norm_spec",
    "validate_bias_dtype",
    "validate_bias_metadata",
    "validate_input_metadata",
    "validate_linear_operands",
    "validate_multi_linear",
    "validate_prepare_metadata",
    "validate_prepared_compatibility",
    "validate_prepared_linear_operands",
    "validate_projection_siblings",
    "validate_stacked_prepare_weight",
    "validate_supported_weight",
    "validate_weight_contract",
]
