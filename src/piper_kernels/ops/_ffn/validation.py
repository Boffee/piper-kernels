"""Pure-Python operand, shape, residual, and chunk-sizing validation for ``ffn``."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TypeGuard

import torch
from torch._guards import detect_fake_mode

from piper_kernels._input_activations import (
    ActivationSpec,
    InputActivation,
    PreparedActivation,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels.ops._linear import _bias
from piper_kernels.ops._linear.validation import validate_prepared_compatibility
from piper_kernels.weights._convrot._quantization import validate_activation_scale
from piper_kernels.weights._convrot.int8._quantization import validate_storage
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.validation import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._dispatch import QuantizedWeight, require_untransposed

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


@dataclass(frozen=True, slots=True)
class ValidatedFfn:
    """Validated metadata, dtypes, and shape dimensions for :func:`ffn`."""

    activation_spec: ActivationSpec
    input_dtype: torch.dtype
    device: torch.device
    device_tensor: torch.Tensor
    gu_dtype: torch.dtype
    down_dtype: torch.dtype
    gu_bias_dtype: torch.dtype | None
    down_bias_dtype: torch.dtype | None
    leading_shape: tuple[int | torch.SymInt, ...]
    rows: int | torch.SymInt
    out_features: int | torch.SymInt
    requires_grad: bool
    is_meta_or_fake: bool


def is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    """Return whether ``weight`` is a :class:`ConvRotInt8Tensor`."""
    return isinstance(weight, ConvRotInt8Tensor)


def is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    """Return whether ``weight`` is a :class:`ConvRotTrellisTensor`."""
    return isinstance(weight, ConvRotTrellisTensor)


def cast_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast ``tensor`` to ``dtype`` when they differ."""
    return tensor if tensor.dtype is dtype else tensor.to(dtype=dtype)


def cast_optional_dtype(
    tensor: torch.Tensor | None,
    dtype: torch.dtype | None,
) -> torch.Tensor | None:
    """Cast an optional ``tensor`` to ``dtype`` when both are present and differ."""
    if tensor is None or dtype is None or tensor.dtype is dtype:
        return tensor
    return tensor.to(dtype=dtype)


def default_chunk_rows(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight_qdata: torch.Tensor,
    down_weight_qdata: torch.Tensor,
    activation_fn: InputActivation,
    *,
    adds_residual: bool,
    logical_dtype: torch.dtype | None = None,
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
    elem_size = input.element_size() if logical_dtype is None else logical_dtype.itemsize
    intermediate_features = projection_features // activation_width
    projection_bytes = projection_features * elem_size
    preparation_bytes = max(input_features, intermediate_features) * torch.int8.itemsize
    scale_bytes = torch.float32.itemsize
    projected_output_bytes = (
        output_features * elem_size
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = projection_bytes + preparation_bytes + scale_bytes + projected_output_bytes
    rows = _WORKSPACE_LIMIT_BYTES // bytes_per_row
    return max(_CHUNK_ROW_GRANULARITY, rows // _CHUNK_ROW_GRANULARITY * _CHUNK_ROW_GRANULARITY)


def generic_default_chunk_rows(
    logical_dtype: torch.dtype,
    projection_features: int | torch.SymInt,
) -> int:
    """Return bounded row chunk size for dense, Trellis, and mixed-format FFNs."""
    if not isinstance(projection_features, int) or projection_features < 1:
        return DEFAULT_CHUNK_ROWS
    bytes_per_row = projection_features * logical_dtype.itemsize
    rows = _WORKSPACE_LIMIT_BYTES // max(bytes_per_row, 1)
    return max(
        _CHUNK_ROW_GRANULARITY,
        rows // _CHUNK_ROW_GRANULARITY * _CHUNK_ROW_GRANULARITY,
    )


def _validate_chunked_bias(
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


def build_convrot_int8_operands(  # noqa: PLR0913 - bundles flat custom_op schema tensors
    *,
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
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[ActivationSpec, LinearOperands, LinearOperands]:
    """Validate activation options and bundle flat ``custom_op`` tensors into operands."""
    activation = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        require_activation=True,
        name="ConvRot INT8 FFN",
    )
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


def _resolve_logical_dtype(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    logical_dtype: torch.dtype | None,
    *,
    has_prepared: bool,
) -> torch.dtype:
    """Resolve and validate the logical floating-point dtype for ConvRot INT8 FFN."""
    if has_prepared:
        if input.dtype is not torch.int8:
            raise ValueError(
                f"ConvRot INT8 FFN prepared_scale requires contiguous INT8 input, got {input.dtype}"
            )
        if logical_dtype is None:
            raise ValueError("ConvRot INT8 FFN prepared_scale requires logical_dtype")
        return logical_dtype
    if logical_dtype is None:
        return input.dtype
    if input.dtype is not logical_dtype:
        raise ValueError(
            f"ConvRot INT8 FFN logical_dtype {logical_dtype} must match input dtype {input.dtype}"
        )
    return logical_dtype


def validate_convrot_int8_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    down: LinearOperands,
    activation: ActivationSpec,
    chunk_rows: int,
    *,
    prepared_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> tuple[int, int, int, torch.dtype]:
    """Validate bounded ConvRot INT8 FFN metadata and return its dimensions and logical dtype."""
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

    resolved_dtype = _resolve_logical_dtype(
        input, logical_dtype, has_prepared=prepared_scale is not None
    )
    if prepared_scale is not None and (
        prepared_scale.dtype is not torch.float32
        or prepared_scale.device != input.device
        or prepared_scale.layout is not torch.strided
        or not prepared_scale.is_contiguous()
        or tuple(prepared_scale.shape) != tuple(input.shape[:-1])
    ):
        raise ValueError(
            "ConvRot INT8 FFN prepared_scale must be contiguous FP32 matching input leading shape"
        )
    for linear in (gate_up, down):
        validate_storage(
            linear.weight_qdata,
            linear.weight_scale,
            linear.group_size,
            resolved_dtype,
        )
        if linear.weight_qdata.device != input.device or linear.weight_scale.device != input.device:
            raise ValueError("ConvRot INT8 FFN operands must share a device")
        validate_activation_scale(linear.input_scale, input.device)

    activation_width = input_activation_width(activation.activation_fn)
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
            f"ConvRot INT8 {activation.activation_fn} FFN gate_up weight has "
            f"{projection_features} output features, expected "
            f"{activation_width * intermediate_features}"
        )
    _validate_chunked_bias(
        gate_up.bias,
        features=projection_features,
        input=input,
        name="gate_up",
    )
    _validate_chunked_bias(down.bias, features=output_features, input=input, name="down")
    differentiable = (
        input,
        gate_up.weight_scale,
        down.weight_scale,
        *(t for t in (prepared_scale, gate_up.bias, down.bias) if t is not None),
    )
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in differentiable):
        raise RuntimeError("ConvRot INT8 FFN is inference-only and does not support autograd")
    return input_features, intermediate_features, output_features, resolved_dtype


def _is_dtensor(value: object) -> bool:
    module = sys.modules.get("torch.distributed.tensor")
    if module is None:
        return False
    cls = getattr(module, "DTensor", None)
    return isinstance(cls, type) and isinstance(value, cls)


def _autocast_dtype(input: torch.Tensor) -> torch.dtype | None:  # noqa: A002
    device_type = input.device.type
    if not torch.amp.autocast_mode.is_autocast_available(device_type):
        return None
    if not torch.is_autocast_enabled(device_type):
        return None
    return torch.get_autocast_dtype(device_type)


def _effective_dtype(
    tensor: torch.Tensor,
    device_type: str,
    autocast_dtype: torch.dtype | None,
) -> torch.dtype:
    if (
        autocast_dtype is not None
        and tensor.is_floating_point()
        and tensor.device.type == device_type
        and tensor.dtype is not torch.float64
    ):
        return autocast_dtype
    return tensor.dtype


def _validate_supported_weight(weight: object, label: str) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"FFN {label} weight must be a torch.Tensor, got {type(weight).__name__}")
    if isinstance(weight, QuantizedWeight):
        if not (is_convrot_int8(weight) or is_convrot_trellis(weight)):
            raise TypeError(
                f"FFN does not support quantized {label} weight type {type(weight).__name__}"
            )
        require_untransposed(weight, "ffn")
    if weight.ndim != 2:
        raise ValueError(f"FFN {label} weight must be 2-D, got {weight.ndim}-D")
    return weight


def _validate_bias(
    bias: object,
    *,
    weight: torch.Tensor,
    weight_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    label: str,
) -> None:
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(
            f"FFN {label} bias must be a dense tensor or None, got {type(bias).__name__}"
        )
    if tuple(bias.shape) != (weight.shape[0],):
        raise ValueError(
            f"FFN {label} bias must have shape {(weight.shape[0],)}, got {tuple(bias.shape)}"
        )
    if bias.device != weight.device:
        raise ValueError(f"FFN {label} bias must share device {weight.device}, got {bias.device}")
    if bias.layout is not torch.strided:
        raise ValueError(f"FFN {label} bias must use strided layout")
    effective_dtype = bias.dtype if bias_dtype is None else bias_dtype
    if isinstance(weight, QuantizedWeight):
        if effective_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                f"FFN {label} bias must be float16, bfloat16, or float32, got {effective_dtype}"
            )
    elif effective_dtype is not weight_dtype:
        raise ValueError(
            f"FFN {label} bias dtype {effective_dtype} must match weight dtype {weight_dtype}"
        )


def _validate_residual_and_out(  # noqa: PLR0912
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> None:
    if not isinstance(python_indexing, bool):
        raise TypeError(f"python_indexing must be a bool, got {type(python_indexing).__name__}")
    if residual_gate is not None and residual is None:
        raise ValueError("FFN residual_gate requires residual")
    if residual_gate_indices is not None and residual_gate is None:
        raise ValueError("FFN residual_gate_indices requires residual_gate")

    expected_shape = (*leading_shape, out_features)
    for label, tensor in (("residual", residual), ("out", out)):
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight):
            raise TypeError(f"FFN {label} must be a dense tensor or None")
        if (
            tuple(tensor.shape) != expected_shape
            or tensor.dtype is not dtype
            or tensor.device != device
            or tensor.layout is not torch.strided
        ):
            raise ValueError(
                f"FFN {label} must be a strided tensor with shape {expected_shape}, "
                f"dtype {dtype}, and device {device}"
            )

    if residual_gate is not None:
        if not isinstance(residual_gate, torch.Tensor) or isinstance(
            residual_gate, QuantizedWeight
        ):
            raise TypeError("FFN residual_gate must be a dense tensor or None")
        if (
            residual_gate.dtype is not dtype
            or residual_gate.device != device
            or residual_gate.layout is not torch.strided
        ):
            raise ValueError(
                f"FFN residual_gate must be a strided tensor with dtype {dtype} on {device}"
            )
        if residual_gate_indices is not None:
            if (
                residual_gate.ndim != 2
                or residual_gate.shape[0] < 1
                or residual_gate.shape[-1] != out_features
                or residual_gate.stride(-1) != 1
            ):
                raise ValueError(
                    "Indexed FFN residual_gate must be a nonempty 2-D column-contiguous "
                    f"tensor with last dimension {out_features}"
                )
            if (
                not isinstance(residual_gate_indices, torch.Tensor)
                or isinstance(residual_gate_indices, QuantizedWeight)
                or residual_gate_indices.ndim != 1
                or residual_gate_indices.numel() != rows
                or residual_gate_indices.dtype not in (torch.int32, torch.int64)
                or residual_gate_indices.device != device
                or residual_gate_indices.layout is not torch.strided
                or not residual_gate_indices.is_contiguous()
            ):
                raise ValueError(
                    "FFN residual_gate_indices must be a 1-D contiguous INT32 or INT64 "
                    f"tensor with {rows} elements on {device}"
                )
        else:
            try:
                broadcast = torch.broadcast_shapes(residual_gate.shape, expected_shape)
            except RuntimeError as error:
                raise ValueError(
                    f"FFN residual_gate shape {tuple(residual_gate.shape)} is not broadcastable "
                    f"to {expected_shape}"
                ) from error
            if tuple(broadcast) != expected_shape:
                raise ValueError(
                    f"FFN residual_gate shape {tuple(residual_gate.shape)} must broadcast "
                    f"to {expected_shape}, got {tuple(broadcast)}"
                )


def _validate_quantized_weight_storage(
    device: torch.device,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    weight_dtype: torch.dtype,
    input_requires_grad: bool,
) -> None:
    if not isinstance(weight, QuantizedWeight):
        return
    if torch.is_grad_enabled() and (
        input_requires_grad or (bias is not None and bias.requires_grad)
    ):
        raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
    if is_convrot_int8(weight):
        weight._require_matrix("ffn")
        validate_storage(weight.qdata, weight.scale, weight.group_size, weight_dtype)
        validate_activation_scale(weight.act_per_tensor_scale, device)
        if torch.is_grad_enabled() and weight.scale.requires_grad:
            raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
        return
    if is_convrot_trellis(weight):
        weight._require_matrix("ffn")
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
        if torch.is_grad_enabled() and (
            weight.scale.requires_grad or weight.block_scales.requires_grad
        ):
            raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
        return


def _validate_ffn_input(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
) -> tuple[
    PreparedActivation | None,
    torch.Tensor,
    torch.device,
    int | torch.SymInt,
    tuple[int | torch.SymInt, ...],
    bool,
]:
    if isinstance(input, PreparedActivation):
        if input.data.ndim == 0 or not input.logical_dtype.is_floating_point:
            raise ValueError("FFN input must be a non-scalar floating-point activation")
        input_requires_grad = input.data.requires_grad or (
            input.scale is not None and input.scale.requires_grad
        )
        return (
            input,
            input.data,
            input.data.device,
            input.in_features,
            tuple(input.leading_shape),
            input_requires_grad,
        )
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError("ffn requires a dense tensor or PreparedActivation input")
    if input.ndim == 0 or not input.is_floating_point():
        raise ValueError("FFN input must be a non-scalar floating-point tensor")
    if input.layout is not torch.strided:
        raise ValueError("FFN input must use strided layout")
    return (
        None,
        input,
        input.device,
        input.shape[-1],
        tuple(input.shape[:-1]),
        input.requires_grad,
    )


def validate_ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> ValidatedFfn:
    """Validate metadata, storage, residual, and autograd contracts for :func:`ffn`."""
    input_tensors: tuple[torch.Tensor | None, ...] = (
        (input.data, input.scale)
        if isinstance(input, PreparedActivation)
        else ((input,) if isinstance(input, torch.Tensor) else ())
    )
    if any(
        _is_dtensor(tensor)
        for tensor in (
            *input_tensors,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            residual,
            residual_gate,
            residual_gate_indices,
            out,
        )
    ):
        raise TypeError(
            "piper_kernels.ops.ffn expects plain local tensors; "
            "unwrap distributed tensors before calling"
        )
    (
        prepared,
        device_tensor,
        input_device,
        input_in_features,
        leading_shape,
        input_requires_grad,
    ) = _validate_ffn_input(input)

    activation_spec = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        require_activation=True,
        name="FFN",
    )
    parsed_activation = activation_spec.activation_fn
    assert parsed_activation is not None
    if chunk_rows is not None and (
        isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1
    ):
        raise ValueError("FFN chunk_rows must be a positive integer")

    gate_up_weight = _validate_supported_weight(gate_up_weight, "gate_up")
    down_weight = _validate_supported_weight(down_weight, "down")

    autocast_dtype = _autocast_dtype(device_tensor)
    input_dtype = (
        prepared.logical_dtype
        if prepared is not None
        else _effective_dtype(device_tensor, input_device.type, autocast_dtype)
    )
    gu_dtype = _effective_dtype(gate_up_weight, input_device.type, autocast_dtype)
    down_dtype = _effective_dtype(down_weight, input_device.type, autocast_dtype)

    if gate_up_weight.device != input_device or down_weight.device != input_device:
        raise ValueError(
            "FFN input and weights must share a device, "
            f"got {input_device}/{gate_up_weight.device}/{down_weight.device}"
        )
    if gu_dtype is not input_dtype or down_dtype is not input_dtype:
        raise ValueError(
            "FFN input and weights must share a logical dtype, "
            f"got {input_dtype}/{gu_dtype}/{down_dtype}"
        )

    in_features = gate_up_weight.shape[1]
    intermediate_features = down_weight.shape[1]
    out_features = down_weight.shape[0]
    activation_width = input_activation_width(parsed_activation)
    if input_in_features != in_features:
        raise ValueError(f"FFN input has {input_in_features} features, expected {in_features}")
    if gate_up_weight.shape[0] != activation_width * intermediate_features:
        raise ValueError(
            f"FFN {parsed_activation} gate_up_weight has {gate_up_weight.shape[0]} output "
            f"features, expected {activation_width * intermediate_features}"
        )
    if prepared is not None:
        validate_prepared_compatibility(prepared, gate_up_weight)

    gu_bias_dtype = (
        None
        if gate_up_bias is None
        else _effective_dtype(gate_up_bias, input_device.type, autocast_dtype)
    )
    down_bias_dtype = (
        None
        if down_bias is None
        else _effective_dtype(down_bias, input_device.type, autocast_dtype)
    )
    _validate_bias(
        gate_up_bias,
        weight=gate_up_weight,
        weight_dtype=gu_dtype,
        bias_dtype=gu_bias_dtype,
        label="gate_up",
    )
    _validate_bias(
        down_bias,
        weight=down_weight,
        weight_dtype=down_dtype,
        bias_dtype=down_bias_dtype,
        label="down",
    )

    rows = math.prod(leading_shape)
    _validate_residual_and_out(
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        device=input_device,
        dtype=input_dtype,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )
    _validate_quantized_weight_storage(
        input_device,
        gate_up_weight,
        gate_up_bias,
        weight_dtype=gu_dtype,
        input_requires_grad=input_requires_grad,
    )
    _validate_quantized_weight_storage(
        input_device,
        down_weight,
        down_bias,
        weight_dtype=down_dtype,
        input_requires_grad=input_requires_grad,
    )

    requires_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            *input_tensors,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            residual,
            residual_gate,
            out,
        )
    )
    has_quantized_weight = isinstance(gate_up_weight, QuantizedWeight) or isinstance(
        down_weight, QuantizedWeight
    )
    if requires_grad and has_quantized_weight:
        raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
    if requires_grad and out is not None:
        raise RuntimeError("FFN with out= does not support autograd")
    if has_quantized_weight and device_tensor.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"Quantized FFN requires a supported CUDA or ROCm GPU, got {device_tensor.device}"
        )

    is_meta_or_fake = input_device.type == "meta" or (
        not torch.compiler.is_compiling() and detect_fake_mode() is not None
    )
    return ValidatedFfn(
        activation_spec=activation_spec,
        input_dtype=input_dtype,
        device=input_device,
        device_tensor=device_tensor,
        gu_dtype=gu_dtype,
        down_dtype=down_dtype,
        gu_bias_dtype=gu_bias_dtype,
        down_bias_dtype=down_bias_dtype,
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        requires_grad=requires_grad,
        is_meta_or_fake=is_meta_or_fake,
    )


__all__ = [
    "DEFAULT_CHUNK_ROWS",
    "LinearOperands",
    "ValidatedFfn",
    "build_convrot_int8_operands",
    "cast_dtype",
    "cast_optional_dtype",
    "default_chunk_rows",
    "generic_default_chunk_rows",
    "is_convrot_int8",
    "is_convrot_trellis",
    "validate_convrot_int8_ffn",
    "validate_ffn",
]
