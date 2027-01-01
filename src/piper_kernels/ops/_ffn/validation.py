"""Pure-Python operand, shape, residual, and chunk-sizing validation for ``ffn``."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    activation_width,
    parse_activation,
    validate_activation_op_args,
)
from piper_kernels._norm.validation import (
    Norm,
    unflatten_grouped_in_row,
    validate_norm,
    validate_norm_instance,
)
from piper_kernels._validation import (
    DEFAULT_WORKSPACE_BYTES,
    balance_chunk_size,
    in_fake_mode,
    require_strided,
    validate_workspace_bytes,
)
from piper_kernels.ops._linear._common import (
    SUPPORTED_BIAS_DTYPES,
    autocast_effective_dtype,
    linear_autocast_dtype,
    validate_bias_dtype,
)
from piper_kernels.ops._linear._common import cast_for_autocast as cast_dtype
from piper_kernels.ops._linear.validation import (
    is_convrot_int8,
    is_convrot_trellis,
    resolve_grouped_norm_layout,
    validate_prepared_compatibility,
)
from piper_kernels.weights._convrot.int8.validation import validate_storage
from piper_kernels.weights._convrot.trellis.validation import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._convrot.validation import validate_activation_scale
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed

DEFAULT_CHUNK_ROWS = 4_096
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

    activation: Activation
    norm: Norm | None
    grouped_in_row: bool
    flatten_groups: bool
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


def cast_optional_dtype(
    tensor: torch.Tensor | None,
    dtype: torch.dtype | None,
) -> torch.Tensor | None:
    """Cast an optional ``tensor`` to ``dtype`` when both are present and differ."""
    if tensor is None or dtype is None or tensor.dtype is dtype:
        return tensor
    return tensor.to(dtype=dtype)


def _aligned_default_chunk_rows(row_alignment: int) -> int:
    min_align = max(1, row_alignment)
    return max(min_align, (DEFAULT_CHUNK_ROWS // min_align) * min_align)


def _align_and_balance_chunk_rows(
    raw_rows: int,
    total_rows: int | torch.SymInt | None = None,
    *,
    row_alignment: int = 1,
) -> int:
    min_align = max(1, row_alignment)
    fit_rows = max(min_align, (max(1, raw_rows) // min_align) * min_align)
    if isinstance(total_rows, int) and total_rows <= fit_rows:
        return max(min_align, total_rows)
    alignment = (
        _CHUNK_ROW_GRANULARITY
        if (_CHUNK_ROW_GRANULARITY % min_align == 0 and fit_rows >= _CHUNK_ROW_GRANULARITY)
        else min_align
    )
    max_rows = (fit_rows // alignment) * alignment
    if not isinstance(total_rows, int):
        return max_rows
    return balance_chunk_size(total_rows, max_rows, alignment=alignment)


def resolve_convrot_int8_chunk_rows(
    gate_up_weight_qdata: torch.Tensor,
    down_weight_qdata: torch.Tensor,
    activation: Activation,
    *,
    adds_residual: bool,
    logical_dtype: torch.dtype,
    total_rows: int | torch.SymInt | None = None,
    workspace_bytes: int | None = None,
    norm_workspace_bytes_per_row: int = 0,
    row_alignment: int = 1,
) -> int:
    """Return bounded, balanced row chunk size for ConvRot INT8 FFNs fitting ``workspace_bytes``.

    Bounds reusable workspace to ``workspace_bytes`` (default 512 MiB) across unary and
    gated activations while amortizing per-chunk launches and accounting for standalone
    residual scratch when the output is wider than the gate/up workspace. Falls back to
    ``DEFAULT_CHUNK_ROWS`` (aligned to ``row_alignment``) when widths or budget are symbolic.
    """
    act_width = activation_width(activation)
    input_features = gate_up_weight_qdata.shape[1]
    projection_features = gate_up_weight_qdata.shape[0]
    output_features = down_weight_qdata.shape[0]
    if not all(
        isinstance(features, int)
        for features in (input_features, projection_features, output_features)
    ) or (workspace_bytes is not None and not isinstance(workspace_bytes, int)):
        return _aligned_default_chunk_rows(row_alignment)
    elem_size = logical_dtype.itemsize
    intermediate_features = projection_features // act_width
    projection_bytes = projection_features * elem_size
    preparation_bytes = max(input_features, intermediate_features) * torch.int8.itemsize
    scale_bytes = torch.float32.itemsize
    projected_output_bytes = (
        output_features * elem_size
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = (
        projection_bytes
        + preparation_bytes
        + scale_bytes
        + projected_output_bytes
        + norm_workspace_bytes_per_row
    )
    budget = DEFAULT_WORKSPACE_BYTES if workspace_bytes is None else workspace_bytes
    return _align_and_balance_chunk_rows(
        budget // max(bytes_per_row, 1),
        total_rows,
        row_alignment=row_alignment,
    )


def resolve_generic_chunk_rows(
    logical_dtype: torch.dtype,
    projection_features: int | torch.SymInt,
    activation: Activation,
    *,
    total_rows: int | torch.SymInt | None = None,
    workspace_bytes: int | None = None,
    norm_workspace_bytes_per_row: int = 0,
    row_alignment: int = 1,
) -> int:
    """Return bounded, balanced row chunk size for unquantized, Trellis, and mixed-format FFNs."""
    if (
        not isinstance(projection_features, int)
        or projection_features < 1
        or (workspace_bytes is not None and not isinstance(workspace_bytes, int))
    ):
        return _aligned_default_chunk_rows(row_alignment)
    intermediate_features = projection_features // activation_width(activation)
    bytes_per_row = (
        projection_features + intermediate_features
    ) * logical_dtype.itemsize + norm_workspace_bytes_per_row
    budget = DEFAULT_WORKSPACE_BYTES if workspace_bytes is None else workspace_bytes
    return _align_and_balance_chunk_rows(
        budget // max(bytes_per_row, 1),
        total_rows,
        row_alignment=row_alignment,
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
    validate_bias_dtype(bias, f"chunked ConvRot INT8 {name}")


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
    act_params: Sequence[float] | None = None,
) -> tuple[Activation, LinearOperands, LinearOperands]:
    """Validate activation options and bundle flat ``custom_op`` tensors into operands."""
    activation = validate_activation_op_args(
        activation_fn,
        up_first=up_first,
        act_params=act_params,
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
    activation: Activation,
    workspace_bytes: int | None = None,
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
    validate_workspace_bytes(workspace_bytes, operator="ConvRot INT8 FFN")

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

    act_width = activation_width(activation)
    input_features = gate_up.weight_qdata.shape[1]
    projection_features = gate_up.weight_qdata.shape[0]
    intermediate_features = down.weight_qdata.shape[1]
    output_features = down.weight_qdata.shape[0]
    if input.shape[-1] != input_features:
        raise ValueError(
            f"ConvRot INT8 FFN input has {input.shape[-1]} features, expected {input_features}"
        )
    if projection_features != act_width * intermediate_features:
        raise ValueError(
            f"ConvRot INT8 {activation.name} FFN gate_up weight has "
            f"{projection_features} output features, expected "
            f"{act_width * intermediate_features}"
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
            f"FFN {label} bias must be an unquantized tensor or None, got {type(bias).__name__}"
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
        if effective_dtype not in SUPPORTED_BIAS_DTYPES:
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
            raise TypeError(f"FFN {label} must be an unquantized tensor or None")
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
            raise TypeError("FFN residual_gate must be an unquantized tensor or None")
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
        raise TypeError("ffn requires an unquantized tensor or PreparedActivation input")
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


def _validate_ffn_norm_layout(
    device_tensor: torch.Tensor,
    norm: Norm | None,
    *,
    in_features: int | torch.SymInt,
    input_in_features: int | torch.SymInt,
    leading_shape: tuple[int | torch.SymInt, ...],
    input_dtype: torch.dtype,
) -> tuple[tuple[int | torch.SymInt, ...], bool, bool]:
    """Resolve grouped norm layout and validate ``norm`` metadata against ``device_tensor``."""
    if norm is None:
        if input_in_features != in_features:
            raise ValueError(f"FFN input has {input_in_features} features, expected {in_features}")
        return leading_shape, False, False

    affine_ref = norm._affine_ref
    if affine_ref is not None and affine_ref.ndim == 2:
        resolved_leading, grouped_in_row, flatten_groups = resolve_grouped_norm_layout(
            device_tensor,
            affine_ref,
            in_features,
            caller="FFN",
        )
    else:
        if input_in_features != in_features:
            raise ValueError(f"FFN input has {input_in_features} features, expected {in_features}")
        resolved_leading, grouped_in_row, flatten_groups = leading_shape, False, False

    if grouped_in_row and not flatten_groups:
        norm_gate = norm._gate
        if norm_gate is not None:
            require_strided(norm_gate, name="gate", allow_neg_conj=True)
            if tuple(norm_gate.shape) != tuple(device_tensor.shape):
                raise ValueError(
                    f"gate shape {tuple(norm_gate.shape)} must match x shape "
                    f"{tuple(device_tensor.shape)}"
                )
        val_x, val_norm = unflatten_grouped_in_row(device_tensor, norm)
    else:
        val_x, val_norm = device_tensor, norm
    validate_norm(val_x, val_norm, dtype=input_dtype, operator="FFN")
    return resolved_leading, grouped_in_row, flatten_groups


def _parse_ffn_norm(norm: Norm | None, *, has_prepared: bool) -> Norm | None:
    if norm is None:
        return None
    if has_prepared:
        raise ValueError("Cannot combine PreparedActivation input with norm")
    resolved_norm = validate_norm_instance(
        norm,
        operator="FFN",
        allowed_names=("rms", "layer"),
        allow_gate=True,
        allow_modulation=True,
    )
    for field_name, tensor in resolved_norm._iter_tensors(include_indices=True):
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedWeight):
            raise TypeError(
                f"FFN norm.{field_name} must be an unquantized torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
    return resolved_norm


def validate_ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation: Activation,
    norm: Norm | None = None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    workspace_bytes: int | None,
) -> ValidatedFfn:
    """Validate metadata, storage, norm, residual, and autograd contracts for :func:`ffn`."""
    input_tensors: tuple[torch.Tensor | None, ...] = (
        (input.data, input.scale)
        if isinstance(input, PreparedActivation)
        else ((input,) if isinstance(input, torch.Tensor) else ())
    )
    norm_all_tensors: tuple[torch.Tensor, ...] = (
        tuple(t for _, t in norm._iter_tensors(include_indices=True))
        if isinstance(norm, Norm)
        else ()
    )
    if any(
        _is_dtensor(tensor)
        for tensor in (
            *input_tensors,
            *norm_all_tensors,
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

    resolved_norm = _parse_ffn_norm(norm, has_prepared=prepared is not None)

    validated_activation = parse_activation(activation, require_activation=True, name="FFN")
    validate_workspace_bytes(workspace_bytes, operator="FFN")

    gate_up_weight = _validate_supported_weight(gate_up_weight, "gate_up")
    down_weight = _validate_supported_weight(down_weight, "down")

    autocast_dtype = linear_autocast_dtype(device_tensor)
    input_dtype = (
        prepared.logical_dtype
        if prepared is not None
        else autocast_effective_dtype(device_tensor, input_device.type, autocast_dtype)
    )
    gu_dtype = autocast_effective_dtype(gate_up_weight, input_device.type, autocast_dtype)
    down_dtype = autocast_effective_dtype(down_weight, input_device.type, autocast_dtype)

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
    act_width = activation_width(validated_activation)
    leading_shape, grouped_in_row, flatten_groups = _validate_ffn_norm_layout(
        device_tensor,
        resolved_norm,
        in_features=in_features,
        input_in_features=input_in_features,
        leading_shape=leading_shape,
        input_dtype=input_dtype,
    )
    if gate_up_weight.shape[0] != act_width * intermediate_features:
        raise ValueError(
            f"FFN {validated_activation.name} gate_up_weight has {gate_up_weight.shape[0]} output "
            f"features, expected {act_width * intermediate_features}"
        )
    if prepared is not None:
        validate_prepared_compatibility(prepared, gate_up_weight)

    gu_bias_dtype = (
        None
        if gate_up_bias is None
        else autocast_effective_dtype(gate_up_bias, input_device.type, autocast_dtype)
    )
    down_bias_dtype = (
        None
        if down_bias is None
        else autocast_effective_dtype(down_bias, input_device.type, autocast_dtype)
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

    norm_diff_tensors = (
        tuple(t for _, t in resolved_norm._iter_tensors()) if resolved_norm is not None else ()
    )
    effective_input_requires_grad = input_requires_grad or any(
        t.requires_grad for t in norm_diff_tensors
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
        input_requires_grad=effective_input_requires_grad,
    )
    _validate_quantized_weight_storage(
        input_device,
        down_weight,
        down_bias,
        weight_dtype=down_dtype,
        input_requires_grad=effective_input_requires_grad,
    )

    requires_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            *input_tensors,
            *norm_diff_tensors,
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
        not torch.compiler.is_compiling() and in_fake_mode((device_tensor,))
    )
    return ValidatedFfn(
        activation=validated_activation,
        norm=resolved_norm,
        grouped_in_row=grouped_in_row,
        flatten_groups=flatten_groups,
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
    "is_convrot_int8",
    "is_convrot_trellis",
    "resolve_convrot_int8_chunk_rows",
    "resolve_generic_chunk_rows",
    "validate_convrot_int8_ffn",
    "validate_ffn",
]
