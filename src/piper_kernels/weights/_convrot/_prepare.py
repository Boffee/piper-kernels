"""Pure-Python validation, wrapping, and reference helpers for ``prepare_for=`` ConvRot prep.

Keep this module strictly free of Triton imports so portable CPU, fake-tensor,
and ``torch.compile`` paths can validate and wrap prepared activations without
initializing GPU drivers.
"""

from __future__ import annotations

import contextlib

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._validation import reject_autograd, require_strided
from piper_kernels.weights._convrot._quantization import (
    dynamic_quantize_rows,
    validate_activation_scale,
)
from piper_kernels.weights._convrot._rotation import rotate_groups, validate_group_size
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._dispatch import QuantizedWeight, is_slot_contiguous


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def validate_convrot_prep_args(
    convrot_group_size: int | torch.SymInt,
    convrot_input_scale: torch.Tensor | None,
    *,
    operator: str,
    in_features: int | torch.SymInt,
    device: torch.device,
    in_features_label: str = "in_features",
) -> int:
    """Validate low-level ConvRot activation preparation args for fused ``prepare_for=`` ops."""
    if isinstance(convrot_group_size, bool) or not isinstance(
        convrot_group_size, (int, torch.SymInt)
    ):
        raise TypeError(
            f"{operator} convrot_group_size must be an integer, "
            f"got {type(convrot_group_size).__name__}"
        )
    if convrot_group_size == 0:
        if convrot_input_scale is not None:
            raise ValueError(f"{operator} convrot_input_scale requires convrot_group_size > 0")
        return 0
    resolved_group_size = validate_group_size(int(convrot_group_size))
    if isinstance(in_features, torch.SymInt):
        torch._check(
            in_features % resolved_group_size == 0,
            lambda: (
                f"{operator} {in_features_label} must be divisible by convrot_group_size "
                f"({resolved_group_size})"
            ),
        )
    elif in_features % resolved_group_size != 0:
        raise ValueError(
            f"{operator} {in_features_label} ({in_features}) must be divisible by "
            f"convrot_group_size ({resolved_group_size})"
        )
    if convrot_input_scale is not None:
        validate_activation_scale(convrot_input_scale, device)
    return resolved_group_size


def _validate_prepare_for_rank(
    prepare_for: torch.Tensor,
    *,
    operator: str,
    allow_3d: bool,
    input_shape: tuple[int | torch.SymInt, ...] | None,
    in_features_label: str,
) -> None:
    if allow_3d:
        if prepare_for.ndim not in (2, 3):
            raise ValueError(
                f"{operator} prepare_for weight must be 2-D [out, {in_features_label}] or "
                f"3-D [num_slots, out, {in_features_label}], got {tuple(prepare_for.shape)}"
            )
        if prepare_for.ndim == 3 and input_shape is not None and len(input_shape) < 2:
            raise ValueError(
                f"{operator} 3-D prepare_for weight requires input with at least 2 dims "
                f"[..., {in_features_label}], got {input_shape}"
            )
    elif prepare_for.ndim != 2:
        raise ValueError(
            f"{operator} prepare_for weight must be 2-D [out_features, {in_features_label}], "
            f"got {tuple(prepare_for.shape)}"
        )


def _check_equal_in_features(
    actual: int | torch.SymInt,
    expected: int | torch.SymInt,
    *,
    operator: str,
    in_features_label: str,
    expected_in_features_label: str,
) -> None:
    if isinstance(actual, torch.SymInt) or isinstance(expected, torch.SymInt):
        torch._check(
            actual == expected,
            lambda: (
                f"{operator} prepare_for weight {in_features_label} must match "
                f"{expected_in_features_label}"
            ),
        )
    elif actual != expected:
        raise ValueError(
            f"{operator} prepare_for weight {in_features_label} ({actual}) must match "
            f"{expected_in_features_label} ({expected})"
        )


def validate_prepare_for_weight(
    prepare_for: torch.Tensor,
    *,
    operator: str,
    device: torch.device,
    dtype: torch.dtype,
    in_features: int | torch.SymInt,
    allow_3d: bool = False,
    input_shape: tuple[int | torch.SymInt, ...] | None = None,
    in_features_label: str = "in_features",
    expected_in_features_label: str = "input.shape[-1]",
    dtype_label: str = "input",
) -> tuple[int, torch.Tensor | None]:
    """Validate optional downstream ``prepare_for`` weight and return ``(group_size, scale)``."""
    if not isinstance(prepare_for, torch.Tensor):
        raise TypeError(
            f"{operator} prepare_for must be a torch.Tensor or None, "
            f"got {type(prepare_for).__name__}"
        )
    _validate_prepare_for_rank(
        prepare_for,
        operator=operator,
        allow_3d=allow_3d,
        input_shape=input_shape,
        in_features_label=in_features_label,
    )
    if prepare_for.device != device:
        raise ValueError(
            f"{operator} prepare_for weight must be on {device}, got {prepare_for.device}"
        )
    if prepare_for.dtype is not dtype:
        raise ValueError(
            f"{operator} prepare_for weight dtype ({prepare_for.dtype}) "
            f"must match {dtype_label} dtype ({dtype})"
        )
    _check_equal_in_features(
        prepare_for.shape[-1],
        in_features,
        operator=operator,
        in_features_label=in_features_label,
        expected_in_features_label=expected_in_features_label,
    )
    if isinstance(prepare_for, QuantizedWeight):
        if not isinstance(prepare_for, (ConvRotInt8Tensor, ConvRotTrellisTensor)):
            raise TypeError(
                f"{operator} prepare_for does not support quantized weight type "
                f"{type(prepare_for).__name__}"
            )
        prepare_for._validate_storage_for_export()
        if isinstance(prepare_for, ConvRotInt8Tensor):
            reject_autograd(
                prepare_for,
                prepare_for.scale,
                prepare_for.act_per_tensor_scale,
                operator=operator,
            )
            return int(prepare_for.group_size), prepare_for.act_per_tensor_scale
        reject_autograd(
            prepare_for,
            prepare_for.scale,
            prepare_for.block_scales,
            operator=operator,
        )
        return int(prepare_for.group_size), None
    require_strided(prepare_for, name=f"{operator} prepare_for weight")
    if prepare_for.ndim == 3 and not is_slot_contiguous(prepare_for):
        raise ValueError(f"{operator} 3-D prepare_for weight must be contiguous per expert slot")
    reject_autograd(prepare_for, operator=operator)
    return 0, None


def wrap_prepared_activation(
    data: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int = 0,
    scale: torch.Tensor | None = None,
    input_scale_source: torch.Tensor | None = None,
    clone_unquantized: bool = False,
) -> PreparedActivation:
    """Wrap ConvRot INT8 or unquantized activation tensors into :class:`PreparedActivation`."""
    if group_size > 0:
        if scale is None:
            raise ValueError("ConvRot INT8 PreparedActivation requires a scale tensor")
        return PreparedActivation(
            format="convrot_int8",
            data=data,
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            scale=scale,
            group_size=group_size,
            input_scale_source=input_scale_source,
        )
    resolved = data.resolve_neg().resolve_conj()
    unquantized_data = (
        resolved.clone(memory_format=torch.contiguous_format)
        if clone_unquantized
        else resolved.contiguous()
    )
    return PreparedActivation(
        format="unquantized",
        data=unquantized_data,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def prepare_activation_reference(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    *,
    group_size: int,
    input_scale: torch.Tensor | None = None,
    clone_unquantized: bool = False,
) -> PreparedActivation:
    """Portable FP32 PyTorch reference for ConvRot INT8 / unquantized ``prepare_for=`` snapshots."""
    leading = tuple(input.shape[:-1])
    in_features = input.shape[-1]
    if group_size == 0:
        return wrap_prepared_activation(
            input,
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=in_features,
            clone_unquantized=clone_unquantized,
        )
    if input.numel() == 0:
        return wrap_prepared_activation(
            torch.empty((*leading, in_features), dtype=torch.int8, device=input.device),
            logical_dtype=input.dtype,
            leading_shape=leading,
            in_features=in_features,
            group_size=group_size,
            scale=torch.empty(leading, dtype=torch.float32, device=input.device),
            input_scale_source=input_scale,
        )
    with _autocast_disabled(input.device):
        x_2d = input.reshape(-1, in_features)
        rotated = rotate_groups(x_2d.to(torch.float32), group_size)
        if input_scale is not None:
            scale = input_scale.to(device=input.device, dtype=torch.float32).reshape(())
            qdata = (rotated / scale).round().clamp(-128, 127).to(torch.int8)
            row_scales = scale.expand(x_2d.shape[0]).contiguous()
        else:
            qdata, row_scales = dynamic_quantize_rows(rotated)
            row_scales = row_scales.squeeze(-1).contiguous()
    return wrap_prepared_activation(
        qdata.reshape((*leading, in_features)).contiguous(),
        logical_dtype=input.dtype,
        leading_shape=leading,
        in_features=in_features,
        group_size=group_size,
        scale=row_scales.reshape(leading).contiguous(),
        input_scale_source=input_scale,
    )


def validate_head_prepare_for(
    prepare_for: torch.Tensor | None,
    *,
    query: torch.Tensor,
    operator: str,
) -> tuple[int, torch.Tensor | None]:
    """Validate optional 2-D ``prepare_for`` weight against a 4-D ``[B, S, Hq, D]`` query."""
    if prepare_for is None:
        return 0, None
    require_strided(query, name=f"{operator} query")
    if query.ndim != 4:
        raise ValueError(
            f"{operator} query must have shape [batch, sequence, heads, head_dim], "
            f"got {tuple(query.shape)}"
        )
    return validate_prepare_for_weight(
        prepare_for,
        operator=operator,
        device=query.device,
        dtype=query.dtype,
        in_features=query.shape[2] * query.shape[3],
        expected_in_features_label="q_heads * head_dim",
        dtype_label="query",
    )


def wrap_head_prepared_output(
    out: torch.Tensor,
    *,
    query: torch.Tensor,
    group_size: int,
    qscale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
) -> PreparedActivation:
    """Wrap 4-D float or 3-D ConvRot INT8 head-attention output into :class:`PreparedActivation`."""
    batch, seq_q, q_heads, head_dim = query.shape
    in_features = q_heads * head_dim
    return wrap_prepared_activation(
        out if group_size > 0 else out.reshape(batch, seq_q, in_features),
        logical_dtype=query.dtype,
        leading_shape=(batch, seq_q),
        in_features=in_features,
        group_size=group_size,
        scale=qscale,
        input_scale_source=input_scale,
    )


__all__ = [
    "prepare_activation_reference",
    "validate_convrot_prep_args",
    "validate_head_prepare_for",
    "validate_prepare_for_weight",
    "wrap_head_prepared_output",
    "wrap_prepared_activation",
]
