"""Offload-first unquantized and quantized MoE FFN operators over 3-D slot weights."""

from __future__ import annotations

import math

import torch

from piper_kernels._input_activations import ActivationSpec
from piper_kernels.ops._linear._ops import PreparedInput
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._dispatch import QuantizedWeight

from . import _ops
from .reference import MoEActivation, validate_moe_activation

_SUPPORTED_LOGICAL_DTYPES = _ops._SUPPORTED_LOGICAL_DTYPES


def _extract_quantized_storage(
    gate_up_weight: ConvRotInt8Tensor | ConvRotTrellisTensor,
    down_weight: ConvRotInt8Tensor | ConvRotTrellisTensor,
    *,
    activation_fn: MoEActivation,
    act: ActivationSpec,
) -> tuple[_ops._MoEWeightStorage, torch.dtype, int, torch.device, str]:
    gate_up_weight._validate_storage_for_export()
    down_weight._validate_storage_for_export()
    if gate_up_weight.dtype is not down_weight.dtype:
        raise ValueError(
            "MoE gate_up_weight and down_weight must share logical_dtype, "
            f"got {gate_up_weight.dtype} and {down_weight.dtype}"
        )
    if gate_up_weight.group_size != down_weight.group_size:
        raise ValueError(
            "MoE gate_up_weight and down_weight must share group_size, "
            f"got {gate_up_weight.group_size} and {down_weight.group_size}"
        )
    if isinstance(gate_up_weight, ConvRotTrellisTensor):
        assert isinstance(down_weight, ConvRotTrellisTensor)
        storage = _ops._MoEWeightStorage(
            gate_up_qdata=gate_up_weight.bitstreams,
            gate_up_scale=gate_up_weight.scale.squeeze(2),
            down_qdata=down_weight.bitstreams,
            down_scale=down_weight.scale.squeeze(2),
            group_size=gate_up_weight.group_size,
            activation_fn=activation_fn,
            up_first=act.up_first,
            gate_up_block_scales=gate_up_weight.block_scales,
            down_block_scales=down_weight.block_scales,
            gate_up_row_offsets=gate_up_weight.row_offsets,
            down_row_offsets=down_weight.row_offsets,
            gate_up_slot_offsets=gate_up_weight.slot_offsets,
            down_slot_offsets=down_weight.slot_offsets,
            gate_up_block_size=gate_up_weight.block_size,
            down_block_size=down_weight.block_size,
            gate_bound=act.gate_bound,
            up_bound=act.up_bound,
            gate_alpha=act.gate_alpha,
            up_bias=act.up_bias,
        )
        weight_format = "convrot_trellis"
    else:
        assert isinstance(down_weight, ConvRotInt8Tensor)
        storage = _ops._MoEWeightStorage(
            gate_up_qdata=gate_up_weight.qdata,
            gate_up_scale=gate_up_weight.scale.squeeze(2),
            down_qdata=down_weight.qdata,
            down_scale=down_weight.scale.squeeze(2),
            group_size=gate_up_weight.group_size,
            activation_fn=activation_fn,
            up_first=act.up_first,
            gate_bound=act.gate_bound,
            up_bound=act.up_bound,
            gate_alpha=act.gate_alpha,
            up_bias=act.up_bias,
        )
        weight_format = "convrot_int8"
    return (
        storage,
        gate_up_weight.dtype,
        int(down_weight.shape[1]),
        down_weight.device,
        weight_format,
    )


def _extract_weight_storage(
    gate_up_weight: object,
    down_weight: object,
    *,
    activation_fn: MoEActivation,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
) -> tuple[_ops._MoEWeightStorage, torch.dtype, int, torch.device, str]:
    act = validate_moe_activation(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    if not isinstance(gate_up_weight, torch.Tensor) or not isinstance(down_weight, torch.Tensor):
        raise TypeError(
            "MoE gate_up_weight and down_weight must be torch.Tensor instances, "
            f"got {type(gate_up_weight).__name__} and {type(down_weight).__name__}"
        )
    if gate_up_weight.ndim != 3 or down_weight.ndim != 3:
        raise ValueError(
            "MoE gate_up_weight and down_weight must be 3-D [num_slots, out, in] tensors, "
            f"got {gate_up_weight.ndim}-D and {down_weight.ndim}-D"
        )

    if isinstance(gate_up_weight, QuantizedWeight) or isinstance(down_weight, QuantizedWeight):
        if type(gate_up_weight) is not type(down_weight):
            raise ValueError(
                "MoE gate_up_weight and down_weight must use the same weight format, "
                f"got {type(gate_up_weight).__name__} and {type(down_weight).__name__}"
            )
        if isinstance(gate_up_weight, (ConvRotTrellisTensor, ConvRotInt8Tensor)):
            assert isinstance(down_weight, (ConvRotTrellisTensor, ConvRotInt8Tensor))
            return _extract_quantized_storage(
                gate_up_weight, down_weight, activation_fn=activation_fn, act=act
            )
        raise TypeError(f"MoE FFN does not support weight type {type(gate_up_weight).__name__}")

    if gate_up_weight.dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"Unquantized MoE weight dtype must be float16, bfloat16, or float32, "
            f"got {gate_up_weight.dtype}"
        )
    if down_weight.dtype is not gate_up_weight.dtype:
        raise ValueError(
            "Unquantized MoE gate_up_weight and down_weight must share dtype, "
            f"got {gate_up_weight.dtype} and {down_weight.dtype}"
        )
    storage = _ops._MoEWeightStorage(
        gate_up_qdata=gate_up_weight,
        gate_up_scale=None,
        down_qdata=down_weight,
        down_scale=None,
        group_size=0,
        activation_fn=activation_fn,
        up_first=act.up_first,
        gate_bound=act.gate_bound,
        up_bound=act.up_bound,
        gate_alpha=act.gate_alpha,
        up_bias=act.up_bias,
    )
    return (
        storage,
        gate_up_weight.dtype,
        int(down_weight.shape[1]),
        down_weight.device,
        "unquantized",
    )


def _unwrap_int8_prepared_input(
    prepared_input: PreparedInput,
    *,
    expected_leading: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    data_2d: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        prepared_input.data.dtype is not torch.int8
        or prepared_input.scale is None
        or prepared_input.scale.dtype is not torch.float32
        or prepared_input.scale.device != device
        or prepared_input.scale.layout is not torch.strided
        or not prepared_input.scale.is_contiguous()
        or tuple(prepared_input.scale.shape) != expected_leading
    ):
        raise ValueError("MoE INT8 prepared_input requires contiguous int8 data and float32 scale")
    return data_2d, prepared_input.scale.view(rows)


def _unwrap_prepared_input(
    prepared_input: PreparedInput | None,
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    *,
    weight_format: str,
    logical_dtype: torch.dtype,
    hidden_size: int,
    device: torch.device,
    group_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if prepared_input is None:
        return None, None
    if not isinstance(prepared_input, PreparedInput):
        raise TypeError(f"Expected PreparedInput or None, got {type(prepared_input).__name__}")
    expected_leading = tuple(input.shape[:-1])
    if (
        tuple(prepared_input.leading_shape) != expected_leading
        or prepared_input.in_features != hidden_size
        or prepared_input.logical_dtype is not logical_dtype
        or prepared_input.data.device != device
        or prepared_input.input_scale_source is not None
    ):
        raise ValueError("MoE prepared_input does not match weights")
    expected_data_shape = (*expected_leading, hidden_size)
    if (
        prepared_input.data.layout is not torch.strided
        or not prepared_input.data.is_contiguous()
        or tuple(prepared_input.data.shape) != expected_data_shape
    ):
        raise ValueError("MoE prepared_input data must be contiguous and match input shape")
    rows = math.prod(expected_leading)
    data_2d = prepared_input.data.view(rows, hidden_size)

    if weight_format != "unquantized":
        if prepared_input.format != "convrot_int8" or prepared_input.group_size != group_size:
            raise ValueError("MoE prepared_input does not match weights")
        return _unwrap_int8_prepared_input(
            prepared_input,
            expected_leading=expected_leading,
            rows=rows,
            data_2d=data_2d,
            device=device,
        )

    if prepared_input.format != "dense" or prepared_input.group_size != 0:
        raise ValueError("MoE prepared_input does not match weights")
    if prepared_input.scale is not None:
        raise ValueError("MoE prepared_input scale must be None")
    if prepared_input.data.dtype is not logical_dtype:
        raise ValueError(
            f"MoE prepared_input data must be {logical_dtype}, got {prepared_input.data.dtype}"
        )
    return data_2d, None


def moe_ffn(  # noqa: PLR0913 - mirrors piper_kernels.ops.ffn activation & routing controls
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    activation_fn: MoEActivation = "swiglu",
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    expert_to_slot: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
    prepared_input: PreparedInput | None = None,
    active_slots_hint: int | None = None,
) -> torch.Tensor:
    """Execute a routed MoE FFN over 3-D unquantized or quantized slot weights.

    ``gate_up_weight`` (``[num_slots, gate_up_out, H]``) and ``down_weight``
    (``[num_slots, H, I]``) may be plain FP16/BF16/FP32 tensors, 3-D
    :class:`~piper_kernels.weights.ConvRotInt8Tensor` weights, or 3-D
    :class:`~piper_kernels.weights.ConvRotTrellisTensor` weights (including
    zero-copy byte-slab or paged-arena views built via ``from_storage``).
    """
    if not isinstance(accumulate, bool):
        raise TypeError("MoE accumulate must be a bool")
    if accumulate and out is None:
        raise ValueError("accumulate=True requires a caller-owned out tensor")

    storage, logical_dtype, hidden_size, device, weight_format = _extract_weight_storage(
        gate_up_weight,
        down_weight,
        activation_fn=activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    if input.dtype is not logical_dtype:
        raise ValueError(
            f"MoE input dtype {input.dtype} must match weight logical_dtype {logical_dtype}"
        )

    prepared_data, prepared_scale = _unwrap_prepared_input(
        prepared_input,
        input,
        weight_format=weight_format,
        logical_dtype=logical_dtype,
        hidden_size=hidden_size,
        device=device,
        group_size=storage.group_size,
    )

    if active_slots_hint is None:
        hint = 0
    else:
        if isinstance(active_slots_hint, bool) or not isinstance(
            active_slots_hint, (int, torch.SymInt)
        ):
            raise TypeError("MoE active_slots_hint must be an integer or None")
        if active_slots_hint <= 0:
            raise ValueError("MoE active_slots_hint must be positive")
        hint = active_slots_hint

    return _ops.dispatch_moe_ffn(
        _ops._MoEOperands(
            input=input,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            weights=storage,
            expert_to_slot=expert_to_slot,
            prepared_data=prepared_data,
            prepared_scale=prepared_scale,
            out=out,
            accumulate=accumulate,
            active_slots_hint=hint,
        )
    )


__all__ = [
    "MoEActivation",
    "moe_ffn",
]
