"""Triton-free operand, weight-storage, prepared-activation, and aliasing validators for MoE."""

from __future__ import annotations

import math

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import (
    ActivationSpec,
    InputActivation,
    PreparedActivation,
    validate_activation_spec,
)
from piper_kernels._validation import require_strided
from piper_kernels.ops._linear._splitk import INT8_MAX_REDUCTION_WIDTH
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.trellis.tensor import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.validation import validate_bitstream_alignment
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._dispatch import is_slot_contiguous as _is_slot_contiguous
from piper_kernels.weights.trellis._layout import validate_block_size

from .contracts import MoEOperands, MoEWeightKind, MoEWeightOperands

SUPPORTED_LOGICAL_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def validate_moe_activation(
    activation_fn: str,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> ActivationSpec:
    """Validate MoE activation name, half order, bounds, slope, and up bias (SymFloat-safe)."""
    return validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        require_activation=True,
        name="MoE",
    )


def validate_convrot_widths(
    label: str,
    group_size: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Validate ConvRot group divisibility and INT32 reduction-width bounds."""
    validate_group_size(group_size)
    if hidden_size % group_size or intermediate_size % group_size:
        raise ValueError(f"{label} dimensions must be divisible by group_size {group_size}")
    if hidden_size > INT8_MAX_REDUCTION_WIDTH or intermediate_size > INT8_MAX_REDUCTION_WIDTH:
        raise ValueError(
            f"{label} widths must not exceed {INT8_MAX_REDUCTION_WIDTH} "
            f"for INT32 accumulation, got hidden_size={hidden_size}, "
            f"intermediate_size={intermediate_size}"
        )


def _require_strided_contiguous(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    require_strided(tensor, name=name)
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous per expert slot")


def _require_slot_contiguous(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    require_strided(tensor, name=name)
    if not _is_slot_contiguous(tensor):
        raise ValueError(f"{name} must be contiguous per expert slot")


def _extract_quantized_storage(
    gate_up_weight: ConvRotInt8Tensor | ConvRotTrellisTensor,
    down_weight: ConvRotInt8Tensor | ConvRotTrellisTensor,
    *,
    activation_fn: InputActivation,
    act: ActivationSpec,
) -> tuple[MoEWeightOperands, torch.dtype, int, torch.device, str]:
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
        storage = MoEWeightOperands(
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
        storage = MoEWeightOperands(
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


def extract_weight_storage(
    gate_up_weight: object,
    down_weight: object,
    *,
    activation_fn: InputActivation,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
) -> tuple[MoEWeightOperands, torch.dtype, int, torch.device, str]:
    """Validate and unpack unquantized or quantized 3-D MoE weight tensors."""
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

    if gate_up_weight.dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"Unquantized MoE weight dtype must be float16, bfloat16, or float32, "
            f"got {gate_up_weight.dtype}"
        )
    if down_weight.dtype is not gate_up_weight.dtype:
        raise ValueError(
            "Unquantized MoE gate_up_weight and down_weight must share dtype, "
            f"got {gate_up_weight.dtype} and {down_weight.dtype}"
        )
    storage = MoEWeightOperands(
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


def _unwrap_int8_prepared_activation(
    prepared: PreparedActivation,
    *,
    expected_leading: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    device: torch.device,
) -> torch.Tensor:
    if (
        prepared.data.dtype is not torch.int8
        or prepared.scale is None
        or prepared.scale.dtype is not torch.float32
        or prepared.scale.device != device
        or prepared.scale.layout is not torch.strided
        or not prepared.scale.is_contiguous()
        or tuple(prepared.scale.shape) != expected_leading
    ):
        raise ValueError(
            "MoE INT8 PreparedActivation requires contiguous int8 data and float32 scale"
        )
    return prepared.scale.view(rows)


def unwrap_prepared_activation(
    prepared: PreparedActivation,
    *,
    weight_format: str,
    logical_dtype: torch.dtype,
    hidden_size: int,
    device: torch.device,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.dtype | None]:
    """Validate and unwrap a ``PreparedActivation`` for unquantized or quantized MoE weights."""
    expected_leading = tuple(prepared.leading_shape)
    if (
        len(expected_leading) < 1
        or prepared.in_features != hidden_size
        or prepared.logical_dtype is not logical_dtype
        or prepared.data.device != device
        or prepared.input_scale_source is not None
    ):
        raise ValueError("MoE PreparedActivation does not match weights")
    expected_data_shape = (*expected_leading, hidden_size)
    if (
        prepared.data.layout is not torch.strided
        or not prepared.data.is_contiguous()
        or tuple(prepared.data.shape) != expected_data_shape
    ):
        raise ValueError("MoE PreparedActivation data must be contiguous and match shape")
    rows = math.prod(expected_leading)

    if weight_format != "unquantized":
        if prepared.format != "convrot_int8" or prepared.group_size != group_size:
            raise ValueError("MoE PreparedActivation does not match weights")
        prep_scale = _unwrap_int8_prepared_activation(
            prepared,
            expected_leading=expected_leading,
            rows=rows,
            device=device,
        )
        return prepared.data, prep_scale, logical_dtype

    if prepared.format != "unquantized" or prepared.group_size != 0:
        raise ValueError("MoE PreparedActivation does not match weights")
    if prepared.scale is not None:
        raise ValueError("MoE PreparedActivation scale must be None")
    if prepared.data.dtype is not logical_dtype:
        raise ValueError(
            f"MoE PreparedActivation data must be {logical_dtype}, got {prepared.data.dtype}"
        )
    return prepared.data, None, None


def validate_active_slots_hint(active_slots_hint: int | None) -> int:
    """Validate public ``active_slots_hint`` (positive integer or ``None``)."""
    if active_slots_hint is None:
        return 0
    if isinstance(active_slots_hint, bool) or not isinstance(
        active_slots_hint, (int, torch.SymInt)
    ):
        raise TypeError("MoE active_slots_hint must be an integer or None")
    if active_slots_hint <= 0:
        raise ValueError("MoE active_slots_hint must be positive")
    return active_slots_hint


def _validate_trellis_projection(  # noqa: PLR0913 - checks flat Trellis projection tensors
    *,
    name: str,
    qdata: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int | torch.SymInt,
    num_slots: int,
    out_features: int,
    in_features: int,
    device: torch.device,
) -> int:
    if isinstance(block_size, bool) or not isinstance(block_size, (int, torch.SymInt)):
        raise TypeError(f"MoE {name}_block_size must be an integer, got {block_size!r}")
    resolved_block_size = int(block_size) if isinstance(block_size, torch.SymInt) else block_size
    validate_block_size(resolved_block_size)
    if in_features % resolved_block_size:
        raise ValueError(
            f"ConvRot Trellis MoE {name} width {in_features} must be divisible by "
            f"block_size {resolved_block_size}"
        )
    expected_blocks = in_features // resolved_block_size
    if row_offsets is None:
        raise ValueError(f"ConvRot Trellis MoE {name}_row_offsets is required")
    if slot_offsets is None:
        raise ValueError(f"ConvRot Trellis MoE {name}_slot_offsets is required")

    _require_strided_contiguous(qdata, name=f"{name}_qdata", device=device)
    _require_slot_contiguous(block_scales, name=f"{name}_block_scales", device=device)
    _require_slot_contiguous(scale, name=f"{name}_scale", device=device)

    if qdata.dtype is not torch.uint8:
        raise ValueError(f"ConvRot Trellis MoE {name}_qdata must be uint8, got {qdata.dtype}")
    if qdata.ndim != 1:
        raise ValueError(
            f"ConvRot Trellis MoE 1-D {name}_qdata must be 1-D [total_bytes], "
            f"got {tuple(qdata.shape)}"
        )
    validate_bitstream_alignment(qdata, prefix=f"ConvRot Trellis MoE 1-D {name}")
    if block_scales.dtype is not torch.uint8 or tuple(block_scales.shape) != (
        num_slots,
        out_features,
        expected_blocks,
    ):
        raise ValueError(
            f"ConvRot Trellis MoE {name}_block_scales must be uint8 with shape "
            f"{(num_slots, out_features, expected_blocks)}, "
            f"got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    if scale.dtype is not torch.float32 or tuple(scale.shape) != (num_slots, out_features):
        raise ValueError(
            f"ConvRot Trellis MoE {name}_scale must be float32 with shape "
            f"{(num_slots, out_features)}, got {scale.dtype} {tuple(scale.shape)}"
        )

    _require_slot_contiguous(row_offsets, name=f"{name}_row_offsets", device=device)
    if row_offsets.dtype is not torch.int32 or tuple(row_offsets.shape) != (
        num_slots,
        out_features + 1,
    ):
        raise ValueError(
            f"ConvRot Trellis MoE {name}_row_offsets must be int32 with shape "
            f"{(num_slots, out_features + 1)}, got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )

    _require_strided_contiguous(slot_offsets, name=f"{name}_slot_offsets", device=device)
    if slot_offsets.dtype is not torch.int64 or tuple(slot_offsets.shape) != (num_slots,):
        raise ValueError(
            f"ConvRot Trellis MoE {name}_slot_offsets must be int64 with shape {(num_slots,)}, "
            f"got {slot_offsets.dtype} {tuple(slot_offsets.shape)}"
        )
    return resolved_block_size


def _validate_trellis_storage(
    weights: MoEWeightOperands,
    group_size: int,
    device: torch.device,
) -> tuple[MoEWeightKind, int, int, int, torch.device]:
    validate_group_size(group_size)
    if weights.gate_up_scale is None or weights.down_scale is None:
        raise ValueError("ConvRot Trellis MoE weights require gate_up_scale and down_scale")
    if (
        weights.gate_up_block_scales is None
        or weights.down_block_scales is None
        or weights.gate_up_block_scales.ndim != 3
        or weights.down_block_scales.ndim != 3
    ):
        raise ValueError(
            "ConvRot Trellis MoE weights require 3-D gate_up_block_scales and down_block_scales"
        )
    if weights.gate_up_block_scales.shape[0] != weights.down_block_scales.shape[0]:
        raise ValueError("MoE gate_up and down tensors must have matching slot counts")
    if isinstance(weights.down_block_size, bool) or not isinstance(
        weights.down_block_size, (int, torch.SymInt)
    ):
        raise TypeError(f"MoE down_block_size must be an integer, got {weights.down_block_size!r}")
    resolved_down_bs = (
        int(weights.down_block_size)
        if isinstance(weights.down_block_size, torch.SymInt)
        else weights.down_block_size
    )
    validate_block_size(resolved_down_bs)
    num_slots, hidden_size, down_blocks = weights.down_block_scales.shape
    intermediate_size = down_blocks * resolved_down_bs
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("MoE hidden_size and intermediate_size must be positive")
    validate_convrot_widths("ConvRot Trellis MoE", group_size, hidden_size, intermediate_size)
    gate_up_out = intermediate_size * (2 if weights.activation.is_gated else 1)
    _validate_trellis_projection(
        name="gate_up",
        qdata=weights.gate_up_qdata,
        block_scales=weights.gate_up_block_scales,
        scale=weights.gate_up_scale,
        row_offsets=weights.gate_up_row_offsets,
        slot_offsets=weights.gate_up_slot_offsets,
        block_size=weights.gate_up_block_size,
        num_slots=num_slots,
        out_features=gate_up_out,
        in_features=hidden_size,
        device=device,
    )
    _validate_trellis_projection(
        name="down",
        qdata=weights.down_qdata,
        block_scales=weights.down_block_scales,
        scale=weights.down_scale,
        row_offsets=weights.down_row_offsets,
        slot_offsets=weights.down_slot_offsets,
        block_size=resolved_down_bs,
        num_slots=num_slots,
        out_features=hidden_size,
        in_features=intermediate_size,
        device=device,
    )
    return "convrot_trellis", num_slots, hidden_size, intermediate_size, device


def _validate_unquantized_storage(
    weights: MoEWeightOperands,
    group_size: int,
    device: torch.device,
) -> tuple[MoEWeightKind, int, int, int, torch.device]:
    if group_size != 0:
        raise ValueError(f"Unquantized MoE requires group_size=0, got {group_size}")
    if weights.gate_up_scale is not None or weights.down_scale is not None:
        raise ValueError("Unquantized MoE weights must not provide gate_up_scale or down_scale")
    num_slots, hidden_size, intermediate_size = weights.down_qdata.shape
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("MoE hidden_size and intermediate_size must be positive")
    gate_up_out = intermediate_size * (2 if weights.activation.is_gated else 1)
    if weights.down_qdata.dtype is not weights.gate_up_qdata.dtype or tuple(
        weights.gate_up_qdata.shape
    ) != (num_slots, gate_up_out, hidden_size):
        raise ValueError("Unquantized MoE weight storage shapes or dtypes are invalid")
    return "unquantized", num_slots, hidden_size, intermediate_size, device


def _validate_int8_storage(
    weights: MoEWeightOperands,
    group_size: int,
    device: torch.device,
) -> tuple[MoEWeightKind, int, int, int, torch.device]:
    if weights.gate_up_scale is None or weights.down_scale is None:
        raise ValueError("ConvRot INT8 MoE weights require gate_up_scale and down_scale")
    _require_slot_contiguous(weights.gate_up_scale, name="gate_up_scale", device=device)
    _require_slot_contiguous(weights.down_scale, name="down_scale", device=device)
    validate_group_size(group_size)
    num_slots, hidden_size, intermediate_size = weights.down_qdata.shape
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("MoE hidden_size and intermediate_size must be positive")
    validate_convrot_widths("ConvRot INT8 MoE", group_size, hidden_size, intermediate_size)
    gate_up_out = intermediate_size * (2 if weights.activation.is_gated else 1)
    if (
        weights.down_qdata.dtype is not torch.int8
        or weights.gate_up_scale.dtype is not torch.float32
        or weights.down_scale.dtype is not torch.float32
        or tuple(weights.gate_up_qdata.shape) != (num_slots, gate_up_out, hidden_size)
        or tuple(weights.gate_up_scale.shape) != (num_slots, gate_up_out)
        or tuple(weights.down_scale.shape) != (num_slots, hidden_size)
    ):
        raise ValueError("ConvRot INT8 MoE weight storage shapes or dtypes are invalid")
    return "convrot_int8", num_slots, hidden_size, intermediate_size, device


def _validate_weight_storage(
    weights: MoEWeightOperands,
) -> tuple[MoEWeightKind, int, int, int, torch.device]:
    validate_moe_activation(
        weights.activation_fn,
        up_first=weights.up_first,
        gate_bound=weights.gate_bound,
        up_bound=weights.up_bound,
        gate_alpha=weights.gate_alpha,
        up_bias=weights.up_bias,
    )
    group_size = weights.group_size
    if isinstance(group_size, bool) or not isinstance(group_size, (int, torch.SymInt)):
        raise TypeError(f"MoE group_size must be an integer, got {group_size!r}")
    if isinstance(group_size, torch.SymInt):
        group_size = int(group_size)

    device = weights.gate_up_qdata.device
    if weights.has_trellis:
        return _validate_trellis_storage(weights, group_size, device)

    if weights.gate_up_qdata.ndim != 3 or weights.down_qdata.ndim != 3:
        raise ValueError("MoE qdata tensors must be 3-D [num_slots, out, in]")
    if weights.gate_up_qdata.shape[0] != weights.down_qdata.shape[0]:
        raise ValueError("MoE gate_up and down tensors must have matching slot counts")

    _require_slot_contiguous(weights.gate_up_qdata, name="gate_up_qdata", device=device)
    _require_slot_contiguous(weights.down_qdata, name="down_qdata", device=device)

    if weights.gate_up_qdata.dtype in SUPPORTED_LOGICAL_DTYPES:
        return _validate_unquantized_storage(weights, group_size, device)

    if weights.gate_up_qdata.dtype is torch.int8:
        return _validate_int8_storage(weights, group_size, device)

    raise ValueError(
        "MoE gate_up_qdata must be fp16/bf16/fp32 (unquantized), int8 (ConvRot INT8), or uint8 "
        f"with Trellis block scales (ConvRot Trellis), got {weights.gate_up_qdata.dtype}"
    )


def _validate_prepared_scale(
    inp: torch.Tensor,
    prepared_scale: torch.Tensor,
    *,
    rows: int,
    weight_device: torch.device,
) -> None:
    if not inp.is_contiguous():
        raise ValueError("MoE prepared int8 input must be contiguous")
    if prepared_scale.dtype is not torch.float32:
        raise ValueError(
            "ConvRot INT8 prepared activation requires contiguous [rows] float32 scale"
        )
    _require_strided_contiguous(prepared_scale, name="MoE prepared_scale", device=weight_device)
    if tuple(prepared_scale.shape) != (rows,):
        raise ValueError(
            "ConvRot INT8 prepared activation requires contiguous [rows] float32 scale"
        )


def _validate_input_and_prepared(
    ops: MoEOperands,
    *,
    weight_format: MoEWeightKind,
    hidden_size: int,
    weight_device: torch.device,
) -> tuple[torch.dtype, int]:
    inp = ops.input
    if inp.ndim < 2 or inp.shape[-1] != hidden_size:
        raise ValueError(f"MoE input must have shape [..., {hidden_size}], got {tuple(inp.shape)}")
    if ops.prepared_scale is not None:
        if weight_format == "unquantized":
            raise ValueError("MoE prepared_scale must be None for unquantized weights")
        if inp.dtype is not torch.int8:
            raise ValueError("MoE prepared_scale must be None unless input is contiguous int8")
        if ops.logical_dtype not in SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                f"MoE logical_dtype must be fp16, bf16, or fp32, got {ops.logical_dtype}"
            )
        resolved_dtype = ops.logical_dtype
    else:
        if inp.dtype not in SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(f"MoE input must be fp16, bf16, or fp32, got {inp.dtype}")
        if ops.logical_dtype is not None and ops.logical_dtype is not inp.dtype:
            raise ValueError(
                f"MoE logical_dtype {ops.logical_dtype} must match input dtype {inp.dtype}"
            )
        resolved_dtype = inp.dtype
    if weight_format == "unquantized" and resolved_dtype is not ops.weights.gate_up_qdata.dtype:
        raise ValueError(
            f"MoE input dtype {resolved_dtype} must match unquantized weight dtype "
            f"{ops.weights.gate_up_qdata.dtype}"
        )
    if inp.device != weight_device:
        raise ValueError(f"MoE input device {inp.device} must match weights on {weight_device}")
    if inp.layout is not torch.strided:
        raise ValueError("MoE input must use strided layout")
    rows = math.prod(inp.shape[:-1])
    if ops.prepared_scale is not None:
        _validate_prepared_scale(inp, ops.prepared_scale, rows=rows, weight_device=weight_device)
    return resolved_dtype, rows


def _validate_out_tensor(
    out: torch.Tensor,
    inp: torch.Tensor,
    *,
    resolved_dtype: torch.dtype,
    hidden_size: int,
    rows: int,
    weight_device: torch.device,
) -> None:
    if (
        out.shape != inp.shape
        or out.dtype is not resolved_dtype
        or out.device != weight_device
        or out.layout is not torch.strided
        or out.stride(-1) != 1
    ):
        raise ValueError("MoE out tensor must match input shape/dtype/device with stride(-1)==1")
    require_strided(out, name="MoE out tensor")
    if rows > 0:
        try:
            out_2d = out.view(rows, hidden_size)
        except RuntimeError as error:
            raise ValueError(
                "MoE out tensor leading dimensions must be viewable as 2-D [rows, H]"
            ) from error
        if rows > 1 and out_2d.stride(0) < hidden_size:
            raise ValueError("MoE out tensor rows must not overlap in storage")
    if out.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )


def _validate_routing_and_out(
    ops: MoEOperands,
    *,
    resolved_dtype: torch.dtype,
    hidden_size: int,
    rows: int,
    weight_device: torch.device,
) -> None:
    inp = ops.input
    if ops.topk_ids.shape[:-1] != inp.shape[:-1] or ops.topk_weights.shape != ops.topk_ids.shape:
        raise ValueError(
            "MoE topk_ids and topk_weights must share leading shape "
            f"{tuple(inp.shape[:-1])} and matching top_k"
        )
    if ops.topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"MoE topk_ids must be int32 or int64, got {ops.topk_ids.dtype}")
    if ops.topk_weights.dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"MoE topk_weights must be fp16, bf16, or fp32, got {ops.topk_weights.dtype}"
        )
    if ops.topk_ids.device != weight_device or ops.topk_weights.device != weight_device:
        raise ValueError("MoE routing tensors must share the weight device")
    if ops.topk_ids.layout is not torch.strided or ops.topk_weights.layout is not torch.strided:
        raise ValueError("MoE routing tensors must use strided layout")

    if ops.expert_to_slot is not None:
        if ops.expert_to_slot.ndim != 1 or ops.expert_to_slot.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("MoE expert_to_slot must be 1-D int32 or int64")
        if (
            ops.expert_to_slot.device != weight_device
            or ops.expert_to_slot.layout is not torch.strided
        ):
            raise ValueError("MoE expert_to_slot must be strided on the weight device")

    if ops.out is not None:
        _validate_out_tensor(
            ops.out,
            inp,
            resolved_dtype=resolved_dtype,
            hidden_size=hidden_size,
            rows=rows,
            weight_device=weight_device,
        )


def validate_op_operands(ops: MoEOperands) -> tuple[MoEWeightKind, int, int]:
    """Validate all custom-op MoE operand tensors, metadata, shapes, and dtypes."""
    if not isinstance(ops.accumulate, bool):
        raise TypeError("MoE accumulate must be a bool")
    if isinstance(ops.active_slots_hint, bool) or not isinstance(
        ops.active_slots_hint, (int, torch.SymInt)
    ):
        raise TypeError("MoE active_slots_hint must be an integer")
    if ops.active_slots_hint < 0:
        raise ValueError("MoE active_slots_hint must be non-negative")

    weight_format, num_slots, hidden_size, _inter, weight_device = _validate_weight_storage(
        ops.weights
    )
    resolved_dtype, rows = _validate_input_and_prepared(
        ops,
        weight_format=weight_format,
        hidden_size=hidden_size,
        weight_device=weight_device,
    )
    _validate_routing_and_out(
        ops,
        resolved_dtype=resolved_dtype,
        hidden_size=hidden_size,
        rows=rows,
        weight_device=weight_device,
    )
    return weight_format, num_slots, rows


def reject_autograd(ops: MoEOperands) -> None:
    """Reject gradient-tracking tensors on inference-only MoE FFN calls."""
    if not torch.is_grad_enabled():
        return
    w = ops.weights
    if ops.input.requires_grad:
        raise RuntimeError("MoE FFN is inference-only and does not support gradients on input")
    if ops.topk_weights.requires_grad:
        raise RuntimeError("MoE FFN does not support gradients on topk_weights")
    if any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            w.gate_up_qdata,
            w.down_qdata,
            w.gate_up_scale,
            w.down_scale,
            w.gate_up_block_scales,
            w.down_block_scales,
        )
    ):
        raise RuntimeError("MoE weights do not support autograd")
    if ops.prepared_scale is not None and ops.prepared_scale.requires_grad:
        raise RuntimeError("MoE prepared_scale does not support autograd")
    if ops.out is not None and ops.out.requires_grad:
        raise RuntimeError("MoE out tensor must not require gradients")


def _concrete_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _tensor_span_elements(tensor: torch.Tensor) -> int | None:
    span = 0
    for size_raw, stride_raw in zip(tensor.shape, tensor.stride(), strict=True):
        size = _concrete_int(size_raw)
        stride = _concrete_int(stride_raw)
        if size is None or stride is None:
            return None
        span += (size - 1) * stride
    return span


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    numel = _concrete_int(tensor.numel())
    storage_offset = _concrete_int(tensor.storage_offset())
    span = _tensor_span_elements(tensor)
    if numel in (None, 0) or storage_offset is None or span is None:
        return None
    elem_size = tensor.element_size()
    start = storage_offset * elem_size
    end = start + (span + 1) * elem_size
    if isinstance(tensor, FakeTensor):
        return start, end
    if tensor.device.type == "meta":
        return None
    storage_ptr = tensor.untyped_storage().data_ptr()
    return None if storage_ptr == 0 else (storage_ptr + start, storage_ptr + end)


def tensors_overlap(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Return True when ``first`` and ``second`` overlap in storage."""
    if first.device != second.device:
        return False
    is_fake = isinstance(first, FakeTensor) or isinstance(second, FakeTensor)
    if is_fake and first.untyped_storage() is not second.untyped_storage():
        return False
    first_range = _storage_byte_range(first)
    second_range = _storage_byte_range(second)
    if first_range is None or second_range is None:
        if is_fake and first.untyped_storage() is second.untyped_storage():
            return _concrete_int(first.numel()) != 0 and _concrete_int(second.numel()) != 0
        return False
    return first_range[0] < second_range[1] and second_range[0] < first_range[1]


def reject_weight_aliasing(ops: MoEOperands) -> None:
    """Reject in-place MoE outputs whose storage overlaps any weight tensor."""
    out = ops.out
    assert out is not None
    for weight_tensor in ops.weights.tensors():
        if weight_tensor is not None and tensors_overlap(out, weight_tensor):
            raise ValueError("MoE out tensor must not alias weight storage")


__all__ = [
    "SUPPORTED_LOGICAL_DTYPES",
    "extract_weight_storage",
    "reject_autograd",
    "reject_weight_aliasing",
    "tensors_overlap",
    "unwrap_prepared_activation",
    "validate_active_slots_hint",
    "validate_convrot_widths",
    "validate_moe_activation",
    "validate_op_operands",
]
