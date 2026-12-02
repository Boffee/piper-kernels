"""Unified feed-forward network operator across dense and quantized weights."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    InputActivation,
    input_activation_width,
    parse_input_activation,
    validate_up_first,
)
from piper_kernels._residual import ResidualAdd, validate_residual_add
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._views import require_untransposed

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Placement

    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
    from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
    from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
    from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

_GENERIC_WORKSPACE_LIMIT_BYTES = 512 * 1_024 * 1_024
_GENERIC_CHUNK_GRANULARITY = 128


@dataclass(frozen=True, slots=True)
class _ValidatedFfn:
    activation_fn: InputActivation
    input_dtype: torch.dtype
    gu_dtype: torch.dtype
    down_dtype: torch.dtype
    gu_bias_dtype: torch.dtype | None
    down_bias_dtype: torch.dtype | None
    leading_shape: tuple[int | torch.SymInt, ...]
    rows: int | torch.SymInt
    out_features: int | torch.SymInt
    requires_grad: bool


def _is_loaded_instance(value: object, module_name: str, class_name: str) -> bool:
    module = sys.modules.get(module_name)
    if module is None:
        return False
    cls = getattr(module, class_name, None)
    return isinstance(cls, type) and isinstance(value, cls)


def _is_dtensor(value: object) -> bool:
    return _is_loaded_instance(value, "torch.distributed.tensor", "DTensor")


def _is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    return _is_loaded_instance(
        weight, "piper_kernels.weights.convrot.int8.tensor", "ConvRotInt8Tensor"
    )


def _is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    return _is_loaded_instance(
        weight, "piper_kernels.weights.convrot.trellis.tensor", "ConvRotTrellisTensor"
    )


def _is_convrot_nvfp4(weight: object) -> TypeGuard[ConvRotNVFP4Tensor]:
    return _is_loaded_instance(
        weight, "piper_kernels.weights.convrot.nvfp4.tensor", "ConvRotNVFP4Tensor"
    )


def _is_nvfp4(weight: object) -> TypeGuard[PiperNVFP4Tensor]:
    return _is_loaded_instance(weight, "piper_kernels.weights.nvfp4.tensor", "PiperNVFP4Tensor")


def _in_fake_mode() -> bool:
    from torch._guards import detect_fake_mode  # noqa: PLC0415

    return detect_fake_mode() is not None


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


def _cast_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype is dtype else tensor.to(dtype=dtype)


def _validate_supported_weight(weight: object, label: str) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"FFN {label} weight must be a torch.Tensor, got {type(weight).__name__}")
    if isinstance(weight, QuantizedWeight):
        if not (_is_convrot_int8(weight) or _is_convrot_trellis(weight) or _is_nvfp4(weight)):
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
    if _is_convrot_int8(weight):
        from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
            validate_activation_scale,
            validate_storage,
        )

        weight._require_matrix("ffn")
        validate_storage(weight.qdata, weight.scale, weight.group_size, weight_dtype)
        validate_activation_scale(weight.act_per_tensor_scale, device)
        if torch.is_grad_enabled() and weight.scale.requires_grad:
            raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
        return
    if _is_convrot_trellis(weight):
        from piper_kernels.weights.convrot.trellis.tensor import (  # noqa: PLC0415
            validate_storage as validate_trellis_storage,
        )

        validate_trellis_storage(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.block_size,
            weight.group_size,
            weight_dtype,
            row_offsets=weight.row_offsets,
            act_per_tensor_scale=weight.act_per_tensor_scale,
            require_contiguous=True,
        )
        if torch.is_grad_enabled() and (
            weight.scale.requires_grad or weight.block_scales.requires_grad
        ):
            raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
        return
    if _is_nvfp4(weight):
        from piper_kernels.linear.nvfp4 import _validation as nvfp4_validation  # noqa: PLC0415
        from piper_kernels.weights.nvfp4 import _layout as nvfp4_layout  # noqa: PLC0415

        require_swizzled = weight.act_quant is not None or _is_convrot_nvfp4(weight)
        if not (
            weight_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.ndim == 2
            and weight.block_size == nvfp4_layout.BLOCK_SIZE
            and (weight.is_swizzled_scales if require_swizzled else True)
            and (weight.per_tensor_scale is None or weight.per_tensor_scale.ndim == 0)
        ):
            raise ValueError(
                "NVFP4 FFN requires matching floating-point dense activation and "
                "canonical block-16 NVFP4 weight"
            )
        if weight.act_quant is not None:
            group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
            name = "ConvRot NVFP4 FFN" if group_size else "NVFP4 FFN"
            in_features = weight.shape[1]
            if isinstance(in_features, int) and (in_features < 16 or in_features % 16):
                raise ValueError(f"{name} input features must be a positive multiple of 16")
            if group_size and isinstance(in_features, int) and in_features % group_size:
                raise ValueError(
                    f"ConvRot NVFP4 FFN features {in_features} must be divisible by group size "
                    f"{group_size}"
                )
            nvfp4_validation.validate_activation_scale(
                weight.act_per_tensor_scale,
                weight.act_quant == "dynamic",
                device,
                name,
            )
        if torch.is_grad_enabled() and (
            weight.per_tensor_scale is not None and weight.per_tensor_scale.requires_grad
        ):
            raise RuntimeError("Quantized FFN is inference-only and does not support autograd")


def _can_use_fused_residual(
    *,
    out: torch.Tensor | None,
    leading_shape: tuple[int | torch.SymInt, ...],
    out_features: int | torch.SymInt,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
) -> bool:
    if out is not None and not out.is_contiguous():
        return False
    if residual_gate is None or residual_gate_indices is not None:
        return True
    if tuple(residual_gate.shape) in ((out_features,), (1, out_features)):
        return residual_gate.stride(-1) == 1
    if tuple(residual_gate.shape) == (*leading_shape, out_features):
        return residual_gate.is_contiguous()
    return False


def _prepare_residual_target(
    residual: torch.Tensor,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if out is residual:
        return residual
    if out is None:
        return residual.clone(memory_format=torch.contiguous_format)
    out.copy_(residual)
    return out


def _build_fused_residual(
    *,
    target: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
) -> ResidualAdd | None:
    """Construct a ``ResidualAdd`` when the residual matches the fused epilogue contract."""
    if not target.is_contiguous():
        return None
    if residual_gate is None:
        gate = target.new_ones((1, out_features))
        indices = torch.zeros((rows,), dtype=torch.int32, device=target.device)
        return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
    if residual_gate_indices is not None:
        return ResidualAdd(
            base=target,
            gate=residual_gate,
            gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
    if tuple(residual_gate.shape) in ((out_features,), (1, out_features)) and (
        residual_gate.stride(-1) == 1
    ):
        gate = residual_gate.view(1, out_features)
        indices = torch.zeros((rows,), dtype=torch.int32, device=target.device)
        return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
    if tuple(residual_gate.shape) == (*leading_shape, out_features) and (
        residual_gate.is_contiguous()
    ):
        gate = residual_gate.view(rows, out_features)
        indices = torch.arange(rows, dtype=torch.int32, device=target.device)
        return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
    return None


def _apply_generic_residual(
    projection: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if residual is None:
        if out is None:
            return projection
        out.copy_(projection)
        return out
    if residual_gate is None:
        result = (residual.float() + projection.float()).to(projection.dtype)
    elif residual_gate_indices is not None:
        selected = residual_gate.index_select(
            0,
            torch.where(
                residual_gate_indices < 0,
                residual_gate_indices + residual_gate.shape[0],
                residual_gate_indices,
            )
            if python_indexing
            else residual_gate_indices,
        ).reshape(projection.shape)
        result = (residual.float() + selected.float() * projection.float()).to(projection.dtype)
    else:
        result = (residual.float() + residual_gate.float() * projection.float()).to(
            projection.dtype
        )
    if out is None:
        return result
    out.copy_(result)
    return out


def _run_convrot_int8_fast_path(  # noqa: PLR0913
    converted_input: torch.Tensor,
    gate_up: ConvRotInt8Tensor,
    down: ConvRotInt8Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> torch.Tensor:
    from . import _convrot_int8 as int8_ffn  # noqa: PLC0415

    contiguous_input = converted_input.contiguous()
    canonical_gu_bias = None if gate_up_bias is None else gate_up_bias.contiguous()
    canonical_down_bias = None if down_bias is None else down_bias.contiguous()
    resolved_chunk_rows = (
        int8_ffn.default_chunk_rows(
            contiguous_input,
            gate_up.qdata,
            down.qdata,
            activation_fn,
            adds_residual=residual is not None,
        )
        if chunk_rows is None
        else chunk_rows
    )
    gu_operands = int8_ffn.LinearOperands(
        gate_up.qdata,
        gate_up.scale,
        canonical_gu_bias,
        gate_up.group_size,
        gate_up.act_per_tensor_scale,
    )
    down_operands = int8_ffn.LinearOperands(
        down.qdata,
        down.scale,
        canonical_down_bias,
        down.group_size,
        down.act_per_tensor_scale,
    )
    is_compiling = torch.compiler.is_compiling()

    if residual is not None:
        if _can_use_fused_residual(
            out=out,
            leading_shape=leading_shape,
            out_features=out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
        ):
            int8_ffn.validate_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            )
            target = _prepare_residual_target(residual, out)
            fused_residual = _build_fused_residual(
                target=target,
                leading_shape=leading_shape,
                rows=rows,
                out_features=out_features,
                residual_gate=residual_gate,
                residual_gate_indices=residual_gate_indices,
                python_indexing=python_indexing,
            )
            assert fused_residual is not None
            validate_residual_add(contiguous_input, fused_residual, out_features)
            if is_compiling:
                int8_ffn.convrot_int8_ffn_update_op(
                    contiguous_input,
                    gate_up.qdata,
                    gate_up.scale,
                    canonical_gu_bias,
                    gate_up.group_size,
                    down.qdata,
                    down.scale,
                    canonical_down_bias,
                    down.group_size,
                    activation_fn,
                    target,
                    fused_residual.gate,
                    fused_residual.gate_indices,
                    fused_residual.python_indexing,
                    resolved_chunk_rows,
                    None,
                    None,
                    gate_up.act_per_tensor_scale,
                    down.act_per_tensor_scale,
                    up_first,
                )
            else:
                int8_ffn.run_chunked_ffn(
                    contiguous_input,
                    gu_operands,
                    down_operands,
                    activation_fn,
                    resolved_chunk_rows,
                    up_first=up_first,
                    residual_add=fused_residual,
                )
            return target
        # Broadcastable non-indexed residual_gate or non-contiguous out fallback.
        if is_compiling:
            proj = int8_ffn.convrot_int8_ffn_op(
                contiguous_input,
                gate_up.qdata,
                gate_up.scale,
                canonical_gu_bias,
                gate_up.group_size,
                down.qdata,
                down.scale,
                canonical_down_bias,
                down.group_size,
                activation_fn,
                resolved_chunk_rows,
                gate_up.act_per_tensor_scale,
                down.act_per_tensor_scale,
                up_first,
            )
        else:
            proj = int8_ffn.run_chunked_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            )
        return _apply_generic_residual(
            proj,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    if is_compiling:
        result = int8_ffn.convrot_int8_ffn_op(
            contiguous_input,
            gate_up.qdata,
            gate_up.scale,
            canonical_gu_bias,
            gate_up.group_size,
            down.qdata,
            down.scale,
            canonical_down_bias,
            down.group_size,
            activation_fn,
            resolved_chunk_rows,
            gate_up.act_per_tensor_scale,
            down.act_per_tensor_scale,
            up_first,
        )
        if out is not None:
            out.copy_(result)
            return out
        return result

    if out is not None and out.is_contiguous():
        return int8_ffn.run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_fn,
            resolved_chunk_rows,
            up_first=up_first,
            out=out,
        )
    result = int8_ffn.run_chunked_ffn(
        contiguous_input,
        gu_operands,
        down_operands,
        activation_fn,
        resolved_chunk_rows,
        up_first=up_first,
    )
    return result if out is None else _copy_into(result, out)


def _copy_into(source: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    out.copy_(source)
    return out


def _run_nvfp4_fast_path(  # noqa: PLR0913
    converted_input: torch.Tensor,
    gate_up: PiperNVFP4Tensor,
    down: PiperNVFP4Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> torch.Tensor:
    from piper_kernels.linear.nvfp4._functional import canonical_weight_scale  # noqa: PLC0415

    from . import _nvfp4 as nvfp4_ffn  # noqa: PLC0415

    contiguous_input = converted_input.contiguous()
    canonical_gu_bias = None if gate_up_bias is None else gate_up_bias.contiguous()
    canonical_down_bias = None if down_bias is None else down_bias.contiguous()
    gu_scale = canonical_weight_scale(gate_up)
    down_scale = canonical_weight_scale(down)
    gu_group = gate_up.group_size if _is_convrot_nvfp4(gate_up) else None
    down_group = down.group_size if _is_convrot_nvfp4(down) else None
    gu_dynamic = gate_up.act_quant == "dynamic"
    down_dynamic = down.act_quant == "dynamic"
    resolved_chunk_rows = (
        nvfp4_ffn.default_chunk_rows(
            contiguous_input,
            gate_up.qdata,
            down.qdata,
            activation_fn,
            adds_residual=residual is not None,
        )
        if chunk_rows is None
        else chunk_rows
    )
    gu_operands = nvfp4_ffn.LinearOperands(
        gate_up.qdata,
        gu_scale,
        gate_up.per_tensor_scale,
        gate_up.act_per_tensor_scale,
        canonical_gu_bias,
        gu_dynamic,
        gu_group,
        gate_up.high_first,
    )
    down_operands = nvfp4_ffn.LinearOperands(
        down.qdata,
        down_scale,
        down.per_tensor_scale,
        down.act_per_tensor_scale,
        canonical_down_bias,
        down_dynamic,
        down_group,
        down.high_first,
    )
    is_compiling = torch.compiler.is_compiling()

    if residual is not None:
        if _can_use_fused_residual(
            out=out,
            leading_shape=leading_shape,
            out_features=out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
        ):
            nvfp4_ffn.validate_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            )
            target = _prepare_residual_target(residual, out)
            fused_residual = _build_fused_residual(
                target=target,
                leading_shape=leading_shape,
                rows=rows,
                out_features=out_features,
                residual_gate=residual_gate,
                residual_gate_indices=residual_gate_indices,
                python_indexing=python_indexing,
            )
            assert fused_residual is not None
            validate_residual_add(contiguous_input, fused_residual, out_features)
            if is_compiling:
                nvfp4_ffn.nvfp4_ffn_update_op(
                    contiguous_input,
                    gate_up.qdata,
                    gu_scale,
                    gate_up.per_tensor_scale,
                    gate_up.act_per_tensor_scale,
                    canonical_gu_bias,
                    gu_dynamic,
                    gu_group,
                    gate_up.high_first,
                    down.qdata,
                    down_scale,
                    down.per_tensor_scale,
                    down.act_per_tensor_scale,
                    canonical_down_bias,
                    down_dynamic,
                    down_group,
                    down.high_first,
                    activation_fn,
                    target,
                    fused_residual.gate,
                    fused_residual.gate_indices,
                    fused_residual.python_indexing,
                    resolved_chunk_rows,
                    None,
                    None,
                    up_first,
                )
            else:
                nvfp4_ffn.run_chunked_ffn(
                    contiguous_input,
                    gu_operands,
                    down_operands,
                    activation_fn,
                    resolved_chunk_rows,
                    up_first=up_first,
                    residual_add=fused_residual,
                )
            return target
        proj = (
            nvfp4_ffn.nvfp4_ffn_op(
                contiguous_input,
                gate_up.qdata,
                gu_scale,
                gate_up.per_tensor_scale,
                gate_up.act_per_tensor_scale,
                canonical_gu_bias,
                gu_dynamic,
                gu_group,
                gate_up.high_first,
                down.qdata,
                down_scale,
                down.per_tensor_scale,
                down.act_per_tensor_scale,
                canonical_down_bias,
                down_dynamic,
                down_group,
                down.high_first,
                activation_fn,
                resolved_chunk_rows,
                up_first,
            )
            if is_compiling
            else nvfp4_ffn.run_chunked_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            )
        )
        return _apply_generic_residual(
            proj,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    if is_compiling:
        result = nvfp4_ffn.nvfp4_ffn_op(
            contiguous_input,
            gate_up.qdata,
            gu_scale,
            gate_up.per_tensor_scale,
            gate_up.act_per_tensor_scale,
            canonical_gu_bias,
            gu_dynamic,
            gu_group,
            gate_up.high_first,
            down.qdata,
            down_scale,
            down.per_tensor_scale,
            down.act_per_tensor_scale,
            canonical_down_bias,
            down_dynamic,
            down_group,
            down.high_first,
            activation_fn,
            resolved_chunk_rows,
            up_first,
        )
        if out is not None:
            out.copy_(result)
            return out
        return result

    if out is not None and out.is_contiguous():
        return nvfp4_ffn.run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_fn,
            resolved_chunk_rows,
            up_first=up_first,
            out=out,
        )
    result = nvfp4_ffn.run_chunked_ffn(
        contiguous_input,
        gu_operands,
        down_operands,
        activation_fn,
        resolved_chunk_rows,
        up_first=up_first,
    )
    return result if out is None else _copy_into(result, out)


def _generic_default_chunk_rows(
    input: torch.Tensor,  # noqa: A002
    projection_features: int | torch.SymInt,
) -> int:
    if not isinstance(projection_features, int) or projection_features < 1:
        return 4_096
    bytes_per_row = projection_features * input.element_size()
    rows = _GENERIC_WORKSPACE_LIMIT_BYTES // max(bytes_per_row, 1)
    return max(
        _GENERIC_CHUNK_GRANULARITY,
        rows // _GENERIC_CHUNK_GRANULARITY * _GENERIC_CHUNK_GRANULARITY,
    )


def _run_generic_ffn_slice(
    input_slice: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
) -> torch.Tensor:
    if not isinstance(gate_up_weight, QuantizedWeight) and not isinstance(
        down_weight, QuantizedWeight
    ):
        projected = F.linear(input_slice, gate_up_weight, gate_up_bias)
        if activation_fn == "gelu_tanh":
            activated = F.gelu(projected.float(), approximate="tanh").to(projected.dtype)
        else:
            first, second = projected.float().chunk(2, dim=-1)
            gate, up = (second, first) if up_first else (first, second)
            activated = (F.silu(gate) * up).to(projected.dtype)
        return F.linear(activated, down_weight, down_bias)

    from piper_kernels.linear import linear_prepared, prepare_linear_input  # noqa: PLC0415

    prepared_in = prepare_linear_input(input_slice, gate_up_weight)
    projected = linear_prepared(prepared_in, gate_up_weight, gate_up_bias)
    prepared_act = prepare_linear_input(
        projected,
        down_weight,
        activation_fn=activation_fn,
        up_first=up_first,
    )
    return linear_prepared(prepared_act, down_weight, down_bias)


def _run_generic_ffn(  # noqa: PLR0913
    converted_input: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
    requires_grad: bool,
) -> torch.Tensor:
    is_compiling = torch.compiler.is_compiling()
    default_chunk = _generic_default_chunk_rows(converted_input, gate_up_weight.shape[0])
    resolved_chunk = default_chunk if chunk_rows is None else chunk_rows
    should_chunk = (
        isinstance(rows, int)
        and rows > resolved_chunk
        and (not is_compiling or chunk_rows is not None)
    )
    if not should_chunk:
        projected = _run_generic_ffn_slice(
            converted_input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation_fn,
            up_first,
        )
        return _apply_generic_residual(
            projected,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    assert isinstance(rows, int)
    input_2d = converted_input.reshape(rows, converted_input.shape[-1])
    if requires_grad:
        residual_2d = None if residual is None else residual.reshape(rows, out_features)
        expanded_gate_2d = (
            None
            if residual_gate is None or residual_gate_indices is not None
            else residual_gate.expand(*leading_shape, out_features).reshape(rows, out_features)
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, rows, resolved_chunk):
            stop = min(start + resolved_chunk, rows)
            chunk_out = _run_generic_ffn_slice(
                input_2d[start:stop],
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                activation_fn,
                up_first,
            )
            chunk_gate = (
                residual_gate
                if residual_gate_indices is not None
                else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
            )
            chunk_indices = (
                None if residual_gate_indices is None else residual_gate_indices[start:stop]
            )
            chunks.append(
                _apply_generic_residual(
                    chunk_out,
                    residual=None if residual_2d is None else residual_2d[start:stop],
                    residual_gate=chunk_gate,
                    residual_gate_indices=chunk_indices,
                    python_indexing=python_indexing,
                    out=None,
                )
            )
        return torch.cat(chunks, dim=0).reshape(*leading_shape, out_features)

    if residual is not None:
        direct_out = out is not None and out.is_contiguous()
        target = (
            _prepare_residual_target(residual, out)
            if (out is None or direct_out)
            else residual.clone(memory_format=torch.contiguous_format)
        )
        fused_residual = (
            _build_fused_residual(
                target=target,
                leading_shape=leading_shape,
                rows=rows,
                out_features=out_features,
                residual_gate=residual_gate,
                residual_gate_indices=residual_gate_indices,
                python_indexing=python_indexing,
            )
            if target.device.type == "cuda" and target.is_contiguous()
            else None
        )
        if fused_residual is not None:
            from piper_kernels._residual.triton import apply_residual_add  # noqa: PLC0415

            for start in range(0, rows, resolved_chunk):
                stop = min(start + resolved_chunk, rows)
                chunk_out = _run_generic_ffn_slice(
                    input_2d[start:stop],
                    gate_up_weight,
                    down_weight,
                    gate_up_bias,
                    down_bias,
                    activation_fn,
                    up_first,
                )
                apply_residual_add(chunk_out, fused_residual, start)
            return target if (out is None or direct_out) else _copy_into(target, out)

        target_2d = target.view(rows, out_features)
        residual_2d = residual.reshape(rows, out_features)
        expanded_gate_2d = (
            None
            if residual_gate is None or residual_gate_indices is not None
            else residual_gate.expand(*leading_shape, out_features).reshape(rows, out_features)
        )
        for start in range(0, rows, resolved_chunk):
            stop = min(start + resolved_chunk, rows)
            chunk_out = _run_generic_ffn_slice(
                input_2d[start:stop],
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                activation_fn,
                up_first,
            )
            chunk_gate = (
                residual_gate
                if residual_gate_indices is not None
                else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
            )
            chunk_indices = (
                None if residual_gate_indices is None else residual_gate_indices[start:stop]
            )
            _apply_generic_residual(
                chunk_out,
                residual=residual_2d[start:stop],
                residual_gate=chunk_gate,
                residual_gate_indices=chunk_indices,
                python_indexing=python_indexing,
                out=target_2d[start:stop],
            )
        return target if (out is None or direct_out) else _copy_into(target, out)

    output = (
        out
        if out is not None and out.is_contiguous()
        else torch.empty(
            (*leading_shape, out_features),
            device=converted_input.device,
            dtype=converted_input.dtype,
        )
    )
    output_2d = output.view(rows, out_features)
    for start in range(0, rows, resolved_chunk):
        stop = min(start + resolved_chunk, rows)
        chunk_out = _run_generic_ffn_slice(
            input_2d[start:stop],
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation_fn,
            up_first,
        )
        output_2d[start:stop].copy_(chunk_out)
    return output if (out is None or output is out) else _copy_into(output, out)


def _can_use_convrot_int8_fast_path(
    converted_input: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    if not (_is_convrot_int8(gate_up_weight) and _is_convrot_int8(down_weight)):
        return False
    if converted_input.device.type != "cuda":
        return False
    from piper_kernels.linear.convrot.int8 import _backend as int8_backend  # noqa: PLC0415

    return int8_backend.select_linear_backend(converted_input) is not None


def _can_use_nvfp4_fast_path(
    converted_input: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    if not (_is_nvfp4(gate_up_weight) and _is_nvfp4(down_weight)):
        return False
    if gate_up_weight.act_quant is None or down_weight.act_quant is None:
        return False
    if converted_input.device.type != "cuda" or converted_input.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        return False
    from piper_kernels._triton.targets import AcceleratorTarget  # noqa: PLC0415

    return AcceleratorTarget.from_device(converted_input.device).is_cuda_capability(12, 0)


def _local_optional(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    from torch.distributed.tensor import DTensor  # noqa: PLC0415

    assert isinstance(tensor, DTensor)
    return tensor.to_local()


def _resolve_dtensor_placements(  # noqa: PLR0912
    *,
    input: torch.Tensor,  # noqa: A002
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    out: torch.Tensor | None,
) -> tuple[DeviceMesh, tuple[Placement, ...], int]:
    from torch.distributed.tensor import (  # noqa: PLC0415
        DTensor,
        Partial,
        Replicate,
        Shard,
    )

    tensors = (
        input,
        gate_up_weight,
        down_weight,
        gate_up_bias,
        down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
        out,
    )
    dtensors = [tensor for tensor in tensors if tensor is not None]
    for tensor in dtensors:
        if not isinstance(tensor, DTensor):
            raise ValueError("FFN cannot mix DTensor and plain tensors")
    assert isinstance(input, DTensor)
    assert isinstance(gate_up_weight, DTensor)
    assert isinstance(down_weight, DTensor)
    mesh = input.device_mesh
    for tensor in dtensors:
        assert isinstance(tensor, DTensor)
        if tensor.device_mesh != mesh:
            raise ValueError("FFN DTensor operands must share a DeviceMesh")

    out_placements: list[Placement] = []
    down_bias_scale = 1
    for dim_idx in range(mesh.ndim):
        p_in = input.placements[dim_idx]
        p_gu = gate_up_weight.placements[dim_idx]
        p_down = down_weight.placements[dim_idx]
        if p_gu == Replicate() and p_down == Replicate():
            if not (
                p_in == Replicate() or (isinstance(p_in, Shard) and 0 <= p_in.dim < input.ndim - 1)
            ):
                raise ValueError(f"Unsupported DTensor input placement {p_in} for FFN")
            if (
                isinstance(gate_up_bias, DTensor)
                and gate_up_bias.placements[dim_idx] != Replicate()
            ):
                raise ValueError("Replicated FFN gate_up_bias must use Replicate() placement")
            if isinstance(down_bias, DTensor) and down_bias.placements[dim_idx] != Replicate():
                raise ValueError("Replicated FFN down_bias must use Replicate() placement")
            if isinstance(residual, DTensor) and residual.placements[dim_idx] != p_in:
                raise ValueError("FFN residual placement must match input placement")
            if isinstance(out, DTensor) and out.placements[dim_idx] != p_in:
                raise ValueError("FFN out placement must match input placement")
            if isinstance(residual_gate, DTensor):
                p_gate = residual_gate.placements[dim_idx]
                if residual_gate_indices is not None:
                    assert isinstance(residual_gate_indices, DTensor)
                    p_idx = residual_gate_indices.placements[dim_idx]
                    valid_idx = (
                        p_idx == Replicate()
                        if p_in == Replicate()
                        else (input.ndim == 2 and p_in == Shard(0) and p_idx == Shard(0))
                    )
                    if p_gate != Replicate() or not valid_idx:
                        raise ValueError("Unsupported DTensor placement for indexed residual_gate")
                elif p_gate not in (Replicate(), p_in):
                    raise ValueError(
                        "FFN residual_gate placement must be Replicate() or match input"
                    )
            out_placements.append(p_in)
        elif p_in == Replicate() and p_gu == Shard(0) and p_down == Shard(1):
            if isinstance(gate_up_bias, DTensor) and gate_up_bias.placements[dim_idx] != Shard(0):
                raise ValueError("Tensor-parallel FFN gate_up_bias must use Shard(0) placement")
            if isinstance(down_bias, DTensor) and down_bias.placements[dim_idx] != Replicate():
                raise ValueError("Tensor-parallel FFN down_bias must use Replicate() placement")
            if residual is not None or out is not None:
                raise ValueError(
                    "Tensor-parallel FFN with Partial output does not support residual or out"
                )
            down_bias_scale *= mesh.size(dim_idx)
            out_placements.append(Partial())
        else:
            raise ValueError(
                f"Unsupported DTensor placements for FFN: input={p_in}, "
                f"gate_up_weight={p_gu}, down_weight={p_down}"
            )
    return mesh, tuple(out_placements), down_bias_scale


def _dispatch_dtensor_ffn(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> torch.Tensor:
    from torch.distributed.tensor import DTensor  # noqa: PLC0415

    mesh, out_placements, down_bias_scale = _resolve_dtensor_placements(
        input=input,
        gate_up_weight=gate_up_weight,
        down_weight=down_weight,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        out=out,
    )
    assert isinstance(input, DTensor)
    assert isinstance(gate_up_weight, DTensor)
    assert isinstance(down_weight, DTensor)
    local_residual = _local_optional(residual)
    local_out = local_residual if out is residual else _local_optional(out)
    raw_down_bias = _local_optional(down_bias)
    local_down_bias = (
        None
        if raw_down_bias is None
        else (raw_down_bias / down_bias_scale if down_bias_scale > 1 else raw_down_bias)
    )
    local_result = ffn(
        input.to_local(),
        gate_up_weight.to_local(),
        down_weight.to_local(),
        gate_up_bias=_local_optional(gate_up_bias),
        down_bias=local_down_bias,
        activation_fn=activation_fn,
        up_first=up_first,
        residual=local_residual,
        residual_gate=_local_optional(residual_gate),
        residual_gate_indices=_local_optional(residual_gate_indices),
        python_indexing=python_indexing,
        out=local_out,
        chunk_rows=chunk_rows,
    )
    if out is not None:
        return out
    return DTensor.from_local(local_result, mesh, out_placements, run_check=False)


def _validate_ffn(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> _ValidatedFfn:
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError("ffn requires a dense tensor input")
    if input.ndim == 0 or not input.is_floating_point():
        raise ValueError("FFN input must be a non-scalar floating-point tensor")
    if input.layout is not torch.strided:
        raise ValueError("FFN input must use strided layout")
    parsed_activation = parse_input_activation(activation_fn, name="FFN")
    validate_up_first(up_first)
    if chunk_rows is not None and (
        isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1
    ):
        raise ValueError("FFN chunk_rows must be a positive integer")

    gate_up_weight = _validate_supported_weight(gate_up_weight, "gate_up")
    down_weight = _validate_supported_weight(down_weight, "down")

    autocast_dtype = _autocast_dtype(input)
    input_dtype = _effective_dtype(input, input.device.type, autocast_dtype)
    gu_dtype = _effective_dtype(gate_up_weight, input.device.type, autocast_dtype)
    down_dtype = _effective_dtype(down_weight, input.device.type, autocast_dtype)

    if gate_up_weight.device != input.device or down_weight.device != input.device:
        raise ValueError(
            "FFN input and weights must share a device, "
            f"got {input.device}/{gate_up_weight.device}/{down_weight.device}"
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
    if input.shape[-1] != in_features:
        raise ValueError(f"FFN input has {input.shape[-1]} features, expected {in_features}")
    if gate_up_weight.shape[0] != activation_width * intermediate_features:
        raise ValueError(
            f"FFN {parsed_activation} gate_up_weight has {gate_up_weight.shape[0]} output "
            f"features, expected {activation_width * intermediate_features}"
        )

    gu_bias_dtype = (
        None
        if gate_up_bias is None
        else _effective_dtype(gate_up_bias, input.device.type, autocast_dtype)
    )
    down_bias_dtype = (
        None
        if down_bias is None
        else _effective_dtype(down_bias, input.device.type, autocast_dtype)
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

    leading_shape = tuple(input.shape[:-1])
    rows = math.prod(leading_shape)
    _validate_residual_and_out(
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        device=input.device,
        dtype=input_dtype,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )
    _validate_quantized_weight_storage(
        input.device,
        gate_up_weight,
        gate_up_bias,
        weight_dtype=gu_dtype,
        input_requires_grad=input.requires_grad,
    )
    _validate_quantized_weight_storage(
        input.device,
        down_weight,
        down_bias,
        weight_dtype=down_dtype,
        input_requires_grad=input.requires_grad,
    )
    requires_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (
            input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            residual,
            residual_gate,
            out,
        )
    )
    if requires_grad and (
        isinstance(gate_up_weight, QuantizedWeight) or isinstance(down_weight, QuantizedWeight)
    ):
        raise RuntimeError("Quantized FFN is inference-only and does not support autograd")
    if requires_grad and out is not None:
        raise RuntimeError("FFN with out= does not support autograd")

    return _ValidatedFfn(
        activation_fn=parsed_activation,
        input_dtype=input_dtype,
        gu_dtype=gu_dtype,
        down_dtype=down_dtype,
        gu_bias_dtype=gu_bias_dtype,
        down_bias_dtype=down_bias_dtype,
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        requires_grad=requires_grad,
    )


def ffn(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation_fn: InputActivation = "swiglu",
    up_first: bool = False,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """Run a dense, quantized, or mixed-format feed-forward network with fused ``gate_up``.

    Supports dense floating-point weights, ``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, ``PiperNVFP4Tensor`` (W4A4 and W4A16), and
    ``ConvRotNVFP4Tensor`` (W4A4 and W4A16), including mixed ``gate_up`` / ``down``
    combinations as well as replicated and tensor-parallel ``DTensor`` operands.

    For ``activation_fn="swiglu"``, ``gate_up_weight`` has shape ``[2 * I, H]``,
    ordered as ``[gate | up]`` when ``up_first=False`` (default) or ``[up | gate]``
    when ``up_first=True``. For ``activation_fn="gelu_tanh"``, ``gate_up_weight``
    has shape ``[I, H]``.

    When ``residual`` is provided, returns ``residual + ffn(input)`` (or
    ``residual + residual_gate * ffn(input)``, optionally indexed per flattened row
    via ``residual_gate_indices``). Pass ``out=residual`` to update ``residual`` in
    place without allocating a full output buffer.
    """
    if any(
        _is_dtensor(tensor)
        for tensor in (
            input,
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
        return _dispatch_dtensor_ffn(
            input,
            gate_up_weight,
            down_weight,
            gate_up_bias=gate_up_bias,
            down_bias=down_bias,
            activation_fn=activation_fn,
            up_first=up_first,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            chunk_rows=chunk_rows,
        )

    spec = _validate_ffn(
        input,
        gate_up_weight,
        down_weight,
        gate_up_bias=gate_up_bias,
        down_bias=down_bias,
        activation_fn=activation_fn,
        up_first=up_first,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
    )

    if input.device.type == "meta" or (not torch.compiler.is_compiling() and _in_fake_mode()):
        return (
            out
            if out is not None
            else input.new_empty(
                (*spec.leading_shape, spec.out_features),
                dtype=spec.input_dtype,
                requires_grad=spec.requires_grad,
            )
        )

    if (isinstance(spec.rows, int) and spec.rows == 0) or (
        isinstance(spec.out_features, int) and spec.out_features == 0
    ):
        return (
            out
            if out is not None
            else input.new_empty(
                (*spec.leading_shape, spec.out_features),
                dtype=spec.input_dtype,
                requires_grad=spec.requires_grad,
            )
        )

    converted_input = _cast_dtype(input, spec.input_dtype)
    converted_gu = _cast_dtype(gate_up_weight, spec.gu_dtype)
    converted_down = _cast_dtype(down_weight, spec.down_dtype)
    converted_gu_bias = (
        None
        if gate_up_bias is None
        else _cast_dtype(
            gate_up_bias,
            spec.gu_bias_dtype if spec.gu_bias_dtype is not None else gate_up_bias.dtype,
        )
    )
    converted_down_bias = (
        None
        if down_bias is None
        else _cast_dtype(
            down_bias,
            spec.down_bias_dtype if spec.down_bias_dtype is not None else down_bias.dtype,
        )
    )

    if _can_use_convrot_int8_fast_path(converted_input, converted_gu, converted_down):
        assert _is_convrot_int8(converted_gu)
        assert _is_convrot_int8(converted_down)
        return _run_convrot_int8_fast_path(
            converted_input,
            converted_gu,
            converted_down,
            converted_gu_bias,
            converted_down_bias,
            spec.activation_fn,
            up_first,
            leading_shape=spec.leading_shape,
            rows=spec.rows,
            out_features=spec.out_features,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            chunk_rows=chunk_rows,
        )

    if _can_use_nvfp4_fast_path(converted_input, converted_gu, converted_down):
        assert _is_nvfp4(converted_gu)
        assert _is_nvfp4(converted_down)
        return _run_nvfp4_fast_path(
            converted_input,
            converted_gu,
            converted_down,
            converted_gu_bias,
            converted_down_bias,
            spec.activation_fn,
            up_first,
            leading_shape=spec.leading_shape,
            rows=spec.rows,
            out_features=spec.out_features,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
            chunk_rows=chunk_rows,
        )

    return _run_generic_ffn(
        converted_input,
        converted_gu,
        converted_down,
        converted_gu_bias,
        converted_down_bias,
        spec.activation_fn,
        up_first,
        leading_shape=spec.leading_shape,
        rows=spec.rows,
        out_features=spec.out_features,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
        chunk_rows=chunk_rows,
        requires_grad=spec.requires_grad,
    )


__all__ = ["ffn"]
