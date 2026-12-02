"""Boundary validation, shared chunked orchestration, and dispatch for ``piper_kernels.ffn``."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeGuard

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import (
    InputActivation,
    input_activation_width,
    parse_input_activation,
    validate_up_first,
)
from piper_kernels._residual import ResidualAdd, apply_residual_add, validate_residual_add
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._views import require_untransposed

from .reference import apply_residual, dense_ffn_slice

if TYPE_CHECKING:
    from piper_kernels.linear._ops import PreparedInput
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


@dataclass(frozen=True, slots=True)
class _ChunkedFastPath:
    """Format-specific callbacks plugged into the shared chunked FFN host orchestrator."""

    validate: Callable[[], object]
    run_eager: Callable[[torch.Tensor | None, ResidualAdd | None], torch.Tensor]
    run_compiled_plain: Callable[[], torch.Tensor]
    run_compiled_update: Callable[[torch.Tensor, ResidualAdd], object]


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


def _copy_into(source: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    out.copy_(source)
    return out


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two strided tensors may share overlapping storage."""
    if a is b:
        return True
    if a.device != b.device:
        return False
    if (
        torch.compiler.is_compiling()
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
        or a.device.type == "meta"
    ):
        base_a = a._base if a._base is not None else a
        base_b = b._base if b._base is not None else b
        return base_a is base_b
    if a.numel() == 0 or b.numel() == 0:
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    ea = a.element_size()
    eb = b.element_size()
    a_start = a.storage_offset() * ea
    b_start = b.storage_offset() * eb
    a_span = (
        sum((size - 1) * stride for size, stride in zip(a.shape, a.stride(), strict=True)) * ea + ea
    )
    b_span = (
        sum((size - 1) * stride for size, stride in zip(b.shape, b.stride(), strict=True)) * eb + eb
    )
    return bool(a_start < b_start + b_span and b_start < a_start + a_span)


def _is_aligned_inplace_pair(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``a`` and ``b`` address identical elements in contiguous row order."""
    return bool(
        a.is_contiguous()
        and b.is_contiguous()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype is b.dtype
        and a.storage_offset() == b.storage_offset()
    )


def _protect_aliased_operands(
    out: torch.Tensor | None,
    *,
    converted_input: torch.Tensor,
    prepared_input: PreparedInput | None,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    PreparedInput | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Clone any read operand whose storage would be clobbered by mutating ``out``."""
    if out is None:
        return (
            converted_input,
            prepared_input,
            gate_up_bias,
            down_bias,
            residual,
            residual_gate,
            residual_gate_indices,
        )

    # When ``out`` is initialized from a separate ``residual`` before computing the FFN,
    # any overlap between ``out`` and ``converted_input`` (including ``out is input``)
    # would overwrite the input before the first projection reads it. When ``out`` is
    # NOT pre-copied from a separate residual, identical contiguous row-aligned storage
    # (e.g. ``ffn(h, gu, down, residual=h, out=h)`` or ``ffn(h, gu, down, out=h)``) is
    # safe because each chunk reads rows ``[start:stop]`` before writing ``[start:stop]``.
    pre_copies_residual = residual is not None and out is not residual
    if _tensors_may_overlap(out, converted_input) and (
        pre_copies_residual or not _is_aligned_inplace_pair(out, converted_input)
    ):
        converted_input = converted_input.clone(memory_format=torch.contiguous_format)
    if prepared_input is not None:
        prep_data = prepared_input.data
        prep_scale = prepared_input.scale
        prep_pts = prepared_input.per_tensor_scale
        changed = False
        if _tensors_may_overlap(out, prep_data) and (
            pre_copies_residual or not _is_aligned_inplace_pair(out, prep_data)
        ):
            prep_data = prep_data.clone(memory_format=torch.contiguous_format)
            changed = True
        if prep_scale is not None and _tensors_may_overlap(out, prep_scale):
            prep_scale = prep_scale.clone(memory_format=torch.contiguous_format)
            changed = True
        if prep_pts is not None and _tensors_may_overlap(out, prep_pts):
            prep_pts = prep_pts.clone(memory_format=torch.contiguous_format)
            changed = True
        if changed:
            prepared_input = replace(
                prepared_input,
                data=prep_data,
                scale=prep_scale,
                per_tensor_scale=prep_pts,
            )
    if (
        residual is not None
        and out is not residual
        and _tensors_may_overlap(out, residual)
        and not _is_aligned_inplace_pair(out, residual)
    ):
        residual = residual.clone(memory_format=torch.contiguous_format)
    if gate_up_bias is not None and _tensors_may_overlap(out, gate_up_bias):
        gate_up_bias = gate_up_bias.clone(memory_format=torch.contiguous_format)
    if down_bias is not None and _tensors_may_overlap(out, down_bias):
        down_bias = down_bias.clone(memory_format=torch.contiguous_format)
    if residual_gate is not None and _tensors_may_overlap(out, residual_gate):
        residual_gate = residual_gate.clone(memory_format=torch.contiguous_format)
    if residual_gate_indices is not None and _tensors_may_overlap(out, residual_gate_indices):
        residual_gate_indices = residual_gate_indices.clone(memory_format=torch.contiguous_format)
    return (
        converted_input,
        prepared_input,
        gate_up_bias,
        down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
    )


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


def _run_chunked_fast_path(
    contiguous_input: torch.Tensor,
    ops: _ChunkedFastPath,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    rows: int | torch.SymInt,
    out_features: int | torch.SymInt,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Shared host orchestration for bounded-workspace GPU FFN fast paths."""
    is_compiling = torch.compiler.is_compiling()

    if residual is not None:
        if _can_use_fused_residual(
            out=out,
            leading_shape=leading_shape,
            out_features=out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
        ):
            ops.validate()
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
                ops.run_compiled_update(target, fused_residual)
            else:
                ops.run_eager(None, fused_residual)
            return target
        proj = ops.run_compiled_plain() if is_compiling else ops.run_eager(None, None)
        return apply_residual(
            proj,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    if is_compiling:
        result = ops.run_compiled_plain()
        return result if out is None else _copy_into(result, out)

    if out is not None and out.is_contiguous():
        return ops.run_eager(out, None)
    result = ops.run_eager(None, None)
    return result if out is None else _copy_into(result, out)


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
    prepared_input: PreparedInput | None,
) -> torch.Tensor:
    from . import _convrot_int8 as int8_ffn  # noqa: PLC0415

    contiguous_input = converted_input.contiguous()
    canonical_gu_bias = None if gate_up_bias is None else gate_up_bias.contiguous()
    canonical_down_bias = None if down_bias is None else down_bias.contiguous()
    prepared_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    if prepared_input is not None:
        assert prepared_input.scale is not None
        prepared_pair = (prepared_input.data, prepared_input.scale)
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
    compiled_prepared_args = () if prepared_pair is None else prepared_pair
    ops = _ChunkedFastPath(
        validate=lambda: (
            int8_ffn.validate_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            ),
            None
            if prepared_pair is None
            else int8_ffn._validate_prepared_input(contiguous_input, *prepared_pair),
        ),
        run_eager=lambda target_out, residual_add: int8_ffn.run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_fn,
            resolved_chunk_rows,
            up_first=up_first,
            residual_add=residual_add,
            out=target_out,
            prepared_input=prepared_pair,
        ),
        run_compiled_plain=lambda: int8_ffn.convrot_int8_ffn_op(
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
            *compiled_prepared_args,
        ),
        run_compiled_update=lambda target, fused: int8_ffn.convrot_int8_ffn_update_op(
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
            fused.gate,
            fused.gate_indices,
            fused.python_indexing,
            resolved_chunk_rows,
            None,
            None,
            gate_up.act_per_tensor_scale,
            down.act_per_tensor_scale,
            up_first,
            *compiled_prepared_args,
        ),
    )
    return _run_chunked_fast_path(
        contiguous_input,
        ops,
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )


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
    prepared_input: PreparedInput | None,
) -> torch.Tensor:
    from piper_kernels.linear.nvfp4._functional import canonical_weight_scale  # noqa: PLC0415

    from . import _nvfp4 as nvfp4_ffn  # noqa: PLC0415

    contiguous_input = converted_input.contiguous()
    canonical_gu_bias = None if gate_up_bias is None else gate_up_bias.contiguous()
    canonical_down_bias = None if down_bias is None else down_bias.contiguous()
    prepared_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if prepared_input is not None:
        assert prepared_input.scale is not None
        assert prepared_input.per_tensor_scale is not None
        prepared_triple = (
            prepared_input.data,
            prepared_input.scale,
            prepared_input.per_tensor_scale,
        )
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
    compiled_prepared_args = () if prepared_triple is None else prepared_triple
    ops = _ChunkedFastPath(
        validate=lambda: (
            nvfp4_ffn.validate_ffn(
                contiguous_input,
                gu_operands,
                down_operands,
                activation_fn,
                resolved_chunk_rows,
                up_first=up_first,
            ),
            None
            if prepared_triple is None
            else nvfp4_ffn._validate_prepared_input(contiguous_input, *prepared_triple),
        ),
        run_eager=lambda target_out, residual_add: nvfp4_ffn.run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_fn,
            resolved_chunk_rows,
            up_first=up_first,
            residual_add=residual_add,
            out=target_out,
            prepared_input=prepared_triple,
        ),
        run_compiled_plain=lambda: nvfp4_ffn.nvfp4_ffn_op(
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
            *compiled_prepared_args,
        ),
        run_compiled_update=lambda target, fused: nvfp4_ffn.nvfp4_ffn_update_op(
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
            fused.gate,
            fused.gate_indices,
            fused.python_indexing,
            resolved_chunk_rows,
            None,
            None,
            up_first,
            *compiled_prepared_args,
        ),
    )
    return _run_chunked_fast_path(
        contiguous_input,
        ops,
        leading_shape=leading_shape,
        rows=rows,
        out_features=out_features,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )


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


def _slice_prepared_input(
    prepared: PreparedInput,
    rows: int,
    start: int,
    stop: int,
) -> PreparedInput:
    chunk_len = stop - start
    if prepared.format == "dense":
        data_2d = prepared.data.reshape(rows, prepared.in_features)
        return replace(prepared, data=data_2d[start:stop], leading_shape=(chunk_len,))
    if prepared.format == "convrot_int8":
        assert prepared.scale is not None
        data_2d = prepared.data.view(rows, prepared.in_features)
        scale_1d = prepared.scale.view(rows)
        return replace(
            prepared,
            data=data_2d[start:stop],
            scale=scale_1d[start:stop],
            leading_shape=(chunk_len,),
        )
    assert prepared.scale is not None
    from piper_kernels.linear.nvfp4 import _storage as nvfp4_storage  # noqa: PLC0415
    from piper_kernels.weights.nvfp4 import _layout as nvfp4_layout  # noqa: PLC0415

    chunk_qdata, chunk_scale = nvfp4_storage.prepared_input_chunk(
        prepared.data,
        prepared.scale,
        start,
        stop,
    )
    chunk_scale = chunk_scale.view(nvfp4_layout.scale_shape(chunk_len, prepared.in_features))
    return replace(prepared, data=chunk_qdata, scale=chunk_scale, leading_shape=(chunk_len,))


def _run_generic_ffn_slice(
    input_slice: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
    *,
    prepared_slice: PreparedInput | None = None,
) -> torch.Tensor:
    if not isinstance(gate_up_weight, QuantizedWeight) and not isinstance(
        down_weight, QuantizedWeight
    ):
        effective_input = input_slice if prepared_slice is None else prepared_slice.data
        return dense_ffn_slice(
            effective_input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation_fn,
            up_first,
        )

    from piper_kernels.linear import linear_prepared, prepare_input  # noqa: PLC0415

    prepared_in = (
        prepare_input(input_slice, gate_up_weight) if prepared_slice is None else prepared_slice
    )
    projected = linear_prepared(prepared_in, gate_up_weight, gate_up_bias)
    prepared_act = prepare_input(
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
    prepared_input: PreparedInput | None,
) -> torch.Tensor:
    is_compiling = torch.compiler.is_compiling()
    default_chunk = _generic_default_chunk_rows(converted_input, gate_up_weight.shape[0])
    resolved_chunk = default_chunk if chunk_rows is None else chunk_rows
    if (
        prepared_input is not None
        and prepared_input.format in ("nvfp4", "convrot_nvfp4")
        and isinstance(rows, int)
        and rows > resolved_chunk
        and resolved_chunk % _GENERIC_CHUNK_GRANULARITY != 0
    ):
        resolved_chunk = max(
            _GENERIC_CHUNK_GRANULARITY,
            (resolved_chunk // _GENERIC_CHUNK_GRANULARITY) * _GENERIC_CHUNK_GRANULARITY,
        )
    should_chunk = (
        isinstance(rows, int)
        and rows > resolved_chunk
        and converted_input.device.type != "meta"
        and not isinstance(converted_input, FakeTensor)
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
            prepared_slice=prepared_input,
        )
        return apply_residual(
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
            chunk_prepared = (
                None
                if prepared_input is None
                else _slice_prepared_input(prepared_input, rows, start, stop)
            )
            chunk_out = _run_generic_ffn_slice(
                input_2d[start:stop],
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                activation_fn,
                up_first,
                prepared_slice=chunk_prepared,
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
                apply_residual(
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
        fused_residual = _build_fused_residual(
            target=target,
            leading_shape=leading_shape,
            rows=rows,
            out_features=out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        if fused_residual is not None:
            for start in range(0, rows, resolved_chunk):
                stop = min(start + resolved_chunk, rows)
                chunk_prepared = (
                    None
                    if prepared_input is None
                    else _slice_prepared_input(prepared_input, rows, start, stop)
                )
                chunk_out = _run_generic_ffn_slice(
                    input_2d[start:stop],
                    gate_up_weight,
                    down_weight,
                    gate_up_bias,
                    down_bias,
                    activation_fn,
                    up_first,
                    prepared_slice=chunk_prepared,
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
            chunk_prepared = (
                None
                if prepared_input is None
                else _slice_prepared_input(prepared_input, rows, start, stop)
            )
            chunk_out = _run_generic_ffn_slice(
                input_2d[start:stop],
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                activation_fn,
                up_first,
                prepared_slice=chunk_prepared,
            )
            chunk_gate = (
                residual_gate
                if residual_gate_indices is not None
                else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
            )
            chunk_indices = (
                None if residual_gate_indices is None else residual_gate_indices[start:stop]
            )
            apply_residual(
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
        chunk_prepared = (
            None
            if prepared_input is None
            else _slice_prepared_input(prepared_input, rows, start, stop)
        )
        chunk_out = _run_generic_ffn_slice(
            input_2d[start:stop],
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation_fn,
            up_first,
            prepared_slice=chunk_prepared,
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


def _validate_prepared_input(
    prepared_input: PreparedInput | None,
    *,
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    input_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, ...]:
    if prepared_input is None:
        return ()
    from piper_kernels.linear._ops import (  # noqa: PLC0415
        PreparedInput,
        _validate_prepared_compatibility,
    )

    if not isinstance(prepared_input, PreparedInput):
        raise TypeError(
            f"FFN prepared_input must be PreparedInput or None, got {type(prepared_input).__name__}"
        )
    prepared_tensors = (
        prepared_input.data,
        prepared_input.scale,
        prepared_input.per_tensor_scale,
    )
    if any(_is_dtensor(tensor) for tensor in prepared_tensors):
        raise TypeError(
            "piper_kernels.ffn.ffn expects plain local tensors; "
            "unwrap distributed tensors before calling"
        )
    if prepared_input.data.device != input.device:
        raise ValueError(
            f"FFN prepared_input device {prepared_input.data.device} must match "
            f"input device {input.device}"
        )
    if (
        tuple(prepared_input.leading_shape) != leading_shape
        or prepared_input.in_features != in_features
    ):
        prep_shape = (*prepared_input.leading_shape, prepared_input.in_features)
        raise ValueError(
            f"FFN prepared_input shape {prep_shape} does not match input shape {tuple(input.shape)}"
        )
    if prepared_input.logical_dtype is not input_dtype:
        raise ValueError(
            f"FFN prepared_input logical_dtype {prepared_input.logical_dtype} must match "
            f"input dtype {input_dtype}"
        )
    _validate_prepared_compatibility(prepared_input, gate_up_weight)
    return prepared_tensors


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
    prepared_input: PreparedInput | None,
) -> _ValidatedFfn:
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
        raise TypeError(
            "piper_kernels.ffn.ffn expects plain local tensors; "
            "unwrap distributed tensors before calling"
        )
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
    prepared_tensors = _validate_prepared_input(
        prepared_input,
        input=input,
        gate_up_weight=gate_up_weight,
        leading_shape=leading_shape,
        in_features=in_features,
        input_dtype=input_dtype,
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
            *prepared_tensors,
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
    prepared_input: PreparedInput | None = None,
) -> torch.Tensor:
    """Run a dense, quantized, or mixed-format feed-forward network with fused ``gate_up``.

    Supports dense floating-point weights (with autograd when ``out=None``),
    ``ConvRotInt8Tensor``, ``ConvRotTrellisTensor``, ``PiperNVFP4Tensor`` (W4A4 and
    W4A16), and ``ConvRotNVFP4Tensor`` (W4A4 and W4A16), including mixed
    ``gate_up`` / ``down`` combinations.

    For ``activation_fn="swiglu"``, ``gate_up_weight`` has shape ``[2 * I, H]``,
    ordered as ``[gate | up]`` when ``up_first=False`` (default) or ``[up | gate]``
    when ``up_first=True``. For ``activation_fn="gelu_tanh"``, ``gate_up_weight``
    has shape ``[I, H]``.

    Pass ``prepared_input`` (from ``piper_kernels.linear.prepare_input`` or
    ``piper_kernels.moe.prepare_input``) to reuse a prepared input snapshot for
    ``gate_up_weight`` across sibling projections, shared experts, and MoE waves.

    When ``residual`` is provided, returns ``residual + ffn(input)`` (or
    ``residual + residual_gate * ffn(input)``, optionally indexed per flattened row
    via ``residual_gate_indices``). Pass ``out=residual`` to update ``residual`` in
    place without allocating a full output buffer.
    """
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
        prepared_input=prepared_input,
    )

    is_meta_or_standalone_fake = input.device.type == "meta" or (
        not torch.compiler.is_compiling() and detect_fake_mode() is not None
    )
    is_empty = (isinstance(spec.rows, int) and spec.rows == 0) or (
        isinstance(spec.out_features, int) and spec.out_features == 0
    )
    if not spec.requires_grad and (is_meta_or_standalone_fake or is_empty):
        return (
            out
            if out is not None
            else input.new_empty((*spec.leading_shape, spec.out_features), dtype=spec.input_dtype)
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

    (
        converted_input,
        prepared_input,
        converted_gu_bias,
        converted_down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
    ) = _protect_aliased_operands(
        out,
        converted_input=converted_input,
        prepared_input=prepared_input,
        gate_up_bias=converted_gu_bias,
        down_bias=converted_down_bias,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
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
            prepared_input=prepared_input,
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
            prepared_input=prepared_input,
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
        prepared_input=prepared_input,
    )


__all__ = ["ffn"]
