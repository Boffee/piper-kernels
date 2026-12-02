"""Optimized linear operators and reusable prepared-input projections."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeGuard

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import (
    InputActivation,
    apply_input_activation,
    input_activation_width,
    validate_input_activation,
    validate_up_first,
)
from piper_kernels._triton import runtime
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._views import require_untransposed

from . import _bias
from ._dispatch import linear_autocast_dtype
from ._storage import same_tensor_storage

if TYPE_CHECKING:
    from piper_kernels.moe._functional import MoEWeights
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
    from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
    from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
    from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

type PreparedInputFormat = Literal[
    "dense",
    "convrot_int8",
    "convrot_rotated",
    "nvfp4",
    "convrot_nvfp4",
]
type LinearProjectionSpec = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


def _is_loaded_instance(value: object, module_name: str, class_name: str) -> bool:
    module = sys.modules.get(module_name)
    if module is None:
        return False
    cls = getattr(module, class_name, None)
    return isinstance(cls, type) and isinstance(value, cls)


def _is_moe_weights(weight: object) -> TypeGuard[MoEWeights]:
    return _is_loaded_instance(weight, "piper_kernels.moe._functional", "MoEWeights")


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


@dataclass(frozen=True, slots=True)
class PreparedInput:
    """Reusable prepared activation snapshot shared across linear, FFN, and MoE operators."""

    format: PreparedInputFormat
    data: torch.Tensor
    logical_dtype: torch.dtype
    leading_shape: tuple[int | torch.SymInt, ...]
    in_features: int | torch.SymInt
    scale: torch.Tensor | None = None
    per_tensor_scale: torch.Tensor | None = None
    group_size: int = 0
    act_quant: str | None = None
    high_first: bool = False
    input_scale_source: torch.Tensor | None = None


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.amp.autocast(device.type, enabled=False)
    return nullcontext()


def _in_fake_mode() -> bool:
    from torch._guards import detect_fake_mode  # noqa: PLC0415

    return detect_fake_mode() is not None


def _supports_trellis_int8_linear_prep(device: torch.device) -> bool:
    """Return whether ConvRot Trellis linear runs W8A8 INT8 on ``device``."""
    if device.type != "cuda":
        return False
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling and _in_fake_mode():
        return False
    if not is_compiling and not runtime.supports_device(device):
        return False
    target = AcceleratorTarget.from_device(device)
    return target.cuda_capability_at_least(8, 0) or target.is_hip_architecture(
        *GFX120X_ARCHITECTURES
    )


def _validate_supported_weight(weight: object) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"Linear weight must be a torch.Tensor, got {type(weight).__name__}")
    if isinstance(weight, QuantizedWeight):
        if not (_is_convrot_int8(weight) or _is_convrot_trellis(weight) or _is_nvfp4(weight)):
            raise TypeError(
                f"Prepared linear does not support quantized weight type {type(weight).__name__}"
            )
        require_untransposed(weight, "linear")
    if weight.ndim != 2:
        raise ValueError(f"Linear weight must be 2-D, got {weight.ndim}-D")
    return weight


def _autocast_effective_dtype(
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


def _cast_for_autocast(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype is target_dtype else tensor.to(dtype=target_dtype)


def _validate_input_metadata(input: object, caller: str) -> torch.Tensor:  # noqa: A002
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError(f"{caller} requires a dense tensor input")
    if input.ndim == 0 or not input.is_floating_point():
        raise ValueError("Linear input must be a non-scalar floating-point tensor")
    if input.layout is not torch.strided:
        raise ValueError("Linear input must use strided layout")
    return input


def _validate_prepare_metadata(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    activation_fn: InputActivation | None,
) -> int | torch.SymInt:
    in_features = weight.shape[1]
    expected_features = in_features * input_activation_width(activation_fn)
    if input.shape[-1] != expected_features:
        raise ValueError(
            f"Linear input has {input.shape[-1]} features, expected {expected_features}"
        )
    if input.device != weight.device:
        raise ValueError(
            f"Linear input and weight must share a device, got {input.device}/{weight.device}"
        )
    if input_dtype is not weight_dtype:
        raise ValueError(
            f"Linear input must match the weight's logical dtype, got {input_dtype}/{weight_dtype}"
        )
    if isinstance(weight, QuantizedWeight) and torch.is_grad_enabled() and input.requires_grad:
        raise RuntimeError(
            "Quantized linear does not support autograd; detach inputs or use no_grad"
        )
    return in_features


def _prepare_dense_activation(
    input: torch.Tensor,  # noqa: A002
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedInput:
    activated = apply_input_activation(input, activation_fn, up_first=up_first)
    if activated.dtype is not logical_dtype:
        activated = activated.to(dtype=logical_dtype)
    return PreparedInput(
        format="dense",
        data=activated,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _prepare_convrot_int8(
    input: torch.Tensor,  # noqa: A002
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int,
    activation_fn: InputActivation | None = None,
    input_scale_source: torch.Tensor | None = None,
    up_first: bool = False,
) -> PreparedInput:
    from piper_kernels.linear.convrot.int8 import _ops as int8_ops  # noqa: PLC0415

    with _autocast_disabled(input.device):
        qdata, row_scales = int8_ops.prepare_input(
            input,
            group_size,
            activation_fn,
            input_scale_source,
            up_first=up_first,
        )
    return PreparedInput(
        format="convrot_int8",
        data=qdata,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=row_scales,
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_nvfp4(
    input: torch.Tensor,  # noqa: A002
    weight: PiperNVFP4Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedInput:
    if weight.act_quant is None:
        return _prepare_dense_activation(
            input, weight.dtype, leading_shape, in_features, activation_fn, up_first
        )
    group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
    dynamic = weight.act_quant == "dynamic"
    if input.device.type in ("cuda", "meta"):
        from piper_kernels.linear.nvfp4 import _ops as nvfp4_ops  # noqa: PLC0415

        with _autocast_disabled(input.device):
            qdata, scale, per_tensor_scale = nvfp4_ops.prepare_input(
                input,
                weight.act_per_tensor_scale,
                dynamic,
                activation_fn,
                weight.high_first,
                group_size=group_size or None,
                up_first=up_first,
            )
    else:
        from piper_kernels.linear.nvfp4 import reference as nvfp4_ref  # noqa: PLC0415

        qdata, scale, per_tensor_scale = nvfp4_ref.prepare_input(
            input,
            weight.act_per_tensor_scale,
            dynamic,
            activation_fn,
            weight.high_first,
            group_size=group_size,
            up_first=up_first,
        )
    return PreparedInput(
        format="convrot_nvfp4" if group_size else "nvfp4",
        data=qdata,
        logical_dtype=weight.dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=scale,
        per_tensor_scale=per_tensor_scale,
        group_size=group_size,
        act_quant=weight.act_quant,
        high_first=weight.high_first,
        input_scale_source=weight.act_per_tensor_scale,
    )


def _prepare_moe_weights_input(
    input: torch.Tensor,  # noqa: A002
    weights: MoEWeights,
    *,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedInput:
    if activation_fn is not None:
        raise ValueError("MoE input preparation does not support activation_fn")
    if up_first:
        raise ValueError("MoE input preparation does not support up_first=True")
    if input.ndim < 2 or input.shape[-1] != weights.hidden_size:
        raise ValueError(
            f"MoE input must have shape [..., {weights.hidden_size}], got {tuple(input.shape)}"
        )
    if input.dtype is not weights.logical_dtype:
        raise ValueError(
            f"MoE input dtype {input.dtype} must match weight logical_dtype {weights.logical_dtype}"
        )
    if input.device != weights.device:
        raise ValueError(f"MoE input device {input.device} must match weights on {weights.device}")
    if torch.is_grad_enabled() and input.requires_grad:
        raise RuntimeError("MoE FFN is inference-only and does not support gradients on input")

    leading_shape = tuple(input.shape[:-1])
    hidden_size = weights.hidden_size
    rows = math.prod(leading_shape)
    is_empty = isinstance(rows, int) and rows == 0
    is_int8 = weights.weight_format == "convrot_int8" or weights._supports_trellis_int8_prep(
        input.device
    )
    resolved = input.resolve_neg().resolve_conj().contiguous()
    if is_int8:
        if is_empty:
            return PreparedInput(
                format="convrot_int8",
                data=input.new_empty((*leading_shape, hidden_size), dtype=torch.int8),
                logical_dtype=weights.logical_dtype,
                leading_shape=leading_shape,
                in_features=hidden_size,
                scale=input.new_empty(leading_shape, dtype=torch.float32),
                group_size=weights.group_size,
            )
        return _prepare_convrot_int8(
            resolved,
            logical_dtype=weights.logical_dtype,
            leading_shape=leading_shape,
            in_features=hidden_size,
            group_size=weights.group_size,
        )

    if weights.group_size > 0:
        if is_empty:
            return PreparedInput(
                format="convrot_rotated",
                data=input.new_empty((*leading_shape, hidden_size), dtype=torch.float32),
                logical_dtype=weights.logical_dtype,
                leading_shape=leading_shape,
                in_features=hidden_size,
                group_size=weights.group_size,
            )
        if (
            input.device.type == "cuda"
            and not torch.compiler.is_compiling()
            and not _in_fake_mode()
            and runtime.supports_device(input.device)
        ):
            from piper_kernels.weights.convrot.triton import rotate_input  # noqa: PLC0415

            assert isinstance(rows, int)
            rotated_2d = torch.empty((rows, hidden_size), device=input.device, dtype=torch.float32)
            rotate_input(
                resolved.reshape(rows, hidden_size), rotated_2d, weights.group_size, num_warps=4
            )
            rotated = rotated_2d.view(*leading_shape, hidden_size)
        else:
            from piper_kernels.weights.convrot._rotation import rotate_groups  # noqa: PLC0415

            with _autocast_disabled(input.device):
                rotated = rotate_groups(resolved.float(), weights.group_size)
        return PreparedInput(
            format="convrot_rotated",
            data=rotated,
            logical_dtype=weights.logical_dtype,
            leading_shape=leading_shape,
            in_features=hidden_size,
            group_size=weights.group_size,
        )

    return PreparedInput(
        format="dense",
        data=resolved.clone(),
        logical_dtype=weights.logical_dtype,
        leading_shape=leading_shape,
        in_features=hidden_size,
        group_size=0,
    )


def _prepare_validated_input(
    converted_input: torch.Tensor,
    converted_weight: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedInput:
    if _is_convrot_int8(converted_weight):
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation_fn=activation_fn,
            input_scale_source=converted_weight.act_per_tensor_scale,
            up_first=up_first,
        )

    if _is_convrot_trellis(converted_weight):
        if _supports_trellis_int8_linear_prep(converted_input.device):
            return _prepare_convrot_int8(
                converted_input,
                logical_dtype=converted_weight.dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                group_size=converted_weight.group_size,
                activation_fn=activation_fn,
                input_scale_source=None,
                up_first=up_first,
            )
        return _prepare_dense_activation(
            converted_input,
            converted_weight.dtype,
            leading_shape,
            in_features,
            activation_fn,
            up_first,
        )

    if _is_nvfp4(converted_weight):
        return _prepare_nvfp4(
            converted_input,
            converted_weight,
            leading_shape,
            in_features,
            activation_fn,
            up_first,
        )

    return _prepare_dense_activation(
        converted_input,
        converted_weight.dtype,
        leading_shape,
        in_features,
        activation_fn,
        up_first,
    )


def prepare_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor | MoEWeights,
    *,
    activation_fn: InputActivation | None = None,
    up_first: bool = False,
) -> PreparedInput:
    """Prepare ``input`` once for reuse across compatible linear, FFN, and MoE operators.

    Supports dense floating-point 2-D weights, ``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, ``PiperNVFP4Tensor``, ``ConvRotNVFP4Tensor``, and
    ``MoEWeights``. On NVIDIA SM80+ and AMD RDNA4, ``ConvRotTrellisTensor`` and
    aligned ConvRot Trellis ``MoEWeights`` emit the exact same rotated INT8
    snapshot as dynamic ``ConvRotInt8Tensor`` / ConvRot INT8 ``MoEWeights`` with
    matching ``group_size``, enabling a single preparation pass to feed sibling
    projections, dense FFNs, and routed MoE experts.
    """
    validated_input = _validate_input_metadata(input, "prepare_input")
    validate_input_activation(activation_fn)
    validate_up_first(up_first)
    if _is_moe_weights(weight):
        return _prepare_moe_weights_input(
            validated_input,
            weight,
            activation_fn=activation_fn,
            up_first=up_first,
        )
    weight = _validate_supported_weight(weight)
    autocast_dtype = linear_autocast_dtype(validated_input)
    input_dtype = _autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    weight_dtype = _autocast_effective_dtype(weight, validated_input.device.type, autocast_dtype)
    in_features = _validate_prepare_metadata(
        validated_input,
        weight,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        activation_fn=activation_fn,
    )
    _validate_weight_contract(
        validated_input.device,
        weight,
        None,
        weight_dtype=weight_dtype,
    )
    converted_input = _cast_for_autocast(validated_input, input_dtype)
    converted_weight = _cast_for_autocast(weight, weight_dtype)
    return _prepare_validated_input(
        converted_input,
        converted_weight,
        tuple(converted_input.shape[:-1]),
        in_features,
        activation_fn,
        up_first,
    )


def _validate_bias_metadata(
    bias: torch.Tensor | None,
    *,
    out_features: int | torch.SymInt,
    device: torch.device,
    bias_dtype: torch.dtype | None,
    name: str,
    dense_dtype: torch.dtype | None = None,
) -> None:
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(f"{name} bias must be a dense tensor or None, got {type(bias).__name__}")
    if tuple(bias.shape) != (out_features,):
        raise ValueError(f"{name} bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    if bias.device != device:
        raise ValueError(f"{name} bias must share device {device}, got {bias.device}")
    effective_dtype = bias.dtype if bias_dtype is None else bias_dtype
    if dense_dtype is not None:
        if effective_dtype is not dense_dtype:
            raise ValueError(
                f"{name} bias dtype {effective_dtype} must match weight dtype {dense_dtype}"
            )
    elif effective_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        _bias.validate_dtype(bias, name)
    if bias.layout is not torch.strided:
        raise ValueError(f"{name} bias must use strided layout")


def _validate_weight_contract(
    device: torch.device,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    weight_dtype: torch.dtype,
) -> None:
    if _is_convrot_int8(weight):
        from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
            validate_activation_scale as validate_int8_activation_scale,
        )
        from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
            validate_storage as validate_int8_storage,
        )

        weight._require_matrix("linear")
        validate_int8_storage(weight.qdata, weight.scale, weight.group_size, weight_dtype)
        validate_int8_activation_scale(weight.act_per_tensor_scale, device)
        if torch.is_grad_enabled() and (
            weight.scale.requires_grad or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "ConvRot linear does not support autograd; detach its inputs or use no_grad"
            )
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
            weight.scale.requires_grad
            or weight.block_scales.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "ConvRot linear does not support autograd; detach its inputs or use no_grad"
            )
        return
    if _is_nvfp4(weight):
        from piper_kernels.linear.nvfp4 import _validation as nvfp4_validation  # noqa: PLC0415
        from piper_kernels.weights.nvfp4 import _layout as nvfp4_layout  # noqa: PLC0415

        require_swizzled = weight.act_quant is not None
        if not (
            weight_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.ndim == 2
            and weight.block_size == nvfp4_layout.BLOCK_SIZE
            and (weight.is_swizzled_scales if require_swizzled else True)
            and (weight.per_tensor_scale is None or weight.per_tensor_scale.ndim == 0)
        ):
            raise ValueError(
                "NVFP4 linear requires matching floating-point dense activation and "
                "canonical block-16 NVFP4 weight"
            )
        if weight.act_quant is not None:
            group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
            name = "ConvRot NVFP4 linear" if group_size else "NVFP4 linear"
            in_features = weight.shape[1]
            if isinstance(in_features, int) and (in_features < 16 or in_features % 16):
                raise ValueError(f"{name} input features must be a positive multiple of 16")
            if group_size and isinstance(in_features, int) and in_features % group_size:
                raise ValueError(
                    f"ConvRot NVFP4 input features {in_features} must be divisible by group size "
                    f"{group_size}"
                )
            nvfp4_validation.validate_activation_scale(
                weight.act_per_tensor_scale,
                weight.act_quant == "dynamic",
                device,
                name,
            )
        if torch.is_grad_enabled() and (
            (weight.per_tensor_scale is not None and weight.per_tensor_scale.requires_grad)
            or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "NVFP4 linear does not support autograd; detach its inputs or use no_grad"
            )


def _execute_convrot_int8_prepared(
    prepared: PreparedInput,
    weight: ConvRotInt8Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    assert prepared.scale is not None
    if prepared.data.device.type == "meta":
        return prepared.data.new_empty(
            (*prepared.leading_shape, weight.shape[0]), dtype=prepared.logical_dtype
        )
    from piper_kernels.linear.convrot.int8 import _backend as int8_backend  # noqa: PLC0415
    from piper_kernels.linear.convrot.int8 import _ops as int8_ops  # noqa: PLC0415
    from piper_kernels.linear.convrot.int8 import reference as int8_ref  # noqa: PLC0415

    is_compiling = torch.compiler.is_compiling()
    if (
        not is_compiling
        and prepared.data.device.type == "cuda"
        and (isinstance(prepared.data, FakeTensor) or _is_fake_tensor(prepared.data))
    ):
        return int8_ops.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    backend = (
        None
        if prepared.data.device.type == "cpu"
        else int8_backend.select_linear_backend(prepared.data)
    )
    if backend is None:
        if (not isinstance(weight.shape[0], torch.SymInt) and weight.shape[0] == 0) or (
            not any(isinstance(dim, torch.SymInt) for dim in prepared.leading_shape)
            and math.prod(prepared.leading_shape) == 0
        ):
            return prepared.data.new_empty(
                (*prepared.leading_shape, weight.shape[0]), dtype=prepared.logical_dtype
            )
        return int8_ref.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            prepared.logical_dtype,
            canonical_bias,
        )
    if is_compiling:
        return int8_ops.linear_prepared(
            prepared.data,
            prepared.scale,
            weight.qdata,
            weight.scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    return backend.linear_prepared(
        prepared.data,
        prepared.scale,
        weight.qdata,
        weight.scale,
        canonical_bias,
        prepared.logical_dtype,
    )


def _execute_nvfp4_prepared(
    prepared: PreparedInput,
    weight: PiperNVFP4Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    if weight.act_quant is None:
        return F.linear(prepared.data, weight, canonical_bias)
    assert prepared.scale is not None
    assert prepared.per_tensor_scale is not None
    from piper_kernels.linear.nvfp4._functional import canonical_weight_scale  # noqa: PLC0415

    weight_scale = canonical_weight_scale(weight)
    if prepared.data.device.type in ("cuda", "meta"):
        from piper_kernels.linear.nvfp4 import _ops as nvfp4_ops  # noqa: PLC0415

        result_2d = nvfp4_ops.linear_prepared(
            prepared.data,
            prepared.scale,
            prepared.per_tensor_scale,
            weight.qdata,
            weight_scale,
            weight.per_tensor_scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    else:
        from piper_kernels.linear.nvfp4 import reference as nvfp4_ref  # noqa: PLC0415

        result_2d = nvfp4_ref.linear_prepared(
            prepared.data,
            prepared.scale,
            prepared.per_tensor_scale,
            weight.qdata,
            weight_scale,
            weight.per_tensor_scale,
            canonical_bias,
            prepared.logical_dtype,
        )
    return result_2d.reshape(*prepared.leading_shape, weight.shape[0])


def _execute_validated_linear_prepared(
    prepared: PreparedInput,
    weight: torch.Tensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    if _is_convrot_int8(weight):
        return _execute_convrot_int8_prepared(prepared, weight, canonical_bias)

    if _is_convrot_trellis(weight):
        if prepared.format == "convrot_int8":
            assert prepared.scale is not None
            from piper_kernels.linear.convrot.trellis import _ops as trellis_ops  # noqa: PLC0415

            return trellis_ops.linear(
                prepared.data,
                weight.bitstreams,
                weight.block_scales,
                weight.scale,
                weight.row_offsets,
                canonical_bias,
                weight.block_size,
                weight.group_size,
                prepared.scale,
                weight.dtype,
            )
        from piper_kernels.linear.convrot.trellis import _ops as trellis_ops  # noqa: PLC0415

        return trellis_ops.linear(
            prepared.data,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            canonical_bias,
            weight.block_size,
            weight.group_size,
        )

    if _is_nvfp4(weight):
        return _execute_nvfp4_prepared(prepared, weight, canonical_bias)

    return F.linear(prepared.data, weight, canonical_bias)


def _validate_prepared_int8_snapshot(
    prepared: PreparedInput,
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
        raise ValueError(f"Prepared input is incompatible with {weight_type_name} weight")
    if torch.is_grad_enabled() and prepared.scale.requires_grad:
        raise RuntimeError(
            "ConvRot linear does not support autograd; detach its inputs or use no_grad"
        )


def _validate_prepared_dense_snapshot(
    prepared: PreparedInput,
    *,
    weight_type_name: str,
    reject_autograd: bool,
) -> None:
    if (
        prepared.format != "dense"
        or prepared.data.dtype is not prepared.logical_dtype
        or prepared.data.layout is not torch.strided
        or tuple(prepared.data.shape) != (*prepared.leading_shape, prepared.in_features)
    ):
        raise ValueError(
            f"Prepared input format {prepared.format!r} is incompatible with {weight_type_name}"
        )
    if reject_autograd and torch.is_grad_enabled() and prepared.data.requires_grad:
        raise RuntimeError(
            "Quantized linear does not support autograd; detach its inputs or use no_grad"
        )


def _validate_prepared_nvfp4_snapshot(
    prepared: PreparedInput,
    weight: PiperNVFP4Tensor,
) -> None:
    if weight.act_quant is None:
        _validate_prepared_dense_snapshot(
            prepared,
            weight_type_name="W4A16 NVFP4 weight",
            reject_autograd=True,
        )
        return
    group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
    expected_format: PreparedInputFormat = "convrot_nvfp4" if group_size else "nvfp4"
    if (
        prepared.format != expected_format
        or prepared.scale is None
        or prepared.per_tensor_scale is None
        or prepared.data.dtype is not torch.uint8
        or prepared.scale.dtype is not torch.float8_e4m3fn
        or prepared.per_tensor_scale.dtype is not torch.float32
        or prepared.scale.device != prepared.data.device
        or prepared.per_tensor_scale.device != prepared.data.device
        or prepared.group_size != group_size
        or prepared.act_quant != weight.act_quant
        or prepared.high_first != weight.high_first
        or not same_tensor_storage(prepared.input_scale_source, weight.act_per_tensor_scale)
    ):
        raise ValueError(f"Prepared input is incompatible with {type(weight).__name__} weight")
    if torch.is_grad_enabled() and prepared.per_tensor_scale.requires_grad:
        raise RuntimeError(
            "NVFP4 linear does not support autograd; detach its inputs or use no_grad"
        )


def _validate_prepared_compatibility(
    prepared: PreparedInput,
    weight: torch.Tensor,
) -> None:
    if _is_convrot_int8(weight):
        _validate_prepared_int8_snapshot(
            prepared,
            group_size=weight.group_size,
            expected_scale_source=weight.act_per_tensor_scale,
            weight_type_name="ConvRotInt8Tensor",
        )
        return
    if _is_convrot_trellis(weight):
        if prepared.format == "convrot_int8":
            _validate_prepared_int8_snapshot(
                prepared,
                group_size=weight.group_size,
                expected_scale_source=None,
                weight_type_name="ConvRotTrellisTensor",
            )
            return
        if prepared.format == "dense":
            _validate_prepared_dense_snapshot(
                prepared,
                weight_type_name="ConvRotTrellisTensor",
                reject_autograd=True,
            )
            return
        raise ValueError(
            f"Prepared input format {prepared.format!r} is incompatible with ConvRotTrellisTensor"
        )
    if _is_nvfp4(weight):
        _validate_prepared_nvfp4_snapshot(prepared, weight)
        return
    _validate_prepared_dense_snapshot(
        prepared,
        weight_type_name="dense weight",
        reject_autograd=False,
    )


def linear_prepared(
    prepared: PreparedInput,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``weight`` (and optional ``bias``) to a :class:`PreparedInput`."""
    if not isinstance(prepared, PreparedInput):
        raise TypeError(f"Expected PreparedInput, got {type(prepared).__name__}")
    weight = _validate_supported_weight(weight)
    if bias is not None and (
        not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
    ):
        raise TypeError(f"Linear bias must be a dense tensor or None, got {type(bias).__name__}")
    autocast_dtype = linear_autocast_dtype(weight)
    weight_dtype = _autocast_effective_dtype(weight, prepared.data.device.type, autocast_dtype)
    bias_dtype = (
        None
        if bias is None
        else _autocast_effective_dtype(bias, prepared.data.device.type, autocast_dtype)
    )
    if weight.device != prepared.data.device:
        raise ValueError(
            f"Prepared input and weight must share a device, "
            f"got {prepared.data.device}/{weight.device}"
        )
    if weight.shape[1] != prepared.in_features:
        raise ValueError(
            f"Weight input features {weight.shape[1]} must match prepared input width "
            f"{prepared.in_features}"
        )
    if weight_dtype is not prepared.logical_dtype:
        raise ValueError(
            f"Weight logical dtype {weight_dtype} must match prepared input dtype "
            f"{prepared.logical_dtype}"
        )
    _validate_prepared_compatibility(prepared, weight)
    _validate_bias_metadata(
        bias,
        out_features=weight.shape[0],
        device=weight.device,
        bias_dtype=bias_dtype,
        name="Linear",
        dense_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
    )
    _validate_weight_contract(prepared.data.device, weight, bias, weight_dtype=weight_dtype)

    converted_weight = _cast_for_autocast(weight, weight_dtype)
    converted_bias = (
        None
        if bias is None
        else _cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
    )
    canonical_bias = (
        converted_bias
        if converted_bias is None or not isinstance(converted_weight, QuantizedWeight)
        else converted_bias.contiguous()
    )
    return _execute_validated_linear_prepared(prepared, converted_weight, canonical_bias)


def _normalize_projection(spec: LinearProjectionSpec) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(spec, torch.Tensor):
        return _validate_supported_weight(spec), None
    if isinstance(spec, tuple) and len(spec) == 2:
        weight, bias = spec
        if bias is not None and (
            not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
        ):
            raise TypeError(
                f"Linear bias must be a dense tensor or None, got {type(bias).__name__}"
            )
        return _validate_supported_weight(weight), bias
    raise TypeError("Each projection must be a weight tensor or a (weight, bias) pair")


def _weight_prep_descriptor(
    device: torch.device,
    weight: torch.Tensor,
) -> tuple[PreparedInputFormat, torch.dtype, int, str | None, bool, torch.Tensor | None]:
    if _is_convrot_int8(weight):
        return (
            "convrot_int8",
            weight.dtype,
            weight.group_size,
            None,
            False,
            weight.act_per_tensor_scale,
        )
    if _is_convrot_trellis(weight):
        if _supports_trellis_int8_linear_prep(device):
            return ("convrot_int8", weight.dtype, weight.group_size, None, False, None)
        return ("dense", weight.dtype, 0, None, False, None)
    if _is_nvfp4(weight):
        if weight.act_quant is None:
            return ("dense", weight.dtype, 0, None, False, None)
        group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
        fmt: PreparedInputFormat = "convrot_nvfp4" if group_size else "nvfp4"
        return (
            fmt,
            weight.dtype,
            group_size,
            weight.act_quant,
            weight.high_first,
            weight.act_per_tensor_scale,
        )
    return ("dense", weight.dtype, 0, None, False, None)


def _find_matching_prepared(
    cache: list[
        tuple[
            tuple[PreparedInputFormat, torch.dtype, int, str | None, bool, torch.Tensor | None],
            PreparedInput,
        ]
    ],
    descriptor: tuple[PreparedInputFormat, torch.dtype, int, str | None, bool, torch.Tensor | None],
) -> PreparedInput | None:
    fmt, dtype, gs, act_quant, high_first, scale_src = descriptor
    for (c_fmt, c_dtype, c_gs, c_act, c_hf, c_scale), prepared in cache:
        if (
            c_fmt == fmt
            and c_dtype is dtype
            and c_gs == gs
            and c_act == act_quant
            and c_hf == high_first
            and same_tensor_storage(c_scale, scale_src)
        ):
            return prepared
    return None


def linear_projections(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    projections: Sequence[LinearProjectionSpec],
    *,
    activation_fn: InputActivation | None = None,
    up_first: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run multiple sibling linear projections sharing ``input`` with shared preparation.

    Each element of ``projections`` is either a 2-D weight tensor or a
    ``(weight, bias)`` tuple. Sibling weights sharing the same preparation contract
    (including mixed ``ConvRotInt8Tensor`` and ``ConvRotTrellisTensor`` weights with
    matching ``group_size`` on SM80+ or RDNA4) share a single input preparation call.
    """
    validated_input = _validate_input_metadata(input, "linear_projections")
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    validate_input_activation(activation_fn)
    validate_up_first(up_first)
    normalized = [_normalize_projection(spec) for spec in projections]
    if not normalized:
        return ()

    # Validate all sibling metadata up front before allocating or casting any tensor.
    autocast_dtype = linear_autocast_dtype(validated_input)
    input_dtype = _autocast_effective_dtype(
        validated_input, validated_input.device.type, autocast_dtype
    )
    leading_shape = tuple(validated_input.shape[:-1])
    validated_specs: list[
        tuple[
            torch.Tensor, torch.dtype, torch.Tensor | None, torch.dtype | None, int | torch.SymInt
        ]
    ] = []
    for weight, bias in normalized:
        weight_dtype = _autocast_effective_dtype(
            weight, validated_input.device.type, autocast_dtype
        )
        in_features = _validate_prepare_metadata(
            validated_input,
            weight,
            input_dtype=input_dtype,
            weight_dtype=weight_dtype,
            activation_fn=activation_fn,
        )
        bias_dtype = (
            None
            if bias is None
            else _autocast_effective_dtype(bias, validated_input.device.type, autocast_dtype)
        )
        _validate_bias_metadata(
            bias,
            out_features=weight.shape[0],
            device=weight.device,
            bias_dtype=bias_dtype,
            name="Linear",
            dense_dtype=(None if isinstance(weight, QuantizedWeight) else weight_dtype),
        )
        _validate_weight_contract(validated_input.device, weight, bias, weight_dtype=weight_dtype)
        validated_specs.append((weight, weight_dtype, bias, bias_dtype, in_features))

    converted_input = _cast_for_autocast(validated_input, input_dtype)
    cache: list[
        tuple[
            tuple[PreparedInputFormat, torch.dtype, int, str | None, bool, torch.Tensor | None],
            PreparedInput,
        ]
    ] = []
    outputs: list[torch.Tensor] = []
    for weight, weight_dtype, bias, bias_dtype, in_features in validated_specs:
        converted_weight = _cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else _cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if converted_bias is None or not isinstance(converted_weight, QuantizedWeight)
            else converted_bias.contiguous()
        )
        descriptor = _weight_prep_descriptor(converted_input.device, converted_weight)
        prepared = _find_matching_prepared(cache, descriptor)
        if prepared is None:
            prepared = _prepare_validated_input(
                converted_input,
                converted_weight,
                leading_shape,
                in_features,
                activation_fn,
                up_first,
            )
            cache.append((descriptor, prepared))
        outputs.append(
            _execute_validated_linear_prepared(prepared, converted_weight, canonical_bias)
        )
    return tuple(outputs)


__all__ = [
    "LinearProjectionSpec",
    "PreparedInput",
    "PreparedInputFormat",
    "linear_prepared",
    "linear_projections",
    "prepare_input",
]
