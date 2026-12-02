"""Optimized linear operators and reusable prepared-input projections."""

from __future__ import annotations

import math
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
from piper_kernels.linear import _bias
from piper_kernels.linear._dispatch import (
    apply_linear_autocast,
    linear_autocast_dtype,
)
from piper_kernels.linear._storage import same_tensor_storage
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._views import require_untransposed

if TYPE_CHECKING:
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
    from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
    from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
    from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

type PreparedLinearFormat = Literal["dense", "convrot_int8", "nvfp4", "convrot_nvfp4"]
type LinearProjectionSpec = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


def _has_weight_class(weight: object, module_name: str, class_name: str) -> bool:
    return any(
        cls.__module__ == module_name and cls.__name__ == class_name for cls in type(weight).__mro__
    )


def _is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    return _has_weight_class(
        weight, "piper_kernels.weights.convrot.int8.tensor", "ConvRotInt8Tensor"
    )


def _is_convrot_trellis(weight: object) -> TypeGuard[ConvRotTrellisTensor]:
    return _has_weight_class(
        weight, "piper_kernels.weights.convrot.trellis.tensor", "ConvRotTrellisTensor"
    )


def _is_convrot_nvfp4(weight: object) -> TypeGuard[ConvRotNVFP4Tensor]:
    return _has_weight_class(
        weight, "piper_kernels.weights.convrot.nvfp4.tensor", "ConvRotNVFP4Tensor"
    )


def _is_nvfp4(weight: object) -> TypeGuard[PiperNVFP4Tensor]:
    return _has_weight_class(weight, "piper_kernels.weights.nvfp4.tensor", "PiperNVFP4Tensor")


@dataclass(frozen=True, slots=True)
class PreparedLinearInput:
    """Reusable prepared activation snapshot for one or more compatible linear weights."""

    format: PreparedLinearFormat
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


def _validate_prepare_operands(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int | torch.SymInt, ...], int | torch.SymInt]:
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError("prepare_linear_input requires a dense tensor input")
    validate_input_activation(activation_fn)
    validate_up_first(up_first)
    weight = _validate_supported_weight(weight)
    converted_input, converted_weight, _ = apply_linear_autocast(input, weight, None)
    if converted_input.ndim == 0 or not converted_input.is_floating_point():
        raise ValueError("Linear input must be a non-scalar floating-point tensor")
    if converted_input.layout is not torch.strided:
        raise ValueError("Linear input must use strided layout")
    in_features = converted_weight.shape[1]
    expected_features = in_features * input_activation_width(activation_fn)
    if converted_input.shape[-1] != expected_features:
        raise ValueError(
            f"Linear input has {converted_input.shape[-1]} features, expected {expected_features}"
        )
    if converted_input.device != converted_weight.device:
        raise ValueError(
            "Linear input and weight must share a device, "
            f"got {converted_input.device}/{converted_weight.device}"
        )
    if converted_input.dtype is not converted_weight.dtype:
        raise ValueError(
            "Linear input must match the weight's logical dtype, "
            f"got {converted_input.dtype}/{converted_weight.dtype}"
        )
    if (
        isinstance(converted_weight, QuantizedWeight)
        and torch.is_grad_enabled()
        and converted_input.requires_grad
    ):
        raise RuntimeError(
            "Quantized linear does not support autograd; detach inputs or use no_grad"
        )
    return converted_input, converted_weight, tuple(converted_input.shape[:-1]), in_features


def _prepare_dense_activation(
    input: torch.Tensor,  # noqa: A002
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedLinearInput:
    activated = apply_input_activation(input, activation_fn, up_first=up_first)
    if activated.dtype is not logical_dtype:
        activated = activated.to(dtype=logical_dtype)
    return PreparedLinearInput(
        format="dense",
        data=activated,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _prepare_nvfp4(
    input: torch.Tensor,  # noqa: A002
    weight: PiperNVFP4Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation_fn: InputActivation | None,
    up_first: bool,
) -> PreparedLinearInput:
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
    return PreparedLinearInput(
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


def prepare_linear_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    *,
    activation_fn: InputActivation | None = None,
    up_first: bool = False,
) -> PreparedLinearInput:
    """Prepare ``input`` once for reuse across compatible linear projections.

    Supports dense floating-point weights, ``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, ``PiperNVFP4Tensor``, and ``ConvRotNVFP4Tensor``.
    On NVIDIA SM80+ and AMD RDNA4, ``ConvRotTrellisTensor`` emits the exact same
    rotated INT8 snapshot as dynamic ``ConvRotInt8Tensor`` with matching
    ``group_size``, enabling shared preparation across mixed sibling projections.
    """
    converted_input, converted_weight, leading_shape, in_features = _validate_prepare_operands(
        input, weight, activation_fn, up_first
    )
    _validate_weight_contract(converted_input, converted_weight, None)

    if _is_convrot_int8(converted_weight):
        from piper_kernels.linear.convrot.int8 import _ops as int8_ops  # noqa: PLC0415

        with _autocast_disabled(converted_input.device):
            qdata, row_scales = int8_ops.prepare_input(
                converted_input,
                converted_weight.group_size,
                activation_fn,
                converted_weight.act_per_tensor_scale,
                up_first=up_first,
            )
        return PreparedLinearInput(
            format="convrot_int8",
            data=qdata,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            scale=row_scales,
            group_size=converted_weight.group_size,
            input_scale_source=converted_weight.act_per_tensor_scale,
        )

    if _is_convrot_trellis(converted_weight):
        if _supports_trellis_int8_linear_prep(converted_input.device):
            from piper_kernels.linear.convrot.int8 import _ops as int8_ops  # noqa: PLC0415

            with _autocast_disabled(converted_input.device):
                qdata, row_scales = int8_ops.prepare_input(
                    converted_input,
                    converted_weight.group_size,
                    activation_fn,
                    None,
                    up_first=up_first,
                )
            return PreparedLinearInput(
                format="convrot_int8",
                data=qdata,
                logical_dtype=converted_weight.dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                scale=row_scales,
                group_size=converted_weight.group_size,
                input_scale_source=None,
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


def _cast_weight_bias_for_autocast(
    device: torch.device,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    dtype = linear_autocast_dtype(weight)
    if dtype is None or weight.device.type != device.type:
        return weight, bias
    converted_weight = (
        weight.to(dtype=dtype)
        if weight.is_floating_point() and weight.dtype is not torch.float64
        else weight
    )
    converted_bias = (
        None
        if bias is None
        else (
            bias.to(dtype=dtype)
            if bias.is_floating_point()
            and bias.device.type == device.type
            and bias.dtype is not torch.float64
            else bias
        )
    )
    return converted_weight, converted_bias


def _validate_prepared_bias(
    bias: torch.Tensor | None,
    *,
    out_features: int | torch.SymInt,
    device: torch.device,
    name: str,
    dense_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    if bias is None:
        return None
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(f"{name} bias must be a dense tensor or None, got {type(bias).__name__}")
    if tuple(bias.shape) != (out_features,):
        raise ValueError(f"{name} bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    if bias.device != device:
        raise ValueError(f"{name} bias must share device {device}, got {bias.device}")
    if dense_dtype is not None:
        if bias.dtype is not dense_dtype:
            raise ValueError(
                f"{name} bias dtype {bias.dtype} must match weight dtype {dense_dtype}"
            )
    else:
        _bias.validate_dtype(bias, name)
    if bias.layout is not torch.strided:
        raise ValueError(f"{name} bias must use strided layout")
    return bias if dense_dtype is not None else bias.contiguous()


def _validate_weight_contract(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> None:
    if _is_convrot_int8(weight):
        from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
            validate_activation_scale as validate_int8_activation_scale,
        )
        from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
            validate_storage as validate_int8_storage,
        )

        weight._require_matrix("linear")
        validate_int8_storage(weight.qdata, weight.scale, weight.group_size, weight.dtype)
        validate_int8_activation_scale(weight.act_per_tensor_scale, input.device)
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
            weight.dtype,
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
        from piper_kernels.linear.nvfp4._functional import (  # noqa: PLC0415
            supports_common_nvfp4_linear,
        )

        require_swizzled = weight.act_quant is not None
        if not supports_common_nvfp4_linear(input, weight, require_swizzled=require_swizzled):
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
                input.device,
                name,
            )
        if torch.is_grad_enabled() and (
            (weight.per_tensor_scale is not None and weight.per_tensor_scale.requires_grad)
            or (bias is not None and bias.requires_grad)
        ):
            raise RuntimeError(
                "NVFP4 linear does not support autograd; detach its inputs or use no_grad"
            )


def _linear_prepared_convrot_int8(
    prepared: PreparedLinearInput,
    weight: ConvRotInt8Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if (
        prepared.format != "convrot_int8"
        or prepared.scale is None
        or prepared.group_size != weight.group_size
        or not same_tensor_storage(prepared.input_scale_source, weight.act_per_tensor_scale)
    ):
        raise ValueError("Prepared linear input is incompatible with ConvRotInt8Tensor weight")
    from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
        validate_activation_scale as validate_int8_activation_scale,
    )
    from piper_kernels.weights.convrot.int8._quantization import (  # noqa: PLC0415
        validate_storage as validate_int8_storage,
    )

    weight._require_matrix("linear")
    validate_int8_storage(weight.qdata, weight.scale, weight.group_size, weight.dtype)
    validate_int8_activation_scale(weight.act_per_tensor_scale, weight.device)
    canonical_bias = _validate_prepared_bias(
        bias, out_features=weight.shape[0], device=weight.device, name="ConvRot linear"
    )
    if torch.is_grad_enabled() and (
        prepared.scale.requires_grad
        or weight.scale.requires_grad
        or (canonical_bias is not None and canonical_bias.requires_grad)
    ):
        raise RuntimeError(
            "ConvRot linear does not support autograd; detach its inputs or use no_grad"
        )
    if prepared.data.device.type == "meta":
        return prepared.data.new_empty(
            (*prepared.leading_shape, weight.shape[0]), dtype=prepared.logical_dtype
        )
    from piper_kernels.linear.convrot.int8 import _backend as int8_backend  # noqa: PLC0415
    from piper_kernels.linear.convrot.int8 import _ops as int8_ops  # noqa: PLC0415
    from piper_kernels.linear.convrot.int8 import reference as int8_ref  # noqa: PLC0415

    if prepared.data.device.type == "cuda" and (
        torch.compiler.is_compiling()
        or isinstance(prepared.data, FakeTensor)
        or _is_fake_tensor(prepared.data)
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
        if weight.shape[0] == 0 or (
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
    return backend.linear_prepared(
        prepared.data,
        prepared.scale,
        weight.qdata,
        weight.scale,
        canonical_bias,
        prepared.logical_dtype,
    )


def _linear_prepared_nvfp4(
    prepared: PreparedLinearInput,
    weight: PiperNVFP4Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if weight.act_quant is None:
        if prepared.format != "dense":
            raise ValueError(
                f"Prepared input format {prepared.format!r} is incompatible with W4A16 NVFP4 weight"
            )
        return F.linear(prepared.data, weight, bias)
    group_size = weight.group_size if _is_convrot_nvfp4(weight) else 0
    expected_format: PreparedLinearFormat = "convrot_nvfp4" if group_size else "nvfp4"
    if (
        prepared.format != expected_format
        or prepared.scale is None
        or prepared.per_tensor_scale is None
        or prepared.group_size != group_size
        or prepared.act_quant != weight.act_quant
        or prepared.high_first != weight.high_first
        or not same_tensor_storage(prepared.input_scale_source, weight.act_per_tensor_scale)
    ):
        raise ValueError(
            f"Prepared linear input is incompatible with {type(weight).__name__} weight"
        )
    if not weight.is_swizzled_scales:
        raise ValueError("NVFP4 prepared linear requires canonical swizzled scales")
    canonical_bias = _validate_prepared_bias(
        bias, out_features=weight.shape[0], device=weight.device, name="NVFP4 linear"
    )
    if torch.is_grad_enabled() and (
        prepared.per_tensor_scale.requires_grad
        or (weight.per_tensor_scale is not None and weight.per_tensor_scale.requires_grad)
        or (canonical_bias is not None and canonical_bias.requires_grad)
    ):
        raise RuntimeError(
            "NVFP4 linear does not support autograd; detach its inputs or use no_grad"
        )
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


def linear_prepared(
    prepared: PreparedLinearInput,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``weight`` (and optional ``bias``) to a :class:`PreparedLinearInput`."""
    if not isinstance(prepared, PreparedLinearInput):
        raise TypeError(f"Expected PreparedLinearInput, got {type(prepared).__name__}")
    weight = _validate_supported_weight(weight)
    if bias is not None and (
        not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight)
    ):
        raise TypeError(f"Linear bias must be a dense tensor or None, got {type(bias).__name__}")
    weight, bias = _cast_weight_bias_for_autocast(prepared.data.device, weight, bias)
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
    if weight.dtype is not prepared.logical_dtype:
        raise ValueError(
            f"Weight logical dtype {weight.dtype} must match prepared input dtype "
            f"{prepared.logical_dtype}"
        )

    if _is_convrot_int8(weight):
        return _linear_prepared_convrot_int8(prepared, weight, bias)

    if _is_convrot_trellis(weight):
        if prepared.format == "convrot_int8":
            if (
                prepared.scale is None
                or prepared.group_size != weight.group_size
                or prepared.input_scale_source is not None
            ):
                raise ValueError(
                    "Prepared linear input is incompatible with ConvRotTrellisTensor weight"
                )
            from piper_kernels.linear.convrot.trellis._functional import (  # noqa: PLC0415
                convrot_trellis_linear_prepared,
            )

            return convrot_trellis_linear_prepared(prepared.data, prepared.scale, weight, bias)
        if prepared.format == "dense":
            from piper_kernels.linear.convrot.trellis import (  # noqa: PLC0415
                convrot_trellis_linear,
            )

            return convrot_trellis_linear(prepared.data, weight, bias)
        raise ValueError(
            f"Prepared input format {prepared.format!r} is incompatible with ConvRotTrellisTensor"
        )

    if _is_nvfp4(weight):
        return _linear_prepared_nvfp4(prepared, weight, bias)

    if prepared.format != "dense":
        raise ValueError(
            f"Prepared input format {prepared.format!r} is incompatible with dense weight"
        )
    return F.linear(prepared.data, weight, bias)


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
) -> tuple[PreparedLinearFormat, torch.dtype, int, str | None, bool, torch.Tensor | None]:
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
        fmt: PreparedLinearFormat = "convrot_nvfp4" if group_size else "nvfp4"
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
            tuple[PreparedLinearFormat, torch.dtype, int, str | None, bool, torch.Tensor | None],
            PreparedLinearInput,
        ]
    ],
    descriptor: tuple[
        PreparedLinearFormat, torch.dtype, int, str | None, bool, torch.Tensor | None
    ],
) -> PreparedLinearInput | None:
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
    if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedWeight):
        raise TypeError("linear_projections requires a dense tensor input")
    if isinstance(projections, torch.Tensor):
        raise TypeError("projections must be a sequence of weights or (weight, bias) pairs")
    validate_input_activation(activation_fn)
    validate_up_first(up_first)
    normalized = [_normalize_projection(spec) for spec in projections]
    if not normalized:
        return ()

    # Validate all sibling operands up front before launching any preparation or projection.
    validated_pairs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    for weight, bias in normalized:
        converted_input, converted_weight, _, _ = _validate_prepare_operands(
            input, weight, activation_fn, up_first
        )
        converted_bias = (
            None
            if bias is None
            else _cast_weight_bias_for_autocast(input.device, converted_weight, bias)[1]
        )
        if converted_bias is not None:
            _validate_prepared_bias(
                converted_bias,
                out_features=converted_weight.shape[0],
                device=converted_weight.device,
                name="Linear",
                dense_dtype=(
                    None
                    if isinstance(converted_weight, QuantizedWeight)
                    else converted_weight.dtype
                ),
            )
        _validate_weight_contract(converted_input, converted_weight, converted_bias)
        validated_pairs.append((converted_weight, converted_bias))

    cache: list[
        tuple[
            tuple[PreparedLinearFormat, torch.dtype, int, str | None, bool, torch.Tensor | None],
            PreparedLinearInput,
        ]
    ] = []
    outputs: list[torch.Tensor] = []
    for weight, bias in validated_pairs:
        descriptor = _weight_prep_descriptor(input.device, weight)
        prepared = _find_matching_prepared(cache, descriptor)
        if prepared is None:
            prepared = prepare_linear_input(
                input, weight, activation_fn=activation_fn, up_first=up_first
            )
            cache.append((descriptor, prepared))
        outputs.append(linear_prepared(prepared, weight, bias))
    return tuple(outputs)


__all__ = [
    "LinearProjectionSpec",
    "PreparedLinearFormat",
    "PreparedLinearInput",
    "linear_prepared",
    "linear_projections",
    "prepare_linear_input",
]
