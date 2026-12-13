"""Pure-Python metadata, storage, and dispatch validation for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import is_fake_or_compiling, reject_autograd, require_strided
from piper_kernels.ops._linear.validation import (
    apply_linear_autocast,
    bind_linear_arguments,
    validate_linear_operands,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights._convrot.trellis.validation import (
    validate_storage as validate_trellis_storage,
)
from piper_kernels.weights._convrot.trellis.validation import validate_trellis_tensors
from piper_kernels.weights._dispatch import require_untransposed

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def supports_trellis_linear_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports ConvRot Trellis linear."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_trellis_device(device: torch.device, *, check_target: bool) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_trellis_linear_target(device)
    ):
        raise ValueError(
            f"ConvRot Trellis linear requires a supported CUDA or ROCm GPU, got {device}"
        )


def _validate_static_projection_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    device: torch.device,
) -> None:
    require_strided(bitstreams, name="bitstreams", allow_neg_conj=True)
    require_strided(block_scales, name="block_scales", allow_neg_conj=True)
    require_strided(scale, name="scale", allow_neg_conj=True)
    require_strided(row_offsets, name="row_offsets", allow_neg_conj=True)
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 1:
        raise ValueError(
            "ConvRot Trellis bitstreams must be a 1-D uint8 tensor [total_bytes], "
            f"got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 2:
        raise ValueError(
            "ConvRot Trellis block_scales must be a 2-D uint8 tensor [out, blocks], "
            f"got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    if scale.dtype is not torch.float32 or scale.ndim not in (1, 2):
        raise ValueError(
            "ConvRot Trellis scale must be a 1-D or 2-D float32 tensor, "
            f"got {scale.dtype} {tuple(scale.shape)}"
        )
    if row_offsets.dtype is not torch.int32 or row_offsets.ndim != 1:
        raise ValueError(
            "ConvRot Trellis row_offsets must be a 1-D int32 tensor, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )
    if any(t.device != device for t in (bitstreams, block_scales, scale, row_offsets)):
        raise ValueError("ConvRot Trellis linear operands must share a device")
    if bias is not None:
        require_strided(bias, name="bias", allow_neg_conj=True)
        if bias.device != device:
            raise ValueError("ConvRot Trellis linear operands must share a device")
        if bias.ndim != 1 or bias.dtype not in _FLOAT_DTYPES:
            raise ValueError(
                "ConvRot linear bias must be a 1-D float16, bfloat16, or float32 tensor, "
                f"got {bias.dtype} {tuple(bias.shape)}"
            )


def validate_trellis_linear_op(  # noqa: PLR0912, PLR0913
    input: torch.Tensor,  # noqa: A002
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    input_scale: torch.Tensor | None,
    logical_dtype: torch.dtype | None,
    *,
    symbolic: bool,
    check_target: bool,
) -> torch.dtype:
    """Validate direct ``convrot_trellis_linear`` custom-op arguments and return output dtype."""
    require_strided(input, name="input", allow_neg_conj=True)
    if input.ndim < 1:
        raise ValueError("ConvRot Trellis linear input must be at least 1-D")

    if input_scale is not None:
        require_strided(input_scale, name="input_scale", allow_neg_conj=True)
        if input.dtype is not torch.int8:
            raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
        if input_scale.dtype is not torch.float32 or input_scale.ndim != input.ndim - 1:
            raise ValueError(
                "Prepared ConvRot Trellis input_scale must be float32 matching input leading dims, "
                f"got {input_scale.dtype} {tuple(input_scale.shape)}"
            )
        if input_scale.device != input.device:
            raise ValueError("ConvRot Trellis linear operands must share a device")
        if logical_dtype not in _FLOAT_DTYPES:
            raise ValueError(
                "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
                f"logical_dtype, got {logical_dtype}"
            )
        out_dtype = logical_dtype
    else:
        if input.dtype not in _FLOAT_DTYPES:
            raise ValueError(
                "ConvRot Trellis linear input must be float16, bfloat16, or float32, "
                f"got {input.dtype}"
            )
        out_dtype = input.dtype

    _validate_static_projection_tensors(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        device=input.device,
    )

    if not symbolic:
        out_features, blocks_per_row, resolved_bs, _ = validate_trellis_tensors(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size,
            require_contiguous=True,
            allow_1d_scale=True,
            prefix="ConvRot Trellis",
        )
        in_features = blocks_per_row * resolved_bs
        if input_scale is None:
            resolved_gs = validate_group_size(group_size)
            if in_features % resolved_gs:
                raise ValueError(
                    f"ConvRot Trellis in_features {in_features} is not divisible by "
                    f"group size {resolved_gs}"
                )
        if input.shape[-1] != in_features:
            raise ValueError(
                f"ConvRot linear input has {input.shape[-1]} features, expected {in_features}"
            )
        if input_scale is not None and tuple(input_scale.shape) != tuple(input.shape[:-1]):
            raise ValueError(
                f"Prepared ConvRot Trellis input_scale must have shape {tuple(input.shape[:-1])}, "
                f"got {tuple(input_scale.shape)}"
            )
        if bias is not None and tuple(bias.shape) != (out_features,):
            raise ValueError(
                f"ConvRot linear bias must have shape {(out_features,)}, got {tuple(bias.shape)}"
            )

    reject_autograd(input, scale, block_scales, bias, input_scale, operator="ConvRot linear")
    require_supported_trellis_device(input.device, check_target=check_target)
    return out_dtype


def validate_multi_args(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    symbolic: bool,
    check_target: bool,
) -> None:
    """Validate sibling prepared ConvRot Trellis projection arguments and reject autograd."""
    count = len(bitstreams)
    if (
        count == 0
        or len(block_scales) != count
        or len(scales) != count
        or len(row_offsets) != count
        or len(biases) != count
    ):
        raise ValueError(
            "ConvRot Trellis linear_projections requires non-empty matching projection sequences"
        )
    require_strided(input, name="input", allow_neg_conj=True)
    require_strided(input_scale, name="input_scale", allow_neg_conj=True)
    if input.ndim < 1:
        raise ValueError("ConvRot Trellis linear input must be at least 1-D")
    if input.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
    if input_scale.dtype is not torch.float32 or input_scale.ndim != input.ndim - 1:
        raise ValueError(
            f"Prepared ConvRot Trellis input_scale must be float32, got {input_scale.dtype}"
        )
    if input_scale.device != input.device:
        raise ValueError("ConvRot Trellis linear operands must share a device")
    if logical_dtype not in _FLOAT_DTYPES:
        raise ValueError(
            "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )

    for idx in range(count):
        _validate_static_projection_tensors(
            bitstreams[idx],
            block_scales[idx],
            scales[idx],
            row_offsets[idx],
            biases[idx],
            device=input.device,
        )

    if not symbolic:
        if tuple(input_scale.shape) != tuple(input.shape[:-1]):
            raise ValueError(
                f"Prepared ConvRot Trellis input_scale must have shape {tuple(input.shape[:-1])}, "
                f"got {tuple(input_scale.shape)}"
            )
        for idx in range(count):
            out_features, blocks_per_row, resolved_bs, _ = validate_trellis_tensors(
                bitstreams[idx],
                block_scales[idx],
                scales[idx],
                row_offsets[idx],
                block_size,
                require_contiguous=True,
                allow_1d_scale=True,
                prefix="ConvRot Trellis",
            )
            in_features = blocks_per_row * resolved_bs
            if input.shape[-1] != in_features:
                raise ValueError(
                    f"ConvRot linear input has {input.shape[-1]} features, expected {in_features}"
                )
            bias = biases[idx]
            if bias is not None and tuple(bias.shape) != (out_features,):
                raise ValueError(
                    f"ConvRot linear bias must have shape {(out_features,)}, "
                    f"got {tuple(bias.shape)}"
                )

    reject_autograd(input_scale, *scales, *block_scales, *biases, operator="ConvRot linear")
    require_supported_trellis_device(input.device, check_target=check_target)


def validate_linear_dispatch_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, ConvRotTrellisTensor, torch.Tensor | None]:
    """Bind, validate, and apply autocast to ``F.linear`` / ATen ConvRot Trellis dispatch args."""
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotTrellisTensor):
        raise TypeError(
            "ConvRot Trellis linear requires a tensor input and ConvRotTrellisTensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    weight._require_matrix("linear")
    require_untransposed(weight, "linear")
    converted_input, converted_weight, bias = apply_linear_autocast(linear_input, weight, bias)
    assert isinstance(converted_weight, ConvRotTrellisTensor)
    out_features, in_features = validate_trellis_storage(
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.row_offsets,
        converted_weight.block_size,
        converted_weight.group_size,
        converted_weight.dtype,
        act_per_tensor_scale=converted_weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    canonical_bias = validate_linear_operands(
        converted_input,
        out_features=out_features,
        expected_features=in_features,
        weight_device=converted_weight.bitstreams.device,
        dtype=converted_weight.dtype,
        scale=converted_weight.scale,
        bias=bias,
        extra_grad_tensor=converted_weight.block_scales,
    )
    non_null = (
        converted_input,
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.row_offsets,
        *(() if canonical_bias is None else (canonical_bias,)),
    )
    require_supported_trellis_device(
        converted_input.device, check_target=not is_fake_or_compiling(non_null)
    )
    return converted_input, converted_weight, canonical_bias


__all__ = [
    "require_supported_trellis_device",
    "supports_trellis_linear_target",
    "validate_linear_dispatch_args",
    "validate_multi_args",
    "validate_trellis_linear_op",
]
