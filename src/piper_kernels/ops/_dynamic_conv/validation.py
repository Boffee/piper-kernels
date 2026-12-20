"""Pure-Python compile-safe metadata validation for grouped dynamic 1-D convolution."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._rms_norm import Norm, validate_norm_instance, validate_rms_norm
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    check_tensor_mutability,
    require_int_in_range,
    require_strided,
    tensors_may_overlap,
)

SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)

type _Dim = int | torch.SymInt


@dataclass(frozen=True, slots=True)
class ValidatedDynamicConvArgs:
    """Validated metadata and normalized scalars for ``grouped_dynamic_conv1d``."""

    resolved_block_size: _Dim | None
    has_norm: bool
    norm_weight: torch.Tensor | None
    norm_eps: float
    norm_weight_offset: float


def _check_positive_dim(dim: _Dim, name: str) -> None:
    if torch.compiler.is_compiling() or isinstance(dim, torch.SymInt):
        torch._check(dim >= 1, lambda: f"{name} must be >= 1")
    elif dim < 1:
        raise ValueError(f"{name} must be >= 1, got {dim}")


def _validate_kernel_tensors(
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
) -> None:
    device = x.device
    dtype = x.dtype
    leading_shape = tuple(x.shape[:-1])
    channels = x.shape[-1]

    require_strided(delta_kernel, name="delta_kernel", allow_neg_conj=False)
    if delta_kernel.device != device:
        raise ValueError(f"delta_kernel must be on {device}, got {delta_kernel.device}")
    if delta_kernel.dtype not in (dtype, torch.float32):
        raise ValueError(
            f"delta_kernel dtype must match input ({dtype}) or float32, got {delta_kernel.dtype}"
        )
    if delta_kernel.ndim != x.ndim + 1 or tuple(delta_kernel.shape[:-2]) != leading_shape:
        raise ValueError(
            f"delta_kernel must have shape {[*leading_shape, 'kernel_size', 'num_groups']}, "
            f"got {tuple(delta_kernel.shape)}"
        )
    kernel_size = delta_kernel.shape[-2]
    num_groups = delta_kernel.shape[-1]
    _check_positive_dim(kernel_size, "delta_kernel kernel_size")
    _check_positive_dim(num_groups, "delta_kernel num_groups")
    if (
        torch.compiler.is_compiling()
        or isinstance(channels, torch.SymInt)
        or isinstance(num_groups, torch.SymInt)
    ):
        torch._check(
            channels % num_groups == 0,
            lambda: "input channels must be divisible by delta_kernel num_groups",
        )
    elif channels % num_groups != 0:
        raise ValueError(
            f"input channels ({channels}) must be divisible by "
            f"delta_kernel num_groups ({num_groups})"
        )

    if base_kernel is None:
        return
    require_strided(base_kernel, name="base_kernel", allow_neg_conj=False)
    if base_kernel.device != device:
        raise ValueError(f"base_kernel must be on {device}, got {base_kernel.device}")
    if base_kernel.dtype not in (dtype, torch.float32):
        raise ValueError(
            f"base_kernel dtype must match input ({dtype}) or float32, got {base_kernel.dtype}"
        )
    if base_kernel.ndim != 2:
        raise ValueError(
            f"base_kernel must be 2-D [kernel_size, channels], got shape {tuple(base_kernel.shape)}"
        )
    if base_kernel.shape[0] != kernel_size or base_kernel.shape[1] != channels:
        raise ValueError(
            f"base_kernel shape must be [{kernel_size}, {channels}], got {tuple(base_kernel.shape)}"
        )


def parse_dynamic_conv_norm(
    norm: Norm | None,
) -> tuple[bool, torch.Tensor | None, float, float]:
    """Unpack an optional ungated ``Norm.rms`` into flat ``custom_op`` arguments."""
    if norm is None:
        return False, None, 1e-6, 0.0
    resolved = validate_norm_instance(
        norm,
        operator="grouped_dynamic_conv1d",
        allowed_names=("rms",),
        allow_gate=False,
    )
    return True, resolved._weight, resolved._eps_value, resolved._weight_offset_value


def validate_grouped_dynamic_conv1d(  # noqa: PLR0912 - flat custom_op schema validation
    x: torch.Tensor,
    base_kernel: torch.Tensor | None,
    delta_kernel: torch.Tensor,
    *,
    block_size: _Dim | None = None,
    residual: torch.Tensor | None = None,
    has_norm: bool = False,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
) -> ValidatedDynamicConvArgs:
    """Validate shapes, dtypes, devices, strides, mutability, and aliasing once at the boundary."""
    require_strided(x, name="input", allow_neg_conj=False)
    if x.ndim < 2:
        raise ValueError(
            f"input must have at least 2 dimensions ([..., seq_len, channels]), "
            f"got shape {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"input dtype must be float16, bfloat16, or float32, got {x.dtype}")
    if not isinstance(has_norm, bool):
        raise TypeError(f"has_norm must be a bool, got {type(has_norm).__name__}")
    if not has_norm and norm_weight is not None:
        raise ValueError("norm_weight requires has_norm=True")

    _check_positive_dim(x.shape[-1], "input channels")
    if block_size is None:
        if x.ndim == 2:
            raise ValueError("block_size is required for 2-D packed input [total_tokens, channels]")
        resolved_block_size: _Dim | None = x.shape[-2]
    else:
        resolved_block_size = require_int_in_range(
            block_size, name="block_size", minimum=1, allow_symint=True
        )

    _validate_kernel_tensors(x, base_kernel, delta_kernel)

    resolved_eps, resolved_offset = 1e-6, 0.0
    if has_norm or residual is not None:
        if has_norm and norm_weight is not None:
            require_strided(norm_weight, name="norm.weight", allow_neg_conj=False)
            if norm_weight.ndim != 1:
                raise ValueError(
                    f"norm.weight must be 1-D [{x.shape[-1]}], got shape {tuple(norm_weight.shape)}"
                )
        resolved_eps, resolved_offset = validate_rms_norm(
            x,
            norm_weight if has_norm else None,
            None,
            "silu",
            norm_eps,
            norm_weight_offset,
            residual,
            has_rms_norm=has_norm,
        )

    if residual is not None and not torch.compiler.is_compiling():
        check_tensor_mutability(residual, name="residual")
        for other_name, other in (
            ("input", x),
            ("base_kernel", base_kernel),
            ("delta_kernel", delta_kernel),
        ):
            if other is not None and (residual is other or tensors_may_overlap(residual, other)):
                raise ValueError(f"residual must be disjoint from {other_name}")

    return ValidatedDynamicConvArgs(
        resolved_block_size=resolved_block_size,
        has_norm=has_norm,
        norm_weight=norm_weight if has_norm else None,
        norm_eps=resolved_eps,
        norm_weight_offset=resolved_offset,
    )


def supports_dynamic_conv_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native dynamic conv kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_dynamic_conv_device(
    device: torch.device,
    *,
    operator: str,
    check_target: bool,
) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_dynamic_conv_target(device)
    ):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


__all__ = [
    "SUPPORTED_DTYPES",
    "ValidatedDynamicConvArgs",
    "parse_dynamic_conv_norm",
    "require_supported_dynamic_conv_device",
    "supports_dynamic_conv_target",
    "validate_grouped_dynamic_conv1d",
]
