"""Validation, custom ops, and backend routing for plain and ConvRot NVFP4 updates."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._update import (
    narrow_rounding_seed,
    validate_add_operands,
    validate_addmm_operands,
    validate_real_scalar,
)
from piper_kernels.weights.nvfp4 import _layout
from piper_kernels.weights.nvfp4.tensor import PiperNVFP4Tensor

from . import _update_reference as reference

_UNLOADED = object()
_triton_backend: ModuleType | object | None = _UNLOADED


def _load_triton_backend() -> ModuleType | None:
    """Import the Triton backend lazily on first Blackwell accelerator execution."""
    global _triton_backend  # noqa: PLW0603
    if _triton_backend is _UNLOADED:
        try:
            _triton_backend = importlib.import_module(f"{__package__}.triton")
        except ModuleNotFoundError as error:
            if error.name != "triton":
                raise
            _triton_backend = None
    return cast(ModuleType | None, _triton_backend)


def _select_triton_backend(device: torch.device) -> ModuleType | None:
    """Return the Triton NVFP4 update backend on Blackwell CUDA when Triton is installed."""
    if not AcceleratorTarget.from_device(device).is_blackwell_cuda:
        return None
    return _load_triton_backend()


def _supports_triton(input: torch.Tensor) -> bool:  # noqa: A002
    """Return whether the fused NVFP4 update custom op applies on this device."""
    return AcceleratorTarget.from_device(input.device).is_blackwell_cuda


def _wrap_storage(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor | None,
    dtype: torch.dtype,
    swizzled: bool,
    high_first: bool,
) -> PiperNVFP4Tensor:
    return PiperNVFP4Tensor(
        qdata,
        scale,
        _layout.BLOCK_SIZE,
        dtype,
        per_tensor_scale=per_tensor_scale,
        is_swizzled_scales=swizzled,
        high_first=high_first,
        _validate=False,
    )


@torch.library.custom_op(
    "piper_kernels::nvfp4_addmm_",
    mutates_args=("qdata", "scale", "per_tensor_scale"),
)
def _addmm_op(  # noqa: PLR0913, PLR0917
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor | None,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    swizzled: bool,
    high_first: bool,
    rounding_seed: int | None = None,
) -> None:
    """Fuse an addmm update and optional rotation into in-place NVFP4 packing."""
    if beta == 1 and alpha == 0:
        return
    backend = _select_triton_backend(qdata.device)
    if backend is not None:
        backend.update_(
            qdata,
            scale,
            per_tensor_scale,
            mat1,
            mat2,
            group_size,
            beta,
            alpha,
            swizzled,
            high_first,
            rounding_seed,
        )
        return
    reference.addmm_(
        _wrap_storage(qdata, scale, per_tensor_scale, mat1.dtype, swizzled, high_first),
        group_size,
        mat1,
        mat2,
        beta=beta,
        alpha=alpha,
        rounding_seed=rounding_seed,
    )


@_addmm_op.register_fake
def _addmm_fake(
    _qdata: torch.Tensor,
    _scale: torch.Tensor,
    _per_tensor_scale: torch.Tensor | None,
    _mat1: torch.Tensor,
    _mat2: torch.Tensor,
    _group_size: int,
    _beta: float,
    _alpha: float,
    _swizzled: bool,
    _high_first: bool,
    _rounding_seed: int | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "piper_kernels::nvfp4_add_",
    mutates_args=("qdata", "scale", "per_tensor_scale"),
)
def _add_op(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor | None,
    update: torch.Tensor,
    group_size: int,
    alpha: float,
    swizzled: bool,
    high_first: bool,
    rounding_seed: int | None = None,
    # Last, so calls in existing compiled graphs stay valid. Not keyword-only:
    # PyTorch Inductor can pass it in another argument's position.
    beta: float = 1.0,
) -> None:
    """Fuse a dense update and optional rotation into in-place NVFP4 packing."""
    if beta == 1 and alpha == 0:
        return
    backend = _select_triton_backend(qdata.device)
    if backend is not None:
        backend.update_(
            qdata,
            scale,
            per_tensor_scale,
            update,
            None,
            group_size,
            beta,
            alpha,
            swizzled,
            high_first,
            rounding_seed,
        )
        return
    reference.add_(
        _wrap_storage(qdata, scale, per_tensor_scale, update.dtype, swizzled, high_first),
        group_size,
        update,
        beta=beta,
        alpha=alpha,
        rounding_seed=rounding_seed,
    )


@_add_op.register_fake
def _add_fake(
    _qdata: torch.Tensor,
    _scale: torch.Tensor,
    _per_tensor_scale: torch.Tensor | None,
    _update: torch.Tensor,
    _group_size: int,
    _alpha: float,
    _swizzled: bool,
    _high_first: bool,
    _rounding_seed: int | None = None,
    _beta: float = 1.0,
) -> None:
    return None


def _operation(weight: PiperNVFP4Tensor, name: str) -> str:
    prefix = "ConvRot NVFP4" if weight._update_group_size() else "NVFP4"
    return f"{prefix} {name}"


def _validate_storage(weight: PiperNVFP4Tensor, *, operation: str) -> None:
    _layout.validate_nvfp4_weight(
        weight,
        allowed_ndims=(2,),
        allow_empty=False,
        allow_meta=False,
        prefix=operation,
    )


def _validate_addmm(
    weight: PiperNVFP4Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
) -> None:
    operation = _operation(weight, "addmm_")
    _validate_storage(weight, operation=operation)
    validate_addmm_operands(
        tuple(weight.shape),
        mat1,
        mat2,
        device=weight.device,
        dtype=weight.dtype,
        differentiable_storage=(weight.scale, weight.per_tensor_scale),
        operation=operation,
    )


def _validate_add(
    weight: PiperNVFP4Tensor,
    update: torch.Tensor,
) -> None:
    operation = _operation(weight, "add_")
    _validate_storage(weight, operation=operation)
    validate_add_operands(
        tuple(weight.shape),
        update,
        device=weight.device,
        dtype=weight.dtype,
        differentiable_storage=(weight.scale, weight.per_tensor_scale),
        operation=operation,
    )


def addmm_(
    weight: PiperNVFP4Tensor,
    group_size: int,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Apply a logical addmm update and refill the existing packed storage."""
    _validate_addmm(weight, mat1, mat2)
    operation = _operation(weight, "addmm_")
    beta_float = validate_real_scalar(beta, "beta", operation=operation)
    alpha_float = validate_real_scalar(alpha, "alpha", operation=operation)
    seed = narrow_rounding_seed(rounding_seed, operation=operation)
    if beta_float == 1 and alpha_float == 0:
        return

    if _supports_triton(weight.qdata):
        _addmm_op(
            weight.qdata,
            weight.scale,
            weight.per_tensor_scale,
            mat1,
            mat2,
            group_size,
            beta_float,
            alpha_float,
            weight.is_swizzled_scales,
            weight.high_first,
            seed,
        )
        return

    reference.addmm_(
        weight,
        group_size,
        mat1,
        mat2,
        beta=beta_float,
        alpha=alpha_float,
        rounding_seed=rounding_seed,
    )


def add_(
    weight: PiperNVFP4Tensor,
    group_size: int,
    update: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Apply a logical dense update and refill the existing packed storage."""
    _validate_add(weight, update)
    operation = _operation(weight, "add_")
    beta_float = validate_real_scalar(beta, "beta", operation=operation)
    alpha_float = validate_real_scalar(alpha, "alpha", operation=operation)
    seed = narrow_rounding_seed(rounding_seed, operation=operation)
    if beta_float == 1 and alpha_float == 0:
        return

    if _supports_triton(weight.qdata):
        _add_op(
            weight.qdata,
            weight.scale,
            weight.per_tensor_scale,
            update,
            group_size,
            alpha_float,
            weight.is_swizzled_scales,
            weight.high_first,
            seed,
            beta=beta_float,
        )
        return

    reference.add_(
        weight,
        group_size,
        update,
        beta=beta_float,
        alpha=alpha_float,
        rounding_seed=rounding_seed,
    )


__all__ = ["add_", "addmm_"]
