"""Validated in-place updates, custom ops, and backend routing for ConvRot INT8 weights."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import cast

import torch

from piper_kernels._triton import runtime
from piper_kernels.weights._update import (
    narrow_rounding_seed,
    validate_add_operands,
    validate_addmm_operands,
    validate_real_scalar,
)
from piper_kernels.weights.convrot.int8._quantization import validate_storage

from . import _update_reference as reference

_UNLOADED = object()
_triton_backend: ModuleType | object | None = _UNLOADED


def _load_triton_backend() -> ModuleType | None:
    """Import the Triton backend lazily on first accelerator execution."""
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
    """Return the Triton update backend for a supported accelerator, else None."""
    if not runtime.supports_device(device):
        return None
    return _load_triton_backend()


def _use_triton(value: torch.Tensor) -> bool:
    """Route bounded accelerator rows to the custom op; keep CPU and wide rows on PyTorch."""
    return (
        value.device.type not in ("cpu", "meta") and value.numel() != 0 and value.shape[-1] <= 16384
    )


@torch.library.custom_op(
    "piper_kernels::convrot_int8_addmm_",
    mutates_args=("qdata", "scale"),
)
def _addmm_op(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Apply an in-place ConvRot INT8 matrix-product update on Triton or reference."""
    if (beta == 1 and alpha == 0) or qdata.numel() == 0:
        return
    backend = _select_triton_backend(qdata.device)
    if backend is not None:
        backend.addmm_(qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed)
    else:
        reference.addmm_(qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed)


@_addmm_op.register_fake
def _addmm_fake(
    _qdata: torch.Tensor,
    _scale: torch.Tensor,
    _mat1: torch.Tensor,
    _mat2: torch.Tensor,
    _group_size: int,
    _beta: float,
    _alpha: float,
    _rounding_seed: int | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "piper_kernels::convrot_int8_add_",
    mutates_args=("qdata", "scale"),
)
def _add_op(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    group_size: int,
    alpha: float,
    rounding_seed: int | None = None,
    # Last, so calls in existing compiled graphs stay valid. Not keyword-only:
    # PyTorch Inductor passes it in alpha's position.
    beta: float = 1.0,
) -> None:
    """Apply an in-place ConvRot INT8 dense update on Triton or reference."""
    if (beta == 1 and alpha == 0) or qdata.numel() == 0:
        return
    backend = _select_triton_backend(qdata.device)
    if backend is not None:
        backend.add_(qdata, scale, update, group_size, beta, alpha, rounding_seed)
    else:
        reference.add_(qdata, scale, update, group_size, beta, alpha, rounding_seed)


@_add_op.register_fake
def _add_fake(
    _qdata: torch.Tensor,
    _scale: torch.Tensor,
    _update: torch.Tensor,
    _group_size: int,
    _alpha: float,
    _rounding_seed: int | None = None,
    _beta: float = 1.0,
) -> None:
    return None


def _validate_storage(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    *,
    operation: str,
) -> None:
    if qdata.ndim != 2:
        raise ValueError(f"{operation} requires 2-D qdata")
    validate_storage(qdata, scale, group_size, dtype)
    if qdata.device.type == "meta":
        raise ValueError(f"{operation} cannot update a meta tensor without values")


def _validate_addmm(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
) -> None:
    operation = "ConvRot INT8 addmm_"
    _validate_storage(qdata, scale, dtype, group_size, operation=operation)
    validate_addmm_operands(
        tuple(qdata.shape),
        mat1,
        mat2,
        device=qdata.device,
        dtype=dtype,
        differentiable_storage=(scale,),
        operation=operation,
    )


def _validate_add(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    update: torch.Tensor,
) -> None:
    operation = "ConvRot INT8 add_"
    _validate_storage(qdata, scale, dtype, group_size, operation=operation)
    validate_add_operands(
        tuple(qdata.shape),
        update,
        device=qdata.device,
        dtype=dtype,
        differentiable_storage=(scale,),
        operation=operation,
    )


def add_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    update: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Apply the logical ``beta * weight + alpha * update`` operation in place."""
    _validate_add(qdata, scale, dtype, group_size, update)
    operation = "ConvRot INT8 add_"
    beta_float = validate_real_scalar(beta, "beta", operation=operation)
    alpha_float = validate_real_scalar(alpha, "alpha", operation=operation)
    seed = narrow_rounding_seed(rounding_seed, operation=operation)
    if (beta_float == 1 and alpha_float == 0) or qdata.numel() == 0:
        return
    if _use_triton(qdata):
        _add_op(
            qdata,
            scale,
            update,
            group_size,
            alpha_float,
            seed,
            beta=beta_float,
        )
    else:
        reference.add_(
            qdata,
            scale,
            update,
            group_size,
            beta_float,
            alpha_float,
            seed,
        )


def addmm_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Apply the logical ``beta * weight + alpha * mat1 @ mat2`` update in place."""
    _validate_addmm(qdata, scale, dtype, group_size, mat1, mat2)
    operation = "ConvRot INT8 addmm_"
    beta_float = validate_real_scalar(beta, "beta", operation=operation)
    alpha_float = validate_real_scalar(alpha, "alpha", operation=operation)
    seed = narrow_rounding_seed(rounding_seed, operation=operation)
    if (beta_float == 1 and alpha_float == 0) or qdata.numel() == 0:
        return
    if _use_triton(qdata):
        _addmm_op(
            qdata,
            scale,
            mat1,
            mat2,
            group_size,
            beta_float,
            alpha_float,
            seed,
        )
    else:
        reference.addmm_(
            qdata,
            scale,
            mat1,
            mat2,
            group_size,
            beta_float,
            alpha_float,
            seed,
        )


__all__ = ["add_", "addmm_"]
