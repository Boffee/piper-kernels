"""Validated in-place updates, custom ops, and Triton launchers for ConvRot INT8 weights."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.dispatch import rotate_input
from piper_kernels.weights._convrot.int8.validation import validate_storage
from piper_kernels.weights._update import (
    narrow_rounding_seed,
    validate_add_operands,
    validate_addmm_operands,
    validate_real_scalar,
)

from . import _update_reference as reference
from ._backend import select_vendor_backend
from .kernels.quantize import convrot_int8_reduce_row_scales_kernel
from .kernels.update import (
    ADDMM_BLOCK_K,
    ADDMM_BLOCK_M,
    ADDMM_NUM_STAGES,
    ADDMM_NUM_WARPS,
    convrot_int8_merge_lora_tiles_kernel,
    convrot_int8_requantize_update_rows_kernel,
)

# Amortize GEMM/launch overhead while bounding scratch independently of output rows.
_UPDATE_WORKSPACE_BYTES = 32 * 1024 * 1024
# PyTorch's metadata-only alias predicate is missing from its type stubs.
_shares_storage: Callable[[torch.Tensor, torch.Tensor], bool] = torch._C._is_alias_of  # pyright: ignore[reportAttributeAccessIssue]


def _addmm_fused_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Merge contiguous INT8 rows with group-aligned tiles.

    The first pass computes maxima; the second recomputes and packs the
    product using complete-row scales. Keeping the old scales until all
    packing CTAs finish prevents a race with base-weight dequantization.
    One-column-tile rows can reduce and pack in one pass. Rotation and GEMM
    retain the batched path's dtype rounding boundaries, including autocast.
    """
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    if alpha == 0 or mat1.shape[1] == 0:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=False,
            target=resolved,
        )
        return
    rows, width = qdata.shape
    block_n = max(128, group_size)
    tiles = triton.cdiv(width, block_n)
    maxima = (
        torch.empty((rows, tiles), device=qdata.device, dtype=torch.float32) if tiles > 1 else None
    )
    new_scale = torch.empty_like(scale) if tiles > 1 else scale
    dtype = (
        torch.get_autocast_dtype(qdata.device.type)
        if torch.is_autocast_enabled(qdata.device.type)
        else mat1.dtype
    )
    matmul_dtype = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[dtype]
    fence_opts = lds_only_fence_options(resolved)
    with device_context(qdata.device):
        for write_maxima in (True, False) if tiles > 1 else (False,):
            convrot_int8_merge_lora_tiles_kernel[(triton.cdiv(rows, ADDMM_BLOCK_M), tiles)](
                qdata,
                scale,
                new_scale,
                mat1,
                mat2,
                maxima,
                rows,
                width,
                mat1.shape[1],
                *mat1.stride(),
                *mat2.stride(),
                beta,
                alpha,
                0 if rounding_seed is None else rounding_seed,
                group_size=group_size,
                matmul_dtype=matmul_dtype,
                has_base=beta != 0,
                stochastic=rounding_seed is not None,
                write_maxima=write_maxima,
                single_tile=tiles == 1,
                accelerator_backend=resolved.backend,
                block_m=ADDMM_BLOCK_M,
                block_n=block_n,
                block_k=ADDMM_BLOCK_K,
                num_warps=ADDMM_NUM_WARPS,
                num_stages=ADDMM_NUM_STAGES,
                **fence_opts,
            )
            if write_maxima:
                convrot_int8_reduce_row_scales_kernel[(rows,)](
                    maxima,
                    new_scale,
                    tiles,
                    block_size=triton.next_power_of_2(tiles),
                    reciprocal_scale=select_vendor_backend(resolved).reciprocal_scale,
                    num_warps=4,
                    **fence_opts,
                )
        # Every packing CTA must finish reading the old scales before replacement.
        if tiles > 1:
            scale.copy_(new_scale)


def _triton_addmm_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Fuse supported matrix updates, with bounded GEMM batches on other targets."""
    if alpha != 0 and mat1.shape[1] != 0:
        # Tiles and row batches overwrite storage while other tiles/batches
        # may still read the factors. Snapshot only factors sharing that storage.
        if _shares_storage(mat1, qdata) or _shares_storage(mat1, scale):
            mat1 = mat1.clone()
        if _shares_storage(mat2, qdata) or _shares_storage(mat2, scale):
            mat2 = mat2.clone()
    target = AcceleratorTarget.from_device(qdata.device)
    if target.is_supported:
        _addmm_fused_(
            qdata,
            scale,
            mat1,
            mat2,
            group_size=group_size,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            target=target,
        )
    else:
        _addmm_batched_(
            qdata,
            scale,
            mat1,
            mat2,
            group_size=group_size,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            target=target,
        )


def _addmm_batched_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate the right factor and merge row batches with a bounded product buffer."""
    has_update = alpha != 0 and mat1.shape[1] != 0
    if not has_update:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=False,
            target=target,
        )
        return

    mat2_contiguous = mat2.contiguous()
    rotated_mat2 = torch.empty_like(mat2_contiguous)
    rotate_input(mat2_contiguous, rotated_mat2, group_size, num_warps=4)
    rows, width = qdata.shape
    batch_rows = min(rows, max(1, _UPDATE_WORKSPACE_BYTES // (width * mat1.element_size())))
    if batch_rows == rows:
        update = torch.mm(mat1, rotated_mat2)
        _requantize_update_(
            qdata,
            scale,
            update,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=True,
            target=target,
        )
        return
    for start in range(0, rows, batch_rows):
        stop = min(start + batch_rows, rows)
        batch_update = torch.mm(mat1[start:stop], rotated_mat2)
        _requantize_update_(
            qdata[start:stop],
            scale[start:stop],
            batch_update,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=True,
            start_row=start,
            target=target,
        )
        # Release before the next matmul allocates, keeping only one product live.
        del batch_update


def _requantize_update_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    *,
    beta: float,
    alpha: float,
    rounding_seed: int | None,
    has_update: bool,
    start_row: int = 0,
    target: AcceleratorTarget | None = None,
) -> None:
    """Refill rowwise storage with one shared schedule on the weight's device."""
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    out_features, in_features = qdata.shape
    with device_context(qdata.device):
        convrot_int8_requantize_update_rows_kernel[(out_features,)](
            qdata,
            scale,
            update,
            in_features,
            qdata.stride(0),
            qdata.stride(1),
            scale.stride(0),
            update.stride(0),
            update.stride(1),
            beta,
            alpha,
            0 if rounding_seed is None else rounding_seed,
            start_row,
            block_size=max(128, triton.next_power_of_2(in_features)),
            has_base=beta != 0,
            has_update=has_update,
            stochastic=rounding_seed is not None,
            reciprocal_scale=select_vendor_backend(resolved).reciprocal_scale,
            num_warps=8,
            **lds_only_fence_options(resolved),
        )


def _triton_add_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Rotate a dense update in bounded row batches and merge into existing rowwise storage."""
    if alpha == 0:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=False,
        )
        return
    if _shares_storage(update, qdata) or _shares_storage(update, scale):
        update = update.clone()
    rows, width = qdata.shape
    batch_rows = min(rows, max(1, _UPDATE_WORKSPACE_BYTES // max(1, width * update.element_size())))
    rotated_buf = torch.empty((batch_rows, width), dtype=update.dtype, device=update.device)
    for start in range(0, rows, batch_rows):
        stop = min(start + batch_rows, rows)
        rot_slice = rotated_buf[: stop - start]
        rotate_input(update[start:stop].contiguous(), rot_slice, group_size, num_warps=4)
        _requantize_update_(
            qdata[start:stop],
            scale[start:stop],
            rot_slice,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=True,
            start_row=start,
        )


def _require_triton_device(device: torch.device, operation: str) -> None:
    if not runtime.supports_device(device):
        raise ValueError(f"{operation} requires a supported CUDA or ROCm GPU, got {device}")


def _use_triton(value: torch.Tensor) -> bool:
    """Route bounded accelerator rows to the custom op; keep wide GPU rows on PyTorch."""
    return value.numel() != 0 and value.shape[-1] <= 16384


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
    """Apply an in-place ConvRot INT8 matrix-product update on Triton."""
    if (beta == 1 and alpha == 0) or qdata.numel() == 0:
        return
    _require_triton_device(qdata.device, "ConvRot INT8 addmm_")
    _triton_addmm_(qdata, scale, mat1, mat2, group_size, beta, alpha, rounding_seed)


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
    """Apply an in-place ConvRot INT8 dense update on Triton."""
    if (beta == 1 and alpha == 0) or qdata.numel() == 0:
        return
    _require_triton_device(qdata.device, "ConvRot INT8 add_")
    _triton_add_(qdata, scale, update, group_size, beta, alpha, rounding_seed)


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
    if qdata.device.type != "cuda":
        raise ValueError(f"{operation} requires a supported CUDA or ROCm GPU, got {qdata.device}")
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
    if qdata.device.type != "cuda":
        raise ValueError(f"{operation} requires a supported CUDA or ROCm GPU, got {qdata.device}")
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
