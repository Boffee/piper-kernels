"""Pure Triton-free storage, layout, and finiteness validation helpers for FP8 weights."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._validation import SUPPORTED_LOGICAL_DTYPES, require_strided
from piper_kernels.weights._storage import is_plain_tensor, is_slot_contiguous

FP8_WEIGHT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
FP8_SCALE_DTYPES: frozenset[torch.dtype] = frozenset(SUPPORTED_LOGICAL_DTYPES)


@dataclass(frozen=True, slots=True)
class Fp8Layout:
    """Resolved 3-D normalized geometry for a 2-D or 3-D FP8 weight and scale pair."""

    num_slots: int
    rows: int
    cols: int
    scale_slots: int
    scale_m: int
    scale_k: int
    block_m: int
    block_k: int
    is_global_scalar: bool


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _validate_block_shape(block_shape: object) -> tuple[int, int] | None:
    if block_shape is None:
        return None
    if (
        not isinstance(block_shape, tuple)
        or len(block_shape) != 2
        or any(type(dim) is not int or dim <= 0 for dim in block_shape)
    ):
        raise ValueError(f"FP8 block_shape must be a pair of positive ints, got {block_shape!r}")
    return (block_shape[0], block_shape[1])


def cdiv(numerator: int, denominator: int) -> int:
    """Return SymInt-safe ceiling division ``ceil(numerator / denominator)``."""
    return (numerator + denominator - 1) // denominator


def resolve_fp8_layout(
    qdata_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    block_shape: tuple[int, int] | None = None,
) -> Fp8Layout:
    """Validate an FP8 ``(qdata, scale)`` shape pair and normalize all supported scale layouts."""
    if len(qdata_shape) not in (2, 3):
        raise ValueError(f"FP8 qdata must be 2-D or 3-D, got shape {qdata_shape}")
    resolved_block = _validate_block_shape(block_shape)
    batch = qdata_shape[:-2]
    num_slots = batch[0] if batch else 1
    rows, cols = qdata_shape[-2], qdata_shape[-1]

    if resolved_block is not None:
        bm, bk = resolved_block
        expected_sm, expected_sk = cdiv(rows, bm), cdiv(cols, bk)
        if scale_shape != (*batch, expected_sm, expected_sk):
            raise ValueError(
                f"FP8 scale shape {scale_shape} does not match qdata {qdata_shape} with "
                f"block_shape={(bm, bk)} (expected {(*batch, expected_sm, expected_sk)})"
            )
        return Fp8Layout(
            num_slots=num_slots,
            rows=rows,
            cols=cols,
            scale_slots=num_slots,
            scale_m=expected_sm,
            scale_k=expected_sk,
            block_m=bm,
            block_k=bk,
            is_global_scalar=False,
        )

    # Global scalar: (), (1,), (1, 1), or (1, 1, 1) on 3-D.
    if not scale_shape or (
        len(scale_shape) <= len(qdata_shape) and all(dim == 1 for dim in scale_shape)
    ):
        return Fp8Layout(
            num_slots=num_slots,
            rows=rows,
            cols=cols,
            scale_slots=1,
            scale_m=1,
            scale_k=1,
            block_m=rows if rows > 0 else 1,
            block_k=cols if cols > 0 else 1,
            is_global_scalar=True,
        )

    # Per-slot scalar on 3-D weights: (E,), (E, 1), or (E, 1, 1).
    if batch and scale_shape in (batch, (*batch, 1), (*batch, 1, 1)):
        return Fp8Layout(
            num_slots=num_slots,
            rows=rows,
            cols=cols,
            scale_slots=num_slots,
            scale_m=1,
            scale_k=1,
            block_m=rows if rows > 0 else 1,
            block_k=cols if cols > 0 else 1,
            is_global_scalar=False,
        )

    # Per-row scale: (*batch, rows) or (*batch, rows, 1).
    if scale_shape in ((*batch, rows), (*batch, rows, 1)):
        return Fp8Layout(
            num_slots=num_slots,
            rows=rows,
            cols=cols,
            scale_slots=num_slots,
            scale_m=rows,
            scale_k=1,
            block_m=1,
            block_k=cols if cols > 0 else 1,
            is_global_scalar=False,
        )

    # Tiled / blockwise scale with inferred power-of-two exact block dimensions.
    if len(scale_shape) == len(qdata_shape) and scale_shape[:-2] == batch:
        sm, sk = scale_shape[-2], scale_shape[-1]
        if sm > 0 and sk > 0 and rows > 0 and cols > 0 and rows % sm == 0 and cols % sk == 0:
            bm, bk = rows // sm, cols // sk
            if (sm == 1 or _is_power_of_two(int(bm))) and (sk == 1 or _is_power_of_two(int(bk))):
                return Fp8Layout(
                    num_slots=num_slots,
                    rows=rows,
                    cols=cols,
                    scale_slots=num_slots,
                    scale_m=sm,
                    scale_k=sk,
                    block_m=bm,
                    block_k=bk,
                    is_global_scalar=False,
                )

    raise ValueError(f"incompatible FP8 qdata {qdata_shape} and scale {scale_shape}")


def scale_uses_slot_contiguity(qdata: torch.Tensor, scale: torch.Tensor) -> bool:
    """Return whether ``scale`` may use outer-strided per-slot 3-D slab storage."""
    return qdata.ndim == 3 and scale.ndim >= 2 and scale.shape[0] == qdata.shape[0]


def validate_fp8_storage(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    block_shape: tuple[int, int] | None = None,
    *,
    require_contiguous: bool = True,
) -> Fp8Layout:
    """Validate FP8 storage tensors, scale layout, optional ``block_shape``, and logical dtype."""
    require_strided(qdata, name="FP8 weight storage")
    require_strided(scale, name="FP8 weight storage")
    if not is_plain_tensor(qdata) or not is_plain_tensor(scale):
        raise ValueError("FP8 qdata and scale must be plain strided torch.Tensor instances")
    if qdata.dtype not in FP8_WEIGHT_DTYPES or qdata.ndim not in (2, 3):
        raise ValueError(
            "FP8 qdata must be a 2-D or 3-D float8_e4m3fn or float8_e5m2 tensor, "
            f"got {qdata.dtype} {tuple(qdata.shape)}"
        )
    if scale.dtype not in FP8_SCALE_DTYPES:
        raise ValueError(
            f"FP8 scale must be float16, bfloat16, or float32, got {scale.dtype} "
            f"{tuple(scale.shape)}"
        )
    if scale.device != qdata.device:
        raise ValueError(
            f"FP8 qdata and scale must share a device, got {qdata.device}/{scale.device}"
        )
    layout = resolve_fp8_layout(tuple(qdata.shape), tuple(scale.shape), block_shape=block_shape)
    if require_contiguous:
        q_ok = is_slot_contiguous(qdata) if qdata.ndim == 3 else qdata.is_contiguous()
        s_ok = (
            is_slot_contiguous(scale)
            if scale_uses_slot_contiguity(qdata, scale)
            else scale.is_contiguous()
        )
        if not q_ok or not s_ok:
            msg = (
                "FP8 3-D qdata and per-slot scale must be contiguous per slot"
                if qdata.ndim == 3
                else "FP8 qdata and scale must be contiguous"
            )
            raise ValueError(f"{msg}; use from_quantized to canonicalize storage")
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(f"FP8 logical dtype must be float16, bfloat16, or float32, got {dtype}")
    return layout


def validate_fp8_dequantized(scale: torch.Tensor, out: torch.Tensor) -> None:
    """Fail closed on non-finite dequantized FP8 outputs (1 host sync on valid inputs)."""
    lo, hi = out.aminmax()
    if bool((torch.isfinite(lo) & torch.isfinite(hi)).item()):
        return
    if scale.numel() > 0:
        s_lo, s_hi = scale.aminmax()
        if not bool((torch.isfinite(s_lo) & torch.isfinite(s_hi)).item()):
            raise ValueError("FP8 weight scale contains non-finite values")
    raise ValueError("FP8 dequantization produced non-finite values")


__all__ = [
    "FP8_SCALE_DTYPES",
    "FP8_WEIGHT_DTYPES",
    "Fp8Layout",
    "cdiv",
    "resolve_fp8_layout",
    "scale_uses_slot_contiguity",
    "validate_fp8_dequantized",
    "validate_fp8_storage",
]
