"""Pure Triton-free storage and finiteness validation helpers for OCP MXFP4 and MXFP8."""

from __future__ import annotations

import torch

from piper_kernels._validation import SUPPORTED_LOGICAL_DTYPES, require_strided
from piper_kernels.weights._storage import is_slot_contiguous

MXFP_BLOCK_SIZE = 32
MXFP4_PACKED_PER_BLOCK = MXFP_BLOCK_SIZE // 2
UE8M0_NAN_CODE = 0xFF

MXFP4_WEIGHT_DTYPES: frozenset[torch.dtype] = frozenset({torch.uint8})
MXFP8_WEIGHT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
UE8M0_SCALE_DTYPES: frozenset[torch.dtype] = frozenset({torch.uint8, torch.float8_e8m0fnu})


def validate_mxfp_storage(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    *,
    is_mxfp4: bool,
    require_contiguous: bool = True,
) -> None:
    """Validate OCP MXFP4 or MXFP8 storage, UE8M0 block-32 scales, and logical dtype."""
    format_name = "MXFP4" if is_mxfp4 else "MXFP8"
    valid_qdata = MXFP4_WEIGHT_DTYPES if is_mxfp4 else MXFP8_WEIGHT_DTYPES
    qdata_desc = "uint8" if is_mxfp4 else "float8_e4m3fn or float8_e5m2"
    per_block = MXFP4_PACKED_PER_BLOCK if is_mxfp4 else MXFP_BLOCK_SIZE

    require_strided(qdata, name=f"{format_name} weight storage")
    require_strided(scale, name=f"{format_name} weight storage")
    if qdata.dtype not in valid_qdata or qdata.ndim not in (2, 3):
        raise ValueError(
            f"{format_name} qdata must be a 2-D or 3-D {qdata_desc} tensor, "
            f"got {qdata.dtype} {tuple(qdata.shape)}"
        )
    if scale.dtype not in UE8M0_SCALE_DTYPES or scale.ndim != qdata.ndim:
        raise ValueError(
            f"{format_name} scale must be a {qdata.ndim}-D uint8 or float8_e8m0fnu tensor, "
            f"got {scale.dtype} {tuple(scale.shape)}"
        )
    if scale.device != qdata.device:
        raise ValueError(
            f"{format_name} qdata and scale must share a device, got {qdata.device}/{scale.device}"
        )
    if (
        tuple(scale.shape[:-1]) != tuple(qdata.shape[:-1])
        or qdata.shape[-1] != scale.shape[-1] * per_block
    ):
        raise ValueError(
            f"incompatible {format_name} qdata {tuple(qdata.shape)} and "
            f"scale {tuple(scale.shape)} (expected scale width {qdata.shape[-1]} // {per_block})"
        )
    if require_contiguous:
        if qdata.ndim == 3:
            if not is_slot_contiguous(qdata) or not is_slot_contiguous(scale):
                raise ValueError(
                    f"{format_name} 3-D qdata and scale must be contiguous per slot; "
                    "use from_quantized to canonicalize storage"
                )
        elif not qdata.is_contiguous() or not scale.is_contiguous():
            raise ValueError(
                f"{format_name} qdata and scale must be contiguous; "
                "use from_quantized to canonicalize storage"
            )
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"{format_name} logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )


def validate_mxfp_dequantized(
    scale: torch.Tensor,
    out: torch.Tensor,
    *,
    format_name: str,
) -> None:
    """Fail closed on non-finite dequantized outputs (1 host sync on valid inputs)."""
    lo, hi = out.aminmax()
    if bool((torch.isfinite(lo) & torch.isfinite(hi)).item()):
        return
    scale_u8 = scale.view(torch.uint8) if scale.dtype is torch.float8_e8m0fnu else scale
    if int(scale_u8.amax().item()) == UE8M0_NAN_CODE:
        raise ValueError(f"{format_name} weight scale contains non-finite UE8M0 NaN (0xFF)")
    raise ValueError(f"{format_name} dequantization produced non-finite values")


__all__ = [
    "MXFP4_PACKED_PER_BLOCK",
    "MXFP4_WEIGHT_DTYPES",
    "MXFP8_WEIGHT_DTYPES",
    "MXFP_BLOCK_SIZE",
    "UE8M0_NAN_CODE",
    "UE8M0_SCALE_DTYPES",
    "validate_mxfp_dequantized",
    "validate_mxfp_storage",
]
