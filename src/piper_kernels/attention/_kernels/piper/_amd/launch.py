"""Shared RDNA4 LLVM function attributes and alignment helpers for Piper Attention."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    UNPINNED_WARP_PIPELINE_ATTRS,
)

WGP_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "-cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)
CU_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "+cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)


def build_attention_llvm_fn_attrs(*, wgp_mode: bool = True) -> tuple[tuple[str, str], ...]:
    """Return RDNA4 LLVM function attributes for WGP mode (``-cumode``) or CU mode."""
    return WGP_LLVM_FN_ATTRS if wgp_mode else CU_LLVM_FN_ATTRS


def is_output_aligned_16b(
    output: torch.Tensor,
    strides: tuple[int, int, int] | None = None,
) -> bool:
    """Return whether ``output`` supports 16-byte aligned vectorized stores."""
    elem_bytes = output.element_size()
    resolved = (
        (output.stride(0), output.stride(1), output.stride(2)) if strides is None else strides
    )
    return (
        output.stride(3) == 1
        and (output.shape[0] == 1 or (resolved[0] * elem_bytes) % 16 == 0)
        and (output.shape[1] == 1 or (resolved[1] * elem_bytes) % 16 == 0)
        and (resolved[2] * elem_bytes) % 16 == 0
        and (is_fake(output) or output.data_ptr() % 16 == 0)
    )


def is_aligned_16b(tensor: torch.Tensor) -> bool:
    """Return whether vector loads along features satisfy 16-byte address alignment."""
    element_bytes = tensor.element_size()
    return (
        (8 * element_bytes) % 16 == 0
        and tensor.stride(3) == 1
        and (is_fake(tensor) or tensor.data_ptr() % 16 == 0)
        and all((stride * element_bytes) % 16 == 0 for stride in tensor.stride()[:3])
    )


__all__ = [
    "CU_LLVM_FN_ATTRS",
    "WGP_LLVM_FN_ATTRS",
    "build_attention_llvm_fn_attrs",
    "is_aligned_16b",
    "is_output_aligned_16b",
]
