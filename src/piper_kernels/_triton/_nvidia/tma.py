"""Host 2D TMA descriptor construction and 16-byte alignment checks for NVIDIA INT8 Gluon."""

from __future__ import annotations

import torch
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton.runtime import device_context

_TMA_BLOCK_M = 128
_TMA_BLOCK_K = 64


def async_copy_operands_aligned(*operands: torch.Tensor) -> bool:
    """Return whether INT8 GEMM operands start and step in whole 16-byte copies."""
    return all(operand.data_ptr() % 16 == 0 and operand.stride(0) % 16 == 0 for operand in operands)


def build_matrix_descriptor(
    matrix: torch.Tensor, block_rows: int = _TMA_BLOCK_M
) -> TensorDescriptor:
    """Build a 2D TMA descriptor over contiguous INT8 rows (flattening leading dims)."""
    if not matrix.is_contiguous():
        raise ValueError("TMA operands must be contiguous")
    width = matrix.shape[-1]
    tile = [block_rows, _TMA_BLOCK_K]
    layout = gl.NVMMASharedLayout(
        swizzle_byte_width=_TMA_BLOCK_K if block_rows >= 8 else 0,
        element_bitwidth=8,
    )
    with device_context(matrix.device):
        return TensorDescriptor(
            matrix,
            [matrix.numel() // width, width],
            [width, 1],
            tile,
            layout,
        )


__all__ = [
    "async_copy_operands_aligned",
    "build_matrix_descriptor",
]
