"""Internal Sparse Piper Attention implementation."""

from .coarse import sparse_piper_coarse_residual
from .dispatch import SparsePiperAttention

__all__ = [
    "SparsePiperAttention",
    "sparse_piper_coarse_residual",
]
