"""Trellis v4 layout, Hessian feedback, and format helpers.

The package README specifies the format. Encode high-precision weights directly
with ``piper_kernels.weights.ConvRotTrellisTensor.from_hp``.
"""

from __future__ import annotations

from ._hessian import TrellisHessian
from ._layout import TrellisLayout, resolve_block_size, supported_code_bits

__all__ = [
    "TrellisHessian",
    "TrellisLayout",
    "resolve_block_size",
    "supported_code_bits",
]
