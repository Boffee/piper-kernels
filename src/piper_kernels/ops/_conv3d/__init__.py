"""Unified 3-D convolution operator across unquantized and quantized weights.

Module map:
- ``ops.py``: Public :func:`conv3d` front door.
- ``validation.py``: Pure-Python stride, padding, GroupNorm, and unquantized operand validation.
- ``dispatch.py``: Unquantized PyTorch and quantized ConvRot INT8 Conv3D execution dispatch.
"""

from __future__ import annotations

from .ops import SpatialPaddingMode, conv3d

__all__ = ["SpatialPaddingMode", "conv3d"]
