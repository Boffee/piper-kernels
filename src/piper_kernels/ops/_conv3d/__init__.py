"""Unified 3-D convolution operator across dense and quantized weights."""

from ._ops import SpatialPaddingMode, conv3d

__all__ = ["SpatialPaddingMode", "conv3d"]
