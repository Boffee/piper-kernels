"""Optimized linear operators and reusable prepared-input projections.

Module map:
- ``ops.py``: Public :func:`prepare_input`, :func:`linear`, :func:`linear_projections`
  front doors and ``piper_kernels::linear_projections`` custom op.
- ``validation.py``: Pure-Python metadata, layout, norm/collective, and contract validation.
- ``dispatch.py`` / ``_prepare_dispatch.py`` / ``_norm_dispatch.py``: Host execution,
  sibling batching, floating-point GEMV dispatch, input preparation, and collective/norm helpers.
- ``kernels.py``: Pure Triton JIT multi-projection floating-point GEMV kernel.
"""

from __future__ import annotations

from .ops import (
    LinearProjectionSpec,
    PreparedActivation,
    linear,
    linear_projections,
    prepare_input,
)
from .validation import validate_prepared_compatibility

__all__ = [
    "LinearProjectionSpec",
    "PreparedActivation",
    "linear",
    "linear_projections",
    "prepare_input",
    "validate_prepared_compatibility",
]
