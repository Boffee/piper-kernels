"""Unified feed-forward network operator across unquantized and quantized weights.

Module map:
- ``ops.py``: Public :func:`ffn` front door and ``piper_kernels::convrot_int8_ffn*``
  custom ops.
- ``validation.py``: Pure-Python operand, shape, residual, and chunk-sizing validation.
- ``dispatch.py``: Unquantized, Trellis, and bounded-workspace ConvRot INT8 FFN orchestration.
- ``reference.py``: Pure-PyTorch FFN and residual reference arithmetic.
"""

from __future__ import annotations

from .ops import ffn

__all__ = ["ffn"]
