"""Unquantized ring-buffered sliding-window KV attention with optional ephemeral suffix KV.

Module layout:
- ``ops.py``: Public ``ring_kv_attention`` wrapper, ``custom_op``, ``register_fake``, view guards.
- ``validation.py``: Triton-free tensor, window, scalar, and accelerator validation.
- ``dispatch.py``: Vendor-neutral tile/Split-KV scheduling, launches, and offline compilation.
- ``kernels.py``: Shared Triton FlashAttention and Split-KV reduction kernels.
- ``reference.py``: Pure-PyTorch FP32 oracle for parity testing.
"""

from __future__ import annotations

from .ops import ring_kv_attention

__all__ = ["ring_kv_attention"]
