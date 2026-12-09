"""Stateless GPU vocabulary sampling and Leviathan/Chen speculative verification.

- ``ops.py``: public ``top_k_top_p_sample`` / ``speculative_verify`` APIs and ``custom_op`` schemas
- ``validation.py``: compile-safe scalar/tensor metadata, shape, dtype, and device checks
- ``reference.py``: exact FP32 PyTorch + Philox4x32-10 reference implementations
- ``policy.py``: adaptive vocab-chunking schedules across ``B=1..96+``
- ``kernels/``: shared Triton 2-stage + guarded Stage-3 sampling and speculative verify kernels
"""

from __future__ import annotations

from .ops import speculative_verify, top_k_top_p_sample

__all__ = [
    "speculative_verify",
    "top_k_top_p_sample",
]
