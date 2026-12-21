"""Block-local grouped dynamic causal 1-D convolution operator (3-role feature).

Module map:
- ``ops.py``: Public ``grouped_dynamic_conv1d`` entry point and ``custom_op`` schemas.
- ``validation.py``: Pure-Python compile-safe metadata, mutability, and aliasing checks.
- ``dispatch.py``: Host orchestration, Triton launches, and offline kernel compilation.
- ``kernels.py``: Shared pure-Triton conv and fused residual, RMSNorm, and ConvRot INT8 kernels.
- ``reference.py``: Exact FP32 PyTorch reference implementation for parity tests.
"""

from __future__ import annotations

from .ops import grouped_dynamic_conv1d

__all__ = ["grouped_dynamic_conv1d"]
