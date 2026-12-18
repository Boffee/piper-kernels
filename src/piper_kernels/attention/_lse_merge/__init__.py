"""Multi-wave attention LSE merge operator (3-role feature).

Module map:
- ``ops.py``: Public ``merge_attention_lse`` entry point.
- ``validation.py``: Pure-Python wave, sink, and strided-layout validation.
- ``dispatch.py``: Host dispatch, fused 1..8-wave Triton launch, and offline compilation.
- ``kernels.py``: Pure shared Triton JIT multi-wave LSE merge kernel.
- ``reference.py``: Differentiable PyTorch fallback and numerical oracle.
"""

from __future__ import annotations

from .ops import merge_attention_lse

__all__ = ["merge_attention_lse"]
