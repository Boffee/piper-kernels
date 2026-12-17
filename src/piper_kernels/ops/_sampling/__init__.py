"""Stateless GPU vocabulary top-k, sampling, and speculative verification.

- ``ops.py``: public ``vocab_topk`` / ``top_k_top_p_sample`` / ``speculative_verify`` APIs
- ``validation.py``: compile-safe scalar/tensor metadata, shape, dtype, and device checks
- ``contracts.py``: Triton-free ABI constants, plan dataclasses, and backend protocol
- ``_tuning.py``: shared pipeline/fallback tuning schemas, invariants, and chunking math
- ``_nvidia/`` & ``_amd/``: per-GPU declarative ``tuning.json`` tables and 1-shot planners
- ``dispatch.py``: shared host scratch allocation, vendor routing, and ``device_context`` launches
- ``reference.py``: exact FP32 PyTorch + Philox4x32-10 reference implementations
- ``kernels/``: pure Triton JIT top-k, sampling, and speculative verify compute kernels
"""

from __future__ import annotations

from .ops import speculative_verify, top_k_top_p_sample, vocab_topk

__all__ = [
    "speculative_verify",
    "top_k_top_p_sample",
    "vocab_topk",
]
