"""Fused single-launch QK-Norm, RoPE, and KV-cache scatter for attention decode and prefill.

Module map:
- ``ops.py``: Public ``prepare_attention_qkv`` API, ``custom_op``, and ``register_fake``.
- ``validation.py``: Pure-Python metadata, shape, stride, aliasing, and target validation.
- ``reference.py``: Portable FP32-accumulated PyTorch reference oracle for parity testing.
- ``contracts.py``: Triton-free launch plan, operand bundle, and backend protocol contracts.
- ``_tuning.py``: Shared pure-data config/rule types, matcher, and occupancy clamps.
- ``dispatch.py``: Shared host allocation, ``device_context`` launch, and vendor routing.
- ``kernels.py``: Pure cross-accelerator ``@triton.jit`` compute kernel.
- ``_nvidia/{tuning.json, tuning.py, backend.py}``: NVIDIA SM8x/SM12x tuning tables and planner.
- ``_amd/{tuning.json, tuning.py, backend.py}``: AMD RDNA4 tuning tables and planner.
"""

from __future__ import annotations

from .ops import prepare_attention_qkv

__all__ = ["prepare_attention_qkv"]
