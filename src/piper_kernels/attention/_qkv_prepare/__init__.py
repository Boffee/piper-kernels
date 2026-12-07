"""Fused single-launch QK-Norm, RoPE, and KV-cache scatter for attention decode and prefill.

Module map:
- ``ops.py``: Public ``prepare_attention_qkv`` API, ``custom_op``, and ``register_fake``.
- ``validation.py``: Pure-Python metadata, shape, stride, aliasing, and target validation.
- ``reference.py``: Portable FP32-accumulated PyTorch reference oracle for parity testing.
- ``policy.py``: Shared schedule dataclass and vendor policy router.
- ``kernels.py``: Single-launch cross-accelerator Triton kernel and host launcher.
- ``_nvidia/policy.py``: NVIDIA SM8x/SM12x warp, token-grouping, and SM12x PDL schedules.
- ``_amd/policy.py``: AMD RDNA4 (``gfx1200``/``gfx1201``) wave32 schedules.
"""

from __future__ import annotations

from .ops import prepare_attention_qkv

__all__ = ["prepare_attention_qkv"]
