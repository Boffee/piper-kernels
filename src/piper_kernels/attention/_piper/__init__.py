"""Dense, causal, and windowed Piper Attention with INT8 Q/K/V and UINT8 probabilities.

Module map:
- ``ops.py``: Public ``piper_attention`` / ``merge_attention_lse`` entry points and custom_op.
- ``validation.py``: Pure-Python shape, layout, window, sink, and LSE-wave validation.
- ``contracts.py``: Triton-free operand bundles, 1-shot plan dataclasses, and backend protocol.
- ``_tuning.py``: Shared Triton-free ``LseMergeConfig`` and rule validation helpers.
- ``_launch.py``: Shared Triton host launchers and offline ``ASTSource`` compile helpers.
- ``dispatch.py``: Host orchestration, K1024/V1024 prep routing, and lazy vendor backend doors.
- ``kernels/``: Pure shared Triton JIT kernels (K1024/V1024 quantization and LSE merge).
- ``reference.py``: Portable PyTorch reference for dense Piper Attention.
- ``_nvidia/``: NVIDIA SM8x/SM12x tuning, planner backend, host launcher, and Gluon kernel.
- ``_amd/``: AMD RDNA4 (gfx1200/gfx1201) tuning, planner backend, host launcher, and Gluon kernel.
"""

from .ops import merge_attention_lse, piper_attention

__all__ = ["merge_attention_lse", "piper_attention"]
