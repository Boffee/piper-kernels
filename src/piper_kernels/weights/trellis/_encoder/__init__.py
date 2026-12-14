"""Trellis v4 Triton encoder kernels and host dispatch launchers.

- ``kernels``: pure Triton JIT scale-estimation, multiplier-scoring, fixed-point
  ``m_b`` refit, and guard-free circular bit-packing kernels.
- ``dispatch``: coarse-to-fine host orchestration, multi-rate CUDA stream scheduling,
  Block-LDLQ column loops, and ``device_context`` launchers.
"""
