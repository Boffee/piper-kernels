"""Trellis v4 Triton decode kernels and host dispatch launchers.

- ``kernels``: pure Triton JIT circular little-endian Fix8+Rnd decode kernels and helpers.
- ``dispatch``: host validation, backend stream-flag selection, and ``device_context`` launchers.
"""
