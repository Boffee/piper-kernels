"""Stochastic terminal-code selection for quantized updates.

Import ``piper_kernels._stochastic_quantization.kernels`` for the Triton
primitives that express the same rounding inside a kernel.
"""

from __future__ import annotations

from .rounding import signed_seed, stochastic_round_to_int

__all__ = ["signed_seed", "stochastic_round_to_int"]
