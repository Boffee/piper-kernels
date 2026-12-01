"""Shared NVIDIA SM12x Gluon ``dp4a`` W8A8 GEMV interface for Trellis v4 (V=2, L=18).

TODO(trellis-v4): Implement warp-shuffle circular V=2 L=18 Fix8+Rnd ``dp4a`` GEMV
accumulation (see ``src/piper_kernels/trellis/README.md`` and ``_amd/gemv_int8.py``).
"""

from __future__ import annotations

from .isa import gluon_load_tail_word


def dp4a_w8a8_gemv_accumulate(*args: object, **kwargs: object) -> object:
    """Placeholder for the Trellis v4 SM12x Gluon ``dp4a`` GEMV accumulator."""
    del args, kwargs
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon dp4a W8A8 GEMV is pending the parallel SM12x port."
    )


__all__ = ["dp4a_w8a8_gemv_accumulate", "gluon_load_tail_word"]
