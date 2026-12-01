"""Shared NVIDIA SM12x Gluon SMEM W8A8 ``mma_v2`` engine interface for Trellis v4 (V=2, L=18).

TODO(trellis-v4): Implement circular 2-word V=2 L=18 Fix8+Rnd decode feeding SM12x
``mma_v2`` (see ``src/piper_kernels/trellis/README.md`` and ``_amd/isa.py``).
"""

from __future__ import annotations


def gluon_w8a8_tile_matmul(*args: object, **kwargs: object) -> object:
    """Placeholder for the Trellis v4 SM12x Gluon SMEM W8A8 ``mma_v2`` tile engine."""
    del args, kwargs
    raise NotImplementedError(
        "Trellis v4 NVIDIA SM12x Gluon SMEM W8A8 mma_v2 is pending the parallel SM12x port."
    )


__all__ = ["gluon_w8a8_tile_matmul"]
