"""NVIDIA-specific Trellis decode ISA primitives and shared SM80+ Gluon W8A8 helpers."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

_MMA_K = 32
_MMA_K_128 = 64


def gluon_w8a8_mma_k(block_m: int, block_k: int) -> int:
    """Return ``mma_k`` chunk width for ``gluon_w8a8_tile_matmul``."""
    return _MMA_K_128 if block_m == 128 and block_k == 128 else _MMA_K


def gluon_w8a8_maxnreg(
    target: AcceleratorTarget,
    block_size: int,
    block_m: int,
) -> int | None:
    """Return SM12x ``maxnreg`` cap for ``gluon_w8a8_tile_matmul`` tiles when beneficial."""
    return 128 if (target.is_sm12x and block_size == 256 and block_m <= 64) else None


def gluon_w8a8_launch_opts(num_warps: int, maxnreg: int | None = None) -> dict[str, int]:
    """Return Triton/Gluon launch or compiler options with optional ``maxnreg`` cap."""
    opts: dict[str, int] = {"num_warps": num_warps}
    if maxnreg is not None:
        opts["maxnreg"] = maxnreg
    return opts


__all__ = [
    "gluon_w8a8_launch_opts",
    "gluon_w8a8_maxnreg",
    "gluon_w8a8_mma_k",
]
