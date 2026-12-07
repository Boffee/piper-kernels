"""NVIDIA-specific Trellis decode ISA primitives and shared SM80+ Gluon W8A8 helpers."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget


def gluon_w8a8_maxnreg(target: AcceleratorTarget, block_size: int) -> int | None:
    """Return SM89/SM12x ``maxnreg`` cap for ``gluon_w8a8_tile_matmul`` tiles when beneficial."""
    return (
        128
        if ((target.is_sm12x or target.is_cuda_capability(8, 9)) and block_size == 256)
        else None
    )


def gluon_w8a8_launch_opts(
    num_warps: int,
    maxnreg: int | None = None,
    *,
    launch_pdl: bool = False,
) -> dict[str, int | bool]:
    """Return Triton/Gluon launch or compiler options with optional ``maxnreg`` and PDL."""
    opts: dict[str, int | bool] = {"num_warps": num_warps}
    if maxnreg is not None:
        opts["maxnreg"] = maxnreg
    if launch_pdl:
        opts["launch_pdl"] = True
    return opts


__all__ = [
    "gluon_w8a8_launch_opts",
    "gluon_w8a8_maxnreg",
]
