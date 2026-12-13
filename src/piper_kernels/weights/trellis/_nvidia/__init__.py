"""NVIDIA-specific Trellis decode ISA primitives, Viterbi encoder door, and Gluon W8A8 helpers."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from . import gluon_forward
from .gluon_forward import FP16_SCALE, run_viterbi
from .isa import dp4a_signed_byte_sum_i32, packed32_dp4a_2states_4w_int8

_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)`` for an NVIDIA CUDA target."""
    return (target.is_nvidia_cuda, False, _DEFAULT_DECODE_WARPS)


def supports_encoder_device(device: torch.device) -> bool:
    """Return whether ``device`` supports NVIDIA Gluon Trellis Viterbi encoding."""
    return gluon_forward.supports_device(device)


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
    "FP16_SCALE",
    "decode_stream_flags",
    "dp4a_signed_byte_sum_i32",
    "gluon_w8a8_launch_opts",
    "gluon_w8a8_maxnreg",
    "packed32_dp4a_2states_4w_int8",
    "run_viterbi",
    "supports_encoder_device",
]
