"""NVIDIA Trellis v4 decode flags and ISA door for shared decode kernels."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .isa import dp4a_signed_byte_sum_i32, packed32_dp4a_2states_4w_int8

_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)`` for an NVIDIA CUDA target."""
    return (target.is_nvidia_cuda, False, _DEFAULT_DECODE_WARPS)


__all__ = [
    "decode_stream_flags",
    "dp4a_signed_byte_sum_i32",
    "packed32_dp4a_2states_4w_int8",
]
