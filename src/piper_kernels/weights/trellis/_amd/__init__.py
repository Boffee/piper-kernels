"""AMD-specific Trellis ISA primitives, decode flags, and RDNA4 kernel helpers."""

from __future__ import annotations

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget

from .isa import packed32_u24_dot4_2states_4w_int8

_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)`` for an AMD HIP target."""
    is_gfx120x = target.is_hip_architecture(*SUPPORTED_AMD_ARCHITECTURES)
    return (False, is_gfx120x, 1 if is_gfx120x else _DEFAULT_DECODE_WARPS)


__all__ = [
    "decode_stream_flags",
    "packed32_u24_dot4_2states_4w_int8",
]
