"""AMD-specific Trellis ISA primitives, decode flags, and RDNA4 kernel helpers."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .isa import packed32_u24_dot4_2states_4w_int8

_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)`` for an AMD HIP target."""
    use_rdna4_dot4 = target.is_amd_hip and target.is_supported
    return (False, use_rdna4_dot4, 1 if use_rdna4_dot4 else _DEFAULT_DECODE_WARPS)


__all__ = [
    "decode_stream_flags",
    "packed32_u24_dot4_2states_4w_int8",
]
