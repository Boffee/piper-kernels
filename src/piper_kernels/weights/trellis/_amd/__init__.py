"""AMD-specific Trellis ISA primitives, decode flags, and RDNA4 kernel helpers."""

from __future__ import annotations

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget

from .isa import packed32_u24_dot4_2states_4w_int8

_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)`` for an AMD HIP target."""
    use_rdna4_dot4 = target.is_amd_hip and target.is_supported
    return (False, use_rdna4_dot4, 1 if use_rdna4_dot4 else _DEFAULT_DECODE_WARPS)


def gemm_w8a8_compiler_options() -> dict[str, object]:
    """Return RDNA4 scheduling and LDS-only barrier attributes for W8A8 Gluon kernels."""
    fence_attrs = lds_only_fence_options(True).get("llvm_fn_attrs", ())
    assert isinstance(fence_attrs, tuple)
    return {
        "llvm_fn_attrs": (
            ("amdgpu-sched-strategy", "iterative-ilp"),
            # Barriers here only guard LDS tile reuse, so prefetches need not drain.
            *fence_attrs,
        )
    }


__all__ = [
    "decode_stream_flags",
    "gemm_w8a8_compiler_options",
    "packed32_u24_dot4_2states_4w_int8",
]
