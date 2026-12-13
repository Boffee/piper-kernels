"""NVIDIA target capability predicates for ConvRot INT8 Triton kernels."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget


def supports_fused_addmm(target: AcceleratorTarget) -> bool:
    """Return whether this NVIDIA target supports fused ConvRot INT8 ``addmm_``."""
    return target.cuda_capability_at_least(8)


def use_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    return target.supports_pdl


__all__ = ["supports_fused_addmm", "use_pdl"]
