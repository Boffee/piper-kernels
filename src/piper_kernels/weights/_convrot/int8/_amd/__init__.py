"""AMD target capability predicates for ConvRot INT8 Triton kernels."""

from __future__ import annotations

from piper_kernels._triton.targets import SUPPORTED_AMD_ARCHITECTURES, AcceleratorTarget


def supports_fused_addmm(target: AcceleratorTarget) -> bool:
    """Return whether this AMD target supports fused ConvRot INT8 ``addmm_``."""
    return target.is_hip_architecture(*SUPPORTED_AMD_ARCHITECTURES)


def use_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    del target
    return False


__all__ = ["supports_fused_addmm", "use_pdl"]
