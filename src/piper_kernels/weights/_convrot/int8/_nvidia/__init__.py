"""NVIDIA target capability predicates for ConvRot INT8 Triton kernels."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget


def use_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    return target.supports_pdl


__all__ = ["use_pdl"]
