"""Triton-free NVIDIA/AMD capability backend selector for ConvRot INT8 weight kernels."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import backend as _amd_backend
from ._nvidia import backend as _nvidia_backend

type _VendorBackend = _amd_backend.AmdBackend | _nvidia_backend.NvidiaBackend


def select_vendor_backend(target: AcceleratorTarget) -> _VendorBackend:
    """Return the static NVIDIA or AMD capability backend for ``target``."""
    if target.is_amd_hip:
        return _amd_backend.BACKEND
    return _nvidia_backend.BACKEND


def use_convrot_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    return select_vendor_backend(target).use_pdl(target)


__all__ = [
    "select_vendor_backend",
    "use_convrot_pdl",
]
