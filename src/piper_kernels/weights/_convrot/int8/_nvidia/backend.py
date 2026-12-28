"""NVIDIA target capability backend for ConvRot INT8 weight kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from piper_kernels._triton.targets import AcceleratorTarget


@dataclass(frozen=True, slots=True)
class NvidiaBackend:
    """NVIDIA CUDA launch traits for ConvRot INT8 preparation and weight updates."""

    accelerator_backend: Literal["cuda"] = "cuda"
    reciprocal_scale: bool = False
    lds_only_fences: bool = False
    pass_fused_rotate_rows: bool = False
    prefer_last_cta_head_epilogue: bool = False

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
        return target.supports_pdl


BACKEND = NvidiaBackend()

__all__ = ["BACKEND", "NvidiaBackend"]
