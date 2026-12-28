"""AMD RDNA4 target capability backend for ConvRot INT8 weight kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from piper_kernels._triton.targets import AcceleratorTarget


@dataclass(frozen=True, slots=True)
class AmdBackend:
    """AMD RDNA4 launch traits for ConvRot INT8 preparation and weight updates."""

    accelerator_backend: Literal["hip"] = "hip"
    reciprocal_scale: bool = True
    lds_only_fences: bool = True
    pass_fused_rotate_rows: bool = True
    prefer_last_cta_head_epilogue: bool = True

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
        del target
        return False


BACKEND = AmdBackend()

__all__ = ["BACKEND", "AmdBackend"]
