"""NVIDIA 1-shot CPU planner backend bridging V2 ``tuning.json`` to stage plans."""

from __future__ import annotations

from piper_kernels._triton.targets import NVIDIA_MAX_REGS_PER_THREAD, AcceleratorTarget

from .._planning import SlotCachePlannerBase
from .tuning import NvidiaArchTuning, resolve_arch_tuning


class NvidiaSlotCacheBackend(SlotCachePlannerBase[NvidiaArchTuning]):
    """1-shot NVIDIA ``SlotCache`` planner bound to ``tuning.json`` (or an explicit override)."""

    # Single-CTA planners (grid=(1,)) have no co-resident CTAs on the SM; giving ptxas the
    # 255-register ceiling prevents occupancy-driven spilling at 56-72 regs/thread.
    _single_cta_maxnreg = NVIDIA_MAX_REGS_PER_THREAD

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"SlotCache has no NVIDIA tuning for {target}")
        return resolved if self._arch is None else self._arch

    def _target_use_pdl(self, target: AcceleratorTarget) -> bool:
        return target.supports_pdl


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSlotCacheBackend:
    """Construct an NVIDIA ``SlotCache`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaSlotCacheBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSlotCacheBackend", "make_backend"]
