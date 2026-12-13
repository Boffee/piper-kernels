"""AMD RDNA4 1-shot CPU planner backend bridging ``tuning.json`` to ``SlotCachePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import SlotCachePlannerBase
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdSlotCacheBackend(SlotCachePlannerBase[AmdArchTuning]):
    """1-shot AMD RDNA4 ``SlotCache`` planner bound to ``tuning.json`` or an explicit override."""

    # AMD RDNA4 multi-warp WGPs span two CUs with separate L0 V$; .cg emits global_inv.
    _multi_warp_cm = ".cg"

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"SlotCache has no AMD RDNA4 tuning for {target}")
        return resolved if self._arch is None else self._arch


def make_backend(arch: AmdArchTuning | None = None) -> AmdSlotCacheBackend:
    """Construct an AMD RDNA4 ``SlotCache`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdSlotCacheBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSlotCacheBackend", "make_backend"]
