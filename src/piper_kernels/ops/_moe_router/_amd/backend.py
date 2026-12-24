"""AMD RDNA4 1-shot CPU planner backend bridging V2 ``tuning.json`` to ``MoERouterPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import MoERouterPlannerBase
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdBackend(MoERouterPlannerBase[AmdArchTuning]):
    """1-shot AMD RDNA4 ``moe_router`` planner bound to ``tuning.json`` or an override."""

    _lds_only_fences = True
    _wave32_prep_grid = True

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"moe_router has no AMD RDNA4 tuning for {target}")
        return resolved if self._arch is None else self._arch


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 ``moe_router`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
