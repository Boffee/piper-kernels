"""NVIDIA 1-shot CPU planner backend bridging V2 ``tuning.json`` to ``MoERouterPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import MoERouterPlannerBase
from .tuning import NvidiaArchTuning, resolve_arch_tuning, target_supports_pdl


class NvidiaBackend(MoERouterPlannerBase[NvidiaArchTuning]):
    """1-shot NVIDIA ``moe_router`` planner bound to ``tuning.json`` (or an explicit override)."""

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"moe_router has no NVIDIA tuning for {target}")
        return resolved if self._arch is None else self._arch

    def _target_use_pdl(self, target: AcceleratorTarget) -> bool:
        return target_supports_pdl(target)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``moe_router`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
