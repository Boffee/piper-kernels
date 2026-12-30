"""AMD RDNA4 1-shot CPU planner backend bridging V2 ``tuning.json`` to ``RingKVPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import RingKVPlannerBase
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdBackend(RingKVPlannerBase[AmdArchTuning]):
    """1-shot AMD RDNA4 ``ring_kv_attention`` planner bound to ``tuning.json`` (or an override)."""

    _lds_only_fences = True

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"ring_kv_attention has no AMD RDNA4 tuning for {target}")
        return resolved if self._arch is None else self._arch


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 ``ring_kv_attention`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
