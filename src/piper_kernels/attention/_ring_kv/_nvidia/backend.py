"""NVIDIA 1-shot CPU planner backend bridging V2 ``tuning.json`` to ``RingKVPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import RingKVPlannerBase
from .tuning import NvidiaArchTuning, resolve_arch_tuning


class NvidiaBackend(RingKVPlannerBase[NvidiaArchTuning]):
    """1-shot NVIDIA ``ring_kv_attention`` planner bound to ``tuning.json`` (or an override)."""

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"ring_kv_attention has no NVIDIA tuning for {target}")
        return resolved if self._arch is None else self._arch


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``ring_kv_attention`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
