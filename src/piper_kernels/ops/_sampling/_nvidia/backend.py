"""NVIDIA 1-shot planner backend bridging V2 ``tuning.json`` to ``SamplingPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import SamplingInputs, SamplingPlan, compute_num_chunks
from .tuning import NvidiaArchTuning, resolve_arch_tuning


class NvidiaBackend:
    """1-shot NVIDIA sampling planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: SamplingInputs,
        *,
        num_multiprocessors: int = 0,
    ) -> SamplingPlan:
        """Resolve chunk count and per-kernel ``BlockConfig``s for ``target`` and ``inputs``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sampling has no NVIDIA tuning for {target}")
        num_chunks = compute_num_chunks(
            target,
            num_rows=inputs.num_rows,
            vocab_size=inputs.vocab_size,
            num_multiprocessors=num_multiprocessors,
            stats_warps=arch.stats.num_warps,
        )
        return SamplingPlan(
            num_chunks=num_chunks,
            stats_block_v=arch.stats.block_size,
            stats_warps=arch.stats.num_warps,
            compact_block_v=arch.compact.block_size,
            compact_warps=arch.compact.num_warps,
            reduce_warps=arch.reduce.num_warps,
            fallback_block_v=arch.fallback.block_size,
            fallback_warps=arch.fallback.num_warps,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA sampling planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
