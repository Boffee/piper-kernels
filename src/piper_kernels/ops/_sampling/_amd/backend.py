"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``SamplingPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import SamplingInputs, SamplingPlan
from .tuning import AmdArchTuning, compute_num_chunks, resolve_arch_tuning


class AmdBackend:
    """1-shot AMD RDNA4 sampling planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: SamplingInputs,
        *,
        sm_count: int = 0,
    ) -> SamplingPlan:
        """Resolve chunk count and warp configuration for ``target`` and ``inputs``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sampling has no AMD RDNA4 tuning for {target}")
        pipe = arch.pipeline
        fb = arch.fallback
        num_chunks = compute_num_chunks(
            pipe,
            num_rows=inputs.num_rows,
            vocab_size=inputs.vocab_size,
            sm_count=sm_count,
        )
        return SamplingPlan(
            block_v=pipe.block_v,
            num_chunks=num_chunks,
            stage1_warps=pipe.stage1_warps,
            compact_warps=pipe.compact_warps,
            reduce_warps=pipe.reduce_warps,
            fallback_block_v=fb.block_v,
            fallback_warps=fb.warps,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 sampling planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
