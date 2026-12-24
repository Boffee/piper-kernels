"""NVIDIA SM8x/SM12x 1-shot planner backend bridging ``tuning.json`` to ``QKVPreparePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels._tuning import clamp_pow2_block_size

from ..contracts import QKVPreparePlan, head_dim_bucket
from .tuning import NvidiaArchTuning, resolve_arch_tuning

# Saturated single-warp occupancy floor on SM8x/SM12x before grouping tokens per CTA.
_NVIDIA_TARGET_CTAS_PER_MP = 14


class NvidiaBackend:
    """1-shot NVIDIA planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def select_plan(
        self,
        target: AcceleratorTarget,
        *,
        total_tokens: int,
        total_heads: int,
        head_dim: int,
        num_multiprocessors: int = 0,
    ) -> QKVPreparePlan:
        """Resolve warp count, occupancy-clamped token grouping, and PDL flag for ``target``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"prepare_attention_qkv has no NVIDIA tuning for {target}")
        cfg = arch.prepare.select(head_dim=head_dim_bucket(head_dim))
        num_mps = resolve_multiprocessor_count(target, num_multiprocessors)
        tpc = clamp_pow2_block_size(
            cfg.block_size,
            items=total_tokens,
            parallel_groups=total_heads,
            num_multiprocessors=num_mps,
            target_ctas_per_mp=_NVIDIA_TARGET_CTAS_PER_MP,
        )
        return QKVPreparePlan(
            num_warps=cfg.num_warps,
            tokens_per_cta=tpc,
            use_pdl=0 < total_tokens <= arch.pdl_max_tokens.limit,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``qkv_prepare`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
