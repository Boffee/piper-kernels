"""NVIDIA SM8x/SM12x 1-shot planner backend bridging ``tuning.json`` to ``QKVPreparePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import QKVPreparePlan
from .tuning import (
    NvidiaArchTuning,
    clamp_tokens_per_cta,
    match_prepare_config,
    resolve_arch_tuning,
)
from .tuning import supports_target as _tuning_supports_target


class NvidiaBackend:
    """1-shot NVIDIA planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Return whether ``target`` supports native NVIDIA ``prepare_attention_qkv``."""
        return _tuning_supports_target(target)

    def select_plan(
        self,
        target: AcceleratorTarget,
        *,
        total_tokens: int,
        total_heads: int,
        head_dim: int,
        num_sms: int = 0,
    ) -> QKVPreparePlan:
        """Resolve warp count, occupancy-clamped token grouping, and PDL flag for ``target``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"prepare_attention_qkv has no NVIDIA tuning for {target}")
        prep = arch.prepare
        cfg = match_prepare_config(prep.rules, head_dim=head_dim, total_tokens=total_tokens)
        tpc = clamp_tokens_per_cta(
            cfg.tokens_per_cta,
            total_tokens=total_tokens,
            total_heads=total_heads,
            num_sms=num_sms,
            min_ctas_per_sm=prep.min_ctas_per_sm,
            default_sm_count=prep.default_sm_count,
        )
        return QKVPreparePlan(
            num_warps=cfg.num_warps,
            tokens_per_cta=tpc,
            use_pdl=0 < total_tokens <= prep.pdl_max_tokens,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``qkv_prepare`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
