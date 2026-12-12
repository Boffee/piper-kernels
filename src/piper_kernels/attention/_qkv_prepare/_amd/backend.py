"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``QKVPreparePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import QKVPreparePlan
from .tuning import AmdArchTuning, match_prepare_config, resolve_arch_tuning
from .tuning import supports_target as _tuning_supports_target


class AmdBackend:
    """1-shot AMD RDNA4 planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Return whether ``target`` supports native AMD RDNA4 ``prepare_attention_qkv``."""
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
        """Resolve wave32 warp count and token grouping for ``target``."""
        _ = (total_heads, num_sms)
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"prepare_attention_qkv has no AMD RDNA4 tuning for {target}")
        cfg = match_prepare_config(arch.prepare.rules, head_dim=head_dim, total_tokens=total_tokens)
        tpc = cfg.tokens_per_cta
        while tpc > 1 and tpc > total_tokens:
            tpc //= 2
        return QKVPreparePlan(num_warps=cfg.num_warps, tokens_per_cta=tpc, use_pdl=False)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 ``qkv_prepare`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
