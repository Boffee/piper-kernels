"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``QKVPreparePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import clamp_pow2_block_size

from ..contracts import QKVPreparePlan, head_dim_bucket
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdBackend:
    """1-shot AMD RDNA4 planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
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
        """Resolve wave32 warp count and token grouping for ``target``."""
        del total_heads, num_multiprocessors
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"prepare_attention_qkv has no AMD RDNA4 tuning for {target}")
        cfg = arch.prepare.select(head_dim=head_dim_bucket(head_dim))
        tpc = clamp_pow2_block_size(cfg.block_size, items=total_tokens)
        return QKVPreparePlan(num_warps=cfg.num_warps, tokens_per_cta=tpc, use_pdl=False)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 ``qkv_prepare`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
