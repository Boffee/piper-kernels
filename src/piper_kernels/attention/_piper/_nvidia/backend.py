"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from .._launch import (
    prepare_key_operand,
    prepare_query_operand,
    prepare_value_operand,
)
from .._planning import PiperBackendBase
from ..contracts import (
    TILE_ROWS,
    AttentionInputs,
    AttentionPlan,
    PrepInputs,
    PrepPlan,
)
from .launch import launch_attention as _launch_attention
from .tuning import NvidiaArchTuning, resolve_arch_tuning


class NvidiaBackend(PiperBackendBase[NvidiaArchTuning]):
    """Flat 1-shot NVIDIA SM8x/SM12x planner backend for Unified K64 Piper Attention."""

    _vendor_label = "NVIDIA"

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        super().__init__(
            arch,
            resolve_arch=resolve_arch_tuning,
            prepare_key_fn=prepare_key_operand,
            prepare_value_fn=prepare_value_operand,
            prepare_query_fn=prepare_query_operand,
            launch_attention_fn=_launch_attention,
        )

    def _plan_prep_for_arch(
        self,
        arch: NvidiaArchTuning,
        inputs: PrepInputs,
    ) -> PrepPlan:
        prep_cfg = arch.prep.select(head_dim=inputs.head_dim)
        return PrepPlan(
            block_size=prep_cfg.block_size,
            num_warps=prep_cfg.num_warps,
        )

    def _plan_attention_for_arch(
        self,
        arch: NvidiaArchTuning,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        cfg = arch.attention.select(head_dim=inputs.head_dim)
        return AttentionPlan(
            block_m=cfg.block_m,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            max_registers=cfg.maxnreg,
            paired_k128=(cfg.block_n == 2 * TILE_ROWS),
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA Piper Attention backend optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
