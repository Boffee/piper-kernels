"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import prepare_sparse_piper_operands
from .._planning import PiperBackendBase
from ..contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    AttentionInputs,
    AttentionPlan,
    PrepInputs,
    PrepPlan,
)
from .launch import launch_attention as _launch_attention
from .tuning import (
    NvidiaArchTuning,
    match_attention_rule,
    match_use_fused_prep,
    resolve_arch_tuning,
)


class NvidiaBackend(PiperBackendBase[NvidiaArchTuning]):
    """Flat 1-shot NVIDIA SM8x/SM12x planner backend for Unified K64 Piper Attention."""

    _vendor_label = "NVIDIA"

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        super().__init__(
            arch,
            resolve_arch=resolve_arch_tuning,
            prepare_fn=prepare_sparse_piper_operands,
            launch_attention_fn=_launch_attention,
        )

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan:
        """Resolve NVIDIA fused Q/K summary preparation."""
        arch = self._arch_for_target(target)
        return PrepPlan(
            use_fused_prep=(
                inputs.routing_mode != MEAN_ROUTING
                and match_use_fused_prep(
                    arch.prep,
                    head_dim=inputs.head_dim,
                    sequence_length=inputs.sequence_length,
                )
            ),
        )

    def _plan_attention_for_arch(
        self,
        arch: NvidiaArchTuning,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        cfg = match_attention_rule(arch.attention, head_dim=inputs.head_dim)
        return AttentionPlan(
            block_m=TILE_ROWS,
            num_warps=TILE_ROWS // 16,
            max_registers=cfg.max_registers,
            paired_k128=cfg.paired_k128,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA Piper Attention backend optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
