"""Pure AMD RDNA4 planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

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
from .launch import launch_operand_preparation
from .tuning import (
    AmdArchTuning,
    match_attention_rule,
    resolve_arch_tuning,
)

_prepare_amd_operands = partial(
    prepare_sparse_piper_operands,
    launch_kernels=launch_operand_preparation,
)


class AmdBackend(PiperBackendBase[AmdArchTuning]):
    """Flat 1-shot AMD RDNA4 (``gfx1200``/``gfx1201``) planner backend for Piper Attention."""

    _vendor_label = "AMD"

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        super().__init__(
            arch,
            resolve_arch=resolve_arch_tuning,
            prepare_fn=_prepare_amd_operands,
            launch_attention_fn=_launch_attention,
        )

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan:
        """Resolve RDNA4 fused min/max operand preparation."""
        self._arch_for_target(target)
        return PrepPlan(use_fused_prep=inputs.routing_mode != MEAN_ROUTING)

    def _plan_attention_for_arch(
        self,
        arch: AmdArchTuning,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        cfg = match_attention_rule(arch.attention, head_dim=inputs.head_dim)
        return AttentionPlan(
            block_m=TILE_ROWS,
            num_warps=4,
            max_registers=None,
            wgp_mode=cfg.wgp_mode,
            paired_k128=cfg.paired_k128,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Create an AMD RDNA4 Piper Attention backend optionally pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
