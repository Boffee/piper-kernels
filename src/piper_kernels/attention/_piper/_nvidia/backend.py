"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import (
    prepare_key_operand,
    prepare_query_operand,
    prepare_value_operand,
)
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
from .tuning import NvidiaArchTuning, resolve_arch_tuning

if TYPE_CHECKING:
    import torch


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

    def _prep_num_warps(self, device: torch.device, head_dim: int) -> int:
        arch = self._arch_for_device(device)
        return arch.prep.select(head_dim=head_dim).num_warps

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan:
        """Resolve NVIDIA fused Q/K summary preparation and warp count."""
        arch = self._arch_for_target(target)
        prep_cfg = arch.prep.select(head_dim=inputs.head_dim)
        return PrepPlan(
            use_fused_prep=inputs.routing_mode != MEAN_ROUTING,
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
