"""Pure AMD RDNA4 planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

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
from .launch import (
    launch_attention as _launch_attention,
)
from .launch import (
    launch_key_preparation,
    launch_query_preparation,
    launch_value_preparation,
)
from .tuning import AmdArchTuning, resolve_arch_tuning

_prepare_amd_key = partial(prepare_key_operand, launch_key=launch_key_preparation)
_prepare_amd_value = partial(prepare_value_operand, launch_value=launch_value_preparation)
_prepare_amd_query = partial(prepare_query_operand, launch_query=launch_query_preparation)


class AmdBackend(PiperBackendBase[AmdArchTuning]):
    """Flat 1-shot AMD RDNA4 (``gfx1200``/``gfx1201``) planner backend for Piper Attention."""

    _vendor_label = "AMD"

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        super().__init__(
            arch,
            resolve_arch=resolve_arch_tuning,
            prepare_key_fn=_prepare_amd_key,
            prepare_value_fn=_prepare_amd_value,
            prepare_query_fn=_prepare_amd_query,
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
        cfg = arch.attention.select(head_dim=inputs.head_dim)
        return AttentionPlan(
            block_m=cfg.block_m,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            max_registers=None,
            wgp_mode=(cfg.variant != "cu"),
            paired_k128=(cfg.block_n == 2 * TILE_ROWS),
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Create an AMD RDNA4 Piper Attention backend optionally pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
