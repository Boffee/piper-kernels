"""Pure AMD RDNA4 planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS, ValueFormat

from .._launch import prepare_sparse_piper_operands
from .._prepared import _PreparedSparsePiperOperands
from ..contracts import (
    MEAN_ROUTING,
    AttentionInputs,
    AttentionPlan,
    BoundAttentionBackend,
    MinmaxScoreInputs,
    MinmaxScorePlan,
    PreparedContextOperands,
    PrepInputs,
    PrepPlan,
)
from .launch import bind_context, launch_operand_preparation
from .tuning import (
    AmdArchTuning,
    match_attention_rule,
    match_minmax_score_config,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


class AmdBackend:
    """Flat 1-shot AMD RDNA4 (``gfx1200``/``gfx1201``) planner backend for Sparse Piper."""

    value_format: ValueFormat = ValueFormat.AMD_WMMA

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for_target(self, target: AcceleratorTarget) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported AMD Sparse Piper target: {target}")
        return arch

    def _arch_for_device(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return self._arch_for_target(resolved)

    def plan_minmax_score(
        self,
        target: AcceleratorTarget,
        inputs: MinmaxScoreInputs,
    ) -> MinmaxScorePlan | None:
        """Resolve the RDNA4 fused min/max score tile plan."""
        arch = self._arch_for_target(target)
        cfg = match_minmax_score_config(arch.minmax_score, query_blocks=inputs.query_blocks)
        if cfg is None:
            return None
        return MinmaxScorePlan(
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            block_k=cfg.block_k,
            lds_only_fences=cfg.lds_only_fences,
        )

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan:
        """Resolve RDNA4 operand preparation options (always fused for min/max routing)."""
        self._arch_for_target(target)
        return PrepPlan(
            skip_dense_routing=False,
            use_fused_prep=inputs.routing_mode != MEAN_ROUTING,
        )

    def skip_dense_routing_for(
        self,
        target: AcceleratorTarget,
        head_dim: int,
    ) -> bool:
        """RDNA4 always traverses explicit route lists (never skips dense routing)."""
        del head_dim
        self._arch_for_target(target)
        return False

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        """Resolve the RDNA4 wave32 Gluon attention launch plan."""
        arch = self._arch_for_target(target)
        return self._plan_attention_for_arch(arch, inputs)

    @staticmethod
    def _plan_attention_for_arch(
        arch: AmdArchTuning,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        cfg = match_attention_rule(arch.attention, head_dim=inputs.head_dim)
        return AttentionPlan(
            block_m=TILE_ROWS,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            max_registers=None,
            use_tma=False,
            unpinned_warp_pipeline=cfg.unpinned_warp_pipeline,
            lds_only_fences=cfg.lds_only_fences,
            waves_per_eu=cfg.waves_per_eu,
        )

    def prepare(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        sparse_key_blocks: int,
        combined_key: torch.Tensor,
        combined_value: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        emit_summaries: bool = False,
    ) -> _PreparedSparsePiperOperands:
        """Allocate and quantize Q/K/V operands in RDNA4 ``AMD_WMMA`` format."""
        return prepare_sparse_piper_operands(
            query,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=combined_key,
            combined_value=combined_value,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=emit_summaries,
            value_format=self.value_format,
            launch_kernels=launch_operand_preparation,
        )

    def bind_context(
        self,
        context: PreparedContextOperands,
        *,
        target: AcceleratorTarget | None = None,
    ) -> BoundAttentionBackend:
        """Validate ``AMD_WMMA`` V storage, fold scales, and bind RDNA4 execution."""
        if context.value_format is not self.value_format:
            raise ValueError(f"sparse Piper backend requires {self.value_format.name} V storage")
        arch = self._arch_for_device(context.key.device, target=target)

        def _plan(inputs: AttentionInputs) -> AttentionPlan:
            return self._plan_attention_for_arch(arch, inputs)

        return bind_context(context, plan_attention=_plan)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Create an AMD RDNA4 Sparse Piper backend optionally pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
