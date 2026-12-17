"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import prepare_sparse_piper_operands
from ..contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    AttentionInputs,
    AttentionPlan,
    DenseLaunchInputs,
    MinmaxScoreInputs,
    MinmaxScorePlan,
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedQueryOperands,
    PrepInputs,
    PrepPlan,
)
from .launch import launch_attention as _launch_attention
from .tuning import (
    NvidiaArchTuning,
    match_attention_rule,
    match_minmax_score_config,
    match_use_fused_prep,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


class NvidiaBackend:
    """Flat 1-shot NVIDIA SM8x/SM12x planner backend for Sparse Piper Attention."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for_target(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported NVIDIA Sparse Piper target: {target}")
        return arch

    def _arch_for_device(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return self._arch_for_target(resolved)

    def plan_minmax_score(
        self,
        target: AcceleratorTarget,
        inputs: MinmaxScoreInputs,
    ) -> MinmaxScorePlan | None:
        """Resolve the NVIDIA fused min/max score tile plan, or ``None`` if disabled."""
        arch = self._arch_for_target(target)
        cfg = match_minmax_score_config(arch.minmax_score, query_blocks=inputs.query_blocks)
        if cfg is None:
            return None
        return MinmaxScorePlan(cfg.block_m, cfg.block_n, cfg.block_k, cfg.lds_only_fences)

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

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        """Resolve the NVIDIA Unified K64/K128 direct-MMA Gluon attention launch plan."""
        arch = self._arch_for_target(target)
        return self._plan_attention_for_arch(arch, inputs)

    @staticmethod
    def _plan_attention_for_arch(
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
    ) -> PreparedAttentionOperands:
        """Allocate and quantize Q/K/V operands into Unified K64 5-D tile-packed storage."""
        return prepare_sparse_piper_operands(
            query,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=combined_key,
            combined_value=combined_value,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=emit_summaries,
        )

    def launch_attention(
        self,
        context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        query_block_offset: int = 0,
        query_block_count: int | None = None,
        coarse_output: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        dense: DenseLaunchInputs | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Validate and launch one query window for NVIDIA SM80+ ``cp.async`` execution."""
        arch = self._arch_for_device(context.key.device, target=target)
        plan = self._plan_attention_for_arch(arch, AttentionInputs(head_dim=context.key.shape[-1]))
        _launch_attention(
            context,
            query_state,
            output,
            plan,
            query_block_offset=query_block_offset,
            query_block_count=query_block_count,
            coarse_output=coarse_output,
            coarse_gate=coarse_gate,
            sinks=sinks,
            dense=dense,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA Sparse Piper backend optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
