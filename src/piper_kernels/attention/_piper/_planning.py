"""Shared Triton-free planner backend base for NVIDIA and AMD Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

from ._tuning import MinmaxScoreTuning, match_minmax_score_config
from .contracts import (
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

if TYPE_CHECKING:
    import torch


class HasMinmaxScore(Protocol):
    """Protocol satisfied by vendor arch-tuning records carrying ``minmax_score``."""

    @property
    def minmax_score(self) -> MinmaxScoreTuning: ...


class _LaunchAttentionFn(Protocol):
    def __call__(
        self,
        context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        plan: AttentionPlan,
        *,
        query_block_offset: int = 0,
        query_block_count: int | None = None,
        coarse_output: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        dense: DenseLaunchInputs | None = None,
    ) -> None: ...


class _PrepareOperandsFn(Protocol):
    def __call__(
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
    ) -> PreparedAttentionOperands: ...


class PiperBackendBase[ArchT: HasMinmaxScore]:
    """Shared planner/dispatch boilerplate for NVIDIA and AMD Unified-K64 backends."""

    _vendor_label: ClassVar[str]

    def __init__(
        self,
        arch: ArchT | None,
        *,
        resolve_arch: Callable[[AcceleratorTarget], ArchT | None],
        prepare_fn: _PrepareOperandsFn,
        launch_attention_fn: _LaunchAttentionFn,
    ) -> None:
        self._arch = arch
        self._resolve_arch = resolve_arch
        self._prepare_fn = prepare_fn
        self._launch_attention_fn = launch_attention_fn

    def _arch_for_target(self, target: AcceleratorTarget) -> ArchT:
        if self._arch is not None:
            return self._arch
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"Unsupported {self._vendor_label} Sparse Piper target: {target}")
        return arch

    def _arch_for_device(
        self,
        device: torch.device,
        *,
        target: AcceleratorTarget | None = None,
    ) -> ArchT:
        if self._arch is not None:
            return self._arch
        resolved = AcceleratorTarget.from_device(device) if target is None else target
        return self._arch_for_target(resolved)

    def _plan_attention_for_arch(
        self,
        arch: ArchT,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        raise NotImplementedError

    def plan_minmax_score(
        self,
        target: AcceleratorTarget,
        inputs: MinmaxScoreInputs,
    ) -> MinmaxScorePlan | None:
        """Resolve the fused min/max routing-score tile plan, or ``None`` if disabled."""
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
        """Resolve fused Q/K summary preparation policy."""
        raise NotImplementedError

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        """Resolve the Unified K64/K128 Gluon attention launch plan."""
        arch = self._arch_for_target(target)
        return self._plan_attention_for_arch(arch, inputs)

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
        return self._prepare_fn(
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
        """Resolve arch plan and launch one Unified K64/K128 attention query window."""
        arch = self._arch_for_device(context.key.device, target=target)
        plan = self._plan_attention_for_arch(arch, AttentionInputs(head_dim=context.key.shape[-1]))
        self._launch_attention_fn(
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


__all__ = ["HasMinmaxScore", "PiperBackendBase"]
