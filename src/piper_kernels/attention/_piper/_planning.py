"""Shared Triton-free planner backend base for NVIDIA and AMD Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Protocol

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels._tuning import TileConfig, WaveSchedule, select_tile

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


def plan_minmax_score_from_schedule(
    schedule: WaveSchedule[TileConfig],
    target: AcceleratorTarget,
    inputs: MinmaxScoreInputs,
    *,
    lds_only_fences: bool,
) -> MinmaxScorePlan:
    """Resolve one ``MinmaxScorePlan`` from a ``WaveSchedule`` via wave-occupancy selection."""
    num_mps = resolve_multiprocessor_count(target, inputs.num_multiprocessors)
    cfg = select_tile(
        schedule,
        rows=inputs.query_blocks,
        cols=inputs.key_blocks,
        batch=inputs.batch_heads,
        num_multiprocessors=num_mps,
    )
    return MinmaxScorePlan(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        block_k=cfg.block_k,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
        lds_only_fences=lds_only_fences,
    )


class HasMinmaxScore(Protocol):
    """Protocol satisfied by vendor arch-tuning records carrying ``minmax_score``."""

    @property
    def minmax_score(self) -> WaveSchedule[TileConfig]: ...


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
        fused_qk_num_warps: int = 4,
    ) -> PreparedAttentionOperands: ...


class PiperBackendBase[ArchT: HasMinmaxScore]:
    """Shared planner/dispatch boilerplate for NVIDIA and AMD Unified-K64 backends."""

    _vendor_label: ClassVar[str]
    _lds_only_fences: ClassVar[bool] = False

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
        """Resolve the fused min/max routing-score tile plan via wave-occupancy selection."""
        arch = self._arch_for_target(target)
        return plan_minmax_score_from_schedule(
            arch.minmax_score,
            target,
            inputs,
            lds_only_fences=self._lds_only_fences,
        )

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

    def _fused_qk_num_warps(self, device: torch.device, head_dim: int) -> int:
        del device, head_dim
        return 4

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
        fused_warps = (
            self._fused_qk_num_warps(query.device, query.shape[-1]) if emit_summaries else 4
        )
        return self._prepare_fn(
            query,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=combined_key,
            combined_value=combined_value,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=emit_summaries,
            fused_qk_num_warps=fused_warps,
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


__all__ = ["HasMinmaxScore", "PiperBackendBase", "plan_minmax_score_from_schedule"]
