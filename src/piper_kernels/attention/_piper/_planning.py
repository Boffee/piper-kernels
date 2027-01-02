"""Shared Triton-free planner backend base for NVIDIA and AMD Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Protocol

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels._tuning import TileConfig, WaveSchedule, select_tile

from .contracts import (
    TILE_ROWS,
    AttentionInputs,
    AttentionPlan,
    DenseLaunchInputs,
    MinmaxScoreInputs,
    MinmaxScorePlan,
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedKeyOperands,
    PreparedQueryOperands,
    PreparedValueOperands,
    PrepInputs,
    PrepPlan,
    QKPrepInputs,
)

if TYPE_CHECKING:
    import torch


def plan_minmax_score_from_schedule(
    schedule: WaveSchedule[TileConfig],
    target: AcceleratorTarget,
    inputs: MinmaxScoreInputs,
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


class _PrepareKeyFn(Protocol):
    def __call__(
        self,
        key: torch.Tensor,
        *,
        sparse_key_blocks: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        out: PreparedKeyOperands | None = None,
        global_block_offset: int = 0,
        prep_num_warps: int = 4,
        transform: QKPrepInputs | None = None,
    ) -> PreparedKeyOperands: ...


class _PrepareValueFn(Protocol):
    def __call__(
        self,
        value: torch.Tensor,
        *,
        block_lengths: torch.Tensor | None = None,
        out: PreparedValueOperands | None = None,
        global_block_offset: int = 0,
    ) -> PreparedValueOperands: ...


class _PrepareQueryFn(Protocol):
    def __call__(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        global_block_offset: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        prep_block_size: int = TILE_ROWS,
        prep_num_warps: int = 4,
        transform: QKPrepInputs | None = None,
    ) -> PreparedQueryOperands: ...


class PiperBackendBase[ArchT: HasMinmaxScore]:
    """Shared planner/dispatch boilerplate for NVIDIA and AMD Unified-K64 backends."""

    _vendor_label: ClassVar[str]

    def __init__(
        self,
        arch: ArchT | None,
        *,
        resolve_arch: Callable[[AcceleratorTarget], ArchT | None],
        prepare_key_fn: _PrepareKeyFn,
        prepare_value_fn: _PrepareValueFn,
        prepare_query_fn: _PrepareQueryFn,
        launch_attention_fn: _LaunchAttentionFn,
    ) -> None:
        self._arch = arch
        self._resolve_arch = resolve_arch
        self._prepare_key_fn = prepare_key_fn
        self._prepare_value_fn = prepare_value_fn
        self._prepare_query_fn = prepare_query_fn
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

    def _plan_prep_for_arch(
        self,
        arch: ArchT,
        inputs: PrepInputs,
    ) -> PrepPlan:
        raise NotImplementedError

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
        return plan_minmax_score_from_schedule(arch.minmax_score, target, inputs)

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan:
        """Resolve Q/K operand preparation tile size and warp count."""
        arch = self._arch_for_target(target)
        return self._plan_prep_for_arch(arch, inputs)

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        """Resolve the Unified K64/K128 Gluon attention launch plan."""
        arch = self._arch_for_target(target)
        return self._plan_attention_for_arch(arch, inputs)

    def _plan_prep_for_device(self, device: torch.device, head_dim: int) -> PrepPlan:
        if self._arch is not None:
            return self._plan_prep_for_arch(self._arch, PrepInputs(head_dim=head_dim))
        return self.plan_prep(AcceleratorTarget.from_device(device), PrepInputs(head_dim=head_dim))

    def prepare_key(
        self,
        key: torch.Tensor,
        *,
        sparse_key_blocks: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        out: PreparedKeyOperands | None = None,
        global_block_offset: int = 0,
        transform: QKPrepInputs | None = None,
    ) -> PreparedKeyOperands:
        """Quantize a BHSD key tensor or chunk into Unified K64 INT8 storage."""
        prep = self._plan_prep_for_device(key.device, key.shape[-1])
        return self._prepare_key_fn(
            key,
            sparse_key_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
            out=out,
            global_block_offset=global_block_offset,
            prep_num_warps=prep.num_warps,
            transform=transform,
        )

    def prepare_value(
        self,
        value: torch.Tensor,
        *,
        block_lengths: torch.Tensor | None = None,
        out: PreparedValueOperands | None = None,
        global_block_offset: int = 0,
    ) -> PreparedValueOperands:
        """Quantize a BHSD value tensor or chunk into 5-D tile-packed V64 INT8 storage."""
        return self._prepare_value_fn(
            value,
            block_lengths=block_lengths,
            out=out,
            global_block_offset=global_block_offset,
        )

    def prepare_query(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        global_block_offset: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        transform: QKPrepInputs | None = None,
    ) -> PreparedQueryOperands:
        """Quantize a single BHSD query tensor or chunk into Unified K64 INT8 storage."""
        prep = self._plan_prep_for_device(query.device, query.shape[-1])
        return self._prepare_query_fn(
            query,
            scale,
            global_block_offset=global_block_offset,
            block_lengths=block_lengths,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
            prep_block_size=prep.block_size,
            prep_num_warps=prep.num_warps,
            transform=transform,
        )

    def prepare(  # noqa: PLR0913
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
        mean_pool_summary: bool = False,
        query_transform: QKPrepInputs | None = None,
        key_transform: QKPrepInputs | None = None,
    ) -> PreparedAttentionOperands:
        """Allocate and quantize Q/K/V operands into Unified K64 5-D tile-packed storage."""
        prep = self._plan_prep_for_device(query.device, query.shape[-1])
        query_ops = self._prepare_query_fn(
            query,
            scale,
            block_lengths=block_lengths,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
            prep_block_size=prep.block_size,
            prep_num_warps=prep.num_warps,
            transform=query_transform,
        )
        key_ops = self._prepare_key_fn(
            combined_key,
            sparse_key_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
            prep_num_warps=prep.num_warps,
            transform=key_transform,
        )
        value_ops = self._prepare_value_fn(combined_value, block_lengths=block_lengths)
        query_logical_length = query.shape[2]
        key_logical_length = combined_key.shape[2]
        return PreparedAttentionOperands(
            key=key_ops.key,
            value=value_ops.value,
            key_scale=key_ops.key_scale,
            key_center=key_ops.key_center,
            key_center_scale=key_ops.key_center_scale,
            value_scale_multiplier=value_ops.value_scale_multiplier,
            value_mean=value_ops.value_mean,
            query=query_ops.data,
            query_scale=query_ops.scale,
            block_lengths=block_lengths,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=sparse_query_blocks,
            logical_sequence_length=key_logical_length,
            query_summary=query_ops.query_summary,
            key_summary=key_ops.key_summary,
            key_aux=key_ops.key_aux,
            query_logical_sequence_length=(
                query_logical_length if query_logical_length != key_logical_length else None
            ),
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
