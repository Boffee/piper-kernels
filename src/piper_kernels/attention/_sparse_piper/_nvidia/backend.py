"""Pure NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat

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
from .launch import bind_async_copy_context, bind_tma_context
from .tuning import (
    NvidiaArchTuning,
    match_attention_rule,
    match_minmax_score_config,
    match_skip_dense_routing,
    match_use_fused_prep,
    resolve_arch_tuning,
)

if TYPE_CHECKING:
    import torch


class NvidiaBackend:
    """Flat 1-shot NVIDIA SM8x/SM12x planner backend for Sparse Piper Attention."""

    value_format: ValueFormat = ValueFormat.TRANSPOSED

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
        """Resolve NVIDIA full-keep routing bypass and fused Q/K summary preparation."""
        arch = self._arch_for_target(target)
        return PrepPlan(
            skip_dense_routing=match_skip_dense_routing(arch.prep, head_dim=inputs.head_dim),
            use_fused_prep=(
                inputs.routing_mode != MEAN_ROUTING
                and match_use_fused_prep(
                    arch.prep,
                    head_dim=inputs.head_dim,
                    sequence_length=inputs.sequence_length,
                )
            ),
        )

    def skip_dense_routing_for(
        self,
        target: AcceleratorTarget,
        head_dim: int,
    ) -> bool:
        """Return whether NVIDIA full-keep traversal skips the route list for ``head_dim``."""
        arch = self._arch_for_target(target)
        return match_skip_dense_routing(arch.prep, head_dim=head_dim)

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        """Resolve the NVIDIA paired-K128 Gluon attention launch plan."""
        arch = self._arch_for_target(target)
        return self._plan_attention_for_arch(arch, inputs)

    @staticmethod
    def _plan_attention_for_arch(
        arch: NvidiaArchTuning,
        inputs: AttentionInputs,
    ) -> AttentionPlan:
        cfg = match_attention_rule(
            arch.attention,
            head_dim=inputs.head_dim,
            query_rows=inputs.query_rows,
            key_rows=inputs.key_rows,
            skip_dense_routing=inputs.skip_dense_routing,
            has_coarse_residual=inputs.has_coarse_residual,
            selected_key_rows=inputs.selected_key_rows,
        )
        return AttentionPlan(
            block_m=cfg.block_m,
            num_warps=cfg.num_warps,
            num_stages=1,
            max_registers=cfg.max_registers,
            use_tma=arch.attention.use_tma,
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
        """Allocate and quantize Q/K/V operands in NVIDIA ``TRANSPOSED`` format."""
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
        )

    def bind_context(
        self,
        context: PreparedContextOperands,
        *,
        target: AcceleratorTarget | None = None,
    ) -> BoundAttentionBackend:
        """Validate ``TRANSPOSED`` V storage and bind TMA or ``cp.async`` execution."""
        if context.value_format is not self.value_format:
            raise ValueError(f"sparse Piper backend requires {self.value_format.name} V storage")
        arch = self._arch_for_device(context.key.device, target=target)

        def _plan(inputs: AttentionInputs) -> AttentionPlan:
            return self._plan_attention_for_arch(arch, inputs)

        if arch.attention.use_tma:
            return bind_tma_context(context, plan_attention=_plan)
        return bind_async_copy_context(context, plan_attention=_plan)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA Sparse Piper backend optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
