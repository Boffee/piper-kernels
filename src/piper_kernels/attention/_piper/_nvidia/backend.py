"""NVIDIA SM8x/SM12x planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    KeyPrepOperands,
    PiperAttentionExecutionPlan,
    PiperAttentionInputs,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from .launch import (
    NvidiaAttentionLaunch,
    launch_quantized_into,
    prepare_quantized_context,
    run_attention,
)
from .tuning import NvidiaArchTuning, match_attention_rule, resolve_arch_tuning

if TYPE_CHECKING:
    import torch


class NvidiaBackend:
    """1-shot NVIDIA SM8x/SM12x dense Piper Attention planner backend."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported NVIDIA dense Piper Attention target: {target}")
        return arch

    def _build_launch(
        self,
        arch: NvidiaArchTuning,
        inputs: PiperAttentionInputs,
    ) -> NvidiaAttentionLaunch:
        cfg = match_attention_rule(
            arch.attention,
            head_dim=inputs.head_dim,
            window_mode=inputs.window_mode,
            quantized_query=inputs.quantized_query,
        )
        ctas_per_sm = arch.attention.output_ctas_per_sm if inputs.window_mode == "none" else 0
        return NvidiaAttentionLaunch(
            block_m=cfg.block_m,
            max_registers=cfg.max_registers,
            fuse_query_quantization=cfg.fuse_query_quantization,
            output_ctas_per_sm=ctas_per_sm,
        )

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: PiperAttentionInputs,
    ) -> PiperAttentionPlan:
        """Resolve the NVIDIA dense Piper execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        launch = self._build_launch(arch, inputs)
        execution_plan: PiperAttentionExecutionPlan = launch.to_execution_plan()
        return PiperAttentionPlan(
            accel_backend="cuda",
            block_m=launch.block_m,
            qk_granularity="per_thread",
            supports_quantized_query=arch.attention.supports_quantized_query,
            lse_merge_num_warps=arch.lse_merge.num_warps,
            execution_plan=execution_plan,
            output_ctas_per_sm=launch.output_ctas_per_sm,
            run_attention=partial(run_attention, launch=launch),
        )

    def plan_lse_merge_num_warps(self, target: AcceleratorTarget) -> int:
        """Return the tuned LSE merge warp count for ``target``."""
        return self._arch_for(target).lse_merge.num_warps

    def supports_quantized_query(self, target: AcceleratorTarget) -> bool:
        """Return whether ``target`` supports native quantized-query dense Piper."""
        arch = self._arch if self._arch is not None else resolve_arch_tuning(target)
        return arch is not None and arch.attention.supports_quantized_query

    def prepare_quantized_context(
        self,
        target: AcceleratorTarget,
        context: PreparedContextOperands,
    ) -> PreparedContextOperands:
        """Install the mixed-sign MMA hook and attach the NVIDIA plan to pre-quantized K/V."""
        window_mode = "causal" if context.is_causal else "none"
        plan = self.plan_attention(
            target,
            PiperAttentionInputs(
                head_dim=context.key.shape[-1],
                window_mode=window_mode,
                quantized_query=True,
            ),
        )
        assert plan.execution_plan is not None
        return prepare_quantized_context(context, execution_plan=plan.execution_plan)

    def launch_quantized_into(
        self,
        context: PreparedContextOperands,
        query: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Launch pre-quantized NVIDIA dense Piper into caller-owned BHSD output storage."""
        return launch_quantized_into(context, query, output, sinks=sinks)

    def launch_prepare_key_k1024(self, operands: KeyPrepOperands) -> None:
        """Reject AMD-only Gluon K1024 preparation on NVIDIA."""
        del operands
        raise ValueError("RDNA4 Gluon K1024 key preparation is unavailable on NVIDIA")

    def launch_prepare_value_k1024(self, operands: ValuePrepOperands) -> None:
        """Reject AMD-only Gluon V1024 preparation on NVIDIA."""
        del operands
        raise ValueError("RDNA4 Gluon V1024 value preparation is unavailable on NVIDIA")


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA dense Piper backend, optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = NvidiaBackend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
