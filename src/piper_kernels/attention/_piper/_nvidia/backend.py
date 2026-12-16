"""NVIDIA planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    PiperAttentionInputs,
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from .launch import launch_attention_into, run_attention
from .tuning import NvidiaArchTuning, match_attention_rule, resolve_arch_tuning

if TYPE_CHECKING:
    import torch


class NvidiaBackend:
    """1-shot NVIDIA dense Piper Attention planner backend."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported NVIDIA dense Piper Attention target: {target}")
        return arch

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: PiperAttentionInputs,
    ) -> PiperAttentionPlan:
        """Resolve the NVIDIA dense Piper execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        cfg = match_attention_rule(
            arch.attention,
            head_dim=inputs.head_dim,
            window_mode=inputs.window_mode,
        )
        ctas_per_sm = arch.attention.output_ctas_per_sm if inputs.window_mode == "none" else 0
        return PiperAttentionPlan(
            accel_backend="cuda",
            block_m=cfg.block_m,
            supports_quantized_query=arch.attention.supports_quantized_query,
            max_registers=cfg.max_registers,
            output_ctas_per_sm=ctas_per_sm,
            wgp_mode=False,
        )

    def run_attention(
        self,
        plan: PiperAttentionPlan,
        operands: PiperAttentionOperands,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run NVIDIA dense Piper preparation and recurrence under ``plan``."""
        return run_attention(operands, plan=plan)

    def prepare_quantized_context(
        self,
        target: AcceleratorTarget,
        context: PreparedContextOperands,
    ) -> PreparedContextOperands:
        """Attach the NVIDIA plan to pre-quantized K/V context operands."""
        window_mode = "causal" if context.is_causal else "none"
        plan = self.plan_attention(
            target,
            PiperAttentionInputs(head_dim=context.key.shape[-1], window_mode=window_mode),
        )
        return replace(context, plan=plan)

    def launch_quantized_into(
        self,
        context: PreparedContextOperands,
        query: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Launch pre-quantized NVIDIA dense Piper into caller-owned BHSD output storage."""
        return launch_attention_into(context, query, output, sinks=sinks)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA dense Piper backend, optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = NvidiaBackend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
