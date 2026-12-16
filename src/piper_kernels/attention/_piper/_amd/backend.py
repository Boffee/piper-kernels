"""AMD RDNA4 (gfx1200/gfx1201) planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    KeyPrepOperands,
    PiperAttentionInputs,
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from .launch import (
    launch_attention_into,
    launch_prepare_key_k1024,
    launch_prepare_value_k1024,
    run_attention,
)
from .tuning import AmdArchTuning, match_attention_rule, resolve_arch_tuning

if TYPE_CHECKING:
    import torch


class AmdBackend:
    """1-shot AMD RDNA4 (gfx1200/gfx1201) dense Piper Attention planner backend."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _arch_for(self, target: AcceleratorTarget) -> AmdArchTuning:
        if self._arch is not None:
            return self._arch
        arch = resolve_arch_tuning(target)
        if arch is None:
            raise ValueError(f"Unsupported AMD dense Piper Attention target: {target}")
        return arch

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: PiperAttentionInputs,
    ) -> PiperAttentionPlan:
        """Resolve the AMD RDNA4 dense Piper execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        cfg = match_attention_rule(
            arch.attention,
            head_dim=inputs.head_dim,
            window_mode=inputs.window_mode,
        )
        return PiperAttentionPlan(
            accel_backend="hip",
            block_m=64,
            supports_quantized_query=True,
            max_registers=None,
            output_ctas_per_sm=0,
            wgp_mode=cfg.wgp_mode,
        )

    def run_attention(
        self,
        plan: PiperAttentionPlan,
        operands: PiperAttentionOperands,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run AMD RDNA4 dense Piper preparation and recurrence under ``plan``."""
        return run_attention(operands, plan=plan)

    def prepare_quantized_context(
        self,
        target: AcceleratorTarget,
        context: PreparedContextOperands,
    ) -> PreparedContextOperands:
        """Attach the AMD plan to pre-quantized K/V context operands."""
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
        """Launch pre-quantized AMD dense Piper into caller-owned BHSD output storage."""
        return launch_attention_into(context, query, output, sinks=sinks)

    def launch_prepare_key_k1024(self, operands: KeyPrepOperands) -> None:
        """Launch RDNA4 Gluon K1024 key centering and quantization."""
        launch_prepare_key_k1024(operands)

    def launch_prepare_value_k1024(self, operands: ValuePrepOperands) -> None:
        """Launch RDNA4 Gluon V1024 value centering and WMMA packing."""
        launch_prepare_value_k1024(operands)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Create an AMD dense Piper backend, optionally pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = AmdBackend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
