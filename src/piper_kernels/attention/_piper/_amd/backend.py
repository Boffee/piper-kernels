"""AMD RDNA4 (gfx1200/gfx1201) planner backend bridging ``tuning.py`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    KeyPrepOperands,
    PiperAttentionInputs,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from .launch import (
    AmdAttentionLaunch,
    launch_prepare_key_k1024,
    launch_prepare_value_k1024,
    launch_quantized_into,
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

    def _build_launch(
        self,
        arch: AmdArchTuning,
        inputs: PiperAttentionInputs,
    ) -> AmdAttentionLaunch:
        cfg = match_attention_rule(
            arch.attention,
            head_dim=inputs.head_dim,
            window_mode=inputs.window_mode,
        )
        return AmdAttentionLaunch(
            peel_boundary=cfg.peel_boundary,
            wgp_mode=cfg.wgp_mode,
        )

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: PiperAttentionInputs,
    ) -> PiperAttentionPlan:
        """Resolve the AMD RDNA4 dense Piper execution plan for ``(target, inputs)``."""
        arch = self._arch_for(target)
        launch = self._build_launch(arch, inputs)
        return PiperAttentionPlan(
            accel_backend="hip",
            block_m=64,
            qk_granularity="per_warp",
            supports_quantized_query=True,
            lse_merge_num_warps=arch.lse_merge.num_warps,
            execution_plan=None,
            output_ctas_per_sm=0,
            run_attention=partial(run_attention, launch=launch),
            peel_boundary=launch.peel_boundary,
            wgp_mode=launch.wgp_mode,
        )

    def plan_lse_merge_num_warps(self, target: AcceleratorTarget) -> int:
        """Return the tuned LSE merge warp count for ``target``."""
        return self._arch_for(target).lse_merge.num_warps

    def supports_quantized_query(self, target: AcceleratorTarget) -> bool:
        """Return whether ``target`` supports native quantized-query dense Piper on RDNA4."""
        arch = self._arch if self._arch is not None else resolve_arch_tuning(target)
        return arch is not None

    def prepare_quantized_context(
        self,
        target: AcceleratorTarget,
        context: PreparedContextOperands,
    ) -> PreparedContextOperands:
        """Attach AMD launch knobs to pre-quantized K/V context operands."""
        arch = self._arch_for(target)
        window_mode = "causal" if context.is_causal else "none"
        launch = self._build_launch(
            arch,
            PiperAttentionInputs(
                head_dim=context.key.shape[-1],
                window_mode=window_mode,
                quantized_query=True,
            ),
        )
        return replace(
            context,
            execution_plan=None,
            peel_boundary=launch.peel_boundary,
            wgp_mode=launch.wgp_mode,
        )

    def launch_quantized_into(
        self,
        context: PreparedContextOperands,
        query: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Launch pre-quantized AMD dense Piper into caller-owned BHSD output storage."""
        return launch_quantized_into(context, query, output, sinks=sinks)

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
