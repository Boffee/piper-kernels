"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to recurrent launch plans."""

from __future__ import annotations

from dataclasses import replace

from piper_kernels._triton.targets import AcceleratorTarget

from .._planning import build_conv1d_plan, build_gdn_chunk_plan
from ..contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)
from .tuning import (
    AmdArchTuning,
    match_gdn_recurrent_config,
    next_pow2,
    resolve_arch_tuning,
)


class AmdRecurrentBackend:
    """1-shot AMD RDNA4 recurrent planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"recurrent ops have no AMD tuning for {target}")
        return resolved if self._arch is None else self._arch

    def plan_conv1d(
        self,
        target: AcceleratorTarget,
        inputs: CausalConv1dInputs,
    ) -> CausalConv1dPlan:
        """Resolve ``causal_conv1d`` channel tile and warp schedule for ``target``."""
        arch = self._resolve_arch(target)
        return build_conv1d_plan(arch.conv1d.rules, inputs)

    def plan_gdn_recurrent(
        self,
        target: AcceleratorTarget,
        inputs: GdnRecurrentInputs,
    ) -> GdnRecurrentPlan:
        """Resolve zero-spill RDNA4 recurrent GDN decode schedule for ``target``."""
        arch = self._resolve_arch(target)
        cfg = match_gdn_recurrent_config(
            arch.gdn_recurrent.rules,
            block_k=inputs.block_k,
            seq_len=inputs.seq_len,
        )
        rms_max = arch.gdn_recurrent.rms_norm_max_d_v
        if inputs.block_k <= 64:
            if cfg.prefer_full_rms_norm and inputs.has_rms_norm and 0 < inputs.d_v <= rms_max:
                full_v = max(16, next_pow2(inputs.d_v))
                num_warps = 8 if full_v > 64 else (4 if full_v > 32 else 2)
                return GdnRecurrentPlan(block_v=full_v, num_warps=num_warps, lds_only_fences=True)
            return GdnRecurrentPlan(
                block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True
            )
        if inputs.block_k <= 128:
            if inputs.has_rms_norm and 0 < inputs.d_v <= rms_max:
                if inputs.d_v <= 64 or cfg.prefer_full_rms_norm:
                    full_v = max(16, next_pow2(inputs.d_v))
                    return GdnRecurrentPlan(
                        block_v=full_v,
                        num_warps=16 if full_v > 64 else 8,
                        lds_only_fences=True,
                    )
                if cfg.fuse_norm_split_v:
                    return GdnRecurrentPlan(
                        block_v=32,
                        num_warps=4,
                        lds_only_fences=True,
                        fuse_norm_split_v=True,
                    )
            return GdnRecurrentPlan(
                block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True
            )
        return GdnRecurrentPlan(block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True)

    def plan_gdn_chunk(
        self,
        target: AcceleratorTarget,
        inputs: GdnChunkInputs,
    ) -> GdnChunkPlan:
        """Resolve zero-spill RDNA4 chunked GDN prefill schedule for ``target``."""
        arch = self._resolve_arch(target)
        plan = build_gdn_chunk_plan(arch.gdn_chunk.rules, inputs, lds_only_fences=True)
        # Multi-step WY and output loops carry per-step pointers/decay alongside wide tiles;
        # use 8 warps on wide tiles so RDNA4 stays zero-spill without changing n_h=1 tuning.
        if inputs.is_multi_step:
            wy_warps = max(plan.wy_warps, 8) if plan.wy_block_d >= 128 else plan.wy_warps
            out_warps = max(plan.out_warps, 8) if plan.out_block_v >= 64 else plan.out_warps
            if wy_warps != plan.wy_warps or out_warps != plan.out_warps:
                return replace(plan, wy_warps=wy_warps, out_warps=out_warps)
        return plan


def make_backend(arch: AmdArchTuning | None = None) -> AmdRecurrentBackend:
    """Construct an AMD RDNA4 recurrent planner bound to ``arch`` or ``tuning.json``."""
    return AmdRecurrentBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdRecurrentBackend", "make_backend"]
