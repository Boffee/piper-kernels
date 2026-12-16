"""NVIDIA 1-shot planner backend bridging ``tuning.json`` to recurrent launch plans."""

from __future__ import annotations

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
    NvidiaArchTuning,
    match_gdn_recurrent_config,
    next_pow2,
    resolve_arch_tuning,
)


class NvidiaRecurrentBackend:
    """1-shot NVIDIA recurrent planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"recurrent ops have no NVIDIA tuning for {target}")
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
        """Resolve zero-spill recurrent GDN decode schedule for ``target``."""
        arch = self._resolve_arch(target)
        cfg = match_gdn_recurrent_config(
            arch.gdn_recurrent.rules,
            block_k=inputs.block_k,
            seq_len=inputs.seq_len,
        )
        rms_max = arch.gdn_recurrent.rms_norm_max_d_v
        if (
            cfg.prefer_full_rms_norm
            and inputs.has_rms_norm
            and inputs.block_k <= 64
            and 0 < inputs.d_v <= rms_max
        ):
            full_v = max(16, next_pow2(inputs.d_v))
            return GdnRecurrentPlan(
                block_v=full_v,
                num_warps=8 if full_v > 32 else 2,
                lds_only_fences=False,
            )
        split_v_norm = cfg.fuse_norm_split_v and inputs.has_rms_norm and 0 < inputs.d_v <= 256
        if (
            cfg.wide_v_verify_or_many_heads
            and not inputs.has_pending
            and inputs.d_v >= 64
            and (not inputs.commit or (inputs.total_heads >= 48 and inputs.state_contiguous))
        ):
            return GdnRecurrentPlan(
                block_v=32,
                num_warps=2,
                lds_only_fences=False,
                fuse_norm_split_v=split_v_norm,
            )
        return GdnRecurrentPlan(
            block_v=cfg.block_v,
            num_warps=cfg.num_warps,
            lds_only_fences=False,
            fuse_norm_split_v=split_v_norm,
        )

    def plan_gdn_chunk(
        self,
        target: AcceleratorTarget,
        inputs: GdnChunkInputs,
    ) -> GdnChunkPlan:
        """Resolve zero-spill chunked GDN prefill schedule for ``target``."""
        arch = self._resolve_arch(target)
        return build_gdn_chunk_plan(arch.gdn_chunk.rules, inputs, lds_only_fences=False)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaRecurrentBackend:
    """Construct an NVIDIA recurrent planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaRecurrentBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaRecurrentBackend", "make_backend"]
