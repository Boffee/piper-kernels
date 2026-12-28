"""NVIDIA 1-shot V2 planner backend bridging ``tuning.json`` to recurrent launch plans."""

from __future__ import annotations

from dataclasses import replace

from piper_kernels._triton.targets import (
    NVIDIA_SM_REGFILE_WORDS,
    WARP_SIZE,
    AcceleratorTarget,
    nvidia_single_cta_maxnreg,
    resolve_compute_unit_count,
)

from .._planning import build_conv1d_plan, build_gdn_chunk_plan, build_gdn_recurrent_plan
from ..contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)
from .tuning import NvidiaArchTuning, resolve_arch_tuning

_NVIDIA_MIN_RECURRENT_BLOCK_V = 16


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
        *,
        num_sms: int = 0,
    ) -> CausalConv1dPlan:
        """Resolve ``causal_conv1d`` occupancy-clamped channel tile and warp schedule."""
        arch = self._resolve_arch(target)
        return build_conv1d_plan(
            arch.conv1d_step,
            arch.conv1d_prefill,
            inputs,
            eff_cus=resolve_compute_unit_count(target, num_sms),
        )

    def plan_gdn_recurrent(
        self,
        target: AcceleratorTarget,
        inputs: GdnRecurrentInputs,
        *,
        num_sms: int = 0,
    ) -> GdnRecurrentPlan:
        """Resolve zero-spill recurrent GDN decode schedule for ``target``."""
        arch = self._resolve_arch(target)
        eff_cus = resolve_compute_unit_count(target, num_sms)
        plan = build_gdn_recurrent_plan(
            arch.gdn_recurrent,
            inputs,
            eff_cus=eff_cus,
            min_block_v=_NVIDIA_MIN_RECURRENT_BLOCK_V,
            lds_only_fences=False,
        )
        # When the entire grid already fits concurrently at 128 regs/thread (16 warps/SM),
        # lift ptxas's occupancy throttling so low-batch decode/verify keeps full single-CTA ILP.
        total_ctas = max(1, inputs.parallel_heads) * (
            (max(1, inputs.d_v) + plan.block_v - 1) // plan.block_v
        )
        warps_per_sm_at_128r = NVIDIA_SM_REGFILE_WORDS // (128 * WARP_SIZE)
        maxnreg = (
            nvidia_single_cta_maxnreg(plan.num_warps)
            if total_ctas * plan.num_warps <= warps_per_sm_at_128r * eff_cus
            else None
        )
        return replace(plan, maxnreg=maxnreg, use_pdl=target.supports_pdl)

    def plan_gdn_chunk(
        self,
        target: AcceleratorTarget,
        inputs: GdnChunkInputs,
    ) -> GdnChunkPlan:
        """Resolve zero-spill chunked GDN prefill schedule for ``target``."""
        arch = self._resolve_arch(target)
        return build_gdn_chunk_plan(
            arch.gdn_chunk_wy,
            arch.gdn_chunk_scan,
            arch.gdn_chunk_output,
            inputs,
            lds_only_fences=False,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaRecurrentBackend:
    """Construct an NVIDIA recurrent planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaRecurrentBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaRecurrentBackend", "make_backend"]
