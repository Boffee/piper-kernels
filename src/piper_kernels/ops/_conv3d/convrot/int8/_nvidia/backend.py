"""Pure NVIDIA SM8x/SM12x 1-shot planner backend bridging ``tuning.py`` to ``dispatch.py``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels._tuning import select_tile

from ..contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
)
from .tuning import NvidiaArchTuning, resolve_arch_tuning


class NvidiaBackend:
    """1-shot NVIDIA SM8x/SM12x Conv3D planner bound to ``tuning.json``."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")
        return resolved if self._arch is None else self._arch

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        inputs: Conv3dPlanInputs,
        *,
        convolution_plan: ConvolutionPlan | None = None,
    ) -> ConvolutionExecutionPlan:
        """Resolve preparation and convolution launch plans once before launch."""
        arch = self._resolve_arch(target)
        prep_cfg = arch.preparation
        if convolution_plan is None:
            num_mps = resolve_multiprocessor_count(target, inputs.num_multiprocessors)
            conv_cfg = select_tile(
                arch.convolution,
                rows=inputs.output_rows,
                cols=inputs.outputs,
                num_multiprocessors=num_mps,
            )
            convolution_plan = ConvolutionPlan(
                block_m=conv_cfg.block_m,
                block_n=conv_cfg.block_n,
                block_k=conv_cfg.block_k,
                num_warps=conv_cfg.num_warps,
                num_stages=conv_cfg.num_stages,
            )
        return ConvolutionExecutionPlan(
            preparation=PreparationPlan(block_m=prep_cfg.block_size, num_warps=prep_cfg.num_warps),
            convolution=convolution_plan,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Create an NVIDIA Conv3D planner optionally pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
