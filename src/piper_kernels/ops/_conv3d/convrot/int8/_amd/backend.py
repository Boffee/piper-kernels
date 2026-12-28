"""Pure AMD RDNA4 1-shot planner backend bridging ``tuning.py`` to ``dispatch.py``."""

from __future__ import annotations

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import select_tile

from ..contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
    tile_count,
)
from .tuning import AmdArchTuning, resolve_arch_tuning


class AmdBackend:
    """1-shot AMD RDNA4 Conv3D planner bound to ``tuning.json``."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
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
        """Resolve RDNA4 preparation, convolution, LDS-fence, and accumulator-seed plans."""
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
        output_tiles = tile_count(
            inputs.output_rows,
            inputs.outputs,
            convolution_plan.block_m,
            convolution_plan.block_n,
        )
        return ConvolutionExecutionPlan(
            preparation=PreparationPlan(block_m=prep_cfg.block_size, num_warps=prep_cfg.num_warps),
            convolution=convolution_plan,
            lds_only_fences=True,
            accumulator_seed=gfx1201_int8_accumulator_seed(
                target, 27 * inputs.channels, output_tiles
            ),
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Create an AMD RDNA4 Conv3D planner optionally pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
