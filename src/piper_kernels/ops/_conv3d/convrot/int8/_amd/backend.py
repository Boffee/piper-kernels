"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to shared contracts."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
    tile_count,
)
from .tuning import (
    AmdArchTuning,
    accumulator_seed,
    match_convolution_config,
    match_preparation_config,
    resolve_arch_tuning,
)
from .tuning import supports_target as _tuning_supports_target


class AmdBackend:
    """1-shot AMD RDNA4 Conv3D planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Return whether the AMD RDNA4 ConvRot INT8 Conv3D planner supports ``target``."""
        return _tuning_supports_target(target)

    def select_preparation_plan(
        self, target: AcceleratorTarget, *, channels: int
    ) -> PreparationPlan:
        """Bound the FP32 rotation tile independently of the convolution output width."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")
        cfg = match_preparation_config(arch, channels=channels)
        return PreparationPlan(block_m=cfg.block_m, num_warps=cfg.num_warps)

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        inputs: Conv3dPlanInputs,
        *,
        convolution_plan: ConvolutionPlan | None = None,
    ) -> ConvolutionExecutionPlan:
        """Resolve AMD RDNA4 preparation, convolution, and accumulator-seed execution choices."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")
        prep_cfg = match_preparation_config(arch, channels=inputs.channels)
        if convolution_plan is None:
            conv_cfg = match_convolution_config(
                arch, rows=inputs.output_rows, outputs=inputs.outputs
            )
            conv_plan = ConvolutionPlan(
                block_m=conv_cfg.block_m,
                block_n=conv_cfg.block_n,
                block_k=conv_cfg.block_k,
                num_warps=conv_cfg.num_warps,
                num_stages=conv_cfg.num_stages,
            )
        else:
            conv_plan = convolution_plan
        return ConvolutionExecutionPlan(
            preparation=PreparationPlan(block_m=prep_cfg.block_m, num_warps=prep_cfg.num_warps),
            convolution=conv_plan,
            use_weight_descriptor=False,
            lds_only_fences=arch.convolution.lds_only_fences,
            accumulator_seed=accumulator_seed(
                arch,
                27 * inputs.channels,
                tile_count(
                    inputs.output_rows, inputs.outputs, conv_plan.block_m, conv_plan.block_n
                ),
            ),
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-target or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdBackend",
    "make_backend",
]
