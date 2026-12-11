"""NVIDIA SM8x/SM12x 1-shot planner backend bridging ``tuning.json`` to shared contracts."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
)
from .tuning import (
    NvidiaArchTuning,
    match_convolution_config,
    match_preparation_config,
    resolve_arch_tuning,
    use_weight_descriptor,
)
from .tuning import supports_target as _tuning_supports_target


class NvidiaBackend:
    """1-shot NVIDIA Conv3D planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        if self._arch is not None:
            return self._arch if _tuning_supports_target(target) else None
        return resolve_arch_tuning(target)

    def supports_target(self, target: AcceleratorTarget) -> bool:
        """Return whether the NVIDIA ConvRot INT8 Conv3D planner supports ``target``."""
        return _tuning_supports_target(target)

    def select_preparation_plan(
        self,
        target: AcceleratorTarget,
        *,
        channels: int,
        input_rows: int,
        group_norm: bool,
    ) -> PreparationPlan:
        """Resolve the NVIDIA preparation tile and warp count for one input shape."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")
        cfg = match_preparation_config(
            arch, channels=channels, rows=input_rows, group_norm=group_norm
        )
        return PreparationPlan(block_m=cfg.block_m, num_warps=cfg.num_warps)

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        inputs: Conv3dPlanInputs,
        *,
        convolution_plan: ConvolutionPlan | None = None,
    ) -> ConvolutionExecutionPlan:
        """Resolve NVIDIA preparation, convolution, and weight-descriptor execution choices."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"ConvRot INT8 Conv3D execution has no optimized tuning for {target}")
        prep_cfg = match_preparation_config(
            arch,
            channels=inputs.channels,
            rows=inputs.input_rows,
            group_norm=inputs.group_norm,
        )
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
            use_weight_descriptor=use_weight_descriptor(
                arch,
                channels=inputs.channels,
                outputs=inputs.outputs,
                height=inputs.output_height,
                block_n=conv_plan.block_n,
                aligned=inputs.weight_aligned,
            ),
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaBackend",
    "make_backend",
]
