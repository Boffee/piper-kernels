"""Shared Triton-free launch contracts, operands, and shape helpers for ConvRot INT8 Conv3D."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset({"preparation", "convolution"})

type Padding = tuple[int, int, int, int, int, int]


def _validate_positive_ints(obj: PreparationPlan | ConvolutionPlan, label: str) -> None:
    for field_info in fields(obj):
        value = getattr(obj, field_info.name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} {field_info.name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class Conv3dPlanInputs:
    """Pure-CPU workload geometry and alignment facts for 1-shot Conv3D backend planning."""

    channels: int
    outputs: int
    input_rows: int
    output_rows: int
    output_height: int
    weight_aligned: bool
    group_norm: bool

    @classmethod
    def from_shapes(
        cls,
        input_shape: Sequence[int],
        outputs: int,
        stride: Sequence[int],
        padding: Padding,
        *,
        weight_aligned: bool,
        group_norm: bool,
    ) -> Conv3dPlanInputs:
        """Build planner inputs from NCTHW input shape, output channels, stride, and padding."""
        batch, channels, frames, height, width = input_shape
        shape = output_shape(input_shape, outputs, stride, padding)
        return cls(
            channels=channels,
            outputs=outputs,
            input_rows=batch * frames * height * width,
            output_rows=batch * math.prod(shape[2:]),
            output_height=shape[3],
            weight_aligned=weight_aligned,
            group_norm=group_norm,
        )


@dataclass(frozen=True, slots=True)
class Conv3dOperands:
    """Validated runtime tensor operands and geometry for one ConvRot INT8 Conv3D launch."""

    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    input_scale: torch.Tensor
    stride: tuple[int, int, int]
    padding: Padding
    spatial_reflection: bool
    residual: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PreparationPlan:
    """Rotation/quantization tile and warp count."""

    block_m: int
    num_warps: int

    def __post_init__(self) -> None:
        _validate_positive_ints(self, "ConvRot INT8 Conv3D preparation")


@dataclass(frozen=True, slots=True)
class ConvolutionPlan:
    """Complete immutable convolution tile and launch choices."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int

    def __post_init__(self) -> None:
        _validate_positive_ints(self, "ConvRot INT8 Conv3D convolution")


@dataclass(frozen=True, slots=True)
class ConvolutionExecutionPlan:
    """Concrete preparation, convolution, and weight-load choices for one operation."""

    preparation: PreparationPlan
    convolution: ConvolutionPlan
    use_weight_descriptor: bool
    # Fence only LDS at barriers; an RDNA workaround in _triton.amd_compiler_workarounds.
    lds_only_fences: bool = False
    accumulator_seed: int = 0


class Int8Conv3dBackend(Protocol):
    """1-shot vendor planner protocol bridged by ``dispatch.py``."""

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        inputs: Conv3dPlanInputs,
        *,
        convolution_plan: ConvolutionPlan | None = None,
    ) -> ConvolutionExecutionPlan: ...


def tile_count(rows: int, outputs: int, block_m: int, block_n: int) -> int:
    """Return the grid tile count for ``(rows, outputs)`` at ``(block_m, block_n)``."""
    return ((rows + block_m - 1) // block_m) * ((outputs + block_n - 1) // block_n)


def output_shape(
    input_shape: Sequence[int],
    output_channels: int,
    stride: Sequence[int],
    padding: Padding,
) -> tuple[int, int, int, int, int]:
    """Compute the NCTHW output shape for a 3x3x3 convolution with F.pad-order padding."""
    batch, _, frames, height, width = input_shape
    return (
        batch,
        output_channels,
        (frames + padding[4] + padding[5] - 3) // stride[0] + 1,
        (height + padding[2] + padding[3] - 3) // stride[1] + 1,
        (width + padding[0] + padding[1] - 3) // stride[2] + 1,
    )


__all__ = [
    "SHARED_STAGES",
    "Conv3dOperands",
    "Conv3dPlanInputs",
    "ConvolutionExecutionPlan",
    "ConvolutionPlan",
    "Int8Conv3dBackend",
    "Padding",
    "PreparationPlan",
    "output_shape",
    "tile_count",
]
