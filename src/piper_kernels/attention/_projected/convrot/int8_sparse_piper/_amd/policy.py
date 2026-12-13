"""Validated ROCm fused sparse projection and output integrations on RDNA4."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat

from ..._amd import _isa as amd_isa
from ..._amd._isa import (
    GLUON_ACCUMULATOR_SEED,
    GLUON_ACCUMULATOR_SEED_MIN_K,
    GLUON_BLOCK_K,
    GLUON_BLOCK_M,
    GLUON_GROUP_M,
    GLUON_NUM_WARPS,
    GLUON_ROTARY_DIMS,
    TILE_ROWS,
    supports_head_dim,
)
from ..._launch import ProjectionExecutionPlan
from ..._launch import ProjectionOperation as ProjectionOperation  # noqa: PLC0414


@dataclass(frozen=True, slots=True)
class AmdExecutionPlan(ProjectionExecutionPlan):
    """Complete implementation and launch choices for one RDNA4 sparse projection."""

    kernel: Literal["gluon", "triton"] = "triton"

    @property
    def uses_gluon(self) -> bool:
        return self.kernel == "gluon"


_QK_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=TILE_ROWS,
    block_k=64,
    heads_per_program=1,
    num_warps=4,
    num_stages=2,
    group_m=8,
    lds_only_fences=True,
    kernel="triton",
)
_D64_GLUON_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=GLUON_BLOCK_M,
    block_k=GLUON_BLOCK_K,
    heads_per_program=2,
    num_warps=GLUON_NUM_WARPS,
    num_stages=2,
    group_m=GLUON_GROUP_M,
    lds_only_fences=True,
    kernel="gluon",
)
_D128_GLUON_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=GLUON_BLOCK_M,
    block_k=GLUON_BLOCK_K,
    heads_per_program=1,
    num_warps=GLUON_NUM_WARPS,
    num_stages=2,
    group_m=GLUON_GROUP_M,
    lds_only_fences=True,
    kernel="gluon",
)
_D64_VALUE_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=2 * TILE_ROWS,
    block_k=64,
    heads_per_program=2,
    num_warps=8,
    num_stages=2,
    group_m=8,
    lds_only_fences=True,
    kernel="triton",
)
_D128_VALUE_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=2 * TILE_ROWS,
    block_k=64,
    heads_per_program=1,
    num_warps=8,
    num_stages=2,
    group_m=8,
    lds_only_fences=True,
    kernel="triton",
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Match validated RDNA4 HIP targets on Linux and Windows."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def supports_gluon(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int,
    heads: int,
    rotary_dim: int = 0,
    operands_aligned: bool = True,
    value_format: ValueFormat = ValueFormat.AMD_WMMA,
) -> bool:
    """Return whether RDNA4's 128x128 4x2 Gluon kernels cover these sparse operands."""
    if operation == "value" and value_format is not ValueFormat.AMD_WMMA:
        return False
    return amd_isa.supports_gluon(
        operation,
        head_dim=head_dim,
        input_features=input_features,
        heads=heads,
        rotary_dim=rotary_dim,
        operands_aligned=operands_aligned,
    )


def select_execution_plan(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int | None = None,
    heads: int | None = None,
    rotary_dim: int = 0,
    operands_aligned: bool = False,
    value_format: ValueFormat = ValueFormat.AMD_WMMA,
) -> AmdExecutionPlan:
    """Select RDNA4 Gluon kernels when supported, falling back to Triton schedules otherwise."""
    if (
        input_features is not None
        and heads is not None
        and supports_gluon(
            operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=operands_aligned,
            value_format=value_format,
        )
    ):
        return _D64_GLUON_EXECUTION_PLAN if head_dim == 64 else _D128_GLUON_EXECUTION_PLAN
    if operation != "value":
        return _QK_EXECUTION_PLAN
    return _D64_VALUE_EXECUTION_PLAN if head_dim == 64 else _D128_VALUE_EXECUTION_PLAN


__all__ = [
    "GLUON_ACCUMULATOR_SEED",
    "GLUON_ACCUMULATOR_SEED_MIN_K",
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_GROUP_M",
    "GLUON_NUM_WARPS",
    "GLUON_ROTARY_DIMS",
    "_D64_GLUON_EXECUTION_PLAN",
    "_D64_VALUE_EXECUTION_PLAN",
    "_D128_GLUON_EXECUTION_PLAN",
    "_D128_VALUE_EXECUTION_PLAN",
    "_QK_EXECUTION_PLAN",
    "AmdExecutionPlan",
    "ProjectionOperation",
    "select_execution_plan",
    "supports_gluon",
    "supports_head_dim",
    "supports_target",
]
