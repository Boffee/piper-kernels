"""RDNA4 target support and resolved dense Q/K/V projection choices."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from ..._amd import _isa as amd_isa
from ..._amd._isa import (
    GLUON_BLOCK_K,
    GLUON_BLOCK_M,
    GLUON_GROUP_M,
    GLUON_NUM_WARPS,
    TILE_ROWS,
)
from ..._launch import ProjectionExecutionPlan
from ..._launch import ProjectionOperation as ProjectionOperation  # noqa: PLC0414


@dataclass(frozen=True, slots=True)
class AmdExecutionPlan(ProjectionExecutionPlan):
    """Complete implementation and launch choices for one RDNA4 dense projection."""

    kernel: Literal["gluon", "triton"] = "triton"

    @property
    def uses_gluon(self) -> bool:
        return self.kernel == "gluon"


QK_TRITON_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=TILE_ROWS,
    block_k=64,
    heads_per_program=1,
    num_warps=4,
    num_stages=2,
    group_m=8,
    lds_only_fences=True,
    kernel="triton",
)
D64_GLUON_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=GLUON_BLOCK_M,
    block_k=GLUON_BLOCK_K,
    heads_per_program=2,
    num_warps=GLUON_NUM_WARPS,
    num_stages=2,
    group_m=GLUON_GROUP_M,
    lds_only_fences=True,
    kernel="gluon",
)
D128_GLUON_EXECUTION_PLAN = AmdExecutionPlan(
    block_m=GLUON_BLOCK_M,
    block_k=GLUON_BLOCK_K,
    heads_per_program=1,
    num_warps=GLUON_NUM_WARPS,
    num_stages=2,
    group_m=GLUON_GROUP_M,
    lds_only_fences=True,
    kernel="gluon",
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Match validated RDNA4 HIP targets on Linux and Windows."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def select_execution_plan(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int | None = None,
    heads: int | None = None,
    rotary_dim: int = 0,
    operands_aligned: bool = False,
) -> AmdExecutionPlan:
    """Select RDNA4 Gluon kernels when supported, else fall back to Triton."""
    if (
        input_features is not None
        and heads is not None
        and amd_isa.supports_gluon(
            operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=operands_aligned,
        )
    ):
        return D64_GLUON_EXECUTION_PLAN if head_dim == 64 else D128_GLUON_EXECUTION_PLAN
    return QK_TRITON_EXECUTION_PLAN


__all__ = [
    "D64_GLUON_EXECUTION_PLAN",
    "D128_GLUON_EXECUTION_PLAN",
    "QK_TRITON_EXECUTION_PLAN",
    "TILE_ROWS",
    "AmdExecutionPlan",
    "ProjectionOperation",
    "select_execution_plan",
    "supports_target",
]
