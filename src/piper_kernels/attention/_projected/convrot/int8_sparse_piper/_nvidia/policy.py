"""NVIDIA target support and resolved sparse Q/K/V projection choices."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS

from ..._launch import ProjectionExecutionPlan
from ..._launch import ProjectionOperation as ProjectionOperation  # noqa: PLC0414
from ..._nvidia import _isa as nvidia_isa


@dataclass(frozen=True, slots=True)
class NvidiaExecutionPlan(ProjectionExecutionPlan):
    """Complete implementation and launch choices for one NVIDIA sparse projection."""

    kernel: Literal["gluon_async_copy", "gluon_tma", "triton"] = "triton"

    @property
    def uses_gluon(self) -> bool:
        return self.kernel in ("gluon_async_copy", "gluon_tma")


_SM8X_TRITON_EXECUTION_PLAN = NvidiaExecutionPlan(
    block_m=64,
    block_k=128,
    heads_per_program=1,
    num_warps=4,
    num_stages=3,
    group_m=8,
    round_rsqrt_to_nearest=True,
    value_mean_block_n=32,
)
_SM120_QUERY_EXECUTION_PLAN = NvidiaExecutionPlan(
    block_m=TILE_ROWS,
    block_k=128,
    heads_per_program=2,
    num_warps=8,
    num_stages=3,
    round_rsqrt_to_nearest=True,
)
_SM120_CONTEXT_EXECUTION_PLAN = replace(_SM120_QUERY_EXECUTION_PLAN, block_m=2 * TILE_ROWS)
_GLUON_ASYNC_COPY_EXECUTION_PLAN = NvidiaExecutionPlan(
    block_m=nvidia_isa.GLUON_BLOCK_M,
    block_k=nvidia_isa.GLUON_BLOCK_K,
    heads_per_program=1,
    num_warps=nvidia_isa.GLUON_NUM_WARPS,
    num_stages=nvidia_isa.GLUON_NUM_STAGES,
    round_rsqrt_to_nearest=True,
    value_mean_block_n=32,
    kernel="gluon_async_copy",
)
_GLUON_TMA_EXECUTION_PLAN = replace(_GLUON_ASYNC_COPY_EXECUTION_PLAN, kernel="gluon_tma")


def supports_target(target: AcceleratorTarget) -> bool:
    """Match the native sparse Piper attention targets: NVIDIA SM8x and SM12x."""
    return target.supports_uint8_int8_mma


def select_execution_plan(
    target: AcceleratorTarget,
    *,
    operation: ProjectionOperation,
    input_features: int,
    head_dim: int,
    rotary_dim: int = 0,
    operands_aligned: bool,
) -> NvidiaExecutionPlan:
    """Resolve target, operation, and operand metadata into complete launch choices.

    Every supported target projects the operands that the Gluon kernels cover with
    them, and other operands with its own Triton schedule.
    """
    if not supports_target(target):
        raise ValueError(f"Sparse projections have no NVIDIA policy for {target}")
    # On an RTX 5090 across 193-110K tokens, 8-56 heads, and K64-aligned widths up to
    # 6144, TMA operand loads project Q/K/V up to 17% faster than cp.async (7-10%
    # faster at 110K x 56 x 5376), while Gluon beats SM120's Triton schedules cleanly.
    if nvidia_isa.supports_gluon(
        operation,
        input_features=input_features,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        operands_aligned=operands_aligned,
    ):
        return _GLUON_TMA_EXECUTION_PLAN if target.is_sm12x else _GLUON_ASYNC_COPY_EXECUTION_PLAN
    if target.is_sm12x:
        return (
            _SM120_QUERY_EXECUTION_PLAN if operation == "query" else _SM120_CONTEXT_EXECUTION_PLAN
        )
    return _SM8X_TRITON_EXECUTION_PLAN


__all__ = [
    "NvidiaExecutionPlan",
    "ProjectionOperation",
    "select_execution_plan",
    "supports_target",
]
