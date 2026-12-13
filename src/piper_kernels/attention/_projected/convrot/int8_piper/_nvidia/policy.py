"""NVIDIA target support and resolved dense Q/K/V projection choices."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from piper_kernels._triton.targets import AcceleratorTarget

from ..._launch import ProjectionExecutionPlan
from ..._launch import ProjectionOperation as ProjectionOperation  # noqa: PLC0414
from ..._nvidia import _isa as nvidia_isa


@dataclass(frozen=True, slots=True)
class NvidiaExecutionPlan(ProjectionExecutionPlan):
    """Complete implementation and launch choices for one NVIDIA dense projection."""

    kernel: Literal["gluon_async_copy", "gluon_tma", "triton"] = "triton"

    @property
    def uses_gluon(self) -> bool:
        return self.kernel in ("gluon_async_copy", "gluon_tma")


_SM89_TRITON_EXECUTION_PLAN = NvidiaExecutionPlan(
    block_m=64,
    block_k=128,
    heads_per_program=1,
    num_warps=4,
    num_stages=3,
    group_m=8,
    round_rsqrt_to_nearest=True,
    # The compact mean projection needs more CTAs than the full matrix projection.
    value_mean_block_n=32,
)
_SM120_EXECUTION_PLAN = NvidiaExecutionPlan(
    block_k=128,
    heads_per_program=2,
    num_warps=8,
    num_stages=3,
    round_rsqrt_to_nearest=True,
    # The compact mean projection needs more CTAs than the full matrix projection.
    value_mean_block_n=32,
)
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

PACKED_VALUE = False


def supports_target(target: AcceleratorTarget) -> bool:
    """Match the native quantized dense Piper targets: NVIDIA SM12x and SM89."""
    return target.is_sm12x or target.is_cuda_capability(8, 9)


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

    Both targets project the operands that the Gluon kernels cover with them, and other
    operands with their own Triton schedule.
    """
    if not supports_target(target):
        raise ValueError(f"Dense projections have no NVIDIA policy for {target}")
    # On an RTX 5090 at 1K-32K tokens, Gluon projects Q 1.25-1.41x, K 1.16-1.28x, and V
    # 1.18-1.34x faster than SM120's two-head Triton plan with cp.async, and TMA adds a
    # further 2-11% across Q/K/V.
    if nvidia_isa.supports_gluon(
        operation,
        input_features=input_features,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        operands_aligned=operands_aligned,
    ):
        return _GLUON_TMA_EXECUTION_PLAN if target.is_sm12x else _GLUON_ASYNC_COPY_EXECUTION_PLAN
    return _SM120_EXECUTION_PLAN if target.is_sm12x else _SM89_TRITON_EXECUTION_PLAN


__all__ = [
    "PACKED_VALUE",
    "NvidiaExecutionPlan",
    "ProjectionOperation",
    "select_execution_plan",
    "supports_target",
]
