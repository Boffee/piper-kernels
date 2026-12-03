"""NVIDIA target support and resolved dense Q/K/V projection choices."""

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._convrot_int8_projection._nvidia import policy as projection_policy
from piper_kernels.attention._convrot_int8_projection._nvidia.policy import (
    NvidiaExecutionPlan,
    ProjectionOperation,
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

PACKED_VALUE = False


def supports_target(target: AcceleratorTarget) -> bool:
    """Match the native quantized dense Piper targets: exact SM120 and SM89."""
    return target.is_cuda_capability(12, 0) or target.is_cuda_capability(8, 9)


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
    return projection_policy.select_execution_plan(
        target,
        operation=operation,
        input_features=input_features,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        operands_aligned=operands_aligned,
        triton_execution_plan=(
            _SM120_EXECUTION_PLAN
            if target.is_cuda_capability(12, 0)
            else projection_policy.SM8X_TRITON_EXECUTION_PLAN
        ),
    )
