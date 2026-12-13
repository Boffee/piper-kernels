"""Fixed RDNA4 Gluon projection fragment constants and operand shape eligibility."""

from __future__ import annotations

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
)

from .._launch import ProjectionOperation

TILE_ROWS = 64
QUERY_SCALE_ROWS = 32
GLUON_BLOCK_M = 2 * TILE_ROWS
GLUON_BLOCK_K = 64
GLUON_NUM_WARPS = 8
GLUON_GROUP_M = 8
GLUON_ACCUMULATOR_SEED = GFX1201_INT8_ACCUMULATOR_SEED
GLUON_ACCUMULATOR_SEED_MIN_K = GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
GLUON_ROTARY_DIMS: dict[int, tuple[int, ...]] = {
    64: (0, 32, 48, 64),
    128: (0, 32, 64, 96, 128),
}


def supports_head_dim(head_dim: int) -> bool:
    """Head widths handled by the RDNA4 projection schedules."""
    return head_dim in (64, 128)


def supports_gluon(
    operation: ProjectionOperation,
    *,
    head_dim: int,
    input_features: int,
    heads: int,
    rotary_dim: int = 0,
    operands_aligned: bool = True,
) -> bool:
    """Return whether RDNA4's 128x128 4x2 Gluon kernels cover these operands."""
    if not operands_aligned or head_dim not in (64, 128):
        return False
    if input_features < GLUON_BLOCK_K or input_features % GLUON_BLOCK_K != 0:
        return False
    heads_per_program = 128 // head_dim
    if heads <= 0 or heads % heads_per_program != 0:
        return False
    if operation == "value":
        return True
    return rotary_dim in GLUON_ROTARY_DIMS[head_dim]


__all__ = [
    "GLUON_ACCUMULATOR_SEED",
    "GLUON_ACCUMULATOR_SEED_MIN_K",
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_GROUP_M",
    "GLUON_NUM_WARPS",
    "GLUON_ROTARY_DIMS",
    "QUERY_SCALE_ROWS",
    "TILE_ROWS",
    "supports_gluon",
    "supports_head_dim",
]
