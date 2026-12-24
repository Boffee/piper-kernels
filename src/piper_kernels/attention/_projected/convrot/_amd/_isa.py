"""Fixed RDNA4 Gluon projection fragment constants and operand eligibility."""

from __future__ import annotations

from .._launch import ProjectionOperation

TILE_ROWS = 64
GLUON_BLOCK_M = 2 * TILE_ROWS
GLUON_BLOCK_N = 128
GLUON_BLOCK_K = 64
GLUON_NUM_WARPS = 8
GLUON_NUM_STAGES = 2
GLUON_GROUP_M = 8
GLUON_ROTARY_DIMS: dict[int, tuple[int, ...]] = {
    64: (0, 32, 48, 64),
    128: (0, 32, 64, 96, 128),
}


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
    heads_per_program = GLUON_BLOCK_N // head_dim
    if heads <= 0 or heads % heads_per_program != 0:
        return False
    if operation == "value":
        return True
    return rotary_dim in GLUON_ROTARY_DIMS[head_dim]


__all__ = [
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_BLOCK_N",
    "GLUON_GROUP_M",
    "GLUON_NUM_STAGES",
    "GLUON_NUM_WARPS",
    "GLUON_ROTARY_DIMS",
    "TILE_ROWS",
    "supports_gluon",
]
