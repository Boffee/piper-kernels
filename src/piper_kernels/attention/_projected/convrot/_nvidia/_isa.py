"""Fixed NVIDIA Gluon projection fragment constants and operand eligibility."""

from __future__ import annotations

from .._launch import ProjectionOperation

# The Gluon feature layout and register epilogues compile against this fixed tile.
HEAD_DIM = 128
GLUON_BLOCK_M = 128
GLUON_BLOCK_K = 64
GLUON_NUM_WARPS = 4
GLUON_NUM_STAGES = 3


def supports_gluon(
    operation: ProjectionOperation,
    *,
    input_features: int,
    head_dim: int,
    rotary_dim: int,
    operands_aligned: bool,
) -> bool:
    """Return whether NVIDIA's D128 Gluon projection fragments cover these operands.

    Gluon's Q/K epilogue pairs RoPE features within registers, so Q/K need rotary widths
    in multiples of 32 (including 0 for no RoPE); V has no RoPE. Whole K64 slices and
    16-byte-aligned contiguous operands keep ``cp.async`` and TMA loads valid.
    """
    return (
        head_dim == HEAD_DIM
        and input_features % GLUON_BLOCK_K == 0
        and (operation == "value" or rotary_dim % 32 == 0)
        and operands_aligned
    )


__all__ = [
    "GLUON_BLOCK_K",
    "GLUON_BLOCK_M",
    "GLUON_NUM_STAGES",
    "GLUON_NUM_WARPS",
    "HEAD_DIM",
    "supports_gluon",
]
