"""AMD RDNA4 (gfx1201) INT8 accumulator zero-crossing seed helpers."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

GFX1201_INT8_ACCUMULATOR_SEED = 0x155555
GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION = 4096
# Two output workgroups per WGP on 32-WGP gfx1201.
GFX1201_MIN_FULL_GRID_TILES = 64


def gfx1201_int8_accumulator_seed(
    target: AcceleratorTarget, reduction_width: int, output_tiles: int
) -> int:
    """Return the ``0x155555`` zero-crossing seed for long INT8 reductions on gfx1201.

    For reductions of 4,096+ INT8 elements across a full grid (>= 64 output tiles) on
    ``gfx1201``, seeding INT32 accumulators with ``0x155555`` centers partial sums away
    from the signed zero crossing, sustaining higher matrix clock frequency on a stock
    RX 9070 XT. Kernels subtract the seed in INT32 before scaling; each INT8 product
    contributes at most ``128 * 128``, bounding the overflow-safe reduction width.
    """
    seed = GFX1201_INT8_ACCUMULATOR_SEED
    if (
        target.backend == "hip"
        and target.architecture == "gfx1201"
        and output_tiles >= GFX1201_MIN_FULL_GRID_TILES
        and GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION
        <= reduction_width
        <= (2**31 - 1 - seed) // (128 * 128)
    ):
        return seed
    return 0


__all__ = [
    "GFX1201_INT8_ACCUMULATOR_SEED",
    "GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION",
    "GFX1201_MIN_FULL_GRID_TILES",
    "gfx1201_int8_accumulator_seed",
]
