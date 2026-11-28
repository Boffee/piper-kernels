"""AMD RDNA4 Trellis A16 GEMV launch schedules and W8A8 scratch budgets."""

from __future__ import annotations

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from .._policy import (
    TRELLIS_DEFAULT_GEMV_MAX_ROWS,
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TrellisLinearSchedule,
    default_w8a8_scratch_budget,
    select_default_schedule,
    select_generic_split_k,
    trellis_block_m,
)

_RDNA4_GEMV_MAX_ROWS = 8
_RDNA4_LARGE_SCRATCH_MIN_ROWS = 256
_RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES = 8192


def gemv_max_rows(target: AcceleratorTarget) -> int:
    """Return the small-batch continuous Trellis A16 row cutoff for AMD ``target``."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return _RDNA4_GEMV_MAX_ROWS
    return TRELLIS_DEFAULT_GEMV_MAX_ROWS


def w8a8_scratch_budget(target: AcceleratorTarget, rows: int, in_features: int) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching AMD cache capacity."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        # gfx1201 carries 64 MB Infinity Cache (use 64 MiB for wide-K prefill); gfx1200 has 32 MB.
        use_large = (
            target.is_hip_architecture("gfx1201")
            and rows >= _RDNA4_LARGE_SCRATCH_MIN_ROWS
            and in_features > _RDNA4_LARGE_SCRATCH_MIN_IN_FEATURES
        )
        return (
            TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
            if use_large
            else TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
        )
    return default_w8a8_scratch_budget(rows)


def select_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    """Resolve the AMD Trellis A16 GEMV schedule for ``target`` and workload dimensions."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return select_default_schedule(
            num_sms, rows, out_features, blocks_per_row, weight_bytes, use_dp4a=False
        )
    block_m = trellis_block_m(rows)
    block_n = 2 if block_m >= 2 else 1
    split_k = select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m, block_n=block_n
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=2 if block_m >= 8 else 1,
        split_k=split_k,
        unroll_k=1,
        use_dp4a=False,
        block_n=block_n,
        use_sad_u8=True,
        split_x_loads=True,
    )


__all__ = ["gemv_max_rows", "select_schedule", "w8a8_scratch_budget"]
