"""Triton-free launch schedules and W8A8 scratch budgets for ConvRot Trellis linear."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import policy as amd_policy
from ._nvidia import policy as nvidia_policy
from .contracts import (
    MAX_MULTI_GEMV_PROJS,
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_GEMV_MAX_SPLITK_ROWS,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_MIN_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    GluonW8A8Launch,
    TrellisMultiGemvSlots,
    default_w8a8_scratch_budget,
    prepare_gluon_w8a8_launch,
    select_generic_split_k,
    w8a8_chunk_rows,
)


def w8a8_scratch_budget(
    target: AcceleratorTarget,
    rows: int,
    in_features: int,
    out_features: int | None = None,
) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching target cache capacity."""
    if target.is_nvidia_cuda:
        return nvidia_policy.w8a8_scratch_budget(target, rows, in_features, out_features)
    if target.is_amd_hip:
        return amd_policy.w8a8_scratch_budget(target, rows, in_features)
    return default_w8a8_scratch_budget(rows)


__all__ = [
    "MAX_MULTI_GEMV_PROJS",
    "TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_GEMV_MAX_SPLITK_ROWS",
    "TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_LARGE_SCRATCH_MIN_ROWS",
    "TRELLIS_SPLITK_MIN_WEIGHT_BYTES",
    "GluonW8A8Launch",
    "TrellisMultiGemvSlots",
    "default_w8a8_scratch_budget",
    "prepare_gluon_w8a8_launch",
    "select_generic_split_k",
    "w8a8_chunk_rows",
    "w8a8_scratch_budget",
]
