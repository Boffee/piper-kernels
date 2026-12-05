"""Triton-free launch schedules and W8A8 scratch budgets for ConvRot Trellis linear."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import select_split_k

if TYPE_CHECKING:
    import torch

MAX_MULTI_GEMV_PROJS = 4
TRELLIS_GEMV_MAX_SPLITK_ROWS = 8
TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES = 64 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_MIN_ROWS = 1024
TRELLIS_SPLITK_MIN_WEIGHT_BYTES = 2 * 1024 * 1024
_TRELLIS_SPLITK_MAX = 8


def select_generic_split_k(
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
    block_m: int,
    *,
    block_n: int = 1,
) -> int:
    """Compute generic Split-K factor for bounded small-batch Trellis GEMV."""
    if rows > TRELLIS_GEMV_MAX_SPLITK_ROWS:
        return 1
    output_tiles = ((out_features + block_n - 1) // block_n) * ((rows + block_m - 1) // block_m)
    return select_split_k(
        num_sms,
        output_tiles=output_tiles,
        k_tiles=blocks_per_row,
        weight_bytes=weight_bytes,
        min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
        max_split_k=_TRELLIS_SPLITK_MAX,
        cta_multiplier=4,
        min_k_tiles=4,
        min_tiles_per_split=2,
    )


def default_w8a8_scratch_budget(rows: int) -> int:
    """Return default bounded INT8 scratch decode budget for ``rows``."""
    return (
        TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        if rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS
        else TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
    )


def w8a8_chunk_rows(budget: int, out_features: int, in_features: int) -> int:
    """Resolve aligned W8A8 output-row chunk height for ``budget``."""
    raw = max(1, budget // in_features)
    align = 256 if raw >= 256 else 128
    if raw < out_features and raw >= align:
        return (raw // align) * align
    return min(out_features, raw)


def w8a8_scratch_budget(
    target: AcceleratorTarget,
    rows: int,
    in_features: int,
    out_features: int | None = None,
) -> int:
    """Return bounded Trellis W8A8 INT8 scratch decode budget matching target cache capacity."""
    if target.is_nvidia_cuda:
        from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

        return nvidia_policy.w8a8_scratch_budget(target, rows, in_features, out_features)
    if target.is_amd_hip:
        from ._amd import policy as amd_policy  # noqa: PLC0415

        return amd_policy.w8a8_scratch_budget(target, rows, in_features)
    return default_w8a8_scratch_budget(rows)


@dataclass(frozen=True, slots=True)
class GluonW8A8Launch:
    """Validated shared launch geometry and trellis metadata for Gluon W8A8 kernels."""

    m: int
    n: int
    k: int
    blocks_per_row: int
    block_size: int
    m_tiles: int
    n_tiles: int
    has_bias: bool


def prepare_gluon_w8a8_launch(
    *,
    m: int,
    n: int,
    k: int,
    blocks_per_row: int,
    block_size: int,
    block_m: int,
    block_n: int,
    has_bias: bool,
) -> GluonW8A8Launch:
    """Resolve shared grid geometry for vendor Gluon W8A8 launch."""
    return GluonW8A8Launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        m_tiles=(m + block_m - 1) // block_m,
        n_tiles=(n + block_n - 1) // block_n,
        has_bias=has_bias,
    )


@dataclass(frozen=True, slots=True)
class TrellisMultiGemvSlots:
    """Validated and 4-slot-padded operands for fused vendor multi-projection W8A8 GEMV."""

    num_projs: int
    m: int
    in_features: int
    blocks_per_row: int
    block_size: int
    total_n: int
    total_stream_bytes: int
    bias_mask: int
    bitstreams: tuple[torch.Tensor, ...]
    block_scales: tuple[torch.Tensor, ...]
    scales: tuple[torch.Tensor, ...]
    row_offsets: tuple[torch.Tensor, ...]
    biases: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    ns: tuple[int, ...]
    bs_bytes: tuple[int, ...]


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
