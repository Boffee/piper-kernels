"""Triton-free launch schedules and W8A8 scratch budgets for ConvRot Trellis linear."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.linear._splitk import select_split_k
from piper_kernels.trellis._layout import TrellisLayout

TRELLIS_A16_MAX_BLOCK_M = 8
TRELLIS_DEFAULT_GEMV_MAX_ROWS = 4
TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES = 64 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_MIN_ROWS = 1024
TRELLIS_SPLITK_MIN_WEIGHT_BYTES = 2 * 1024 * 1024
_TRELLIS_SPLITK_MAX = 8


@dataclass(frozen=True, slots=True)
class TrellisLinearSchedule:
    """Resolved ConvRot Trellis A16 GEMV execution schedule for one target and workload."""

    block_m: int
    num_warps: int
    split_k: int
    unroll_k: int
    use_dp4a: bool
    block_n: int = 1
    use_sad_u8: bool = False
    split_x_loads: bool = False
    num_stages: int = 1


def trellis_block_m(rows: int) -> int:
    """Return the padded GEMV row tile covering ``rows``."""
    if rows == 1:
        return 1
    if rows == 2:
        return 2
    if rows <= 4:
        return 4
    return TRELLIS_A16_MAX_BLOCK_M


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
    """Compute generic Split-K factor for bounded small-batch Trellis A16 GEMV."""
    if rows > TRELLIS_A16_MAX_BLOCK_M:
        # Large-M fallback (devices without an optimized W8A8 backend) already fills SMs on M x N.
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


def select_default_schedule(
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
    *,
    use_dp4a: bool = False,
) -> TrellisLinearSchedule:
    """Build the default conservative Trellis A16 GEMV schedule."""
    block_m = trellis_block_m(rows)
    split_k = select_generic_split_k(
        num_sms, rows, out_features, blocks_per_row, weight_bytes, block_m
    )
    return TrellisLinearSchedule(
        block_m=block_m,
        num_warps=1,
        split_k=split_k,
        unroll_k=1,
        use_dp4a=use_dp4a,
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


def select_schedule(
    target: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> TrellisLinearSchedule:
    """Resolve the Trellis A16 GEMV schedule for ``target`` and workload dimensions."""
    if target.is_nvidia_cuda:
        from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

        return nvidia_policy.select_schedule(
            target, num_sms, rows, out_features, blocks_per_row, weight_bytes
        )
    if target.is_amd_hip:
        from ._amd import policy as amd_policy  # noqa: PLC0415

        return amd_policy.select_schedule(
            target, num_sms, rows, out_features, blocks_per_row, weight_bytes
        )
    return select_default_schedule(num_sms, rows, out_features, blocks_per_row, weight_bytes)


@dataclass(frozen=True, slots=True)
class Fp16GemvLaunch:
    """Validated shared launch geometry and trellis metadata for ``FP16x2`` A16 GEMV."""

    rows: int
    out_features: int
    in_features: int
    blocks_per_row: int
    block_size: int
    bytes_per_block: int
    step_bits: int
    num_wide_steps: int
    variable_rows: bool
    needs_w2: bool
    has_bias: bool


@dataclass(frozen=True, slots=True)
class GluonW8A8Launch:
    """Validated shared launch geometry and trellis metadata for Gluon W8A8 kernels."""

    m: int
    n: int
    k: int
    blocks_per_row: int
    block_size: int
    layout: TrellisLayout | None
    bytes_per_block: int
    step_bits: int
    num_wide_steps: int
    variable_rows: bool
    needs_w2: bool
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
    bytes_per_block: int,
    block_m: int,
    block_n: int,
    has_bias: bool,
    variable_rows: bool = False,
) -> GluonW8A8Launch:
    """Resolve shared layout and grid geometry for vendor Gluon W8A8 launch."""
    if variable_rows:
        layout: TrellisLayout | None = None
        bpb = step_bits = num_wide_steps = 0
        needs_w2 = True
    else:
        layout = TrellisLayout.from_storage(block_size, bytes_per_block)
        bpb = layout.bytes_per_block
        step_bits = layout.step_bits
        num_wide_steps = layout.num_wide_steps
        needs_w2 = layout.block_bits > 5 * layout.block_size
    return GluonW8A8Launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        layout=layout,
        bytes_per_block=bpb,
        step_bits=step_bits,
        num_wide_steps=num_wide_steps,
        variable_rows=variable_rows,
        needs_w2=needs_w2,
        m_tiles=(m + block_m - 1) // block_m,
        n_tiles=(n + block_n - 1) // block_n,
        has_bias=has_bias,
    )


__all__ = [
    "TRELLIS_A16_MAX_BLOCK_M",
    "TRELLIS_DEFAULT_GEMV_MAX_ROWS",
    "TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_LARGE_SCRATCH_MIN_ROWS",
    "TRELLIS_SPLITK_MIN_WEIGHT_BYTES",
    "Fp16GemvLaunch",
    "GluonW8A8Launch",
    "TrellisLinearSchedule",
    "default_w8a8_scratch_budget",
    "prepare_gluon_w8a8_launch",
    "select_default_schedule",
    "select_generic_split_k",
    "select_schedule",
    "trellis_block_m",
    "w8a8_chunk_rows",
    "w8a8_scratch_budget",
]
