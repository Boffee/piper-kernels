"""Shared Triton-free launch schedules, tiling constants, and Split-K sizing for MoE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from piper_kernels.linear._splitk import select_int8_split_k_for_tiles, select_split_k

NVFP4_GEMV_BLOCK_N = 16
NVFP4_GEMV_NUM_WARPS = 4
NVFP4_SM120_GEMV_BLOCK_K = 512
NVFP4_SM120_M1_SPLITK_CTA_MULT = 3
NVFP4_SM120_DOT_NUM_WARPS = 4
NVFP4_DOT_NUM_WARPS_CUDA = 8
NVFP4_DOT_BLOCK_N = 64
NVFP4_DOT_BLOCK_K = 128
NVFP4_REDUCE_BLOCK_N = 128
NVFP4_MAX_SPLIT_K = 16
NVFP4_MIN_SPLITK_WEIGHT_BYTES = 4 * 1024 * 1024

INT8_GEMM_BLOCK_M = 16
INT8_GEMM_BLOCK_N = 64
INT8_REDUCE_BLOCK_N = 128

TRELLIS_GEMV_BATCH_BLOCK_M = 4
TRELLIS_GEMV_GFX120X_SPARSE_BLOCK_M = 2
TRELLIS_GEMV_NUM_WARPS = 1
TRELLIS_MAX_SPLIT_K = 8
TRELLIS_MIN_SPLITK_WEIGHT_BYTES = 1024 * 1024
TRELLIS_SCRATCH_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_BYTES = 64 * 1024 * 1024

BATCH_BLOCK_M = 16
BATCH_MAX_ROWS = 16
BUCKET_MAX_PAIRS = 1024

PREFILL_WORKSPACE_BYTES = 512 * 1024 * 1024
PREFILL_MAX_PAIRS = 65_535
PREFILL_BUCKET_BLOCK_P = 256
PREFILL_GATHER_BLOCK_K = 256
PREFILL_GROUP_M = 8
PREFILL_NVFP4_SPARSE_BLOCK_M = 16
PREFILL_NVFP4_DENSE_BLOCK_M = 32
PREFILL_NVFP4_SPARSE_BLOCK_N = 64
PREFILL_NVFP4_BLOCK_K = 64
NVFP4_SM120_PREFILL_BLOCK_K = 128
PREFILL_NVFP4_W4A4_DENSE_THRESHOLD = 128
NVFP4_W4A4_QUANT_BLOCK_K = 256
NVFP4_W4A4_GATHER_BLOCK_BYTES = 512
PREFILL_INT8_SPARSE_BLOCK_M = 16
PREFILL_INT8_DENSE_BLOCK_M = 64
PREFILL_INT8_SPARSE_BLOCK_N = 64
PREFILL_INT8_DENSE_BLOCK_N = 128
PREFILL_INT8_DENSE_BLOCK_K = 64

WEIGHTED_REDUCE_BLOCK_N = 128
ACTIVATE_BLOCK_SIZE = 256
INT8_ACTIVATE_MIN_BLOCK_K = 256
INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH = 4096
INT8_ACTIVATE_TILED_BLOCK_K = 1024
INT8_ACTIVATE_SPLIT_MAX_PAIRS = 128
INT8_ACTIVATE_SPLIT_MAX_BYTES = 8 * 1024 * 1024
INT8_ACTIVATE_SPLIT_REDUCE_BLOCK = 256


def select_int8_activate_schedule(intermediate_size: int) -> tuple[bool, int, int]:
    """Return ``(single_tile, block_k, num_warps)`` for ``int8_moe_activate_quant_kernel``."""
    if intermediate_size <= INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH:
        width = max(INT8_ACTIVATE_MIN_BLOCK_K, intermediate_size)
        block_k = 1 << (width - 1).bit_length()
        num_warps = 8 if block_k >= 4096 else 4
        return True, block_k, num_warps
    return False, INT8_ACTIVATE_TILED_BLOCK_K, 4


def use_int8_activate_split(num_pairs: int, intermediate_size: int) -> bool:
    """Return True when wide-I activation should parallelize across K tiles in 2 stages."""
    return (
        intermediate_size > INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH
        and 0 < num_pairs <= INT8_ACTIVATE_SPLIT_MAX_PAIRS
        and num_pairs * intermediate_size * 4 <= INT8_ACTIVATE_SPLIT_MAX_BYTES
    )


@dataclass(frozen=True, slots=True)
class Nvfp4M1Schedule:
    """Single-token NVFP4 MoE projection tiling and Split-K sizing schedule."""

    block_n: int
    block_k: int
    num_warps: int
    splitk_cta_multiplier: int


@dataclass(frozen=True, slots=True)
class Nvfp4BatchedSchedule:
    """Small-batch NVFP4 MoE projection schedule."""

    use_dot: bool
    cast_fp32_to_bf16: bool
    post_scale_only: bool
    block_n: int
    block_k: int
    num_warps: int
    single_dot: bool


@dataclass(frozen=True, slots=True)
class Nvfp4PrefillSchedule:
    """Grouped prefill NVFP4 MoE projection schedule."""

    cast_fp32_to_bf16: bool
    force_fp32_dot: bool
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    single_dot: bool


@dataclass(frozen=True, slots=True)
class Nvfp4W4A4PrefillSchedule:
    """Grouped prefill NVFP4 W4A4 ``tl.dot_scaled`` MoE projection schedule."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class Int8LaunchSchedule:
    """ConvRot INT8 MoE GEMV/batched K-tiling and barrier-fence schedule."""

    block_k: int
    num_stages: int
    lds_only_fences: bool = False


@dataclass(frozen=True, slots=True)
class Int8PrefillSchedule:
    """ConvRot INT8 MoE grouped prefill GEMM schedule."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    lds_only_fences: bool = False
    use_iterative_ilp: bool = False


@dataclass(frozen=True, slots=True)
class TrellisMoeSchedule:
    """Target-dependent kernel choices for ``trellis_moe_gemv_kernel``."""

    block_m: int
    block_n: int
    num_warps: int
    unroll_k: int
    use_dp4a: bool
    use_sad_u8: bool = False
    split_x_loads: bool = False
    use_subtile_splitk: bool = False


def cdiv(value: int, divisor: int) -> int:
    """Return ceiling integer division ``ceil(value / divisor)``."""
    return (value + divisor - 1) // divisor


def max_bucket_tiles(num_pairs: int, num_slots: int, block_m: int = BATCH_BLOCK_M) -> int:
    """Upper-bound compacted slot-tile count across ``num_pairs`` and ``num_slots``."""
    max_unique = min(num_pairs, num_slots)
    return max_unique + (num_pairs - max_unique) // block_m


def expected_bucket_tiles(
    num_pairs: int,
    num_slots: int,
    active_slots_hint: int,
    *,
    block_m: int = BATCH_BLOCK_M,
    batched: bool,
) -> int:
    """Estimate active slot tiles for Split-K and accumulator-seed heuristics."""
    if not batched:
        return max(1, min(num_pairs, active_slots_hint) if active_slots_hint > 0 else num_pairs)
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    return max(1, max_bucket_tiles(num_pairs, eff_slots, block_m))


def prefill_bytes_per_pair(
    *,
    is_int8: bool,
    hidden_size: int,
    intermediate_size: int,
    up_gate_out: int,
    logical_elem_bytes: int,
    group_size: int,
    is_nvfp4_w4a4: bool = False,
    gather_up: bool = True,
) -> int:
    """Estimate peak-live temporary workspace bytes required per routed `(token, k)` pair."""
    if is_nvfp4_w4a4:
        up_in = hidden_size // 2 + hidden_size // 16 + 4
        mid = up_gate_out * logical_elem_bytes
        act = intermediate_size // 2 + intermediate_size // 16 + 4
        down = hidden_size * 4
        return max(up_in + mid, mid + act, act + down)
    if is_int8:
        up_in = (hidden_size + 4) if gather_up else 0
        mid = up_gate_out * logical_elem_bytes
        act = intermediate_size + 4
        down = hidden_size * 4
        return max(up_in + mid, mid + act, act + down)
    active_elem_bytes = 4 if group_size > 0 else logical_elem_bytes
    up_in = hidden_size * active_elem_bytes
    mid = up_gate_out * 4
    act = intermediate_size * active_elem_bytes
    down = hidden_size * 4
    return max(up_in + mid, mid + act, act + down)


def select_prefill_chunk_rows(rows: int, top_k: int, bytes_per_pair: int) -> int:
    """Bound rows per prefill chunk to fit temporary workspace and pair budgets."""
    max_pairs_mem = max(1, PREFILL_WORKSPACE_BYTES // max(1, bytes_per_pair))
    max_rows = min(rows, PREFILL_MAX_PAIRS // top_k, max_pairs_mem // top_k)
    return max(1, max_rows)


def select_moe_execution_regime(
    rows: int,
    top_k: int,
    bytes_per_pair: int,
) -> tuple[Literal["m1", "batched", "prefill"], int]:
    """Choose between ``m1``, ``batched``, and chunked ``prefill`` execution."""
    if rows == 1:
        return "m1", 1
    if rows <= BATCH_MAX_ROWS and rows * top_k <= BUCKET_MAX_PAIRS:
        return "batched", rows
    chunk_rows = select_prefill_chunk_rows(rows, top_k, bytes_per_pair)
    if chunk_rows == 1 and top_k > PREFILL_MAX_PAIRS:
        return "m1", 1
    return "prefill", chunk_rows


def select_prefill_block_m(
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    *,
    sparse_m: int,
    dense_m: int,
) -> int:
    """Choose sparse or dense M-tile height from expected pairs per active expert."""
    eff_slots = min(num_slots, active_slots_hint) if active_slots_hint > 0 else num_slots
    avg_m = cdiv(chunk_rows * top_k, max(1, eff_slots))
    return sparse_m if avg_m <= sparse_m else dense_m


def select_nvfp4_split_k(
    num_sms: int,
    active_tiles: int,
    out_features: int,
    in_features: int,
    *,
    block_n: int = NVFP4_GEMV_BLOCK_N,
    block_k: int = NVFP4_SM120_GEMV_BLOCK_K,
    cta_multiplier: int = 8,
) -> int:
    """Select Split-K count for NVFP4 MoE projections."""
    return select_split_k(
        num_sms,
        output_tiles=active_tiles * cdiv(out_features, block_n),
        k_tiles=cdiv(in_features, block_k),
        weight_bytes=active_tiles * out_features * (in_features // 2),
        min_weight_bytes=NVFP4_MIN_SPLITK_WEIGHT_BYTES,
        max_split_k=NVFP4_MAX_SPLIT_K,
        cta_multiplier=cta_multiplier,
        min_k_tiles=8,
        min_tiles_per_split=4,
        round_up=True,
    )


def select_int8_split_k(
    num_sms: int,
    active_slots: int,
    out_features: int,
    in_features: int,
    block_k: int,
) -> int:
    """Select Split-K count for ConvRot INT8 MoE projections."""
    return select_int8_split_k_for_tiles(
        num_sms,
        output_tiles=active_slots * cdiv(out_features, INT8_GEMM_BLOCK_N),
        in_features=in_features,
        block_k=block_k,
        weight_bytes=active_slots * out_features * in_features,
    )


def select_trellis_split_k(
    num_sms: int,
    active_tiles: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
) -> int:
    """Select Split-K count for ConvRot Trellis MoE projections."""
    return select_split_k(
        num_sms,
        output_tiles=active_tiles * out_features,
        k_tiles=blocks_per_row,
        weight_bytes=weight_bytes,
        min_weight_bytes=TRELLIS_MIN_SPLITK_WEIGHT_BYTES,
        max_split_k=TRELLIS_MAX_SPLIT_K,
        cta_multiplier=4,
        min_k_tiles=2,
        min_tiles_per_split=2,
        round_up=False,
    )


def build_int8_prefill_schedule(
    launch: Int8LaunchSchedule,
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Resolve grouped prefill INT8 tiling from a target's base launch schedule."""
    block_m = select_prefill_block_m(
        chunk_rows,
        top_k,
        num_slots,
        active_slots_hint,
        sparse_m=PREFILL_INT8_SPARSE_BLOCK_M,
        dense_m=PREFILL_INT8_DENSE_BLOCK_M,
    )
    if block_m == PREFILL_INT8_SPARSE_BLOCK_M:
        return Int8PrefillSchedule(
            block_m=block_m,
            block_n=PREFILL_INT8_SPARSE_BLOCK_N,
            block_k=launch.block_k,
            num_warps=4,
            num_stages=launch.num_stages,
            lds_only_fences=launch.lds_only_fences,
        )
    return Int8PrefillSchedule(
        block_m=block_m,
        block_n=PREFILL_INT8_DENSE_BLOCK_N,
        block_k=PREFILL_INT8_DENSE_BLOCK_K,
        num_warps=8,
        num_stages=launch.num_stages,
        lds_only_fences=launch.lds_only_fences,
    )


def default_int8_launch_schedule() -> Int8LaunchSchedule:
    """Return the portable baseline ConvRot INT8 MoE launch schedule."""
    return Int8LaunchSchedule(block_k=64, num_stages=1, lds_only_fences=False)


def default_trellis_schedule(*, batched: bool) -> TrellisMoeSchedule:
    """Return the portable baseline ConvRot Trellis MoE GEMV schedule."""
    return TrellisMoeSchedule(
        block_m=TRELLIS_GEMV_BATCH_BLOCK_M if batched else 1,
        block_n=1,
        num_warps=TRELLIS_GEMV_NUM_WARPS,
        unroll_k=1,
        use_dp4a=False,
        use_sad_u8=False,
        split_x_loads=False,
        use_subtile_splitk=False,
    )
