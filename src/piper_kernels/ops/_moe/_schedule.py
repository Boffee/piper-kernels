"""Shared Triton-free launch schedules, tiling constants, and Split-K sizing for MoE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from piper_kernels.ops._linear._splitk import select_int8_split_k_for_tiles, select_split_k

INT8_GEMM_BLOCK_M = 16
INT8_GEMM_BLOCK_N = 64
SPLITK_REDUCE_BLOCK_N = 128

UNQUANTIZED_PREFILL_SPARSE_BLOCK_M = 16
UNQUANTIZED_PREFILL_DENSE_BLOCK_M = 64
UNQUANTIZED_PREFILL_DENSE_BLOCK_M_32 = 32
UNQUANTIZED_PREFILL_SPARSE_BLOCK_N = 64
UNQUANTIZED_PREFILL_DENSE_BLOCK_N_16 = 128
UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32 = 64
UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_16 = 64
UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_32 = 32
UNQUANTIZED_PREFILL_BLOCK_K_16 = 32
UNQUANTIZED_PREFILL_BLOCK_K_32 = 32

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
PREFILL_INT8_SPARSE_BLOCK_M = 16
PREFILL_INT8_DENSE_BLOCK_M = 64
PREFILL_INT8_SPARSE_BLOCK_N = 64
PREFILL_INT8_DENSE_BLOCK_N = 128
PREFILL_INT8_DENSE_BLOCK_K = 64

WEIGHTED_REDUCE_BLOCK_N = 128
WEIGHTED_REDUCE_VEC_MAX_K = 16
ACTIVATE_BLOCK_SIZE = 256
INT8_ACTIVATE_MIN_BLOCK_K = 256
INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH = 4096
INT8_ACTIVATE_TILED_BLOCK_K = 1024
INT8_ACTIVATE_SPLIT_MAX_PAIRS = 128
INT8_ACTIVATE_SPLIT_MAX_BYTES = 8 * 1024 * 1024
INT8_ACTIVATE_SPLIT_REDUCE_BLOCK = 256


def select_weighted_reduce_vec_k(top_k: int) -> int:
    """Return power-of-two ``vec_k_block`` for vectorized weighted reduce, or ``0``."""
    if 0 < top_k <= WEIGHTED_REDUCE_VEC_MAX_K:
        width = max(2, top_k)
        return 1 << (width - 1).bit_length()
    return 0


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
class UnquantizedPrefillSchedule:
    """Unquantized FP16/BF16/FP32 MoE grouped GEMM schedule."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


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
    gate_up_out: int,
    logical_elem_bytes: int,
    group_size: int,
    gather_up: bool = True,
) -> int:
    """Estimate peak-live temporary workspace bytes required per routed `(token, k)` pair."""
    if is_int8:
        up_in = (hidden_size + 4) if gather_up else 0
        mid = gate_up_out * logical_elem_bytes
        act = intermediate_size + 4
        down = hidden_size * 4
        return max(up_in + mid, mid + act, act + down)
    active_elem_bytes = 4 if group_size > 0 else logical_elem_bytes
    up_in = (hidden_size * active_elem_bytes) if gather_up else 0
    mid = gate_up_out * 4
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


def select_unquantized_prefill_schedule(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    elem_bytes: int,
    pipelined: bool,
    narrow_fp16_mma: bool = False,
) -> UnquantizedPrefillSchedule:
    """Resolve unquantized FP16/BF16/FP32 grouped MoE GEMM tiling."""
    block_m = select_prefill_block_m(
        chunk_rows,
        top_k,
        num_slots,
        active_slots_hint,
        sparse_m=UNQUANTIZED_PREFILL_SPARSE_BLOCK_M,
        dense_m=UNQUANTIZED_PREFILL_DENSE_BLOCK_M,
    )
    num_stages = 2 if (pipelined and elem_bytes == 2) else 1
    if block_m == UNQUANTIZED_PREFILL_SPARSE_BLOCK_M:
        return UnquantizedPrefillSchedule(
            block_m=block_m,
            block_n=UNQUANTIZED_PREFILL_SPARSE_BLOCK_N,
            block_k=(
                UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_32
                if (elem_bytes == 4 or narrow_fp16_mma)
                else UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_16
            ),
            num_warps=4,
            num_stages=num_stages,
        )
    if elem_bytes == 2:
        return UnquantizedPrefillSchedule(
            block_m=block_m,
            block_n=(
                UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32
                if narrow_fp16_mma
                else UNQUANTIZED_PREFILL_DENSE_BLOCK_N_16
            ),
            block_k=UNQUANTIZED_PREFILL_BLOCK_K_16,
            num_warps=8 if narrow_fp16_mma else 4,
            num_stages=num_stages,
        )
    return UnquantizedPrefillSchedule(
        block_m=UNQUANTIZED_PREFILL_DENSE_BLOCK_M_32,
        block_n=UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32,
        block_k=UNQUANTIZED_PREFILL_BLOCK_K_32,
        num_warps=4,
        num_stages=num_stages,
    )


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
