"""Shared Triton-free launch schedules, tiling constants, and Split-K sizing for MoE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from piper_kernels.ops._linear._splitk import select_split_k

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
TRELLIS_GEMV_SPARSE_BLOCK_M = 2
TRELLIS_MAX_SPLIT_K = 8
TRELLIS_MIN_SPLITK_WEIGHT_BYTES = 1024 * 1024
TRELLIS_SCRATCH_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_BYTES = 64 * 1024 * 1024

BATCH_BLOCK_M = 16
BATCH_MAX_ROWS = 16
BUCKET_MAX_PAIRS = 1024

PREFILL_WORKSPACE_BYTES = 512 * 1024 * 1024
PREFILL_BUCKET_LIVE_BYTES_PER_PAIR = 8  # compact_to_pair + pair_to_compact (2x int32)
PREFILL_BUCKET_TEMP_BYTES_PER_PAIR = 8  # pair_slots + pair_pos (2x int32 during bucketing)
PREFILL_BUCKET_BLOCK_P = 256
PREFILL_BUCKET_SCAN_BLOCK_S = 1024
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


def select_weighted_reduce_num_warps(*, use_compact_map: bool, is_amd_hip: bool) -> int:
    """Return warp count for ``moe_m1_weighted_reduce_kernel`` (2 warps on RDNA4 prefill)."""
    return 2 if (use_compact_map and is_amd_hip) else 4


def select_bucket_num_warps(block_p: int) -> int:
    """Return warp count for ``moe_bucket_tokens_kernel`` (1 warp avoids CTA sync for small P)."""
    return 1 if block_p <= 128 else 4


def select_int8_activate_schedule(
    intermediate_size: int,
    *,
    use_compact_map: bool = False,
    is_amd_hip: bool = False,
) -> tuple[bool, int, int]:
    """Return ``(single_tile, block_k, num_warps)`` for ``int8_moe_activate_quant_kernel``."""
    if intermediate_size <= INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH:
        width = max(INT8_ACTIVATE_MIN_BLOCK_K, intermediate_size)
        block_k = 1 << (width - 1).bit_length()
        if block_k >= 4096:
            num_warps = 8
        elif use_compact_map and is_amd_hip and block_k <= 1024:
            num_warps = 2
        else:
            num_warps = 4
        return True, block_k, num_warps
    return False, INT8_ACTIVATE_TILED_BLOCK_K, 4


def use_int8_activate_split(num_pairs: int, intermediate_size: int) -> bool:
    """Return True when wide-I activation should parallelize across K tiles in 2 stages."""
    return (
        intermediate_size > INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH
        and 0 < num_pairs <= INT8_ACTIVATE_SPLIT_MAX_PAIRS
        and num_pairs * intermediate_size * 4 <= INT8_ACTIVATE_SPLIT_MAX_BYTES
    )


class _HasBlockM(Protocol):
    @property
    def block_m(self) -> int: ...


@dataclass(frozen=True, slots=True)
class Int8GemvSchedule:
    """Resolved zero-SMEM Gluon warp32/wave32 ConvRot INT8 MoE GEMV configuration."""

    block_m: int
    warps_n: int
    rows_per_warp: int = 1


@dataclass(frozen=True, slots=True)
class MoeGemvPlan[TSched: _HasBlockM]:
    """Resolved paired up/down MoE GEMV decode plan shared across INT8 and Trellis."""

    batched: bool
    up_schedule: TSched
    down_schedule: TSched
    use_fused_down: bool = False
    use_fused_up_swiglu: bool = False

    @property
    def bucket_block_m(self) -> int:
        """Bucket tile row height shared by token bucketing and both GEMV projections."""
        return (
            max(self.up_schedule.block_m, self.down_schedule.block_m)
            if self.batched
            else BATCH_BLOCK_M
        )


type Int8GemvPlan = MoeGemvPlan[Int8GemvSchedule]


@dataclass(frozen=True, slots=True)
class TrellisGluonPrefillPlan[TSched]:
    """Resolved Gluon W8A8 prefill schedules and shared bucket tile height."""

    bucket_block_m: int
    up_schedule: TSched | None
    down_schedule: TSched | None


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
) -> int:
    """Estimate peak-live temporary workspace bytes required per routed `(token, k)` pair."""
    if is_int8:
        mid = gate_up_out * logical_elem_bytes
        act = intermediate_size + 4
        down = hidden_size * 4
    else:
        mid = gate_up_out * 4
        act = intermediate_size * logical_elem_bytes
        down = hidden_size * 4
    return PREFILL_BUCKET_LIVE_BYTES_PER_PAIR + max(
        mid + act, act + down, PREFILL_BUCKET_TEMP_BYTES_PER_PAIR
    )


def max_prefill_pairs(bytes_per_pair: int) -> int:
    """Return the maximum routed pairs per prefill chunk fitting ``PREFILL_WORKSPACE_BYTES``."""
    return max(1, PREFILL_WORKSPACE_BYTES // max(1, bytes_per_pair))


def select_prefill_chunk_rows(rows: int, top_k: int, bytes_per_pair: int) -> int:
    """Bound and balance rows per prefill chunk to fit the prefill workspace budget."""
    max_rows = max(1, min(rows, max_prefill_pairs(bytes_per_pair) // top_k))
    num_chunks = cdiv(rows, max_rows)
    return cdiv(rows, num_chunks)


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
    if top_k > max_prefill_pairs(bytes_per_pair):
        return "m1", 1
    return "prefill", select_prefill_chunk_rows(rows, top_k, bytes_per_pair)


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


def default_int8_prefill_schedule(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillSchedule:
    """Return the portable baseline ConvRot INT8 MoE grouped prefill schedule."""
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
            block_k=PREFILL_INT8_DENSE_BLOCK_K,
            num_warps=4,
            num_stages=1,
        )
    return Int8PrefillSchedule(
        block_m=block_m,
        block_n=PREFILL_INT8_DENSE_BLOCK_N,
        block_k=PREFILL_INT8_DENSE_BLOCK_K,
        num_warps=8,
        num_stages=1,
    )


def select_unquantized_prefill_schedule(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    elem_bytes: int,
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
    num_stages = 2 if elem_bytes == 2 else 1
    if block_m == UNQUANTIZED_PREFILL_SPARSE_BLOCK_M:
        return UnquantizedPrefillSchedule(
            block_m=block_m,
            block_n=UNQUANTIZED_PREFILL_SPARSE_BLOCK_N,
            block_k=(
                UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_32
                if elem_bytes == 4
                else UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_16
            ),
            num_warps=4,
            num_stages=num_stages,
        )
    if elem_bytes == 2:
        return UnquantizedPrefillSchedule(
            block_m=block_m,
            block_n=UNQUANTIZED_PREFILL_DENSE_BLOCK_N_16,
            block_k=UNQUANTIZED_PREFILL_BLOCK_K_16,
            num_warps=4,
            num_stages=num_stages,
        )
    return UnquantizedPrefillSchedule(
        block_m=UNQUANTIZED_PREFILL_DENSE_BLOCK_M_32,
        block_n=UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32,
        block_k=UNQUANTIZED_PREFILL_BLOCK_K_32,
        num_warps=4,
        num_stages=num_stages,
    )
