"""Leaf Triton-free contracts, stage vocabulary, grid/schedule math, and backend protocol."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from piper_kernels._input_activations import ActivationSpec, InputActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import select_split_k

from ._tuning import EpilogueConfig, Int8PrefillConfig

if TYPE_CHECKING:
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

type MoEWeightKind = Literal["unquantized", "convrot_int8", "convrot_trellis"]

SHARED_STAGES: frozenset[str] = frozenset(
    {
        "int8_prefill",
        "int8_gemv",
        "trellis_gemv",
        "trellis_gluon",
        "epilogue",
    }
)

MAX_GRID_Y = 65535
_CUDA_MAX_GRID_X = 0x7FFF_FFFF
_HIP_MAX_WORKITEMS_X = 0xFFFF_FFFF
# Conservative wave64 bound covers both wave32 (RDNA) and wave64 (CDNA) HIP targets.
_HIP_MAX_WARP_SIZE = 64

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
TRELLIS_GLUON_BLOCK_SIZES: tuple[int, ...] = (64, 128, 256)
TRELLIS_GLUON_W8A8_MAX_AVG_M = 512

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

_OP_MID_DEFAULTS: tuple[object, ...] = (None, None)
_OP_TAIL_DEFAULTS: tuple[object, ...] = (
    0,
    "swiglu",
    False,
    0,
    None,
    None,
    None,
    None,
    None,
    None,
    0,
    0,
    None,
    None,
    None,
    None,
    None,
)


def cdiv(value: int, divisor: int) -> int:
    """Return ceiling integer division ``ceil(value / divisor)``."""
    return (value + divisor - 1) // divisor


def moe_2d_tile_grid(
    n_tiles: int,
    item_count: int,
    *,
    num_warps: int,
    is_amd_hip: bool,
    split_k: int = 1,
) -> tuple[int, int, int]:
    """Pack ``(n_tiles, item_count)`` across ``(grid_x, grid_y, split_k)`` safely."""
    if n_tiles <= 0 or item_count <= 0:
        return (0, 0, split_k)
    max_grid_x = (
        _HIP_MAX_WORKITEMS_X // (num_warps * _HIP_MAX_WARP_SIZE) if is_amd_hip else _CUDA_MAX_GRID_X
    )
    if n_tiles * item_count <= max_grid_x:
        return (n_tiles * item_count, 1, split_k)
    items_per_x = max(1, max_grid_x // n_tiles)
    return (n_tiles * items_per_x, cdiv(item_count, items_per_x), split_k)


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


def select_weighted_reduce_vec_k(top_k: int) -> int:
    """Return power-of-two ``vec_k_block`` for vectorized weighted reduce, or ``0``."""
    if 0 < top_k <= WEIGHTED_REDUCE_VEC_MAX_K:
        width = max(2, top_k)
        return 1 << (width - 1).bit_length()
    return 0


def select_weighted_reduce_num_warps(*, use_compact_map: bool, prefill_warps: int = 4) -> int:
    """Return warp count for ``moe_m1_weighted_reduce_kernel``."""
    return prefill_warps if use_compact_map else 4


def select_bucket_num_warps(block_p: int) -> int:
    """Return warp count for ``moe_bucket_tokens_kernel`` (1 warp avoids CTA sync for small P)."""
    return 1 if block_p <= 128 else 4


def select_int8_activate_schedule(
    intermediate_size: int,
    *,
    use_compact_map: bool = False,
    prefill_narrow_warps: int = 4,
) -> tuple[bool, int, int]:
    """Return ``(single_tile, block_k, num_warps)`` for ``int8_moe_activate_quant_kernel``."""
    if intermediate_size <= INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH:
        width = max(INT8_ACTIVATE_MIN_BLOCK_K, intermediate_size)
        block_k = 1 << (width - 1).bit_length()
        if block_k >= 4096:
            num_warps = 8
        elif use_compact_map and block_k <= 1024:
            num_warps = prefill_narrow_warps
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


def resolve_int8_vec_u32(in_features: int, weight_ptr: int = 0, weight_slot_stride: int = 0) -> int:
    """Select the widest aligned warp32/wave32 packed-u32 vector width (4, 2, or 1)."""
    if (
        in_features >= 512
        and in_features % 16 == 0
        and weight_ptr % 16 == 0
        and weight_slot_stride % 16 == 0
    ):
        return 4
    if (
        in_features >= 256
        and in_features % 8 == 0
        and weight_ptr % 8 == 0
        and weight_slot_stride % 8 == 0
    ):
        return 2
    return 1


def default_int8_prefill_config(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
) -> Int8PrefillConfig:
    """Return the portable baseline ConvRot INT8 MoE grouped prefill config."""
    block_m = select_prefill_block_m(
        chunk_rows,
        top_k,
        num_slots,
        active_slots_hint,
        sparse_m=PREFILL_INT8_SPARSE_BLOCK_M,
        dense_m=PREFILL_INT8_DENSE_BLOCK_M,
    )
    if block_m == PREFILL_INT8_SPARSE_BLOCK_M:
        return Int8PrefillConfig(
            block_m=block_m,
            block_n=PREFILL_INT8_SPARSE_BLOCK_N,
            block_k=PREFILL_INT8_DENSE_BLOCK_K,
            num_warps=4,
            num_stages=1,
        )
    return Int8PrefillConfig(
        block_m=block_m,
        block_n=PREFILL_INT8_DENSE_BLOCK_N,
        block_k=PREFILL_INT8_DENSE_BLOCK_K,
        num_warps=8,
        num_stages=1,
    )


@dataclass(frozen=True, slots=True)
class UnquantizedPrefillPlan:
    """Unquantized FP16/BF16/FP32 MoE grouped GEMM schedule."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


def select_unquantized_prefill_plan(
    *,
    chunk_rows: int,
    top_k: int,
    num_slots: int,
    active_slots_hint: int,
    elem_bytes: int,
) -> UnquantizedPrefillPlan:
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
        return UnquantizedPrefillPlan(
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
        return UnquantizedPrefillPlan(
            block_m=block_m,
            block_n=UNQUANTIZED_PREFILL_DENSE_BLOCK_N_16,
            block_k=UNQUANTIZED_PREFILL_BLOCK_K_16,
            num_warps=4,
            num_stages=num_stages,
        )
    return UnquantizedPrefillPlan(
        block_m=UNQUANTIZED_PREFILL_DENSE_BLOCK_M_32,
        block_n=UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32,
        block_k=UNQUANTIZED_PREFILL_BLOCK_K_32,
        num_warps=4,
        num_stages=num_stages,
    )


@dataclass(frozen=True, slots=True)
class TrellisProjOperands:
    """Per-projection Trellis metadata tensors and block size."""

    block_scales: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    block_size: int


@dataclass(frozen=True, slots=True)
class MoEWeightOperands:
    """Unpacked 3-D MoE weight tensors and activation metadata."""

    gate_up_qdata: torch.Tensor
    gate_up_scale: torch.Tensor | None
    down_qdata: torch.Tensor
    down_scale: torch.Tensor | None
    group_size: int = 0
    activation_fn: str = "swiglu"
    up_first: bool = False
    gate_up_block_scales: torch.Tensor | None = None
    down_block_scales: torch.Tensor | None = None
    gate_up_row_offsets: torch.Tensor | None = None
    down_row_offsets: torch.Tensor | None = None
    gate_up_slot_offsets: torch.Tensor | None = None
    down_slot_offsets: torch.Tensor | None = None
    gate_up_block_size: int = 0
    down_block_size: int = 0
    gate_bound: float | None = None
    up_bound: float | None = None
    gate_alpha: float | None = None
    up_bias: float | None = None

    @property
    def activation(self) -> ActivationSpec:
        return ActivationSpec(
            activation_fn=cast(InputActivation, self.activation_fn),
            up_first=self.up_first,
            gate_bound=self.gate_bound,
            up_bound=self.up_bound,
            gate_alpha=self.gate_alpha,
            up_bias=self.up_bias,
        )

    @property
    def has_trellis(self) -> bool:
        return (
            any(
                tensor is not None
                for tensor in (
                    self.gate_up_block_scales,
                    self.down_block_scales,
                    self.gate_up_row_offsets,
                    self.down_row_offsets,
                    self.gate_up_slot_offsets,
                    self.down_slot_offsets,
                )
            )
            or self.gate_up_block_size != 0
            or self.down_block_size != 0
        )

    def trellis_proj(self, *, is_down: bool) -> TrellisProjOperands | None:
        block_scales = self.down_block_scales if is_down else self.gate_up_block_scales
        if block_scales is None:
            return None
        row_offsets = self.down_row_offsets if is_down else self.gate_up_row_offsets
        slot_offsets = self.down_slot_offsets if is_down else self.gate_up_slot_offsets
        assert row_offsets is not None
        assert slot_offsets is not None
        return TrellisProjOperands(
            block_scales=block_scales,
            row_offsets=row_offsets,
            slot_offsets=slot_offsets,
            block_size=self.down_block_size if is_down else self.gate_up_block_size,
        )

    def tensors(self) -> tuple[torch.Tensor | None, ...]:
        return (
            self.gate_up_qdata,
            self.gate_up_scale,
            self.down_qdata,
            self.down_scale,
            self.gate_up_block_scales,
            self.down_block_scales,
            self.gate_up_row_offsets,
            self.down_row_offsets,
            self.gate_up_slot_offsets,
            self.down_slot_offsets,
        )


@dataclass(frozen=True, slots=True)
class MoEOperands:
    """Validated custom-op operand bundle for MoE FFN execution."""

    input: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    weights: MoEWeightOperands
    expert_to_slot: torch.Tensor | None = None
    prepared_scale: torch.Tensor | None = None
    out: torch.Tensor | None = None
    accumulate: bool = False
    active_slots_hint: int = 0
    logical_dtype: torch.dtype | None = None

    @classmethod
    def from_op_args(cls, *args: object, inplace: bool) -> MoEOperands:
        # PyTorch custom_op dispatch passes positional args with trailing schema defaults trimmed.
        defaults = (
            (*_OP_MID_DEFAULTS, False, *_OP_TAIL_DEFAULTS)
            if inplace
            else (*_OP_MID_DEFAULTS, *_OP_TAIL_DEFAULTS)
        )
        req = 8 if inplace else 7
        a: Any = args + defaults[len(args) - req :]
        if inplace:
            out, mid, acc, tail = a[7], a[8:10], a[10], a[11:]
        else:
            out, mid, acc, tail = None, a[7:9], False, a[9:]
        return cls(
            input=a[0],
            topk_ids=a[1],
            topk_weights=a[2],
            weights=MoEWeightOperands(*a[3:7], *tail[:3], *tail[4:16]),
            expert_to_slot=mid[0],
            prepared_scale=mid[1],
            out=out,
            accumulate=acc,
            active_slots_hint=tail[3],
            logical_dtype=tail[16],
        )

    def op_args(self, *, inplace: bool) -> tuple[Any, ...]:
        w = self.weights
        head: tuple[Any, ...] = (
            self.input,
            self.topk_ids,
            self.topk_weights,
            w.gate_up_qdata,
            w.gate_up_scale,
            w.down_qdata,
            w.down_scale,
        )
        mid: tuple[Any, ...] = (
            self.expert_to_slot,
            self.prepared_scale,
        )
        tail: tuple[Any, ...] = (
            w.group_size,
            w.activation_fn,
            w.up_first,
            self.active_slots_hint,
            w.gate_up_block_scales,
            w.down_block_scales,
            w.gate_up_row_offsets,
            w.down_row_offsets,
            w.gate_up_slot_offsets,
            w.down_slot_offsets,
            w.gate_up_block_size,
            w.down_block_size,
            w.gate_bound,
            w.up_bound,
            w.gate_alpha,
            w.up_bias,
            self.logical_dtype,
        )
        if inplace:
            assert self.out is not None
            return (*head, self.out, *mid, self.accumulate, *tail)
        return (*head, *mid, *tail)

    def validation_key(self) -> tuple[object, ...]:
        w = self.weights
        return (
            *(
                None if tensor is None else id(tensor)
                for tensor in (
                    self.input,
                    self.topk_ids,
                    self.topk_weights,
                    self.expert_to_slot,
                    self.prepared_scale,
                    self.out,
                    *w.tensors(),
                )
            ),
            self.accumulate,
            w.group_size,
            w.activation_fn,
            w.up_first,
            self.active_slots_hint,
            w.gate_up_block_size,
            w.down_block_size,
            w.gate_bound,
            w.up_bound,
            w.gate_alpha,
            w.up_bias,
            self.logical_dtype,
        )


@dataclass(frozen=True, slots=True)
class ChunkRoutingOperands:
    """Routing and optional bucket-tile metadata for a decode or small-batch MoE chunk."""

    topk_ids_flat: torch.Tensor
    expert_to_slot: torch.Tensor | None
    tile_slots: torch.Tensor | None
    tile_pair_ids: torch.Tensor | None
    num_experts: int
    num_pairs: int
    top_k: int
    has_slot_map: bool


@dataclass(frozen=True, slots=True)
class PrefillBucketOperands:
    """Slot-compacted tile descriptors for grouped MoE prefill GEMM."""

    tile_slots: torch.Tensor
    tile_m_start: torch.Tensor
    tile_m_len: torch.Tensor
    compact_to_pair: torch.Tensor
    pair_to_compact: torch.Tensor
    max_tiles: int
    slot_counts: torch.Tensor


@dataclass(frozen=True, slots=True)
class TrellisProjLaunchOperands:
    """Tensor and launch-flag bundle for vendor Trellis W8A8 MoE GEMV projections."""

    x_q: torch.Tensor
    x_scale: torch.Tensor
    qdata: torch.Tensor
    block_scales: torch.Tensor
    row_scale: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    block_size: int
    routing: ChunkRoutingOperands
    output: torch.Tensor
    out_features: int
    num_slots: int
    split_k: int
    batched: bool
    per_expert_input: bool
    is_splitk: bool
    write_raw_int32: bool
    pdl_wait: bool = False
    pdl_launch_dependents: bool = False


@dataclass(frozen=True, slots=True)
class TrellisUpSwigluOperands:
    """Tensor and activation bundle for fused M=1 Trellis W8A8 ``up_proj`` + SwiGLU."""

    x_q: torch.Tensor
    x_scale: torch.Tensor
    qdata: torch.Tensor
    block_scales: torch.Tensor
    row_scale: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    block_size: int
    routing: ChunkRoutingOperands
    output: torch.Tensor
    inter_size: int
    num_slots: int
    logical_dtype: torch.dtype
    activation: ActivationSpec
    pdl_wait: bool = False
    pdl_launch_dependents: bool = False


@dataclass(frozen=True, slots=True)
class TrellisDownFusedOperands:
    """Tensor bundle for fused M=1 Trellis W8A8 ``down_proj`` + weighted reduce."""

    x_q: torch.Tensor
    x_scale: torch.Tensor
    qdata: torch.Tensor
    block_scales: torch.Tensor
    row_scale: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    block_size: int
    routing: ChunkRoutingOperands
    topk_weights_flat: torch.Tensor
    output: torch.Tensor
    out_features: int
    num_slots: int
    accumulate: bool
    pdl_wait: bool = False


@dataclass(frozen=True, slots=True)
class TrellisGluonOperands:
    """Tensor bundle for vendor Gluon W8A8 grouped prefill MoE GEMM."""

    x_q: torch.Tensor
    x_scale: torch.Tensor
    qdata: torch.Tensor
    block_scales: torch.Tensor
    row_scale: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor
    buckets: PrefillBucketOperands
    output: torch.Tensor
    block_size: int
    accumulator_seed: int
    top_k: int = 1
    gather_free: bool = False


type TrellisProjLaunchFn = Callable[[TrellisProjLaunchOperands], None]
type TrellisUpSwigluLaunchFn = Callable[[TrellisUpSwigluOperands], None]
type TrellisDownFusedLaunchFn = Callable[[TrellisDownFusedOperands], None]
type TrellisGluonLaunchFn = Callable[[TrellisGluonOperands], None]
type CompileCallback = Callable[
    ["ASTSource", "GPUTarget", dict[str, object]],
    "triton.compiler.CompiledKernel",
]
type OfflineCompileFn = Callable[
    ["GPUTarget", "torch.dtype", CompileCallback],
    "triton.compiler.CompiledKernel",
]


@dataclass(frozen=True, slots=True)
class Int8PrefillInputs:
    """Pure-Python workload inputs for ConvRot INT8 MoE grouped prefill planning."""

    target: AcceleratorTarget
    chunk_rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int = 0


@dataclass(frozen=True, slots=True)
class Int8MoEPlanInputs:
    """Pure-Python workload inputs for ConvRot INT8 MoE execution planning."""

    target: AcceleratorTarget
    rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int
    logical_elem_bytes: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    logical_dtype_supported: bool = True
    weights_aligned: bool = True


@dataclass(frozen=True, slots=True)
class TrellisMoEPlanInputs:
    """Pure-Python workload inputs for ConvRot Trellis MoE execution planning."""

    target: AcceleratorTarget
    rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int
    logical_elem_bytes: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    up_block_size: int
    down_block_size: int
    activation_fn: str = "swiglu"
    logical_dtype_supported: bool = True
    up_aligned: bool = True
    down_aligned: bool = True
    up_qdata_align8: bool = True


@dataclass(frozen=True, slots=True)
class TrellisGluonPrefillInputs:
    """Pure-Python workload inputs for Gluon W8A8 grouped prefill planning."""

    target: AcceleratorTarget
    chunk_rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int
    fallback_block_m: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    up_block_size: int
    down_block_size: int
    up_eligible: bool = True
    down_eligible: bool = True


@dataclass(frozen=True, slots=True)
class MoECompileInputs:
    """Pure-Python workload inputs for offline multi-target vendor MoE compilation."""

    target: AcceleratorTarget
    rows: int
    top_k: int
    num_slots: int
    active_slots_hint: int
    logical_elem_bytes: int
    hidden_size: int
    intermediate_size: int
    gate_up_out: int
    block_size: int
    activation: ActivationSpec
    has_slot_map: bool
    split_k: int
    accumulate: bool

    @property
    def is_splitk(self) -> bool:
        return self.split_k > 1


@dataclass(frozen=True, slots=True)
class Int8GemvTilePlan:
    """Resolved zero-SMEM Gluon warp32/wave32 ConvRot INT8 MoE GEMV tile plan."""

    block_m: int
    warps_n: int
    rows_per_warp: int = 1


@dataclass(frozen=True, slots=True)
class Int8GemvPlan:
    """Resolved paired up/down ConvRot INT8 MoE GEMV decode plan."""

    batched: bool
    up_schedule: Int8GemvTilePlan
    down_schedule: Int8GemvTilePlan
    use_fused_down: bool = False

    @property
    def bucket_block_m(self) -> int:
        """Bucket tile row height shared by token bucketing and both GEMV projections."""
        return (
            max(self.up_schedule.block_m, self.down_schedule.block_m)
            if self.batched
            else BATCH_BLOCK_M
        )


@dataclass(frozen=True, slots=True)
class Int8MoEPlan:
    """Resolved ConvRot INT8 MoE execution plan shared by runtime and offline compile."""

    kind: Literal["gemv", "prefill"]
    chunk_rows: int
    gemv_plan: Int8GemvPlan | None = None


@dataclass(frozen=True, slots=True)
class Int8ActivatePlan:
    """Resolved launch/compile schedule for ``int8_moe_activate_quant_kernel``."""

    single_tile: bool
    block_k: int
    num_warps: int
    grid_x: int | torch.SymInt
    split_i: bool
    use_warp32: bool
    use_pdl: bool
    fence_opts: dict[str, object]


@dataclass(frozen=True, slots=True)
class TrellisDecodePlan:
    """Resolved paired up/down vendor Trellis W8A8 GEMV decode plan with launch callables."""

    batched: bool
    bucket_block_m: int
    use_fused_up_swiglu: bool
    use_fused_down: bool
    up_n_tiles: int
    down_cta_n: int
    launch_up: TrellisProjLaunchFn
    launch_down: TrellisProjLaunchFn
    launch_fused_up: TrellisUpSwigluLaunchFn | None
    launch_fused_down: TrellisDownFusedLaunchFn | None
    up_spec: object
    down_spec: object
    use_pdl: bool = False
    fused_down_spec: object = None


@dataclass(frozen=True, slots=True)
class TrellisMoEPlan:
    """Resolved ConvRot Trellis MoE execution plan shared by runtime and offline compile."""

    kind: Literal["w8a8_decode", "prefill"]
    chunk_rows: int
    decode_plan: TrellisDecodePlan | None = None


@dataclass(frozen=True, slots=True)
class TrellisGluonProjPlan:
    """Resolved vendor Gluon W8A8 grouped prefill plan for one projection."""

    block_m: int
    block_n: int
    launch: TrellisGluonLaunchFn
    spec: object


@dataclass(frozen=True, slots=True)
class TrellisGluonPrefillPlan:
    """Resolved vendor Gluon W8A8 grouped prefill plans and shared bucket tile height."""

    bucket_block_m: int
    up_plan: TrellisGluonProjPlan | None
    down_plan: TrellisGluonProjPlan | None


@dataclass(frozen=True, slots=True)
class MoECompileCandidate:
    """Single offline vendor compile entry returned by a 4-role MoE backend."""

    name: str
    compile: OfflineCompileFn
    spec: object


class MoEBackend(Protocol):
    """Protocol implemented by vendor 1-shot MoE planners."""

    @property
    def is_amd_hip(self) -> bool: ...

    def use_pdl(self, target: AcceleratorTarget) -> bool: ...

    def lds_only_fences(self, target: AcceleratorTarget) -> bool: ...

    def epilogue_config(self, target: AcceleratorTarget) -> EpilogueConfig: ...

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int: ...

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]: ...

    def plan_int8_prefill(self, inp: Int8PrefillInputs) -> Int8PrefillConfig: ...

    def plan_int8_moe(self, inp: Int8MoEPlanInputs) -> Int8MoEPlan: ...

    def plan_trellis_moe(self, inp: TrellisMoEPlanInputs) -> TrellisMoEPlan: ...

    def plan_trellis_gluon_prefill(
        self, inp: TrellisGluonPrefillInputs
    ) -> TrellisGluonPrefillPlan | None: ...

    def plan_trellis_decode_compile(
        self, inp: MoECompileInputs, decode_plan: TrellisDecodePlan
    ) -> tuple[MoECompileCandidate, ...]: ...

    def plan_trellis_gluon_compile(
        self,
        inp: MoECompileInputs,
        gluon_plan: TrellisGluonPrefillPlan,
        *,
        chunk_rows: int,
    ) -> tuple[MoECompileCandidate, ...]: ...


__all__ = [
    "ACTIVATE_BLOCK_SIZE",
    "BATCH_BLOCK_M",
    "BATCH_MAX_ROWS",
    "BUCKET_MAX_PAIRS",
    "INT8_ACTIVATE_MIN_BLOCK_K",
    "INT8_ACTIVATE_SINGLE_TILE_MAX_WIDTH",
    "INT8_ACTIVATE_SPLIT_MAX_BYTES",
    "INT8_ACTIVATE_SPLIT_MAX_PAIRS",
    "INT8_ACTIVATE_SPLIT_REDUCE_BLOCK",
    "INT8_ACTIVATE_TILED_BLOCK_K",
    "MAX_GRID_Y",
    "PREFILL_BUCKET_BLOCK_P",
    "PREFILL_BUCKET_LIVE_BYTES_PER_PAIR",
    "PREFILL_BUCKET_SCAN_BLOCK_S",
    "PREFILL_BUCKET_TEMP_BYTES_PER_PAIR",
    "PREFILL_GROUP_M",
    "PREFILL_INT8_DENSE_BLOCK_K",
    "PREFILL_INT8_DENSE_BLOCK_M",
    "PREFILL_INT8_DENSE_BLOCK_N",
    "PREFILL_INT8_SPARSE_BLOCK_M",
    "PREFILL_INT8_SPARSE_BLOCK_N",
    "PREFILL_WORKSPACE_BYTES",
    "SHARED_STAGES",
    "SPLITK_REDUCE_BLOCK_N",
    "TRELLIS_GEMV_BATCH_BLOCK_M",
    "TRELLIS_GEMV_SPARSE_BLOCK_M",
    "TRELLIS_GLUON_BLOCK_SIZES",
    "TRELLIS_GLUON_W8A8_MAX_AVG_M",
    "TRELLIS_LARGE_SCRATCH_BYTES",
    "TRELLIS_MAX_SPLIT_K",
    "TRELLIS_MIN_SPLITK_WEIGHT_BYTES",
    "TRELLIS_SCRATCH_BYTES",
    "UNQUANTIZED_PREFILL_BLOCK_K_16",
    "UNQUANTIZED_PREFILL_BLOCK_K_32",
    "UNQUANTIZED_PREFILL_DENSE_BLOCK_M",
    "UNQUANTIZED_PREFILL_DENSE_BLOCK_M_32",
    "UNQUANTIZED_PREFILL_DENSE_BLOCK_N_16",
    "UNQUANTIZED_PREFILL_DENSE_BLOCK_N_32",
    "UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_16",
    "UNQUANTIZED_PREFILL_SPARSE_BLOCK_K_32",
    "UNQUANTIZED_PREFILL_SPARSE_BLOCK_M",
    "UNQUANTIZED_PREFILL_SPARSE_BLOCK_N",
    "WEIGHTED_REDUCE_BLOCK_N",
    "WEIGHTED_REDUCE_VEC_MAX_K",
    "ChunkRoutingOperands",
    "CompileCallback",
    "Int8ActivatePlan",
    "Int8GemvPlan",
    "Int8GemvTilePlan",
    "Int8MoEPlan",
    "Int8MoEPlanInputs",
    "Int8PrefillInputs",
    "MoEBackend",
    "MoECompileCandidate",
    "MoECompileInputs",
    "MoEOperands",
    "MoEWeightKind",
    "MoEWeightOperands",
    "OfflineCompileFn",
    "PrefillBucketOperands",
    "TrellisDecodePlan",
    "TrellisDownFusedLaunchFn",
    "TrellisDownFusedOperands",
    "TrellisGluonLaunchFn",
    "TrellisGluonOperands",
    "TrellisGluonPrefillInputs",
    "TrellisGluonPrefillPlan",
    "TrellisGluonProjPlan",
    "TrellisMoEPlan",
    "TrellisMoEPlanInputs",
    "TrellisProjLaunchFn",
    "TrellisProjLaunchOperands",
    "TrellisProjOperands",
    "TrellisUpSwigluLaunchFn",
    "TrellisUpSwigluOperands",
    "UnquantizedPrefillPlan",
    "cdiv",
    "default_int8_prefill_config",
    "expected_bucket_tiles",
    "max_bucket_tiles",
    "max_prefill_pairs",
    "moe_2d_tile_grid",
    "prefill_bytes_per_pair",
    "resolve_int8_vec_u32",
    "select_bucket_num_warps",
    "select_int8_activate_schedule",
    "select_moe_execution_regime",
    "select_prefill_block_m",
    "select_prefill_chunk_rows",
    "select_trellis_split_k",
    "select_unquantized_prefill_plan",
    "select_weighted_reduce_num_warps",
    "select_weighted_reduce_vec_k",
    "use_int8_activate_split",
]
