"""Pure-CPU contracts, operand dataclasses, plans, and protocols for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

TILE_ROWS = 64
SUPPORTED_HEAD_DIMS = (64, 128, 256)
SHARED_STAGES: frozenset[str] = frozenset({"minmax_score", "attention"})


def padded_sequence_length(sequence_length: int) -> int:
    """Round a logical sequence length up to the K64 storage tile granularity."""
    return ((sequence_length + TILE_ROWS - 1) // TILE_ROWS) * TILE_ROWS


def value_storage_shape(
    batch: int,
    heads: int,
    storage_sequence_length: int,
    head_dim: int,
) -> tuple[int, int, int, int, int]:
    """Return the canonical 5-D tile-packed INT8 V storage shape ``[B, H, T, D, 64]``."""
    return (batch, heads, storage_sequence_length // TILE_ROWS, head_dim, TILE_ROWS)


type SparseRouting = Literal["mean", "minmax"]
type WindowMode = Literal["none", "causal", "windowed"]

MINMAX_ROUTING = 0
MEAN_ROUTING = 1
ROUTING_MODE_BY_NAME: Mapping[str, int] = MappingProxyType(
    {
        "minmax": MINMAX_ROUTING,
        "mean": MEAN_ROUTING,
    }
)
ROUTING_NAME_BY_MODE: Mapping[int, SparseRouting] = MappingProxyType(
    {
        MINMAX_ROUTING: "minmax",
        MEAN_ROUTING: "mean",
    }
)


def is_valid_routing_mode(routing_mode: object) -> bool:
    """Return whether a value names a supported static routing policy."""
    return (
        not isinstance(routing_mode, bool)
        and isinstance(routing_mode, int)
        and routing_mode in ROUTING_NAME_BY_MODE
    )


def validate_routing_mode(routing_mode: int) -> None:
    """Reject routing modes outside the internal static operator contract."""
    if not is_valid_routing_mode(routing_mode):
        raise ValueError("sparse Piper routing mode must be minmax or mean")


def routing_mode_from_name(routing: str) -> int:
    """Resolve a public routing name to its static operator mode."""
    try:
        return ROUTING_MODE_BY_NAME[routing]
    except (KeyError, TypeError) as exc:
        raise ValueError("sparse Piper routing must be 'mean' or 'minmax'") from exc


@dataclass(frozen=True, slots=True)
class MinmaxScoreInputs:
    """Shape inputs for fused FP32 min/max routing-score tile planning."""

    query_blocks: int
    key_blocks: int = 256
    batch_heads: int = 4
    num_multiprocessors: int = 0


@dataclass(frozen=True, slots=True)
class MinmaxScorePlan:
    """Resolved tile dimensions and launch config for fused FP32 min/max scoring."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int = 4
    num_stages: int = 1


@dataclass(frozen=True, slots=True)
class PrepInputs:
    """Trait inputs for operand preparation planning."""

    head_dim: int


@dataclass(frozen=True, slots=True)
class PrepPlan:
    """Resolved Q/K operand preparation dense Q tile rows and warp count."""

    block_size: int = TILE_ROWS
    num_warps: int = 4


@dataclass(frozen=True, slots=True)
class AttentionInputs:
    """Shape inputs for sparse Piper attention kernel planning."""

    head_dim: int


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    """Resolved launch geometry and compiler options for a sparse Piper attention pass."""

    block_m: int
    num_warps: int
    num_stages: int = 1
    max_registers: int | None = None
    wgp_mode: bool = True
    paired_k128: bool = False


@dataclass(frozen=True, slots=True)
class QKPrepInputs:
    """Optional per-head FP32 RMSNorm and split-half RoPE fused into Q/K preparation.

    - ``norm_eps is None`` disables RMSNorm (``norm_weight`` must also be ``None``).
    - ``norm_eps > 0`` with ``norm_weight is None`` runs weightless RMSNorm.
    - ``norm_eps > 0`` with ``norm_weight`` (1-D contiguous ``[head_dim]`` FP16/BF16/FP32)
      runs weighted RMSNorm; callers fold any ``weight_offset`` into FP32
      ``weight.float() + offset`` once on host.
    - ``cos`` and ``sin`` (both provided or both ``None``) are matching 2-D contiguous
      ``[seq_len, rotary_dim]`` FP16/BF16/FP32 tensors with even ``2 <= rotary_dim <= head_dim``
      and ``seq_len >= logical_sequence_length``.
    """

    norm_weight: torch.Tensor | None = None
    norm_eps: float | None = None
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None

    @property
    def has_norm(self) -> bool:
        return self.norm_eps is not None

    @property
    def has_rope(self) -> bool:
        return self.cos is not None

    @property
    def rotary_dim(self) -> int:
        return 0 if self.cos is None else int(self.cos.shape[1])

    @property
    def is_identity(self) -> bool:
        return self.norm_eps is None and self.cos is None


def unpack_qk_prep_inputs(
    transform: QKPrepInputs | None,
    head_dim: int,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    float,
    int,
    bool,
    bool,
    bool,
    bool,
]:
    """Unpack validated ``QKPrepInputs`` into canonical kernel pointer and constexpr arguments."""
    if transform is None:
        return None, None, None, 0.0, 0, False, False, False, False
    has_norm = transform.has_norm
    has_norm_weight = has_norm and transform.norm_weight is not None
    has_rope = transform.has_rope
    rotary_dim = transform.rotary_dim if has_rope else 0
    return (
        transform.norm_weight if has_norm_weight else None,
        transform.cos if has_rope else None,
        transform.sin if has_rope else None,
        float(transform.norm_eps) if has_norm and transform.norm_eps is not None else 0.0,
        rotary_dim,
        has_norm,
        has_norm_weight,
        has_rope,
        has_rope and rotary_dim < head_dim,
    )


@dataclass(frozen=True, slots=True)
class PreparedContextOperands:
    """Sequence-global K/V and policy metadata validated or produced by preparation.

    Zero routes per query denotes canonical full keep without a route list.
    Caller-supplied route lists retain their ordering and semantics. K/V tensors
    carry KV heads; keep budgets and route offsets carry query heads.
    Producers write 5-D tile-packed V directly without extra copies.
    """

    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    route_head_offsets: torch.Tensor | None
    head_keep_blocks: torch.Tensor | None
    routes_per_query: int
    block_lengths: torch.Tensor | None
    sparse_key_blocks: int
    sparse_query_blocks: int | None
    logical_sequence_length: int
    per_query_routes: bool = False
    num_query_heads: int = 0

    @property
    def resolved_query_heads(self) -> int:
        """Return query head count covered by this context."""
        if self.head_keep_blocks is not None:
            return self.head_keep_blocks.numel()
        return self.num_query_heads


@dataclass(frozen=True, slots=True)
class PreparedKeyOperands:
    """Quantized K64-centered key storage and optional sparse routing summaries."""

    key: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    logical_sequence_length: int
    block_lengths: torch.Tensor | None = None
    sparse_key_blocks: int = 0
    key_summary: torch.Tensor | None = None
    key_aux: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PreparedValueOperands:
    """Quantized 5-D tile-packed V64 storage and BF16 per-tile means."""

    value: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    logical_sequence_length: int
    block_lengths: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PreparedQueryOperands:
    """Quantized storage and optional routes/summaries validated against one context and offset."""

    data: torch.Tensor
    scale: torch.Tensor
    routes: torch.Tensor | None = None
    global_block_offset: int = 0
    route_counts: torch.Tensor | None = None
    logical_sequence_length: int | None = None
    query_summary: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class DenseLaunchInputs:
    """Optional dense-mode window mask and FP32 LSE output settings for launch."""

    lse: torch.Tensor | None = None
    window_mode: WindowMode = "none"
    window_left: int | None = None
    window_right: int | None = None


@dataclass(frozen=True, slots=True)
class ValidatedAttentionOperands:
    """Backend-neutral kernel operands resolved by common launch validation."""

    batch: int
    heads: int
    head_dim: int
    query_block_offset: int
    query_block_count: int
    global_query_block_offset: int
    query_storage_sequence_length: int
    storage_sequence_length: int
    output_sequence_length: int
    logical_sequence_length: int
    sparse_key_blocks: int
    sparse_query_blocks: int
    routes: torch.Tensor
    head_keep_blocks: torch.Tensor | None
    route_head_offsets: torch.Tensor | None
    route_strides: tuple[int, int, int]
    route_head_stride: int
    route_head_group_size: int
    route_counts: torch.Tensor | None
    route_count_strides: tuple[int, int, int]
    per_query_routes: bool
    output_strides: tuple[int, int, int]
    coarse_strides: tuple[int, int, int]
    gate_strides: tuple[int, int, int]
    sink_stride: int
    lse_strides: tuple[int, int, int]
    coarse_output: torch.Tensor
    coarse_gate: torch.Tensor
    sinks: torch.Tensor | None
    lse: torch.Tensor | None
    block_lengths: torch.Tensor
    mask_block_lengths: bool
    mask_ragged_tail: bool
    has_dense_query_suffix: bool
    apply_coarse_residual: bool
    has_sink: bool
    store_lse: bool
    skip_dense_routing: bool
    window_mode: WindowMode = "none"
    window_left: int = -1
    window_right: int = -1


@dataclass(frozen=True, slots=True)
class PreparedSparseOperands:
    """Sequence-global quantized context paired with one full or local query range."""

    context: PreparedContextOperands
    query: PreparedQueryOperands
    backend: SparsePiperBackend | None = None


@dataclass(frozen=True, slots=True)
class PreparedAttentionOperands:
    """Quantized Q/K/V operands before routes are known.

    ``query_summary``/``key_summary``/``key_aux`` are the routing summaries
    (min/max or mean-pool), present only when preparation was asked to emit them.
    Key summaries cover only the sparse prefix; query summaries cover all blocks.
    """

    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    query: torch.Tensor
    query_scale: torch.Tensor
    block_lengths: torch.Tensor | None
    sparse_key_blocks: int
    sparse_query_blocks: int | None
    logical_sequence_length: int
    query_summary: torch.Tensor | None = None
    key_summary: torch.Tensor | None = None
    key_aux: torch.Tensor | None = None
    query_logical_sequence_length: int | None = None

    def _pair(
        self,
        routes: torch.Tensor | None,
        *,
        head_keep_blocks: torch.Tensor | None,
        route_head_offsets: torch.Tensor | None,
        route_counts: torch.Tensor | None,
        backend: SparsePiperBackend | None = None,
    ) -> PreparedSparseOperands:
        per_query = route_counts is not None
        routes_per_query = 0 if routes is None else routes.shape[-1]
        context = PreparedContextOperands(
            key=self.key,
            value=self.value,
            key_scale=self.key_scale,
            key_center=self.key_center,
            key_center_scale=self.key_center_scale,
            value_scale_multiplier=self.value_scale_multiplier,
            value_mean=self.value_mean,
            route_head_offsets=route_head_offsets,
            head_keep_blocks=head_keep_blocks,
            routes_per_query=routes_per_query,
            block_lengths=self.block_lengths,
            sparse_key_blocks=self.sparse_key_blocks,
            sparse_query_blocks=self.sparse_query_blocks,
            logical_sequence_length=self.logical_sequence_length,
            per_query_routes=per_query,
            num_query_heads=self.query.shape[1],
        )
        query = PreparedQueryOperands(
            data=self.query,
            scale=self.query_scale,
            routes=routes,
            route_counts=route_counts,
            logical_sequence_length=self.query_logical_sequence_length,
        )
        return PreparedSparseOperands(context=context, query=query, backend=backend)

    def as_dense(
        self,
        *,
        backend: SparsePiperBackend | None = None,
    ) -> PreparedSparseOperands:
        """Bind these quantized operands for dense full-keep K64 attention without routes."""
        return self._pair(
            None,
            head_keep_blocks=None,
            route_head_offsets=None,
            route_counts=None,
            backend=backend,
        )

    def with_routes(
        self,
        routes: torch.Tensor,
        head_keep_blocks: torch.Tensor,
        route_head_offsets: torch.Tensor,
        *,
        backend: SparsePiperBackend | None = None,
    ) -> PreparedSparseOperands:
        """Attach packed per-head routes to these quantized operands."""
        return self._pair(
            routes,
            head_keep_blocks=head_keep_blocks,
            route_head_offsets=route_head_offsets,
            route_counts=None,
            backend=backend,
        )

    def with_per_query_routes(
        self,
        routes: torch.Tensor,
        route_counts: torch.Tensor,
        *,
        backend: SparsePiperBackend | None = None,
    ) -> PreparedSparseOperands:
        """Attach direct INT32 per-query block routes without packed head metadata."""
        return self._pair(
            routes,
            head_keep_blocks=None,
            route_head_offsets=None,
            route_counts=route_counts,
            backend=backend,
        )


class SparsePiperBackend(Protocol):
    """Vendor planner and execution contract for Sparse Piper Attention."""

    def plan_minmax_score(
        self,
        target: AcceleratorTarget,
        inputs: MinmaxScoreInputs,
    ) -> MinmaxScorePlan | None: ...

    def plan_prep(
        self,
        target: AcceleratorTarget,
        inputs: PrepInputs,
    ) -> PrepPlan: ...

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: AttentionInputs,
    ) -> AttentionPlan: ...

    def prepare_key(
        self,
        key: torch.Tensor,
        *,
        sparse_key_blocks: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        out: PreparedKeyOperands | None = None,
        global_block_offset: int = 0,
        transform: QKPrepInputs | None = None,
    ) -> PreparedKeyOperands: ...

    def prepare_value(
        self,
        value: torch.Tensor,
        *,
        block_lengths: torch.Tensor | None = None,
        out: PreparedValueOperands | None = None,
        global_block_offset: int = 0,
    ) -> PreparedValueOperands: ...

    def prepare_query(
        self,
        query: torch.Tensor,
        scale: float,
        *,
        global_block_offset: int = 0,
        block_lengths: torch.Tensor | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        transform: QKPrepInputs | None = None,
    ) -> PreparedQueryOperands: ...

    def prepare(  # noqa: PLR0913
        self,
        query: torch.Tensor,
        scale: float,
        *,
        sparse_key_blocks: int,
        combined_key: torch.Tensor,
        combined_value: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        emit_summaries: bool = False,
        mean_pool_summary: bool = False,
        query_transform: QKPrepInputs | None = None,
        key_transform: QKPrepInputs | None = None,
    ) -> PreparedAttentionOperands: ...

    def launch_attention(
        self,
        context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        query_block_offset: int = 0,
        query_block_count: int | None = None,
        coarse_output: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        dense: DenseLaunchInputs | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None: ...


__all__ = [
    "MEAN_ROUTING",
    "MINMAX_ROUTING",
    "ROUTING_MODE_BY_NAME",
    "ROUTING_NAME_BY_MODE",
    "SHARED_STAGES",
    "SUPPORTED_HEAD_DIMS",
    "TILE_ROWS",
    "AttentionInputs",
    "AttentionPlan",
    "DenseLaunchInputs",
    "MinmaxScoreInputs",
    "MinmaxScorePlan",
    "PrepInputs",
    "PrepPlan",
    "PreparedAttentionOperands",
    "PreparedContextOperands",
    "PreparedKeyOperands",
    "PreparedQueryOperands",
    "PreparedSparseOperands",
    "PreparedValueOperands",
    "QKPrepInputs",
    "SparsePiperBackend",
    "SparseRouting",
    "ValidatedAttentionOperands",
    "WindowMode",
    "is_valid_routing_mode",
    "padded_sequence_length",
    "routing_mode_from_name",
    "unpack_qk_prep_inputs",
    "validate_routing_mode",
    "value_storage_shape",
]
