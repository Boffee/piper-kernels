"""Pure-CPU contracts, operand dataclasses, plans, and protocols for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS, ValueFormat

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset({"minmax_score", "attention"})

type SparseRouting = Literal["mean", "minmax"]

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


@dataclass(frozen=True, slots=True)
class MinmaxScorePlan:
    """Resolved tile dimensions and fence policy for fused FP32 min/max scoring."""

    block_m: int
    block_n: int
    block_k: int
    lds_only_fences: bool = False


@dataclass(frozen=True, slots=True)
class PrepInputs:
    """Shape and routing-mode inputs for operand preparation planning."""

    head_dim: int
    sequence_length: int
    routing_mode: int


@dataclass(frozen=True, slots=True)
class PrepPlan:
    """Resolved full-keep traversal and fused Q/K summary preparation choices."""

    skip_dense_routing: bool
    use_fused_prep: bool


@dataclass(frozen=True, slots=True)
class AttentionInputs:
    """Shape and epilogue inputs for sparse Piper attention kernel planning."""

    head_dim: int
    query_rows: int
    key_rows: int
    skip_dense_routing: bool
    has_coarse_residual: bool
    selected_key_rows: int


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    """Resolved launch geometry and compiler options for a sparse Piper attention pass."""

    block_m: int
    num_warps: int
    num_stages: int = 1
    max_registers: int | None = None
    use_tma: bool = False
    unpinned_warp_pipeline: bool = False
    lds_only_fences: bool = False
    waves_per_eu: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedContextOperands:
    """Sequence-global K/V and policy metadata validated or produced by preparation.

    Zero routes per query denotes canonical full keep without a route list.
    Each backend validates whether it implements that execution mode.
    Caller-supplied route lists retain their ordering and semantics. K/V tensors
    carry KV heads; keep budgets and route offsets carry query heads.

    K/V, scales, means, and policy tensors remain unchanged for the bound
    launcher's lifetime. Producers write V in ``value_format`` directly;
    binding never creates another V representation. Rebind after mutation.
    """

    key: torch.Tensor
    value: torch.Tensor
    value_format: ValueFormat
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
        """Return query head count covered by this bound context."""
        if self.head_keep_blocks is not None:
            return self.head_keep_blocks.numel()
        return self.num_query_heads


@dataclass(frozen=True, slots=True)
class PreparedQueryOperands:
    """Quantized storage and routes validated against one context and global offset."""

    data: torch.Tensor
    scale: torch.Tensor
    routes: torch.Tensor
    global_block_offset: int = 0
    route_counts: torch.Tensor | None = None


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
    coarse_output: torch.Tensor
    coarse_gate: torch.Tensor
    sinks: torch.Tensor | None
    block_lengths: torch.Tensor
    mask_block_lengths: bool
    mask_ragged_tail: bool
    has_dense_query_suffix: bool
    apply_coarse_residual: bool
    has_sink: bool
    skip_dense_routing: bool

    @property
    def query_rows(self) -> int:
        """Return the number of output rows covered by this launch."""
        return self.query_block_count * TILE_ROWS

    def to_attention_inputs(self, context: PreparedContextOperands) -> AttentionInputs:
        """Build planner ``AttentionInputs`` for one validated query-window launch."""
        selected_sparse_blocks = (
            context.routes_per_query
            if context.per_query_routes
            else context.routes_per_query // self.heads
        )
        selected_key_rows = (
            selected_sparse_blocks * TILE_ROWS
            + self.storage_sequence_length
            - self.sparse_key_blocks * TILE_ROWS
        )
        return AttentionInputs(
            head_dim=self.head_dim,
            query_rows=self.query_rows,
            key_rows=self.storage_sequence_length,
            skip_dense_routing=self.skip_dense_routing,
            has_coarse_residual=self.apply_coarse_residual,
            selected_key_rows=selected_key_rows,
        )


class BoundAttentionBackend(Protocol):
    """Run validated query windows against an immutable bound context."""

    @property
    def context(self) -> PreparedContextOperands: ...

    def __call__(
        self,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        query_block_offset: int = 0,
        query_block_count: int | None = None,
        coarse_output: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None: ...


type ContextBinderBackend = Callable[[PreparedContextOperands], BoundAttentionBackend]


@dataclass(frozen=True, slots=True)
class PreparedBoundOperands:
    """Sequence-global bound launcher paired with one full or local query range."""

    launch: BoundAttentionBackend
    query: PreparedQueryOperands

    @property
    def context(self) -> PreparedContextOperands:
        """The bound launch owns the immutable sequence-global operands."""
        return self.launch.context


@dataclass(frozen=True, slots=True)
class PreparedAttentionOperands:
    """Quantized Q/K/V operands before routes are known.

    ``query_summary``/``key_summary``/``key_aux`` are the min/max routing
    summaries, present only when preparation was asked to emit them.
    Key summaries cover only the sparse prefix; query summaries cover all blocks.
    """

    key: torch.Tensor
    value: torch.Tensor
    value_format: ValueFormat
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

    def _bind(
        self,
        routes: torch.Tensor,
        *,
        head_keep_blocks: torch.Tensor | None,
        route_head_offsets: torch.Tensor | None,
        route_counts: torch.Tensor | None,
        bind: ContextBinderBackend,
    ) -> PreparedBoundOperands:
        per_query = route_counts is not None
        context = PreparedContextOperands(
            key=self.key,
            value=self.value,
            value_format=self.value_format,
            key_scale=self.key_scale,
            key_center=self.key_center,
            key_center_scale=self.key_center_scale,
            value_scale_multiplier=self.value_scale_multiplier,
            value_mean=self.value_mean,
            route_head_offsets=route_head_offsets,
            head_keep_blocks=head_keep_blocks,
            routes_per_query=routes.shape[-1],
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
        )
        return PreparedBoundOperands(launch=bind(context), query=query)

    def with_routes(
        self,
        routes: torch.Tensor,
        head_keep_blocks: torch.Tensor,
        route_head_offsets: torch.Tensor,
        *,
        bind: ContextBinderBackend,
    ) -> PreparedBoundOperands:
        """Bind selected routes to these quantized operands."""
        return self._bind(
            routes,
            head_keep_blocks=head_keep_blocks,
            route_head_offsets=route_head_offsets,
            route_counts=None,
            bind=bind,
        )

    def with_per_query_routes(
        self,
        routes: torch.Tensor,
        route_counts: torch.Tensor,
        *,
        bind: ContextBinderBackend,
    ) -> PreparedBoundOperands:
        """Bind direct INT32 per-query block routes without packed head metadata."""
        return self._bind(
            routes,
            head_keep_blocks=None,
            route_head_offsets=None,
            route_counts=route_counts,
            bind=bind,
        )


class SparsePiperBackend(Protocol):
    """Vendor planner and execution contract for Sparse Piper Attention."""

    @property
    def value_format(self) -> ValueFormat: ...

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

    def prepare(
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
    ) -> PreparedAttentionOperands: ...

    def bind_context(
        self,
        context: PreparedContextOperands,
        *,
        target: AcceleratorTarget | None = None,
    ) -> BoundAttentionBackend: ...


__all__ = [
    "MEAN_ROUTING",
    "MINMAX_ROUTING",
    "ROUTING_MODE_BY_NAME",
    "ROUTING_NAME_BY_MODE",
    "SHARED_STAGES",
    "AttentionInputs",
    "AttentionPlan",
    "BoundAttentionBackend",
    "ContextBinderBackend",
    "MinmaxScoreInputs",
    "MinmaxScorePlan",
    "PrepInputs",
    "PrepPlan",
    "PreparedAttentionOperands",
    "PreparedBoundOperands",
    "PreparedContextOperands",
    "PreparedQueryOperands",
    "SparsePiperBackend",
    "SparseRouting",
    "ValidatedAttentionOperands",
    "is_valid_routing_mode",
    "routing_mode_from_name",
    "validate_routing_mode",
]
