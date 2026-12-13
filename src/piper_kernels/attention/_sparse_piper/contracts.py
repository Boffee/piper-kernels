"""Pure-CPU contracts, plans, and protocols for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat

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


class PreparedContextOperands(Protocol):
    """Sequence-global quantized K/V and routing policy operands."""

    @property
    def key(self) -> torch.Tensor: ...
    @property
    def value(self) -> torch.Tensor: ...
    @property
    def value_format(self) -> ValueFormat: ...
    @property
    def key_scale(self) -> torch.Tensor: ...
    @property
    def key_center(self) -> torch.Tensor: ...
    @property
    def key_center_scale(self) -> torch.Tensor: ...
    @property
    def value_scale_multiplier(self) -> torch.Tensor: ...
    @property
    def value_mean(self) -> torch.Tensor: ...
    @property
    def route_head_offsets(self) -> torch.Tensor | None: ...
    @property
    def head_keep_blocks(self) -> torch.Tensor | None: ...
    @property
    def routes_per_query(self) -> int: ...
    @property
    def block_lengths(self) -> torch.Tensor | None: ...
    @property
    def sparse_key_blocks(self) -> int: ...
    @property
    def sparse_query_blocks(self) -> int | None: ...
    @property
    def logical_sequence_length(self) -> int: ...
    @property
    def per_query_routes(self) -> bool: ...
    @property
    def num_query_heads(self) -> int: ...
    @property
    def resolved_query_heads(self) -> int: ...


class PreparedQueryOperands(Protocol):
    """Query-local quantized storage and routes bound to a sequence context."""

    @property
    def data(self) -> torch.Tensor: ...
    @property
    def scale(self) -> torch.Tensor: ...
    @property
    def routes(self) -> torch.Tensor: ...
    @property
    def global_block_offset(self) -> int: ...
    @property
    def route_counts(self) -> torch.Tensor | None: ...


class ValidatedAttentionOperands(Protocol):
    """Backend-neutral validated launch operands for one query window."""

    @property
    def batch(self) -> int: ...
    @property
    def heads(self) -> int: ...
    @property
    def head_dim(self) -> int: ...
    @property
    def query_block_offset(self) -> int: ...
    @property
    def query_block_count(self) -> int: ...
    @property
    def global_query_block_offset(self) -> int: ...
    @property
    def query_storage_sequence_length(self) -> int: ...
    @property
    def storage_sequence_length(self) -> int: ...
    @property
    def output_sequence_length(self) -> int: ...
    @property
    def logical_sequence_length(self) -> int: ...
    @property
    def sparse_key_blocks(self) -> int: ...
    @property
    def sparse_query_blocks(self) -> int: ...
    @property
    def route_strides(self) -> tuple[int, int, int]: ...
    @property
    def route_head_stride(self) -> int: ...
    @property
    def route_head_group_size(self) -> int: ...
    @property
    def route_counts(self) -> torch.Tensor | None: ...
    @property
    def route_count_strides(self) -> tuple[int, int, int]: ...
    @property
    def per_query_routes(self) -> bool: ...
    @property
    def output_strides(self) -> tuple[int, int, int]: ...
    @property
    def coarse_strides(self) -> tuple[int, int, int]: ...
    @property
    def gate_strides(self) -> tuple[int, int, int]: ...
    @property
    def sink_stride(self) -> int: ...
    @property
    def coarse_output(self) -> torch.Tensor: ...
    @property
    def coarse_gate(self) -> torch.Tensor: ...
    @property
    def sinks(self) -> torch.Tensor | None: ...
    @property
    def block_lengths(self) -> torch.Tensor: ...
    @property
    def mask_block_lengths(self) -> bool: ...
    @property
    def mask_ragged_tail(self) -> bool: ...
    @property
    def has_dense_query_suffix(self) -> bool: ...
    @property
    def apply_coarse_residual(self) -> bool: ...
    @property
    def has_sink(self) -> bool: ...
    @property
    def skip_dense_routing(self) -> bool: ...
    @property
    def query_rows(self) -> int: ...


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


class ContextBinderBackend(Protocol):
    """Bind validated sequence-global quantized operands into a launchable backend."""

    def __call__(self, context: PreparedContextOperands) -> BoundAttentionBackend: ...


class PreparedBoundOperands(Protocol):
    """Bound launch paired with one prepared query window."""

    @property
    def launch(self) -> BoundAttentionBackend: ...
    @property
    def query(self) -> PreparedQueryOperands: ...
    @property
    def context(self) -> PreparedContextOperands: ...


class PreparedAttentionOperands(Protocol):
    """Quantized Q/K/V operands before routes are bound."""

    @property
    def key(self) -> torch.Tensor: ...
    @property
    def value(self) -> torch.Tensor: ...
    @property
    def value_format(self) -> ValueFormat: ...
    @property
    def key_scale(self) -> torch.Tensor: ...
    @property
    def key_center(self) -> torch.Tensor: ...
    @property
    def key_center_scale(self) -> torch.Tensor: ...
    @property
    def value_scale_multiplier(self) -> torch.Tensor: ...
    @property
    def value_mean(self) -> torch.Tensor: ...
    @property
    def query(self) -> torch.Tensor: ...
    @property
    def query_scale(self) -> torch.Tensor: ...
    @property
    def block_lengths(self) -> torch.Tensor | None: ...
    @property
    def sparse_key_blocks(self) -> int: ...
    @property
    def sparse_query_blocks(self) -> int | None: ...
    @property
    def logical_sequence_length(self) -> int: ...
    @property
    def query_summary(self) -> torch.Tensor | None: ...
    @property
    def key_summary(self) -> torch.Tensor | None: ...
    @property
    def key_aux(self) -> torch.Tensor | None: ...

    def with_routes(
        self,
        routes: torch.Tensor,
        head_keep_blocks: torch.Tensor,
        route_head_offsets: torch.Tensor,
        *,
        bind: ContextBinderBackend,
    ) -> PreparedBoundOperands: ...

    def with_per_query_routes(
        self,
        routes: torch.Tensor,
        route_counts: torch.Tensor,
        *,
        bind: ContextBinderBackend,
    ) -> PreparedBoundOperands: ...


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

    def skip_dense_routing_for(
        self,
        target: AcceleratorTarget,
        head_dim: int,
    ) -> bool: ...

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
