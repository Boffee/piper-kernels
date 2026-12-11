"""Shared Triton-free contracts, layouts, schedules, and protocols for sparse Piper."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

import torch
from torch._custom_class_base import CustomClassBase
from torch._library.opaque_object import MemberType, register_custom_class

from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS, ValueFormat

if TYPE_CHECKING:
    from ._prepared import (
        _PreparedSparsePiperContext,
        _PreparedSparsePiperOperands,
        _PreparedSparsePiperQuery,
    )

# Activation and output dtypes supported by sparse Piper kernels.
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _disable_autocast(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """Disable active autocast for device types that support it so FP32 paths stay FP32."""
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def validate_output_dtype(dtype: torch.dtype) -> None:
    """Validate the floating output types supported by the kernels."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError("sparse Piper output dtype must be float16, bfloat16, or float32")


# Device-independent routing policy names and static operator modes.
type SparseRouting = Literal["mean", "minmax"]
_MINMAX_ROUTING = 0
_MEAN_ROUTING = 1
_ROUTING_MODE_BY_NAME: dict[str, int] = {
    "minmax": _MINMAX_ROUTING,
    "mean": _MEAN_ROUTING,
}
_ROUTING_NAME_BY_MODE: dict[int, SparseRouting] = {
    _MINMAX_ROUTING: "minmax",
    _MEAN_ROUTING: "mean",
}


def is_valid_routing_mode(routing_mode: object) -> bool:
    """Return whether a value names a supported static routing policy."""
    return (
        not isinstance(routing_mode, bool)
        and isinstance(routing_mode, int)
        and routing_mode in _ROUTING_NAME_BY_MODE
    )


def validate_routing_mode(routing_mode: int) -> None:
    """Reject routing modes outside the internal static operator contract."""
    if not is_valid_routing_mode(routing_mode):
        raise ValueError("sparse Piper routing mode must be minmax or mean")


def routing_mode_from_name(routing: str) -> int:
    """Resolve a public routing name to its static operator mode."""
    try:
        return _ROUTING_MODE_BY_NAME[routing]
    except (KeyError, TypeError) as exc:
        raise ValueError("sparse Piper routing must be 'mean' or 'minmax'") from exc


# K64 block-length layout and sparse-query scope helpers.
def validate_block_lengths(
    block_lengths: torch.Tensor,
    *,
    sequence_length: int,
    device: torch.device,
    context: str,
    require_contiguous: bool = True,
    check_values: bool = False,
) -> int:
    """Validate metadata (and optionally value range) for one length per K64 block."""
    if (
        block_lengths.ndim != 1
        or block_lengths.numel() < 1
        or block_lengths.dtype is not torch.int32
        or block_lengths.device != device
        or sequence_length != block_lengths.numel() * TILE_ROWS
        or (require_contiguous and not block_lengths.is_contiguous())
    ):
        contiguity = " contiguous" if require_contiguous else ""
        raise ValueError(
            f"{context} block lengths must be one{contiguity} device INT32 value per K64"
        )
    if check_values and not torch.compiler.is_compiling():
        torch._assert_async(
            torch.all((block_lengths >= 1) & (block_lengths <= TILE_ROWS)),
            f"{context} block lengths must lie in [1, {TILE_ROWS}]",
        )
    return block_lengths.numel()


def valid_block_rows(block_lengths: torch.Tensor) -> torch.Tensor:
    """Return the valid-prefix mask ``[blocks, 64]`` described by lengths."""
    return torch.arange(TILE_ROWS, device=block_lengths.device)[None, :] < block_lengths[:, None]


def validate_sparse_query_blocks(
    sparse_query_blocks: int | None,
    *,
    query_blocks: int,
    context: str,
) -> None:
    """Validate an optional leading sparse-query block count."""
    if sparse_query_blocks is None:
        return
    if isinstance(sparse_query_blocks, bool):
        raise TypeError(f"{context} sparse_query_blocks must be an integer or None")
    if torch.compiler.is_compiling():
        torch._check(
            sparse_query_blocks >= 0,
            lambda: f"{context} sparse_query_blocks must be nonnegative",
        )
        torch._check(
            sparse_query_blocks <= query_blocks,
            lambda: f"{context} sparse_query_blocks cannot exceed the query block count",
        )
        return
    if not isinstance(sparse_query_blocks, int):
        raise TypeError(f"{context} sparse_query_blocks must be an integer or None")
    if not 0 <= sparse_query_blocks <= query_blocks:
        raise ValueError(f"{context} sparse_query_blocks must fit the query block count")


# Caller-supplied / forced K64 block lists (metadata validation only; no host readbacks).
def validate_force_blocks(
    indices: torch.Tensor | None,
    counts: torch.Tensor | None,
    *,
    query_blocks: int,
    device: torch.device,
    batch: int | None = None,
    heads: int | None = None,
    allow_per_query_routes: bool = False,
    required: bool = False,
) -> None:
    """Validate storage metadata for caller-supplied or forced K64 block lists.

    Accepts shared 2-D/1-D storage ``([query_blocks, capacity], [query_blocks])``
    and 4-D/3-D storage ``([B_route, H_route, query_blocks, capacity],
    [B_route, H_route, query_blocks])``. Per-batch or per-head layouts
    (``B_route > 1`` or ``H_route > 1``) require ``allow_per_query_routes=True``
    (zero keep ratio) and broadcast via size-1 axes or divisible GQA head groups
    (``heads % H_route == 0``).
    """
    if indices is None and counts is None:
        if required:
            raise ValueError("zero keep ratio requires force_block_indices and force_block_counts")
        return
    if indices is None or counts is None:
        raise ValueError("force_block_indices and force_block_counts must be supplied together")
    if (
        indices.ndim not in (2, 4)
        or counts.ndim != indices.ndim - 1
        or counts.shape != indices.shape[:-1]
    ):
        raise ValueError(
            "forced blocks require indices [query_blocks,capacity] or "
            "[B_route,H_route,query_blocks,capacity] with matching counts"
        )
    if any(t.dtype is not torch.int32 or t.device != device for t in (indices, counts)):
        raise ValueError("forced block indices and counts must be INT32 on the attention device")
    if not allow_per_query_routes and indices.ndim == 2:
        if any(t.layout is not torch.strided or not t.is_contiguous() for t in (indices, counts)):
            raise ValueError("forced block indices and counts must use contiguous strided storage")
    elif any(t.layout is not torch.strided or t.stride(-1) != 1 for t in (indices, counts)):
        raise ValueError(
            "forced block indices and counts must use strided storage with contiguous last axis"
        )
    b_route, h_route, q_route = (1, 1, indices.shape[0]) if indices.ndim == 2 else indices.shape[:3]
    if q_route != query_blocks:
        raise ValueError(
            "forced blocks require indices [query_blocks,capacity] or "
            "[B_route,H_route,query_blocks,capacity] with matching counts"
        )
    if not allow_per_query_routes and (b_route != 1 or h_route != 1):
        raise ValueError("per-batch or per-head force_block_indices requires zero keep ratio")
    if batch is not None and b_route not in (1, batch):
        raise ValueError(f"forced block batch dimension {b_route} must be 1 or match batch {batch}")
    if heads is not None and (h_route < 1 or heads % h_route != 0):
        raise ValueError(f"forced block head dimension {h_route} must divide query heads {heads}")


def normalize_per_query_routes(
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-copy ``[B_route, H_route, Q, cap]`` and ``[B_route, H_route, Q]`` views."""
    if indices.ndim == 2:
        return indices.unsqueeze(0).unsqueeze(0), counts.unsqueeze(0).unsqueeze(0)
    return indices, counts


def normalize_shared_force_blocks(
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous 2-D/1-D views for shared-across-heads bitmask construction."""
    if indices.ndim == 4:
        return (
            indices.squeeze(0).squeeze(0).contiguous(),
            counts.squeeze(0).squeeze(0).contiguous(),
        )
    return indices, counts


def slice_force_blocks_for_heads(
    indices: torch.Tensor | None,
    counts: torch.Tensor | None,
    *,
    start_head: int,
    end_head: int,
    total_heads: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Slice 4-D/3-D per-head block routes to ``[start_head, end_head)``."""
    if indices is None or counts is None or indices.ndim == 2 or indices.shape[1] == 1:
        return indices, counts
    h_route = indices.shape[1]
    group = total_heads // h_route
    if start_head % group != 0 or end_head % group != 0:
        raise ValueError(
            "head_slices must align with forced block head groups "
            f"(route heads={h_route}, query heads={total_heads})"
        )
    rh0, rh1 = start_head // group, end_head // group
    return indices[:, rh0:rh1], counts[:, rh0:rh1]


def build_portable_force_block_bitmask(
    indices: torch.Tensor, counts: torch.Tensor, sparse_key_blocks: int
) -> torch.Tensor:
    """Pack unique active block indices into 32-bit words without reading them on the host."""
    indices, counts = normalize_shared_force_blocks(indices, counts)
    active = torch.arange(indices.shape[1], device=indices.device)[None, :] < counts[:, None]
    safe_ids = torch.where(active, indices, 0).long()
    bits = (1 << (safe_ids % 32)) * active
    words = torch.zeros(
        (indices.shape[0], (sparse_key_blocks + 31) // 32), dtype=torch.int64, device=indices.device
    )
    words.scatter_add_(1, safe_ids // 32, bits)
    return words.to(torch.int32)


# Runtime ratio configuration opaque to Dynamo except for head count and mode.
# Consumers carry ``cudagraph_unsafe`` because automatic CUDA graph replay does
# not guard symbolic custom-class values; explicit CUDA graphs remain valid for
# a fixed profile.
@dataclass(frozen=True, slots=True)
class _SparsePiperRatioProfile(CustomClassBase):
    """Normalized fixed-point ratios; construct from validated Python configuration."""

    units: tuple[int, ...]
    is_scalar: bool = False

    @property
    def num_heads(self) -> int:
        """Number of query heads covered by the profile (1 when scalar-broadcast)."""
        return len(self.units)

    @property
    def is_zero(self) -> bool:
        """Return whether every head keeps zero score-picked blocks (caller routes only)."""
        return bool(self.units) and all(unit == 0 for unit in self.units)

    def expand_units(self, heads: int) -> tuple[int, ...]:
        """Return concrete per-head fixed-point units for ``heads`` query heads."""
        if self.is_scalar:
            return self.units * heads
        if len(self.units) != heads:
            raise ValueError("sparse Piper ratio profile must contain one value per head")
        return self.units


def _profile_guards(profile: _SparsePiperRatioProfile) -> list[int]:
    return [profile.num_heads, int(profile.is_scalar), int(profile.is_zero)]


register_custom_class(
    _SparsePiperRatioProfile,
    typ="symbolic",
    guard_fn=_profile_guards,
    members={
        "num_heads": MemberType.USE_REAL,
        "is_scalar": MemberType.USE_REAL,
        "is_zero": MemberType.USE_REAL,
    },
)


# Immutable launch schedules shared across target policies.
class AttentionSchedule(NamedTuple):
    """Query tile size and warp count selected for an attention launch."""

    block_m: int
    num_warps: int


class MinmaxScoreSchedule(NamedTuple):
    """Tile dimensions and fence policy selected for fused FP32 min/max summary scoring."""

    block_m: int
    block_n: int
    block_k: int
    lds_only_fences: bool = False


# Backend producer/consumer protocols.
class PrepareOperands(Protocol):
    def __call__(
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
    ) -> _PreparedSparsePiperOperands: ...


class LaunchAttention(Protocol):
    """Run validated query windows against an immutable context."""

    @property
    def context(self) -> _PreparedSparsePiperContext: ...

    def __call__(
        self,
        query_state: _PreparedSparsePiperQuery,
        output: torch.Tensor,
        *,
        query_block_offset: int = 0,
        query_block_count: int | None = None,
        coarse_output: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None: ...


class BindAttention(Protocol):
    def __call__(self, context: _PreparedSparsePiperContext) -> LaunchAttention: ...


@dataclass(frozen=True, slots=True)
class AttentionBackend:
    """Producer storage contract and mandatory context binding operation."""

    value_format: ValueFormat
    prepare: PrepareOperands
    bind: BindAttention
    skip_dense_routing: bool = False

    def bind_context(self, context: _PreparedSparsePiperContext) -> LaunchAttention:
        """Validate the producer's format and own its immutable context."""
        if context.value_format is not self.value_format:
            raise ValueError(f"sparse Piper backend requires {self.value_format.name} V storage")
        return self.bind(context)


class SelectRoutes(Protocol):
    def __call__(
        self,
        scores: torch.Tensor,
        routes: torch.Tensor,
        head_keep_blocks: torch.Tensor,
        route_head_offsets: torch.Tensor,
        *,
        query_block_offset: int,
        force_block_mask: torch.Tensor | None = None,
    ) -> None: ...


class MinmaxScores(Protocol):
    def __call__(
        self,
        query_summary: torch.Tensor,
        key_primary: torch.Tensor,
        key_aux: torch.Tensor,
        *,
        score_scale: float | None = None,
    ) -> torch.Tensor: ...


class SequenceSummaries(Protocol):
    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        routing_mode: int,
        block_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
