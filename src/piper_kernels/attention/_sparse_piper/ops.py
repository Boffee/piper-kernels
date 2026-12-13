"""Public front-door operators and custom_op registration for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS

from . import dispatch
from ._budget import (
    _RATIO_SCALE,
    _normalize_ratio_profile,
    _resolve_head_keep_blocks,
    _resolve_route_layout,
    _SparsePiperRatioProfile,
)
from ._coarse import _apply_coarse_attention_residual_unchecked
from .contracts import (
    ROUTING_NAME_BY_MODE,
    SparseRouting,
    routing_mode_from_name,
    validate_routing_mode,
)
from .validation import (
    validate_attention_inputs,
    validate_coarse_residual_inputs,
    validate_force_blocks,
)

_COARSE_ONLY_RATIO_PROFILE = _SparsePiperRatioProfile(())


class SparsePiperAttention(torch.nn.Module):
    """Sparse attention with an immutable per-query-head ratio profile.

    Replacing this module with another profile of the same head count and routing
    policy reuses compiled graphs, including compatible projection/output fusions.
    Ratios are runtime operator inputs; other shape and model guards still apply.
    """

    def __init__(
        self,
        head_keep_ratios: float | Sequence[float] | torch.Tensor,
        *,
        routing: SparseRouting = "minmax",
    ) -> None:
        super().__init__()
        self._ratio_profile = _normalize_ratio_profile(head_keep_ratios)
        self._routing_mode = routing_mode_from_name(routing)

    @property
    def head_keep_ratios(self) -> tuple[float, ...]:
        """Return the device-independent semantic ratio profile."""
        return tuple(units / _RATIO_SCALE for units in self._ratio_profile.units)

    @property
    def routing(self) -> SparseRouting:
        """Return the block-routing policy selected for this module."""
        return ROUTING_NAME_BY_MODE[self._routing_mode]

    def resolve_head_keep_blocks(
        self,
        sparse_key_blocks: int,
        *,
        num_heads: int | None = None,
    ) -> tuple[int, ...]:
        """Return the physical K64 keep budget for each query head, in head order.

        For score-picked profiles (ratios in ``(0, 1]``), ``sparse_key_blocks``
        must be an integer in [1, 65536]; budgets retain at least one block per
        head and exclude the always-dense key suffix. For zero-ratio profiles
        (exact caller-supplied routes), returns ``0`` per head. For scalar
        profiles, pass ``num_heads`` to broadcast to that head count (or omit it
        for a 1-tuple).

        Call this host-only configuration query outside compiled forward calls,
        using the current module and a concrete sparse prefix size. It allocates
        no tensors and accesses no device state.
        """
        if num_heads is not None:
            if isinstance(num_heads, bool) or not isinstance(num_heads, int):
                raise TypeError("num_heads must be an integer or None")
            if num_heads < 1:
                raise ValueError("num_heads must be positive")
            units = self._ratio_profile.expand_units(num_heads)
        else:
            units = self._ratio_profile.units
        return _resolve_head_keep_blocks(units, sparse_key_blocks)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        sparse_key_blocks: int,
        sparse_query_blocks: int | None = None,
        scale: float | None = None,
        block_lengths: torch.Tensor | None = None,
        force_block_indices: torch.Tensor | None = None,
        force_block_counts: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route leading query blocks over a sparse K64 prefix and dense suffix.

        Without ``block_lengths``, Q/K/V use compact FP16, BF16, or FP32
        ``[batch, sequence, heads, head_dim]`` storage (matching
        :func:`piper_attention`) and output is returned as contiguous
        ``[batch, sequence, heads, head_dim]``.
        Supplying one valid-prefix length per physical K64 block selects
        internally padded storage and returns that same physical layout; padded
        query outputs are unspecified.
        ``sparse_query_blocks`` optionally limits routing to the leading query
        blocks; all later query blocks attend every key block densely. Query heads
        may be an integer multiple of the shared K/V head count. Keep ratios and
        routes belong to query heads; K/V preparation and storage remain shared.

        Experimental fixed-budget forced routing takes contiguous device INT32
        ``force_block_indices[query_blocks, capacity]`` and
        ``force_block_counts[query_blocks]``. Each row's active prefix is shared
        across batches and heads. Counts must lie in [0, capacity]; active block
        indices must be unique and in [0, sparse_key_blocks). The active count
        must fit every head's budget from ``resolve_head_keep_blocks``. These
        value requirements are caller preconditions, not runtime tensor-content
        checks. Forced blocks consume the existing budget; the remainder is
        selected by score. Index/count contents may change at fixed shapes without
        recompiling. Compatible projection/output fusions preserve these runtime
        inputs, including chunked query execution and the independent coarse
        residual. Optional ``sinks`` (strided 1-D FP16/BF16/FP32 ``[heads]``)
        folds natural-log attention sinks into the final FP32 epilogue before any
        optional coarse residual.
        """
        converted_scale = validate_attention_inputs(
            query,
            key,
            value,
            self._ratio_profile,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=sparse_query_blocks,
            scale=scale,
            block_lengths=block_lengths,
            sinks=sinks,
        )
        validate_force_blocks(
            force_block_indices,
            force_block_counts,
            query_blocks=(query.shape[1] + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
            device=query.device,
            batch=query.shape[0],
            heads=query.shape[2],
            allow_per_query_routes=self._ratio_profile.is_zero,
            required=self._ratio_profile.is_zero,
        )
        return _sparse_piper_attention_op(
            query,
            key,
            value,
            self._ratio_profile,
            sparse_key_blocks,
            converted_scale,
            self._routing_mode,
            block_lengths,
            sparse_query_blocks,
            force_block_indices,
            force_block_counts,
            False,
            sinks,
        )


def sparse_piper_coarse_residual(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    coarse_gate: torch.Tensor,
    *,
    routing: SparseRouting,
    coarse_key_blocks: int | None = None,
    coarse_scale: float,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a gated coarse branch using the selected block-summary policy.

    All tensors use ``[batch,sequence,heads,features]`` (matching
    :class:`SparsePiperAttention` and :func:`piper_attention`). Query heads may be
    an integer multiple of the shared K/V head count (grouped-query attention);
    ``coarse_gate`` must match ``query``'s shape. Compact storage may end in one
    partial block. With ``block_lengths``, storage instead holds complete
    physical K64 blocks whose valid rows occupy each block's prefix.
    ``coarse_key_blocks`` defaults to every available K64 block.
    """
    routing_mode = routing_mode_from_name(routing)
    validate_routing_mode(routing_mode)
    resolved_blocks, resolved_scale = validate_coarse_residual_inputs(
        query,
        key,
        value,
        coarse_gate,
        coarse_key_blocks,
        coarse_scale,
        block_lengths,
        routing_label=ROUTING_NAME_BY_MODE[routing_mode],
    )
    needs_grad = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (query, key, value)
    )
    if needs_grad:
        coarse_output = dispatch.run_coarse_blocks(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            resolved_blocks=resolved_blocks,
            coarse_scale=resolved_scale,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
        )
    else:
        coarse_output = _sparse_piper_attention_op(
            query,
            key,
            value,
            _COARSE_ONLY_RATIO_PROFILE,
            resolved_blocks,
            resolved_scale,
            routing_mode,
            block_lengths,
            coarse_only=True,
        )
    return _apply_coarse_attention_residual_unchecked(coarse_output, coarse_gate)


@torch.library.custom_op(
    "piper_kernels::sparse_piper_attention",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _sparse_piper_attention_op(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    sparse_key_blocks: int,
    scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_only: bool = False,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    validate_routing_mode(routing_mode)
    if coarse_only:
        return dispatch.run_coarse_blocks(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            resolved_blocks=sparse_key_blocks,
            coarse_scale=scale,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
        )
    layout = (
        None
        if ratio_profile.is_zero
        else _resolve_route_layout(
            ratio_profile.expand_units(query.shape[2]),
            sparse_key_blocks,
            query.device,
        )
    )
    return dispatch.run_sparse_piper_attention(
        query,
        key,
        value,
        layout,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        scale=scale,
        routing_mode=routing_mode,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        sinks=sinks,
    )


@_sparse_piper_attention_op.register_fake
def _sparse_piper_attention_op_fake(
    query: torch.Tensor,
    _key: torch.Tensor,
    _value: torch.Tensor,
    _ratio_profile: _SparsePiperRatioProfile,
    _sparse_key_blocks: int,
    _scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    _sparse_query_blocks: int | None = None,
    _force_block_indices: torch.Tensor | None = None,
    _force_block_counts: torch.Tensor | None = None,
    coarse_only: bool = False,
    _sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    validate_routing_mode(routing_mode)
    if coarse_only:
        batch, seq_len, heads, head_dim = query.shape
        query_blocks = (
            block_lengths.numel()
            if block_lengths is not None
            else (seq_len + _BLOCK_ROWS - 1) // _BLOCK_ROWS
        )
        return torch.empty(
            (batch, heads, query_blocks, head_dim),
            device=query.device,
            dtype=torch.float32,
        )
    if query.device.type not in ("cuda", "meta"):
        raise ValueError(
            "Sparse Piper Attention requires a supported NVIDIA SM80+ or AMD RDNA4 GPU, "
            f"got {query.device}"
        )
    return torch.empty_like(query, memory_format=torch.contiguous_format)


__all__ = [
    "SparsePiperAttention",
    "sparse_piper_coarse_residual",
]
