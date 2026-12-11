"""Public orchestration for sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._kernels.sparse_piper.layout import SUPPORTED_HEAD_DIMS
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS
from piper_kernels.attention._validation import validate_attention_sinks

from . import _backend
from ._budget import (
    _RATIO_SCALE,
    _normalize_ratio_profile,
    _resolve_head_keep_blocks,
    _resolve_route_layout,
    _ResolvedRouteLayout,
)
from ._contracts import (
    _ROUTING_NAME_BY_MODE,
    SUPPORTED_DTYPES,
    SparseRouting,
    _SparsePiperRatioProfile,
    normalize_per_query_routes,
    routing_mode_from_name,
    validate_block_lengths,
    validate_force_blocks,
    validate_routing_mode,
    validate_sparse_query_blocks,
)
from ._routing import (
    packed_routes_from_sequences,
    packed_routes_from_summaries,
)
from .coarse import _compute_coarse_blocks_unchecked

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
        return _ROUTING_NAME_BY_MODE[self._routing_mode]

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
        converted_scale = _validate_inputs(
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


def _validate_sparse_key_blocks(
    sparse_key_blocks: int,
    *,
    available_sparse_key_blocks: int,
) -> None:
    if isinstance(sparse_key_blocks, bool):
        raise TypeError("sparse_key_blocks must be an integer")
    if torch.compiler.is_compiling():
        torch._check(
            sparse_key_blocks >= 1,
            lambda: "sparse_key_blocks must be positive",
        )
        torch._check(
            sparse_key_blocks <= available_sparse_key_blocks,
            lambda: "sparse_key_blocks cannot exceed the sequence block count",
        )
        return
    if not isinstance(sparse_key_blocks, int):
        raise TypeError("sparse_key_blocks must be an integer")
    if not 1 <= sparse_key_blocks <= available_sparse_key_blocks:
        raise ValueError("sparse_key_blocks must fit the sequence block count")


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ratio_profile: _SparsePiperRatioProfile,
    *,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None,
    scale: float | None,
    block_lengths: torch.Tensor | None,
    sinks: torch.Tensor | None = None,
) -> float:
    tensors = (query, key, value)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must use [batch,sequence,heads,features]")
    if (
        query.shape[0] != key.shape[0]
        or query.shape[1] != key.shape[1]
        or query.shape[3] != key.shape[3]
        or key.shape != value.shape
        or query.shape[2] < 1
        or key.shape[2] < 1
        or query.shape[2] % key.shape[2]
    ):
        raise ValueError(
            "sparse Piper requires matching batch/sequence/features "
            "and query heads divisible by KV heads"
        )
    if query.dtype not in SUPPORTED_DTYPES or any(
        tensor.dtype is not query.dtype for tensor in tensors
    ):
        raise ValueError("sparse Piper Q/K/V must share float16, bfloat16, or float32 dtype")
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must share a device")
    if any(tensor.layout is not torch.strided or tensor.stride(-1) != 1 for tensor in tensors):
        raise ValueError("sparse Piper Q/K/V must have contiguous feature dimensions")
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError("sparse Piper is inference-only and does not support autograd")

    _batch, sequence, heads, head_dim = query.shape
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError("sparse Piper requires head_dim=64 or 128")
    if sequence < 64:
        raise ValueError("sparse Piper requires at least 64 sequence rows")
    if not ratio_profile.is_scalar and ratio_profile.num_heads != heads:
        raise ValueError("sparse Piper ratio profile must contain one value per head")
    if block_lengths is not None:
        validate_block_lengths(
            block_lengths,
            sequence_length=sequence,
            device=query.device,
            context="sparse Piper attention",
            require_contiguous=True,
        )
    _validate_sparse_key_blocks(
        sparse_key_blocks,
        available_sparse_key_blocks=sequence // _BLOCK_ROWS,
    )
    validate_sparse_query_blocks(
        sparse_query_blocks,
        query_blocks=(sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
        context="sparse Piper",
    )
    validate_attention_sinks(
        "sparse Piper",
        sinks,
        heads=heads,
        device=query.device,
    )
    if scale is None:
        return head_dim**-0.5
    return validate_positive_finite_float(
        scale,
        "sparse Piper scale must be finite and positive",
    )


def _run_sparse_piper_attention(  # noqa: PLR0913
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layout: _ResolvedRouteLayout | None,
    *,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None,
    scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute validated sparse routing outside Dynamo tracing."""
    backend = _backend.select_attention_backend(query)
    if backend is None:
        raise ValueError(
            "Sparse Piper Attention requires a supported NVIDIA SM80+ or AMD RDNA4 GPU, "
            f"got {query.device}"
        )
    query_bhsd = query.transpose(1, 2)
    key_bhsd = key.transpose(1, 2)
    value_bhsd = value.transpose(1, 2)
    if layout is None:
        if force_block_indices is None or force_block_counts is None:
            raise ValueError("zero keep ratio requires force_block_indices and force_block_counts")
        routes_4d, counts_3d = normalize_per_query_routes(force_block_indices, force_block_counts)
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        prepared = backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=False,
        ).with_per_query_routes(routes_4d, counts_3d, bind=backend.bind_context)
        prepared.launch(prepared.query, output.transpose(1, 2), sinks=sinks)
        return output
    sparse_key_rows = sparse_key_blocks * _BLOCK_ROWS
    sparse_key = key_bhsd[:, :, :sparse_key_rows]
    force_block_mask = None
    if force_block_indices is not None and not layout.keeps_all_blocks(sparse_key_blocks):
        assert force_block_counts is not None
        force_block_mask = _backend.build_force_block_bitmask(
            force_block_indices, force_block_counts, sparse_key_blocks
        )
    # Take min/max routing summaries from the Q/K quantization pass
    # unless this call keeps every block, which needs no summaries at all.
    fuse_summaries = not layout.keeps_all_blocks(
        sparse_key_blocks
    ) and _backend.use_fused_operand_preparation(query_bhsd, key_bhsd, routing_mode)
    if not fuse_summaries:
        routes = packed_routes_from_sequences(
            query_bhsd,
            sparse_key,
            layout,
            routing_mode,
            block_lengths,
            skip_dense_routing=backend.skip_dense_routing,
            force_block_mask=force_block_mask,
            validate=False,
        )
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        prepared = backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
        ).with_routes(
            routes.indices,
            routes.head_keep_blocks,
            routes.route_head_offsets,
            bind=backend.bind_context,
        )
    else:
        operands = backend.prepare(
            query_bhsd,
            scale,
            sparse_key_blocks=sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            emit_summaries=True,
        )
        assert operands.query_summary is not None
        assert operands.key_summary is not None
        assert operands.key_aux is not None
        routes = packed_routes_from_summaries(
            operands.query_summary,
            operands.key_summary,
            operands.key_aux,
            layout,
            routing_mode,
            skip_dense_routing=backend.skip_dense_routing,
            force_block_mask=force_block_mask,
            validate=False,
        )
        prepared = operands.with_routes(
            routes.indices,
            routes.head_keep_blocks,
            routes.route_head_offsets,
            bind=backend.bind_context,
        )
        # Release the routing summaries, then allocate the output, so neither
        # coexists with the other or with routing's scratch storage.
        del operands
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    prepared.launch(prepared.query, output.transpose(1, 2), sinks=sinks)
    return output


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
        return _compute_coarse_blocks_unchecked(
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
    return _run_sparse_piper_attention(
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
