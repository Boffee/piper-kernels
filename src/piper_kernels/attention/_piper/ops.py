"""Public front-door operators and custom_op registrations for Unified K64 Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton.targets import AcceleratorTarget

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
from .contracts import TILE_ROWS as _BLOCK_ROWS
from .validation import (
    decode_op_window,
    validate_coarse_residual_inputs,
    validate_force_blocks,
    validate_lse_waves,
    validate_op_window_bound,
    validate_piper_attention_inputs,
    validate_sparse_attention_inputs,
)

_COARSE_ONLY_RATIO_PROFILE = _SparsePiperRatioProfile(())


@torch.library.custom_op("piper_kernels::piper_attention", mutates_args=())
def _triton_piper_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    window_left: int = -1,
    window_right: int = -1,
    return_lse: bool = False,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Unified-K64 dense/causal/windowed Piper Attention."""
    eff_left, eff_right = decode_op_window(window_left, window_right)
    if not dispatch.supports_target(AcceleratorTarget.from_device(query.device)):
        raise ValueError(
            f"Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
        )
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    lse = (
        torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
        if return_lse
        else None
    )
    if query.shape[0] > 0:
        dispatch.run_dense_k64_attention(
            query,
            key,
            value,
            scale=scale,
            is_causal=is_causal,
            window_left=eff_left,
            window_right=eff_right,
            sinks=sinks,
            return_lse=return_lse,
            output=output,
            lse=lse,
        )
    if return_lse:
        assert lse is not None
        return output, lse
    return output, query.new_empty((0,), dtype=torch.float32)


@_triton_piper_attention.register_fake
def _triton_piper_attention_fake(
    query: torch.Tensor,
    _key: torch.Tensor,
    _value: torch.Tensor,
    _scale: float,
    _is_causal: bool,
    window_left: int = -1,
    window_right: int = -1,
    return_lse: bool = False,
    _sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_op_window_bound(window_left, "window_left")
    validate_op_window_bound(window_right, "window_right")
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    lse = (
        torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
        if return_lse
        else query.new_empty((0,), dtype=torch.float32)
    )
    return out, lse


@overload
def piper_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def piper_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def piper_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def piper_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute dense, causal, or windowed quantized attention, including grouped queries.

    ``query``, ``key``, and ``value`` use strided
    ``[batch, sequence, heads, head_dim]`` tensors on the same device, with
    matching FP16 or BF16 dtype, batch size, and head dimension of 64, 128, or 256.
    The final dimension must be contiguous; outer dimensions may be strided.
    Key and value shapes match. Head counts and sequence lengths must be positive;
    query heads must be an integer multiple of KV heads. Query head ``h`` uses
    KV head ``h // (query_heads // kv_heads)`` without repeating K/V storage.

    ``scale`` must be finite and positive and defaults to ``head_dim**-0.5``.
    Non-causal calls allow different query and key lengths. ``is_causal=True``
    requires equal lengths and caps the effective right window bound at ``0``.
    ``window_left`` and ``window_right`` are inclusive non-negative token
    distances (or ``None`` for unlimited): query position ``q_pos`` attends
    key position ``k_pos`` iff ``q_pos - window_left <= k_pos <= q_pos + eff_right``.
    Queries whose visible key intersection is empty return ``0.0`` output and
    ``-inf`` LSE (or ``sinks`` when ``sinks`` is provided).

    Optional ``sinks`` adds a natural-log logit to each query's softmax
    denominator with zero value contribution (``O * sigmoid(LSE - s)`` and
    ``logaddexp(LSE, s)``). Accepts strided 1-D FP16, BF16, or FP32 tensors on
    the query device with shape ``[query_heads]``.

    Pass ``return_lse=True`` to receive ``(output, lse)`` with FP32 natural-log
    ``lse`` of shape ``[batch, query_sequence, query_heads]``. Without
    ``return_lse``, returns a tensor with the query's shape, dtype, and device,
    without mutating the inputs. This operator is inference-only: detach inputs
    or use ``torch.no_grad()`` / ``torch.inference_mode()`` when they require
    gradients.

    INT8 Q/K/V and UINT8 probabilities approximate floating-point attention.
    K and V are centered independently per 64-token block (``K64 + V64``) across
    both dense and sparse Piper Attention, making KV preparation token-sharding
    friendly across 64-token shard boundaries while eliminating cross-block
    reductions. Native backends cover NVIDIA SM8x/SM12x and AMD RDNA4
    (gfx1200/gfx1201). CPU and unsupported GPU devices raise ``ValueError``
    (``meta`` and CUDA ``FakeTensorMode`` shape tracing remain supported).
    Cross-backend bitwise equality is not promised.
    """
    converted_scale, resolved_left, resolved_right = validate_piper_attention_inputs(
        query,
        key,
        value,
        scale,
        is_causal,
        window_left,
        window_right,
        sinks,
        return_lse,
    )
    if query.device.type != "meta":
        is_compiling = torch.compiler.is_compiling()
        fake_inputs = (query, key, value) if sinks is None else (query, key, value, sinks)
        is_standalone_fake = (not is_compiling) and (detect_fake_mode(fake_inputs) is not None)
        if is_standalone_fake:
            if query.device.type != "cuda":
                raise ValueError(
                    f"Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
                )
        else:
            target = AcceleratorTarget.from_device(query.device)
            if not dispatch.supports_target(target):
                raise ValueError(
                    f"Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
                )
    output, lse = _triton_piper_attention(
        query,
        key,
        value,
        converted_scale,
        is_causal,
        resolved_left,
        resolved_right,
        return_lse,
        sinks,
    )
    return (output, lse) if return_lse else output


def merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge multi-wave attention outputs, natural-log LSE values, and optional sinks.

    Args:
        outputs: Non-empty sequence of strided attention outputs sharing shape
            ``[..., head_dim]`` (at least 1-D), device, and dtype in
            ``{float16, bfloat16, float32, float64}``.
        lses: Matching-length sequence of strided natural-log LSE tensors sharing
            shape ``outputs[0].shape[:-1]`` and device, each independently using a dtype
            in ``{float16, bfloat16, float32, float64}``.
        sinks: Optional strided natural-log attention sink tensor on the same device
            with dtype in ``{float16, bfloat16, float32, float64}`` and same-rank shape
            matching or broadcasting (via size-1 axes, e.g., ``[1, 1, H]`` for
            ``[B, S, H]``) to ``outputs[0].shape[:-1]``. Adds ``exp(sinks)`` once to
            the merged softmax denominator with zero value contribution.

    Returns:
        ``(merged_out, merged_lse)`` with ``merged_out`` cast back to
        ``outputs[0].dtype`` and ``merged_lse`` in ``float64`` if any input uses
        ``float64``, otherwise ``float32``. Accumulates under disabled autocast with
        exact ``-inf`` wave/sink masking and ``NaN`` propagation (``+inf`` LSE or sink
        yields ``NaN``), supporting differentiable autograd, eager execution, and
        ``torch.compile(fullgraph=True)``.
    """
    ref_shape, ref_dtype, ref_device = validate_lse_waves(outputs, lses, sinks)
    return dispatch.run_merge_attention_lse(
        outputs,
        lses,
        sinks=sinks,
        ref_shape=ref_shape,
        ref_dtype=ref_dtype,
        ref_device=ref_device,
    )


@dataclass(frozen=True, slots=True, init=False, repr=False)
class SparsePiperConfig:
    """Immutable per-head keep-ratio and routing configuration for sparse Piper Attention.

    Construct once outside compiled regions and pass to :func:`sparse_piper_attention`
    or :func:`projected_attention` so layers with different per-head keep ratios reuse
    a single ``torch.compile`` graph (guarded only on head count, scalar/zero mode,
    and routing policy).
    """

    _ratio_profile: _SparsePiperRatioProfile
    _routing: SparseRouting

    def __init__(
        self,
        head_keep_ratios: float | Sequence[float] | torch.Tensor,
        *,
        routing: SparseRouting = "minmax",
    ) -> None:
        ratio_profile = _normalize_ratio_profile(head_keep_ratios)
        routing_mode = routing_mode_from_name(routing)
        object.__setattr__(self, "_ratio_profile", ratio_profile)
        object.__setattr__(self, "_routing", ROUTING_NAME_BY_MODE[routing_mode])

    def __repr__(self) -> str:
        ratios: float | tuple[float, ...] = (
            self.head_keep_ratios[0] if self._ratio_profile.is_scalar else self.head_keep_ratios
        )
        return f"SparsePiperConfig({ratios!r}, routing={self._routing!r})"

    @property
    def _routing_mode(self) -> int:
        return routing_mode_from_name(self._routing)

    @property
    def head_keep_ratios(self) -> tuple[float, ...]:
        """Return the device-independent semantic ratio profile."""
        return tuple(units / _RATIO_SCALE for units in self._ratio_profile.units)

    @property
    def routing(self) -> SparseRouting:
        """Return the block-routing policy selected for this configuration."""
        return self._routing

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
        using the current configuration and a concrete sparse prefix size. It
        allocates no tensors and accesses no device state.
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


def sparse_piper_attention(  # noqa: PLR0913 - public sparse attention entry point
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    config: SparsePiperConfig,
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

    ``config`` is a pre-constructed :class:`SparsePiperConfig` holding the
    per-head keep ratios and routing policy so ratio normalization stays off
    the inference path and layers with different keep ratios share a single
    ``torch.compile`` graph.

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
    must fit every head's budget from ``config.resolve_head_keep_blocks``.
    These value requirements are caller preconditions, not runtime
    tensor-content checks. Forced blocks consume the existing budget; the
    remainder is selected by score. Index/count contents may change at fixed
    shapes without recompiling. Compatible projection/output fusions preserve
    these runtime inputs, including chunked query execution and the
    independent coarse residual. Optional ``sinks`` (strided 1-D
    FP16/BF16/FP32 ``[heads]``) folds natural-log attention sinks into the
    final FP32 epilogue before any optional coarse residual.
    """
    if not isinstance(config, SparsePiperConfig):
        raise TypeError("sparse_piper_attention config must be a SparsePiperConfig instance")
    converted_scale = validate_sparse_attention_inputs(
        query,
        key,
        value,
        config._ratio_profile,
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
        allow_per_query_routes=config._ratio_profile.is_zero,
        required=config._ratio_profile.is_zero,
    )
    return _sparse_piper_attention_op(
        query,
        key,
        value,
        config._ratio_profile,
        sparse_key_blocks,
        converted_scale,
        config._routing_mode,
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
    :func:`sparse_piper_attention` and :func:`piper_attention`). Query heads may be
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
            f"Sparse Piper Attention requires a supported CUDA or ROCm GPU, got {query.device}"
        )
    return torch.empty_like(query, memory_format=torch.contiguous_format)


__all__ = [
    "SparsePiperConfig",
    "merge_attention_lse",
    "piper_attention",
    "sparse_piper_attention",
    "sparse_piper_coarse_residual",
]
