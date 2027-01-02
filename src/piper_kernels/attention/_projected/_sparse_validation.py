"""Unified dense/sparse attention mode and coarse-residual validation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from piper_kernels._validation import (
    require_int_in_range,
    validate_nonnegative_int,
    validate_positive_finite_float,
)
from piper_kernels.attention._piper import SparsePiperConfig
from piper_kernels.attention._piper.validation import (
    validate_block_lengths,
    validate_force_blocks,
    validate_sparse_query_blocks,
)

from ._specs import AttentionStream, PrimaryInput, SparseSpec, is_strided_float, validate_weight


def _validate_coarse_gate_operand(
    stream: AttentionStream,
    *,
    primary: PrimaryInput,
    q_heads: int,
    head_dim: int,
    operator: str,
) -> bool:
    """Validate one stream's optional coarse gate; return whether coarse gating is enabled."""
    cg, cgw, cgb = stream.coarse_gate, stream.coarse_gate_weight, stream.coarse_gate_bias
    if cg is not None and cgw is not None:
        raise ValueError("Specify at most one of coarse_gate or coarse_gate_weight")
    if cgb is not None and cgw is None:
        raise ValueError("coarse_gate_bias requires coarse_gate_weight")
    if cg is None and cgw is None:
        return False
    if cg is not None:
        expected_shape = (primary.batch, primary.seq_q, q_heads, head_dim)
        if not is_strided_float(
            cg, device=primary.device, shape=expected_shape, dtype=primary.dtype
        ):
            raise ValueError(
                f"coarse_gate must be a strided {primary.dtype} tensor of shape "
                f"{expected_shape} on {primary.device}"
            )
        return True
    assert cgw is not None
    gate_out = validate_weight(
        cgw,
        cgb,
        name="coarse_gate",
        expected_in=primary.in_features,
        expected_dtype=primary.dtype,
        device=primary.device,
        operator=operator,
    )
    if gate_out != q_heads * head_dim:
        raise ValueError(
            f"coarse_gate_weight must produce {q_heads * head_dim} features, got {gate_out}"
        )
    return True


def _check_bound(condition: bool | torch.SymBool, message: str) -> None:
    if torch.compiler.is_compiling() or isinstance(condition, torch.SymBool):
        torch._check(condition, lambda: message)
    elif not condition:
        raise ValueError(message)


def _check_block_bound(value: int, max_value: int, message: str) -> None:
    _check_bound(value <= max_value, message)


def _validate_sparse_routing(
    spec: SparseSpec,
    *,
    batch: int | torch.SymInt,
    seq_q: int | torch.SymInt,
    device: torch.device,
    q_heads: int,
    operator: str,
) -> None:
    if spec.key_blocks is None:
        raise ValueError(f"Sparse {operator} requires a positive int sparse_key_blocks")
    key_blocks = require_int_in_range(
        spec.key_blocks,
        name=f"{operator} sparse_key_blocks",
        minimum=1,
        allow_symint=True,
    )
    if spec.query_blocks is not None:
        validate_nonnegative_int(
            spec.query_blocks,
            f"Sparse {operator} sparse_query_blocks must be >= 0 or None",
        )
    _check_block_bound(
        64, cast(int, seq_q), f"Sparse {operator} requires at least 64 sequence rows"
    )
    assert spec.config is not None
    profile = spec.config._ratio_profile
    if not profile.is_scalar and profile.num_heads != q_heads:
        raise ValueError(
            f"SparsePiperConfig profile has {profile.num_heads} heads, but q_weight has {q_heads}"
        )

    if spec.block_lengths is not None:
        if not isinstance(spec.block_lengths, torch.Tensor):
            raise ValueError(f"{operator} block_lengths must be a torch.Tensor or None")
        validate_block_lengths(
            spec.block_lengths,
            sequence_length=cast(int, seq_q),
            device=device,
            context=operator,
            require_contiguous=True,
        )
    if not profile.is_zero:
        _check_block_bound(
            key_blocks,
            65536,
            f"{operator} sparse_key_blocks must fit the sequence block count",
        )
    _check_block_bound(
        key_blocks,
        cast(int, seq_q // 64),
        f"{operator} sparse_key_blocks must fit the sequence block count",
    )
    query_blocks = cast(int, (seq_q + 63) // 64)
    validate_sparse_query_blocks(
        spec.query_blocks,
        query_blocks=query_blocks,
        context=operator,
    )
    if spec.coarse_key_blocks is not None:
        coarse_blocks = require_int_in_range(
            spec.coarse_key_blocks,
            name=f"{operator} coarse_key_blocks",
            minimum=1,
            allow_symint=True,
        )
        max_coarse_blocks = (
            spec.block_lengths.numel() if spec.block_lengths is not None else query_blocks
        )
        _check_block_bound(
            coarse_blocks,
            max_coarse_blocks,
            f"{operator} coarse_key_blocks cannot exceed available K64 blocks",
        )
    validate_force_blocks(
        spec.force_block_indices,
        spec.force_block_counts,
        query_blocks=query_blocks,
        device=device,
        batch=cast(int, batch),
        heads=q_heads,
        allow_per_query_routes=profile.is_zero,
        required=profile.is_zero,
    )


def _validate_sparse_stream_alignment(
    spec: SparseSpec,
    *,
    primaries: Sequence[PrimaryInput],
    is_empty: Sequence[bool],
    operator: str,
) -> None:
    if len(primaries) <= 1:
        return
    active_indices = [i for i, empty in enumerate(is_empty) if not empty]
    last_active = active_indices[-1]
    align_msg = (
        f"Sparse {operator} requires non-final nonempty streams "
        "(and all nonempty streams when block_lengths is provided) to have "
        "K64-aligned sequence lengths"
    )
    for idx in active_indices:
        if spec.block_lengths is not None or idx != last_active:
            _check_bound(primaries[idx].seq_q % 64 == 0, align_msg)


def _validate_sparse_coarse(
    spec: SparseSpec,
    *,
    streams: Sequence[AttentionStream],
    primaries: Sequence[PrimaryInput],
    q_heads: int,
    head_dim: int,
    operator: str,
) -> None:
    any_coarse = False
    for stream, primary in zip(streams, primaries, strict=True):
        any_coarse = (
            _validate_coarse_gate_operand(
                stream, primary=primary, q_heads=q_heads, head_dim=head_dim, operator=operator
            )
            or any_coarse
        )
    if not any_coarse:
        if spec.coarse_scale is not None or spec.coarse_key_blocks is not None:
            raise ValueError(
                "coarse_scale and coarse_key_blocks require coarse_gate or coarse_gate_weight"
            )
        return
    if spec.coarse_scale is None:
        raise ValueError("Sparse coarse residual requires a finite positive coarse_scale")
    validate_positive_finite_float(
        spec.coarse_scale, f"{operator} coarse_scale must be finite and positive"
    )


def validate_attention_mode(  # noqa: PLR0913
    spec: SparseSpec,
    *,
    streams: Sequence[AttentionStream],
    primaries: Sequence[PrimaryInput],
    is_empty: Sequence[bool],
    total_seq_q: int | torch.SymInt,
    total_seq_kv: int | torch.SymInt,
    q_heads: int,
    head_dim: int,
    operator: str,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    kv_input: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
) -> None:
    """Validate dense/sparse attention mode, window bounds, K64 alignment, and coarse gates."""
    if not isinstance(is_causal, bool):
        raise TypeError(f"{operator} is_causal must be boolean")
    if window_left is not None:
        validate_nonnegative_int(
            window_left, f"{operator} window_left must be None or a nonnegative integer"
        )
    if window_right is not None:
        validate_nonnegative_int(
            window_right, f"{operator} window_right must be None or a nonnegative integer"
        )

    if spec.config is None:
        sparse_only = (
            spec.key_blocks,
            spec.query_blocks,
            spec.block_lengths,
            spec.force_block_indices,
            spec.force_block_counts,
            spec.coarse_scale,
            spec.coarse_key_blocks,
        )
        stream_coarse = any(
            s.coarse_gate is not None
            or s.coarse_gate_weight is not None
            or s.coarse_gate_bias is not None
            for s in streams
        )
        if any(arg is not None for arg in sparse_only) or stream_coarse:
            raise ValueError(f"{operator} sparse/coarse arguments require a SparsePiperConfig")
        if is_causal and total_seq_q != total_seq_kv:
            raise ValueError(
                f"Causal {operator} requires equal query and key lengths, "
                f"got {total_seq_q}/{total_seq_kv}"
            )
        if len(streams) > 1 or any(is_empty):
            _check_bound(total_seq_q >= 1, f"{operator} requires at least one nonempty stream")
        return

    if not isinstance(spec.config, SparsePiperConfig):
        raise TypeError(f"{operator} sparse must be a SparsePiperConfig instance")
    if kv_input is not None or kv_cos is not None:
        raise ValueError(f"Sparse {operator} supports self-attention only (kv_input=None)")
    if is_causal or window_left is not None or window_right is not None:
        raise ValueError(f"Sparse {operator} supports non-causal full-range routing only")
    _validate_sparse_stream_alignment(
        spec, primaries=primaries, is_empty=is_empty, operator=operator
    )
    _validate_sparse_routing(
        spec,
        batch=primaries[0].batch,
        seq_q=total_seq_q,
        device=primaries[0].device,
        q_heads=q_heads,
        operator=operator,
    )
    _validate_sparse_coarse(
        spec,
        streams=streams,
        primaries=primaries,
        q_heads=q_heads,
        head_dim=head_dim,
        operator=operator,
    )


__all__ = ["validate_attention_mode"]
