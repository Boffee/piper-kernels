"""Dense/sparse attention mode and coarse-residual validation for ``projected_attention``."""

from __future__ import annotations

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

from ._specs import PrimaryInput, SparseSpec, is_strided_float, validate_weight


def _validate_sparse_coarse(
    spec: SparseSpec,
    *,
    batch: int | torch.SymInt,
    seq_q: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
    q_heads: int,
    head_dim: int,
    in_features: int | torch.SymInt,
) -> None:
    if spec.coarse_gate is not None and spec.coarse_gate_weight is not None:
        raise ValueError("Specify at most one of coarse_gate or coarse_gate_weight")
    if spec.coarse_gate_bias is not None and spec.coarse_gate_weight is None:
        raise ValueError("coarse_gate_bias requires coarse_gate_weight")
    has_coarse = spec.coarse_gate is not None or spec.coarse_gate_weight is not None
    if not has_coarse:
        if spec.coarse_scale is not None or spec.coarse_key_blocks is not None:
            raise ValueError(
                "coarse_scale and coarse_key_blocks require coarse_gate or coarse_gate_weight"
            )
        return
    if spec.coarse_scale is None:
        raise ValueError("Sparse coarse residual requires a finite positive coarse_scale")
    validate_positive_finite_float(
        spec.coarse_scale, "projected_attention coarse_scale must be finite and positive"
    )
    if spec.coarse_gate is not None:
        expected_shape = (batch, seq_q, q_heads, head_dim)
        if not is_strided_float(spec.coarse_gate, device=device, shape=expected_shape, dtype=dtype):
            raise ValueError(
                f"coarse_gate must be a strided {dtype} tensor of shape "
                f"{expected_shape} on {device}"
            )
        return
    assert spec.coarse_gate_weight is not None
    gate_out = validate_weight(
        spec.coarse_gate_weight,
        spec.coarse_gate_bias,
        name="coarse_gate",
        expected_in=in_features,
        expected_dtype=dtype,
        device=device,
    )
    if gate_out != q_heads * head_dim:
        raise ValueError(
            f"coarse_gate_weight must produce {q_heads * head_dim} features, got {gate_out}"
        )


def _check_block_bound(value: int, max_value: int, message: str) -> None:
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value <= max_value, lambda: message)
    elif value > max_value:
        raise ValueError(message)


def _validate_sparse_routing(
    spec: SparseSpec,
    *,
    batch: int | torch.SymInt,
    seq_q: int | torch.SymInt,
    device: torch.device,
    q_heads: int,
) -> None:
    if spec.key_blocks is None:
        raise ValueError("Sparse projected_attention requires a positive int sparse_key_blocks")
    key_blocks = require_int_in_range(
        spec.key_blocks,
        name="projected_attention sparse_key_blocks",
        minimum=1,
        allow_symint=True,
    )
    if spec.query_blocks is not None:
        validate_nonnegative_int(
            spec.query_blocks,
            "Sparse projected_attention sparse_query_blocks must be >= 0 or None",
        )
    _check_block_bound(
        64,
        cast(int, seq_q),
        "Sparse projected_attention requires at least 64 sequence rows",
    )
    assert spec.config is not None
    profile = spec.config._ratio_profile
    if not profile.is_scalar and profile.num_heads != q_heads:
        raise ValueError(
            f"SparsePiperConfig profile has {profile.num_heads} heads, but q_weight has {q_heads}"
        )

    if spec.block_lengths is not None:
        if not isinstance(spec.block_lengths, torch.Tensor):
            raise ValueError("projected_attention block_lengths must be a torch.Tensor or None")
        validate_block_lengths(
            spec.block_lengths,
            sequence_length=cast(int, seq_q),
            device=device,
            context="projected_attention",
            require_contiguous=True,
        )
    if not profile.is_zero:
        _check_block_bound(
            key_blocks,
            65536,
            "projected_attention sparse_key_blocks must fit the sequence block count",
        )
    _check_block_bound(
        key_blocks,
        cast(int, seq_q // 64),
        "projected_attention sparse_key_blocks must fit the sequence block count",
    )
    query_blocks = cast(int, (seq_q + 63) // 64)
    validate_sparse_query_blocks(
        spec.query_blocks,
        query_blocks=query_blocks,
        context="projected_attention",
    )
    if spec.coarse_key_blocks is not None:
        coarse_blocks = require_int_in_range(
            spec.coarse_key_blocks,
            name="projected_attention coarse_key_blocks",
            minimum=1,
            allow_symint=True,
        )
        max_coarse_blocks = (
            spec.block_lengths.numel() if spec.block_lengths is not None else query_blocks
        )
        _check_block_bound(
            coarse_blocks,
            max_coarse_blocks,
            "projected_attention coarse_key_blocks cannot exceed available K64 blocks",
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


def validate_attention_mode(
    spec: SparseSpec,
    *,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    primary: PrimaryInput,
    kv_input: torch.Tensor | None,
    kv_cos: torch.Tensor | None,
    q_heads: int,
    head_dim: int,
    seq_kv: int | torch.SymInt,
) -> None:
    """Validate dense/sparse attention mode, window bounds, routing, and coarse residuals."""
    if not isinstance(is_causal, bool):
        raise TypeError("projected_attention is_causal must be boolean")
    if window_left is not None:
        validate_nonnegative_int(
            window_left,
            "projected_attention window_left must be None or a nonnegative integer",
        )
    if window_right is not None:
        validate_nonnegative_int(
            window_right,
            "projected_attention window_right must be None or a nonnegative integer",
        )
    if spec.config is None:
        sparse_only = (
            spec.key_blocks,
            spec.query_blocks,
            spec.block_lengths,
            spec.force_block_indices,
            spec.force_block_counts,
            spec.coarse_gate,
            spec.coarse_gate_weight,
            spec.coarse_gate_bias,
            spec.coarse_scale,
            spec.coarse_key_blocks,
        )
        if any(arg is not None for arg in sparse_only):
            raise ValueError(
                "projected_attention sparse/coarse arguments require a SparsePiperConfig"
            )
        if is_causal and primary.seq_q != seq_kv:
            raise ValueError(
                f"Causal projected_attention requires equal query and key lengths, "
                f"got {primary.seq_q}/{seq_kv}"
            )
        return
    if not isinstance(spec.config, SparsePiperConfig):
        raise TypeError("projected_attention sparse must be a SparsePiperConfig instance")
    if kv_input is not None or kv_cos is not None:
        raise ValueError("Sparse projected_attention supports self-attention only (kv_input=None)")
    if is_causal or window_left is not None or window_right is not None:
        raise ValueError("Sparse projected_attention supports non-causal full-range routing only")
    _validate_sparse_routing(
        spec,
        batch=primary.batch,
        seq_q=primary.seq_q,
        device=primary.device,
        q_heads=q_heads,
    )
    _validate_sparse_coarse(
        spec,
        batch=primary.batch,
        seq_q=primary.seq_q,
        device=primary.device,
        dtype=primary.dtype,
        q_heads=q_heads,
        head_dim=head_dim,
        in_features=primary.in_features,
    )


__all__ = ["validate_attention_mode"]
