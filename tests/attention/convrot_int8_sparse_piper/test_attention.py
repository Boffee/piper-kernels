"""End-to-end ConvRot INT8-to-sparse-Piper fusion tests."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops
from lib.sparse_piper import reference_value_storage
from torch.nn import functional as F  # noqa: N812

from piper_kernels import SparsePiperAttention
from piper_kernels.attention._convrot_int8_sparse_piper import (
    key,
    query,
    value,
)
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._sparse_piper import _quantized_dispatch

from ._helpers import projection_available

_ = (key, query, value)
_MINMAX_ROUTING = 0

_BATCH = 1
_SEQUENCE = 192
_INPUT_FEATURES = 256
_HEADS = 2
_HEAD_DIM = 128
_ROTARY_DIM = 96
_SPARSE_KEY_BLOCKS = 2

type _QuantizedQueryOperands = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type _QuantizedKeyOperands = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]
type _QuantizedValueOperands = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class _Operands:
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    query_weight: torch.Tensor
    key_weight: torch.Tensor
    value_weight: torch.Tensor
    query_weight_scale: torch.Tensor
    key_weight_scale: torch.Tensor
    value_weight_scale: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor


def _operands(
    *, batch: int = _BATCH, sequence_length: int = _SEQUENCE, heads: int = _HEADS
) -> _Operands:
    torch.manual_seed(199)
    input_qdata = torch.randint(
        -127,
        128,
        (batch, sequence_length, _INPUT_FEATURES),
        device="cuda",
        dtype=torch.int8,
    )
    input_scale = (
        torch.rand(
            (batch, sequence_length),
            device="cuda",
            dtype=torch.float32,
        )
        .mul_(0.01)
        .add_(0.001)
    )
    weights = tuple(
        torch.randint(
            -127,
            128,
            (heads * _HEAD_DIM, _INPUT_FEATURES),
            device="cuda",
            dtype=torch.int8,
        )
        for _ in range(3)
    )
    weight_scales = tuple(
        torch.rand(
            (heads * _HEAD_DIM, 1),
            device="cuda",
            dtype=torch.float32,
        )
        .mul_(0.01)
        .add_(0.001)
        for _ in range(3)
    )
    norms = tuple(
        torch.rand((_HEAD_DIM,), device="cuda", dtype=torch.float32).add_(0.5).bfloat16()
        for _ in range(2)
    )
    angles = torch.rand(
        (sequence_length, _ROTARY_DIM),
        device="cuda",
        dtype=torch.float32,
    ).mul_(2 * torch.pi)
    return _Operands(
        input_qdata,
        input_scale,
        *weights,
        *weight_scales,
        *norms,
        angles.cos().contiguous(),
        angles.sin().contiguous(),
    )


def _value_format() -> ValueFormat:
    return ValueFormat.AMD_WMMA if torch.version.hip is not None else ValueFormat.TRANSPOSED


def _prepare(
    operands: _Operands,
    *,
    block_lengths: torch.Tensor | None = None,
) -> tuple[_QuantizedQueryOperands, _QuantizedKeyOperands, _QuantizedValueOperands]:
    prepared_query = query._launch_query_projection_range(
        operands.input_qdata,
        operands.input_scale,
        operands.query_weight,
        operands.query_weight_scale,
        operands.query_norm,
        operands.cos,
        operands.sin,
        1e-5,
        _HEAD_DIM**-0.5,
        _MINMAX_ROUTING,
        block_lengths,
    )
    prepared_key = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default(
        operands.input_qdata,
        operands.input_scale,
        operands.key_weight,
        operands.key_weight_scale,
        operands.key_norm,
        operands.cos,
        operands.sin,
        1e-5,
        _MINMAX_ROUTING,
        block_lengths,
    )
    prepared_value = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default(
        operands.input_qdata,
        operands.input_scale,
        operands.value_weight,
        operands.value_weight_scale,
        block_lengths,
        value_format=int(_value_format()),
    )
    return prepared_query, prepared_key, prepared_value


def _run_sparse_piper_attention_from_quantized(  # noqa: PLR0913
    prepared_query: _QuantizedQueryOperands,
    prepared_key: _QuantizedKeyOperands,
    prepared_value: _QuantizedValueOperands,
    attention: SparsePiperAttention,
    *,
    logical_sequence_length: int,
    sparse_key_blocks: int,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    context = _quantized_dispatch._prepare_quantized_sparse_piper_context(
        *prepared_key,
        *prepared_value,
        attention._ratio_profile,
        sparse_key_blocks,
        logical_sequence_length,
        attention._routing_mode,
        block_lengths,
        coarse_scale,
        coarse_key_blocks,
        sparse_query_blocks,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
    )
    prepared, coarse_output = _quantized_dispatch._prepare_quantized_sparse_piper_query(
        context, *prepared_query, global_block_offset=0
    )
    query_tensor = prepared_query[0]
    sequence_length = _quantized_dispatch._quantized_attention_output_sequence_length(
        query_tensor, logical_sequence_length, block_lengths
    )
    output = query_tensor.new_empty(
        (query_tensor.shape[0], sequence_length, query_tensor.shape[1], query_tensor.shape[3]),
        dtype=torch.bfloat16,
    )
    _quantized_dispatch._launch_quantized_sparse_piper_attention(
        prepared,
        output.transpose(1, 2),
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
    )
    return output


def _materialize_qk(
    operands: _Operands,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    norm: torch.Tensor,
) -> torch.Tensor:
    batch, sequence_length, _input_features = operands.input_qdata.shape
    heads = weight.shape[0] // _HEAD_DIM
    ensure_convrot_int8_linear_ops()
    projected = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        operands.input_qdata,
        operands.input_scale,
        weight,
        weight_scale,
        None,
        torch.bfloat16,
    ).view(batch, sequence_length, heads, _HEAD_DIM)
    normalized = F.rms_norm(projected, (_HEAD_DIM,), norm, 1e-5)
    rotary_dim = operands.cos.shape[1]
    rotary = normalized[..., :rotary_dim]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = operands.cos.to(torch.bfloat16)[None, :, None, :]
    sin = operands.sin.to(torch.bfloat16)[None, :, None, :]
    rotary = rotary * cos + rotated * sin
    return torch.cat((rotary, normalized[..., rotary_dim:]), dim=-1).contiguous()


def _materialize_value(operands: _Operands) -> torch.Tensor:
    batch, sequence_length, _input_features = operands.input_qdata.shape
    ensure_convrot_int8_linear_ops()
    return torch.ops.piper_kernels.convrot_int8_linear_prepared(
        operands.input_qdata,
        operands.input_scale,
        operands.value_weight,
        operands.value_weight_scale,
        None,
        torch.bfloat16,
    ).view(batch, sequence_length, _HEADS, _HEAD_DIM)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_quantized_sparse_piper_writes_engine_layout() -> None:
    operands = _operands()
    query, key, value = _prepare(operands)
    attention = SparsePiperAttention((0.5, 1.0))

    with torch.no_grad():
        output = _run_sparse_piper_attention_from_quantized(
            query,
            key,
            value,
            attention,
            logical_sequence_length=_SEQUENCE,
            sparse_key_blocks=_SPARSE_KEY_BLOCKS,
        )

    assert output.shape == (_BATCH, _SEQUENCE, _HEADS, _HEAD_DIM)
    assert output.dtype is torch.bfloat16
    assert output.is_contiguous()
    assert bool(torch.isfinite(output).all())


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_quantized_sparse_piper_matches_the_materialized_path() -> None:
    operands = _operands()
    query, key, value = _prepare(operands)
    materialized_query = _materialize_qk(
        operands,
        operands.query_weight,
        operands.query_weight_scale,
        operands.query_norm,
    )
    materialized_key = _materialize_qk(
        operands,
        operands.key_weight,
        operands.key_weight_scale,
        operands.key_norm,
    )
    materialized_value = _materialize_value(operands)
    attention = SparsePiperAttention((1.0, 1.0))

    with torch.no_grad():
        expected = attention(
            materialized_query.transpose(1, 2),
            materialized_key.transpose(1, 2),
            materialized_value.transpose(1, 2),
            sparse_key_blocks=_SPARSE_KEY_BLOCKS,
        ).transpose(1, 2)
        actual = _run_sparse_piper_attention_from_quantized(
            query,
            key,
            value,
            attention,
            logical_sequence_length=_SEQUENCE,
            sparse_key_blocks=_SPARSE_KEY_BLOCKS,
        )

    difference = actual.float() - expected.float()
    relative_l2 = difference.norm() / expected.float().norm()
    assert relative_l2 < 0.025


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize(
    ("batch", "sequence_length"),
    [(1, 65), (1, 127), (2, 129), (1, 193)],
)
def test_ragged_fused_projection_matches_materialized_attention(
    batch: int,
    sequence_length: int,
) -> None:
    operands = _operands(batch=batch, sequence_length=sequence_length)
    prepared_query, prepared_key, prepared_value = _prepare(operands)
    assert not torch.count_nonzero(prepared_query[0][:, :, sequence_length:])
    assert not torch.count_nonzero(prepared_key[0][:, :, sequence_length:])
    storage = prepared_key[0].shape[2]
    value_format = _value_format()
    padding = torch.arange(storage, device=prepared_key[0].device) >= sequence_length
    padding = padding.expand(batch, _HEADS, _HEAD_DIM, storage)
    assert not torch.count_nonzero(
        prepared_value[0][reference_value_storage(padding, value_format)]
    )
    assert all(
        bool(torch.isfinite(metadata).all())
        for metadata in (*prepared_query[1:], *prepared_key[1:], *prepared_value[1:])
    )

    materialized_query = _materialize_qk(
        operands,
        operands.query_weight,
        operands.query_weight_scale,
        operands.query_norm,
    )
    materialized_key = _materialize_qk(
        operands,
        operands.key_weight,
        operands.key_weight_scale,
        operands.key_norm,
    )
    materialized_value = _materialize_value(operands)

    sparse_key_blocks = sequence_length // 64
    attention = SparsePiperAttention((1.0, 1.0))
    with torch.no_grad():
        expected = attention(
            materialized_query.transpose(1, 2),
            materialized_key.transpose(1, 2),
            materialized_value.transpose(1, 2),
            sparse_key_blocks=sparse_key_blocks,
        ).transpose(1, 2)
        actual = _run_sparse_piper_attention_from_quantized(
            prepared_query,
            prepared_key,
            prepared_value,
            attention,
            logical_sequence_length=sequence_length,
            sparse_key_blocks=sparse_key_blocks,
        )

    assert actual.shape == (batch, sequence_length, _HEADS, _HEAD_DIM)
    difference = actual.float() - expected.float()
    relative_l2 = difference.norm() / expected.float().norm()
    assert relative_l2 < 0.025
