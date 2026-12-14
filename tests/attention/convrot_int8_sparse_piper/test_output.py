"""Tests for bounded sparse-attention-to-ConvRot INT8 output fusion."""

from __future__ import annotations

import pytest
import torch
from _accelerators import (
    convrot_int8_sparse_output_available as output_available,
)
from _accelerators import (
    ensure_convrot_int8_linear_ops,
)
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import SparsePiperAttention
from piper_kernels.attention._projected.convrot.int8_sparse_piper import ops as output_fusion

from .test_attention import (
    _HEAD_DIM,
    _HEADS,
    _operands,
    _prepare,
    _run_sparse_piper_attention_from_quantized,
)

_OUTPUT_FEATURES = 320


def assert_fusion_output_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    relative_l2: float = 1e-3,
) -> None:
    """Enforce a relative-L2 pipeline accuracy bound (0.1% by default)."""
    assert actual.shape == expected.shape
    assert actual.dtype is expected.dtype
    assert actual.device == expected.device
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    actual_values, expected_values = actual.double(), expected.double()
    error = (actual_values - expected_values).norm()
    reference_norm = expected_values.norm()
    assert bool(error <= relative_l2 * reference_norm), (
        f"fusion output error norm {error.item():.6g} exceeds "
        f"{relative_l2:g} * reference norm {reference_norm.item():.6g}"
    )


def _projection(
    *,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    weight = torch.randint(
        -127,
        128,
        (_OUTPUT_FEATURES, _HEADS * _HEAD_DIM),
        device="cuda",
        dtype=torch.int8,
    )
    scale = (
        torch.rand((_OUTPUT_FEATURES, 1), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001)
    )
    projected_bias = (
        torch.randn(_OUTPUT_FEATURES, device="cuda", dtype=bias_dtype) if bias else None
    )
    return weight, scale, projected_bias


def _arguments(
    *,
    batch: int,
    sequence_length: int,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
    input_scale: torch.Tensor | None = None,
    block_lengths: torch.Tensor | None = None,
) -> tuple[tuple[object, ...], tuple[object, ...], torch.Tensor]:
    operands = _operands(batch=batch, sequence_length=sequence_length)
    prepared_query, prepared_key, prepared_value = _prepare(operands, block_lengths=block_lengths)
    attention = SparsePiperAttention((0.5, 1.0))
    sparse_key_blocks = max(1, sequence_length // 64)
    weight, scale, projected_bias = _projection(bias=bias, bias_dtype=bias_dtype)
    query_prefix = (
        operands.input_qdata,
        operands.input_scale,
        operands.query_weight,
        operands.query_weight_scale,
        operands.query_norm,
        operands.cos,
        operands.sin,
        1e-5,
        _HEAD_DIM**-0.5,
    )
    attention_tail = (
        *prepared_key,
        *prepared_value,
        attention._ratio_profile,
        sparse_key_blocks,
        sequence_length,
        attention._routing_mode,
    )
    projection_args = (
        weight,
        scale,
        projected_bias,
        _HEADS * _HEAD_DIM,
    )
    with torch.no_grad():
        materialized_attention = _run_sparse_piper_attention_from_quantized(
            prepared_query,
            prepared_key,
            prepared_value,
            attention,
            logical_sequence_length=sequence_length,
            sparse_key_blocks=sparse_key_blocks,
        )
        ensure_convrot_int8_linear_ops()
        expected = torch.ops.piper_kernels.convrot_int8_linear(
            materialized_attention.reshape(batch, sequence_length, _HEADS * _HEAD_DIM),
            weight,
            scale,
            projected_bias,
            _HEADS * _HEAD_DIM,
            None,
            input_scale,
        )
    return (
        (*query_prefix, *attention_tail, *projection_args),
        (*prepared_query, *attention_tail),
        expected,
    )


def _padded_arguments(
    *,
    coarse: bool,
    sparse_query_blocks: int | None,
) -> tuple[tuple[object, ...], torch.Tensor]:
    sequence_length = 192
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    op_arguments, attention_arguments, _unbounded_expected = _arguments(
        batch=1,
        sequence_length=sequence_length,
        bias=True,
        block_lengths=block_lengths,
    )
    projection_arguments = op_arguments[-4:]
    coarse_gate = (
        torch.randn(
            (1, sequence_length, _HEADS, _HEAD_DIM),
            device="cuda",
            dtype=torch.bfloat16,
        )
        if coarse
        else None
    )
    coarse_scale = 0.125 if coarse else None
    coarse_key_blocks = sequence_length // 64 if coarse else None
    attention = SparsePiperAttention((0.5, 1.0))
    prepared_query = attention_arguments[:3]
    prepared_key = attention_arguments[3:9]
    prepared_value = attention_arguments[9:12]
    sparse_key_blocks = sequence_length // 64
    materialized_attention = _run_sparse_piper_attention_from_quantized(
        prepared_query,  # type: ignore[arg-type]
        prepared_key,  # type: ignore[arg-type]
        prepared_value,  # type: ignore[arg-type]
        attention,
        logical_sequence_length=sequence_length,
        sparse_key_blocks=sparse_key_blocks,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        coarse_gate=coarse_gate,
        coarse_scale=coarse_scale,
        coarse_key_blocks=coarse_key_blocks,
    )
    weight, scale, bias, group_size = projection_arguments
    ensure_convrot_int8_linear_ops()
    expected = torch.ops.piper_kernels.convrot_int8_linear(
        materialized_attention.flatten(2),
        weight,
        scale,
        bias,
        group_size,
    )
    return (
        *op_arguments,
        64,
        block_lengths,
        coarse_gate,
        coarse_scale,
        coarse_key_blocks,
        sparse_query_blocks,
    ), expected


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize(
    ("batch", "sequence_length", "query_chunk_rows", "bias"),
    [(1, 64, 64, False), (1, 65, 64, True), (2, 193, 128, True)],
)
@pytest.mark.parametrize("static", [False, True])
def test_projected_query_attention_output_matches_materialized_boundary(
    batch: int,
    sequence_length: int,
    query_chunk_rows: int,
    bias: bool,
    static: bool,
) -> None:
    input_scale = torch.tensor(0.04, device="cuda") if static else None
    arguments, _attention_arguments, expected = _arguments(
        batch=batch,
        sequence_length=sequence_length,
        bias=bias,
        input_scale=input_scale,
    )

    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *arguments, query_chunk_rows, output_input_scale=input_scale
        )

    assert actual.shape == (batch, sequence_length, _OUTPUT_FEATURES)
    assert actual.is_contiguous()
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_projected_query_attention_output_supports_mixed_precision_bias(
    bias_dtype: torch.dtype,
) -> None:
    arguments, _attention_arguments, expected = _arguments(
        batch=1,
        sequence_length=65,
        bias=True,
        bias_dtype=bias_dtype,
    )

    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(*arguments, 64)

    assert actual.dtype is torch.bfloat16
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("forced", [False, True])
def test_projected_query_attention_output_matches_multiple_materialized_q_windows(
    forced: bool,
) -> None:
    sequence_length = 193
    operands = _operands(batch=1, sequence_length=sequence_length)
    prepared_query, prepared_key, prepared_value = _prepare(operands)
    attention = SparsePiperAttention((0.5, 1.0))
    sparse_key_blocks = sequence_length // 64
    weight, scale, bias = _projection(bias=True)
    attention_tail = (
        *prepared_key,
        *prepared_value,
        attention._ratio_profile,
        sparse_key_blocks,
        sequence_length,
        attention._routing_mode,
        weight,
        scale,
        bias,
        _HEADS * _HEAD_DIM,
        64,
    )

    force_blocks = (
        {
            "force_block_indices": torch.tensor(
                [[2], [1], [0], [2]], device="cuda", dtype=torch.int32
            ),
            "force_block_counts": torch.ones(4, device="cuda", dtype=torch.int32),
        }
        if forced
        else {}
    )
    with torch.no_grad():
        materialized = _run_sparse_piper_attention_from_quantized(
            prepared_query,
            prepared_key,
            prepared_value,
            attention,
            logical_sequence_length=sequence_length,
            sparse_key_blocks=sparse_key_blocks,
            **force_blocks,
        )
        ensure_convrot_int8_linear_ops()
        expected = torch.ops.piper_kernels.convrot_int8_linear(
            materialized.reshape(1, sequence_length, _HEADS * _HEAD_DIM),
            weight,
            scale,
            bias,
            _HEADS * _HEAD_DIM,
        )
        actual = output_fusion.projected_query_attention_output_op(
            operands.input_qdata,
            operands.input_scale,
            operands.query_weight,
            operands.query_weight_scale,
            operands.query_norm,
            operands.cos,
            operands.sin,
            1e-5,
            _HEAD_DIM**-0.5,
            *attention_tail,
            **force_blocks,
        )

    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
def test_projected_query_attention_output_obeys_a_nondefault_current_stream() -> None:
    arguments, _attention_arguments, _reference = _arguments(
        batch=1, sequence_length=193, bias=False
    )
    with torch.no_grad():
        expected = output_fusion.projected_query_attention_output_op(*arguments, 128)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.no_grad(), torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(*arguments, 128)
    stream.synchronize()

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("sparse_query_blocks", [None, 2])
def test_projected_query_attention_output_supports_bounded_attention_features(
    coarse: bool,
    sparse_query_blocks: int | None,
) -> None:
    arguments, expected = _padded_arguments(
        coarse=coarse,
        sparse_query_blocks=sparse_query_blocks,
    )

    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(*arguments)

    assert actual.shape == expected.shape == (1, 192, _OUTPUT_FEATURES)
    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize(
    ("sequence_length", "nondefault_stream"),
    [(128, False), (193, False), (512, True)],
)
def test_projected_query_attention_output_projects_a_bounded_coarse_gate(
    sequence_length: int,
    nondefault_stream: bool,
) -> None:
    op_arguments, attention_arguments, _fine_expected = _arguments(
        batch=1,
        sequence_length=sequence_length,
        bias=False,
    )
    output_arguments = op_arguments[-4:]
    gate_features = _HEADS * _HEAD_DIM
    gate_input_qdata = torch.randint(
        -127,
        128,
        (1, sequence_length, gate_features),
        device="cuda",
        dtype=torch.int8,
    )
    gate_input_scale = torch.rand(
        (1, sequence_length),
        device="cuda",
        dtype=torch.float32,
    ).mul_(0.01)
    gate_weight, gate_scale, gate_bias = _projection(bias=True, bias_dtype=torch.float32)
    gate_weight = gate_weight[:gate_features, :gate_features].contiguous()
    gate_scale = gate_scale[:gate_features].contiguous()
    assert gate_bias is not None
    gate_bias = gate_bias[:gate_features].contiguous()
    ensure_convrot_int8_linear_ops()
    coarse_gate = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        gate_input_qdata,
        gate_input_scale,
        gate_weight,
        gate_scale,
        gate_bias,
        torch.bfloat16,
    ).unflatten(-1, (_HEADS, _HEAD_DIM))
    query_blocks = (sequence_length + 63) // 64
    coarse_scale = _HEAD_DIM**-0.5
    coarse_key_blocks = query_blocks
    materialized_attention = _run_sparse_piper_attention_from_quantized(
        attention_arguments[:3],  # type: ignore[arg-type]
        attention_arguments[3:9],  # type: ignore[arg-type]
        attention_arguments[9:12],  # type: ignore[arg-type]
        SparsePiperAttention((0.5, 1.0)),
        logical_sequence_length=sequence_length,
        sparse_key_blocks=max(1, sequence_length // 64),
        coarse_gate=coarse_gate,
        coarse_scale=coarse_scale,
        coarse_key_blocks=coarse_key_blocks,
    )
    output_weight, output_scale, output_bias, output_group_size = output_arguments
    expected = torch.ops.piper_kernels.convrot_int8_linear(
        materialized_attention.flatten(2),
        output_weight,
        output_scale,
        output_bias,
        output_group_size,
    )

    stream = torch.cuda.Stream() if nondefault_stream else torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = output_fusion.projected_query_attention_output_op(
            *op_arguments,
            64,
            None,
            None,
            coarse_scale,
            coarse_key_blocks,
            None,
            gate_input_qdata,
            gate_input_scale,
            gate_weight,
            gate_scale,
            gate_bias,
        )
    stream.synchronize()

    assert_fusion_output_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("static", [False, True])
def test_projected_query_attention_output_custom_op_passes_opcheck(static: bool) -> None:
    arguments, _attention_arguments, _expected = _arguments(batch=1, sequence_length=128, bias=True)

    with torch.no_grad():
        result = torch.library.opcheck(
            output_fusion.projected_query_attention_output_op,
            (*arguments, 64),
            {"output_input_scale": torch.tensor(0.04, device="cuda") if static else None},
        )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_sparse_output_custom_ops_pass_opcheck_with_attn_gate(gate_last_dim: int) -> None:
    arguments, _attention_arguments, _expected = _arguments(batch=1, sequence_length=128, bias=True)
    heads = arguments[9].shape[1]
    attn_gate = torch.randn(1, 128, heads, gate_last_dim, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        out_res = torch.library.opcheck(
            output_fusion.projected_query_attention_output_op,
            (*arguments, 64),
            {"attn_gate": attn_gate},
        )
        assert set(out_res.values()) == {"SUCCESS"}

        base = torch.randn(1, 128, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
        gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        gate_indices = torch.zeros(128, device="cuda", dtype=torch.int64)
        res_res = torch.library.opcheck(
            output_fusion.projected_query_attention_residual_add_op,
            (base, gate, gate_indices, False, *arguments, 64),
            {"attn_gate": attn_gate},
        )
        assert set(res_res.values()) == {"SUCCESS"}


def _meta_projected_query_arguments(
    *,
    logical_sequence_length: int = 191,
    block_lengths: torch.Tensor | None = None,
    q_heads: int = 3,
    kv_heads: int = 3,
) -> tuple[object, ...]:
    meta = {"device": "meta"}
    seq = int(block_lengths.numel()) * 64 if block_lengths is not None else logical_sequence_length
    q_width = q_heads * 128
    return (
        torch.empty((2, seq, 256), dtype=torch.int8, **meta),
        torch.empty((2, seq), dtype=torch.float32, **meta),
        torch.empty((q_width, 256), dtype=torch.int8, **meta),
        torch.empty((q_width, 1), dtype=torch.float32, **meta),
        None,
        torch.empty((seq, 96), dtype=torch.float32, **meta),
        torch.empty((seq, 96), dtype=torch.float32, **meta),
        1e-5,
        128**-0.5,
        torch.empty((2, kv_heads, 192, 128), dtype=torch.int8, **meta),
        torch.empty((2, kv_heads, 3), dtype=torch.float32, **meta),
        torch.empty((2, kv_heads, 3, 2, 128), dtype=torch.int8, **meta),
        torch.empty((2, kv_heads, 3, 2), dtype=torch.float32, **meta),
        torch.empty((2, kv_heads, 3, 128), dtype=torch.float32, **meta),
        torch.empty((2, kv_heads, 3, 128), dtype=torch.float32, **meta),
        torch.empty((2, kv_heads, 128, 192), dtype=torch.int8, **meta),
        torch.empty((2, kv_heads, 3, 1), dtype=torch.float32, **meta),
        torch.empty((2, kv_heads, 3, 128), dtype=torch.bfloat16, **meta),
        SparsePiperAttention((0.5,) * q_heads)._ratio_profile,
        2,
        logical_sequence_length,
        0,
        torch.empty((_OUTPUT_FEATURES, q_width), dtype=torch.int8, **meta),
        torch.empty((_OUTPUT_FEATURES, 1), dtype=torch.float32, **meta),
        None,
        64,
        64,
        block_lengths,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_projected_query_attention_output_fake_kernel_propagates_shape(
    dtype: torch.dtype,
) -> None:
    output = output_fusion.projected_query_attention_output_op(
        *_meta_projected_query_arguments(),
        output_dtype=dtype,
        force_block_indices=torch.empty((3, 1), device="meta", dtype=torch.int32),
        force_block_counts=torch.empty(3, device="meta", dtype=torch.int32),
    )

    assert output.shape == (2, 191, _OUTPUT_FEATURES)
    assert output.dtype is dtype


def test_projected_query_attention_output_fake_kernel_uses_padded_storage_length() -> None:
    output = output_fusion.projected_query_attention_output_op(
        *_meta_projected_query_arguments(
            logical_sequence_length=132,
            block_lengths=torch.empty(3, device="meta", dtype=torch.int32),
        ),
    )

    assert output.shape == (2, 192, _OUTPUT_FEATURES)


def test_projected_query_fake_validates_forced_metadata_without_tensor_operations() -> None:
    class OutputOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is torch.ops.aten.new_empty.default
            return func(*args, **(kwargs or {}))

    arguments = _meta_projected_query_arguments()
    gqa_arguments = _meta_projected_query_arguments(q_heads=6, kv_heads=2)
    gqa_sinks = torch.empty(6, device="meta", dtype=torch.float32)
    gqa_attn_gate = torch.empty((2, 191, 6, 1), device="meta", dtype=torch.bfloat16)
    bad_gqa_arguments = _meta_projected_query_arguments(q_heads=3, kv_heads=2)
    ids = torch.empty((3, 1), device="meta", dtype=torch.int32)
    counts = torch.empty(3, device="meta", dtype=torch.int32)
    wrong_counts = torch.empty(1, device="meta", dtype=torch.int32)
    with OutputOnly():
        result = output_fusion._projected_query_attention_output_op_fake(
            *arguments, force_block_indices=ids, force_block_counts=counts
        )
        assert result.shape == (2, 191, _OUTPUT_FEATURES)
        gqa_result = output_fusion._projected_query_attention_output_op_fake(
            *gqa_arguments,
            sinks=gqa_sinks,
            attn_gate=gqa_attn_gate,
        )
        assert gqa_result.shape == (2, 191, _OUTPUT_FEATURES)
        with pytest.raises(ValueError, match="forced blocks require"):
            output_fusion._projected_query_attention_output_op_fake(
                *arguments, force_block_indices=ids, force_block_counts=wrong_counts
            )
        with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
            output_fusion._projected_query_attention_output_op_fake(*bad_gqa_arguments)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("query_chunk_rows", [0, 63, 65])
def test_projected_query_attention_output_rejects_invalid_query_chunk_rows(
    query_chunk_rows: int,
) -> None:
    arguments, _attention_arguments, _expected = _arguments(
        batch=1, sequence_length=128, bias=False
    )

    with pytest.raises(ValueError, match="positive multiple of 64"):
        output_fusion.projected_query_attention_output_op(*arguments, query_chunk_rows)


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
@pytest.mark.parametrize("projected_coarse_gate", [False, True])
def test_projected_query_attention_output_gqa_parity_and_opcheck(
    projected_coarse_gate: bool,
) -> None:
    torch.manual_seed(211)
    batch, sequence_length, q_heads, kv_heads = 1, 192, 4, 2
    base_ops = _operands(batch=batch, sequence_length=sequence_length, heads=q_heads)
    kv_rows = kv_heads * _HEAD_DIM
    gqa_ops = type(base_ops)(
        base_ops.input_qdata,
        base_ops.input_scale,
        base_ops.query_weight,
        base_ops.key_weight[:kv_rows].contiguous(),
        base_ops.value_weight[:kv_rows].contiguous(),
        base_ops.query_weight_scale,
        base_ops.key_weight_scale[:kv_rows].contiguous(),
        base_ops.value_weight_scale[:kv_rows].contiguous(),
        base_ops.query_norm,
        base_ops.key_norm,
        base_ops.cos,
        base_ops.sin,
    )
    prepared_query, prepared_key, prepared_value = _prepare(gqa_ops)
    attention = SparsePiperAttention((0.5, 1.0, 0.5, 1.0))
    sparse_key_blocks = sequence_length // 64
    q_width = q_heads * _HEAD_DIM
    group_size = 256
    weight = torch.randint(-127, 128, (_OUTPUT_FEATURES, q_width), device="cuda", dtype=torch.int8)
    scale = (
        torch.rand((_OUTPUT_FEATURES, 1), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001)
    )
    bias = torch.randn(_OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16)
    coarse_scale = _HEAD_DIM**-0.5
    coarse_key_blocks = sequence_length // 64
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.2
    attn_gate = torch.randn(batch, sequence_length, q_heads, 1, device="cuda", dtype=torch.bfloat16)

    ensure_convrot_int8_linear_ops()
    if projected_coarse_gate:
        gate_weight = torch.randint(
            -127, 128, (q_width, gqa_ops.input_qdata.shape[-1]), device="cuda", dtype=torch.int8
        )
        gate_scale = (
            torch.rand((q_width, 1), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001)
        )
        gate_bias = torch.randn(q_width, device="cuda", dtype=torch.float32) * 0.1
        ref_coarse_gate = torch.ops.piper_kernels.convrot_int8_linear_prepared(
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gate_weight,
            gate_scale,
            gate_bias,
            torch.bfloat16,
        ).unflatten(-1, (q_heads, _HEAD_DIM))
        coarse_gate_arg = None
        gate_args: tuple[object, ...] = (
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gate_weight,
            gate_scale,
            gate_bias,
        )
    else:
        ref_coarse_gate = torch.randn(
            (batch, sequence_length, q_heads, _HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        coarse_gate_arg = ref_coarse_gate
        gate_args = (None, None, None, None, None)

    op_args = (
        gqa_ops.input_qdata,
        gqa_ops.input_scale,
        gqa_ops.query_weight,
        gqa_ops.query_weight_scale,
        gqa_ops.query_norm,
        gqa_ops.cos,
        gqa_ops.sin,
        1e-5,
        _HEAD_DIM**-0.5,
        *prepared_key,
        *prepared_value,
        attention._ratio_profile,
        sparse_key_blocks,
        sequence_length,
        attention._routing_mode,
        weight,
        scale,
        bias,
        group_size,
        64,
        None,
        coarse_gate_arg,
        coarse_scale,
        coarse_key_blocks,
        None,
        *gate_args,
    )

    with torch.no_grad():
        actual = output_fusion.projected_query_attention_output_op(
            *op_args, sinks=sinks, attn_gate=attn_gate
        )
        # Reference: materialize quantized attention with coarse residual (no sinks on helper),
        # so verify exact parity without sinks first, plus opcheck with sinks + attn_gate.
        actual_no_sinks = output_fusion.projected_query_attention_output_op(*op_args)
        materialized = _run_sparse_piper_attention_from_quantized(
            prepared_query,
            prepared_key,
            prepared_value,
            attention,
            logical_sequence_length=sequence_length,
            sparse_key_blocks=sparse_key_blocks,
            coarse_gate=ref_coarse_gate,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
        )
        expected = torch.ops.piper_kernels.convrot_int8_linear(
            materialized.flatten(2), weight, scale, bias, group_size
        )
        assert_fusion_output_close(actual_no_sinks, expected)
        assert actual.shape == (batch, sequence_length, _OUTPUT_FEATURES)
        assert torch.isfinite(actual).all()

        out_check = torch.library.opcheck(
            output_fusion.projected_query_attention_output_op,
            op_args,
            {"sinks": sinks, "attn_gate": attn_gate},
        )
        assert set(out_check.values()) == {"SUCCESS"}

        base = torch.randn(
            batch, sequence_length, _OUTPUT_FEATURES, device="cuda", dtype=torch.bfloat16
        )
        res_gate = torch.full((2, _OUTPUT_FEATURES), 0.5, device="cuda", dtype=torch.bfloat16)
        res_gate_indices = torch.zeros(sequence_length, device="cuda", dtype=torch.int64)
        res_check = torch.library.opcheck(
            output_fusion.projected_query_attention_residual_add_op,
            (base, res_gate, res_gate_indices, False, *op_args),
            {"sinks": sinks, "attn_gate": attn_gate},
        )
        assert set(res_check.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
def test_projected_query_attention_output_gqa_validation_rejects_mismatches() -> None:
    torch.manual_seed(212)
    batch, sequence_length, q_heads, kv_heads = 1, 128, 4, 2
    base_ops = _operands(batch=batch, sequence_length=sequence_length, heads=q_heads)
    kv_rows = kv_heads * _HEAD_DIM
    gqa_ops = type(base_ops)(
        base_ops.input_qdata,
        base_ops.input_scale,
        base_ops.query_weight,
        base_ops.key_weight[:kv_rows].contiguous(),
        base_ops.value_weight[:kv_rows].contiguous(),
        base_ops.query_weight_scale,
        base_ops.key_weight_scale[:kv_rows].contiguous(),
        base_ops.value_weight_scale[:kv_rows].contiguous(),
        base_ops.query_norm,
        base_ops.key_norm,
        base_ops.cos,
        base_ops.sin,
    )
    _pq, prepared_key, prepared_value = _prepare(gqa_ops)
    q_width = q_heads * _HEAD_DIM
    group_size = 256
    weight = torch.randint(-127, 128, (_OUTPUT_FEATURES, q_width), device="cuda", dtype=torch.int8)
    scale = torch.ones((_OUTPUT_FEATURES, 1), device="cuda", dtype=torch.float32)

    # 1) Non-divisible Q heads (3) vs KV heads (2)
    bad_q_rows = 3 * _HEAD_DIM
    with pytest.raises(ValueError, match="divisible by sparse attention key heads"):
        output_fusion.projected_query_attention_output_op(
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gqa_ops.query_weight[:bad_q_rows].contiguous(),
            gqa_ops.query_weight_scale[:bad_q_rows].contiguous(),
            gqa_ops.query_norm,
            gqa_ops.cos,
            gqa_ops.sin,
            1e-5,
            _HEAD_DIM**-0.5,
            *prepared_key,
            *prepared_value,
            SparsePiperAttention((0.5, 1.0))._ratio_profile,
            2,
            sequence_length,
            0,
            weight,
            scale,
            None,
            group_size,
            64,
        )

    # 2) Mismatched ratio profile head count (2 vs Q=4) fails before mutating base
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_output_op(
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gqa_ops.query_weight,
            gqa_ops.query_weight_scale,
            gqa_ops.query_norm,
            gqa_ops.cos,
            gqa_ops.sin,
            1e-5,
            _HEAD_DIM**-0.5,
            *prepared_key,
            *prepared_value,
            SparsePiperAttention((0.5, 1.0))._ratio_profile,
            2,
            sequence_length,
            0,
            weight,
            scale,
            None,
            group_size,
            64,
        )
    base = torch.ones(
        (batch, sequence_length, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16
    )
    base_before = base.clone()
    res_gate = torch.ones((2, _OUTPUT_FEATURES), device="cuda", dtype=torch.bfloat16)
    res_gate_indices = torch.zeros(sequence_length, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="ratio profile must cover"):
        output_fusion.projected_query_attention_residual_add_op(
            base,
            res_gate,
            res_gate_indices,
            False,
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gqa_ops.query_weight,
            gqa_ops.query_weight_scale,
            gqa_ops.query_norm,
            gqa_ops.cos,
            gqa_ops.sin,
            1e-5,
            _HEAD_DIM**-0.5,
            *prepared_key,
            *prepared_value,
            SparsePiperAttention((0.5, 1.0))._ratio_profile,
            2,
            sequence_length,
            0,
            weight,
            scale,
            None,
            group_size,
            64,
        )
    assert torch.equal(base, base_before)

    # 3) Coarse gate weight sized for kv_heads instead of q_heads is rejected
    bad_gate_w = torch.randint(
        -127, 128, (kv_rows, gqa_ops.input_qdata.shape[-1]), device="cuda", dtype=torch.int8
    )
    bad_gate_s = torch.ones((kv_rows, 1), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="one D64/D128 vector per head"):
        output_fusion.projected_query_attention_output_op(
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            gqa_ops.query_weight,
            gqa_ops.query_weight_scale,
            gqa_ops.query_norm,
            gqa_ops.cos,
            gqa_ops.sin,
            1e-5,
            _HEAD_DIM**-0.5,
            *prepared_key,
            *prepared_value,
            SparsePiperAttention((0.5, 1.0, 0.5, 1.0))._ratio_profile,
            2,
            sequence_length,
            0,
            weight,
            scale,
            None,
            group_size,
            64,
            None,
            None,
            0.125,
            2,
            None,
            gqa_ops.input_qdata,
            gqa_ops.input_scale,
            bad_gate_w,
            bad_gate_s,
            None,
        )
