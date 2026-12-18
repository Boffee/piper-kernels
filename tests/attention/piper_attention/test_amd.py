"""RDNA4 dense Piper Attention semantics, preparation, and compiler integration."""

import pytest
import torch
from _accelerators import rdna4_available
from _compile_capture import TargetCapturePass
from _triton_inspection import capture_triton_launch_metadata

from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._piper.reference import reference_piper_attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not rdna4_available(),
        reason="requires Linux RDNA4 ROCm",
    ),
]


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("length", [1, 31, 63, 64, 65, 127, 193, 257])
def test_matches_quantized_reference(head_dim, dtype, causal, length):
    torch.manual_seed(991 + length)
    query = torch.randn(2, length, 3, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(2, length if causal else length + 38, 1, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    actual = piper_attention(query, key, value, is_causal=causal, scale=0.17)
    expected = reference_piper_attention(
        query,
        key,
        value,
        0.17,
        causal,
    )
    # Paired-K128 shares one UINT8 softmax scale across two K64 tiles, adding ~0.006 rel vs K64 ref.
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kind", ["zero", "constant", "varying_scale", "strided"])
def test_value_semantics_and_strides(head_dim, causal, kind):
    torch.manual_seed(992)
    dtype = torch.bfloat16 if kind == "constant" else torch.float16
    inputs = [
        torch.randn(2, 3, 131, head_dim, device="cuda", dtype=dtype).transpose(1, 2)
        for _ in range(3)
    ]
    query, key, value = inputs
    if kind == "zero":
        query.zero_()
        key.zero_()
        value.zero_()
    elif kind == "constant":
        value.copy_(value[:, :1].clone())
    elif kind == "varying_scale":
        value *= torch.exp2(torch.linspace(-8, 8, 131, device="cuda"))[None, :, None, None]
    actual = piper_attention(query, key, value, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        causal,
    )
    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-30)
    assert torch.isfinite(actual).all()
    assert error < 0.01, error.item()
    if kind == "zero":
        assert torch.count_nonzero(actual) == 0
    if kind == "constant":
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_restores_large_constant_value(head_dim, causal, constant_value):
    query = torch.zeros(1, 1089, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)
    actual = piper_attention(query, key, value, is_causal=causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_intra_block_weights_survive_large_k_bias(causal):
    query = torch.zeros(1, 128, 1, 64, device="cuda", dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    for start in (0, 64):
        key[:, start : start + 32, :, 1] = 128.0
        key[:, start + 32 : start + 64, :, 1] = -128.0
    value = torch.zeros_like(query)
    for start in (0, 64):
        value[:, start : start + 32, :, 0] = 1.0
    actual = piper_attention(query, key, value, scale=0.0625, is_causal=causal)
    assert torch.isfinite(actual).all()
    assert actual[0, -1, 0, 0].item() > 0.9


@pytest.mark.parametrize("causal", [False, True])
def test_multi_block_shifted_key_means_match_reference(causal):
    torch.manual_seed(993)
    query = torch.randn(1, 1089, 2, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :1024, :, 0] -= 1.0
    key[:, 1024:, :, 0] += 3.0
    value = torch.randn_like(query)
    value[:, 1024:] += 2.0
    actual = piper_attention(query, key, value, scale=0.125, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        0.125,
        causal,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("zero_operand", ["query", "key"])
@pytest.mark.parametrize("mixed", [False, True])
def test_zero_scores_with_nonzero_values_at_tile_boundaries(
    head_dim, dtype, causal, zero_operand, mixed
):
    """Masked tails must not evaluate zero QK scales times negative infinity."""
    torch.manual_seed(995)
    query = torch.randn(1, 193, 6, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(1, 193 if causal else 231, 2, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    if zero_operand == "query":
        (query[:, :32, 0] if mixed else query).zero_()
    else:
        (key[:, :, 0] if mixed else key).zero_()
    actual = piper_attention(query, key, value, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        causal,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.01)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("boundary", [64, 1024])
def test_causal_outputs_do_not_depend_on_future_values(head_dim, boundary):
    torch.manual_seed(994)
    query, key, value = [
        torch.randn(1, boundary + 33, 2, head_dim, device="cuda", dtype=torch.float16)
        for _ in range(3)
    ]
    expected = piper_attention(query, key, value, is_causal=True)
    value[:, boundary:] *= 16
    actual = piper_attention(query, key, value, is_causal=True)
    torch.testing.assert_close(actual[:, :boundary], expected[:, :boundary], atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_dynamic_fullgraph_and_live_graph_capture(head_dim, causal):
    torch._dynamo.reset()
    capture = TargetCapturePass()

    def attention(query, key, value):
        # Keep the semantic scale constant, as in the existing dense GQA tests.
        return piper_attention(
            query,
            key,
            value,
            is_causal=causal,
            scale=head_dim**-0.5,
        )

    compiled = torch.compile(
        attention, fullgraph=True, dynamic=True, options={"post_grad_custom_pre_pass": capture}
    )
    with torch.inference_mode():
        for length in (65, 193, 257):
            query = torch.randn(2, length, 6, head_dim, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(
                2, length if causal else length + 12, 2, head_dim, device="cuda", dtype=query.dtype
            )
            value = torch.randn_like(key)
            torch.testing.assert_close(
                compiled(query, key, value), attention(query, key, value), atol=0, rtol=0
            )
        assert capture.calls == 1
        # Capture the complete public operation, including fresh preparation.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = attention(query, key, value)
        value.mul_(0.25).add_(3)
        graph.replay()
        torch.testing.assert_close(output, attention(query, key, value), atol=0, rtol=0)


def test_dynamic_lengths_and_equivalent_gqa_shapes_reuse_kernel_specializations():
    with capture_triton_launch_metadata() as records, torch.inference_mode():
        for query_length, key_length, heads, kv_heads in (
            (65, 77, 6, 2),
            (193, 205, 6, 2),
            (257, 269, 6, 2),
            (193, 205, 3, 1),
            (1, 1, 3, 1),
        ):
            query = torch.randn(1, query_length, heads, 64, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(1, key_length, kv_heads, 64, device="cuda", dtype=query.dtype)
            piper_attention(query, key, torch.randn_like(key))
        torch.cuda.synchronize()

    tracked = (
        "sparse_piper_attention_amd_kernel",
        "piper_prepare_query_amd_kernel",
        "sparse_piper_prepare_key_amd_kernel",
        "sparse_piper_prepare_value_amd_kernel",
    )
    launches = {
        name: [info["function"] for info in records if info.get("name") == name] for name in tracked
    }

    assert len(launches["sparse_piper_attention_amd_kernel"]) == 5
    assert len(set(launches["sparse_piper_attention_amd_kernel"])) == 1
    # Even heads (6 / 2) and odd heads (3 / 1) compile once per head-mask parity for D64.
    assert len(launches["piper_prepare_query_amd_kernel"]) == 5
    assert 1 <= len(set(launches["piper_prepare_query_amd_kernel"])) <= 2
    assert len(launches["sparse_piper_prepare_key_amd_kernel"]) == 5
    assert 1 <= len(set(launches["sparse_piper_prepare_key_amd_kernel"])) <= 2
    assert len(launches["sparse_piper_prepare_value_amd_kernel"]) == 5
    assert 1 <= len(set(launches["sparse_piper_prepare_value_amd_kernel"])) <= 2


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quality_against_sdpa(head_dim, causal, dtype):
    torch.manual_seed(995)
    inputs = [torch.randn(1, 1025, 2, head_dim, device="cuda", dtype=dtype) for _ in range(3)]
    actual = piper_attention(*inputs, is_causal=causal).float()
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            *(t.transpose(1, 2) for t in inputs), is_causal=causal
        )
        .transpose(1, 2)
        .float()
    )
    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 0.03, relative_error.item()


def test_empty_batch():
    query = torch.empty(0, 3, 2, 64, device="cuda", dtype=torch.float16)
    output = piper_attention(query, query, query)
    assert output.shape == query.shape
    assert output.dtype is query.dtype
    assert output.is_contiguous()


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("outer_bias", [0.0, 1.0e9])
def test_three_chunk_negligible_middle_bias_preserves_weights(
    head_dim: int,
    outer_bias: float,
) -> None:
    query = torch.zeros((1, 65, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros((1, 3072, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    key[:, :1024, :, 0] = outer_bias
    key[:, 1024:2048, :, 0] = -(2.0**30)
    key[:, 2048:, :, 0] = outer_bias
    value = torch.zeros((1, 3072, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    value[:, 2048:, :, :] = 1.0

    actual = piper_attention(query, key, value, scale=1.0, is_causal=False)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, 0.5),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["bhsd", "bshd", "unaligned"])
@pytest.mark.parametrize(
    ("heads", "length"), [(1, 1), (3, 31), (3, 63), (6, 64), (6, 65), (3, 193)]
)
def test_prepare_query_and_attention_edge_layouts(head_dim, dtype, layout, heads, length):
    torch.manual_seed(1201 + head_dim + heads + length)
    if layout == "bhsd":
        query = torch.randn((2, heads, length, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
    elif layout == "bshd":
        query = torch.randn((2, length, heads, head_dim), device="cuda", dtype=dtype)
    else:
        stride_elem = head_dim + 1
        flat = torch.randn((1 + 2 * length * heads * stride_elem,), device="cuda", dtype=dtype)
        query = flat[1:].view(2, length, heads, stride_elem)[..., :head_dim]
        assert query.data_ptr() % 16 != 0
    key = torch.randn((2, length + 17, 1 if heads % 2 else 2, head_dim), device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    scale = 0.19
    actual = piper_attention(query, key, value, scale=scale)
    if layout != "bshd":
        torch.testing.assert_close(
            actual,
            piper_attention(query.contiguous(), key, value, scale=scale),
            atol=0,
            rtol=0,
        )
    expected = reference_piper_attention(query, key, value, scale=scale, is_causal=False)
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_multi_block_dense_attention_and_lse_match_reference(
    head_dim: int,
    is_causal: bool,
    return_lse: bool,
) -> None:
    torch.manual_seed(1301 + head_dim + int(is_causal) + int(return_lse))
    length = 2049
    query = torch.randn((1, length, 4, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, length, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, length, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    scale = head_dim**-0.5
    result = piper_attention(
        query, key, value, scale=scale, is_causal=is_causal, return_lse=return_lse
    )
    expected = reference_piper_attention(
        query,
        key,
        value,
        scale=scale,
        is_causal=is_causal,
        return_lse=return_lse,
    )
    if return_lse:
        actual_out, actual_lse = result
        expected_out, expected_lse = expected
        assert torch.isfinite(actual_out).all()
        assert torch.isfinite(actual_lse).all()
        torch.testing.assert_close(actual_out, expected_out, atol=0.02, rtol=0.02)
        torch.testing.assert_close(actual_lse, expected_lse, atol=0.02, rtol=0.02)
    else:
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("return_lse", [False, True])
def test_large_scores_with_large_value_scale_stay_finite_without_wraparound(
    head_dim: int,
    return_lse: bool,
) -> None:
    torch.manual_seed(1409 + head_dim + int(return_lse))
    query = torch.randn((1, 129, 2, head_dim), device="cuda", dtype=torch.bfloat16) * 1e5
    key = torch.randn((1, 193, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, 193, 1, head_dim), device="cuda", dtype=torch.bfloat16) * 100.0
    scale = head_dim**-0.5
    result = piper_attention(query, key, value, scale=scale, is_causal=False, return_lse=return_lse)
    expected = reference_piper_attention(
        query,
        key,
        value,
        scale=scale,
        is_causal=False,
        return_lse=return_lse,
    )
    if return_lse:
        actual_out, actual_lse = result
        expected_out, expected_lse = expected
        assert torch.isfinite(actual_out).all()
        assert torch.isfinite(actual_lse).all()
        torch.testing.assert_close(actual_out, expected_out, atol=0.5, rtol=0.03)
        torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.02)
    else:
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, expected, atol=0.5, rtol=0.03)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["bhsd", "bshd", "unaligned"])
@pytest.mark.parametrize(("kv_heads", "length"), [(1, 1), (3, 63), (3, 65), (2, 1025)])
def test_prepare_context_edge_layouts_and_values(
    head_dim: int,
    dtype: torch.dtype,
    layout: str,
    kv_heads: int,
    length: int,
) -> None:
    torch.manual_seed(1501 + head_dim + kv_heads + length)
    q_heads = kv_heads * 2
    query = torch.randn((2, length, q_heads, head_dim), device="cuda", dtype=dtype)
    if layout == "bhsd":
        key = torch.randn((2, kv_heads, length, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
        value = torch.randn((2, kv_heads, length, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
    elif layout == "bshd":
        key = torch.randn((2, length, kv_heads, head_dim), device="cuda", dtype=dtype)
        value = torch.randn_like(key)
    else:
        stride_elem = head_dim + 1
        key_flat = torch.randn(
            (1 + 2 * length * kv_heads * stride_elem,), device="cuda", dtype=dtype
        )
        val_flat = torch.randn_like(key_flat)
        key = key_flat[1:].view(2, length, kv_heads, stride_elem)[..., :head_dim]
        value = val_flat[1:].view(2, length, kv_heads, stride_elem)[..., :head_dim]
        assert key.data_ptr() % 16 != 0
        assert value.data_ptr() % 16 != 0

    backend = piper_dispatch.select_attention_backend(query)
    assert backend is not None
    scale = head_dim**-0.5
    prepared = backend.prepare(
        query.transpose(1, 2),
        scale,
        sparse_key_blocks=0,
        combined_key=key.transpose(1, 2),
        combined_value=value.transpose(1, 2),
        emit_summaries=False,
    )
    assert prepared.value.ndim == 5
    assert torch.count_nonzero(prepared.key[:, :, length:]) == 0

    actual = piper_attention(query, key, value, scale=scale, is_causal=False)
    if layout != "bshd":
        torch.testing.assert_close(
            actual,
            piper_attention(
                query, key.contiguous(), value.contiguous(), scale=scale, is_causal=False
            ),
            atol=0,
            rtol=0,
        )
    expected = reference_piper_attention(query, key, value, scale=scale, is_causal=False)
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("length", [65, 1025])
def test_prepare_context_extreme_constant_and_zero_inputs(head_dim: int, length: int) -> None:
    query = torch.zeros((1, length, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((1, length, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    actual_zero = piper_attention(query, key, value, scale=0.125, is_causal=False)
    assert torch.equal(actual_zero, torch.zeros_like(query))

    torch.manual_seed(1601 + head_dim + length)
    query = torch.randn((1, length, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, length, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    constant_value = torch.full(
        (1, length, 1, head_dim), 2.0**100, device="cuda", dtype=torch.bfloat16
    )
    actual = piper_attention(query, key, constant_value, scale=head_dim**-0.5, is_causal=True)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, constant_value.expand_as(actual), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_prepare_context_cancelling_extreme_values_stay_finite(head_dim: int) -> None:
    q = torch.zeros((1, 1, 1024, head_dim), device="cuda", dtype=torch.bfloat16)
    backend = piper_dispatch.select_attention_backend(q)
    assert backend is not None
    for neg_offset in (1, 8):
        key_tensor = torch.zeros((1, 1, 1024, head_dim), device="cuda", dtype=torch.bfloat16)
        key_tensor[:, :, 0::64, :] = 2.0**118
        key_tensor[:, :, neg_offset::64, :] = -(2.0**118)
        value_tensor = torch.zeros((1, 1, 1024, head_dim), device="cuda", dtype=torch.bfloat16)
        value_tensor[:, :, 0::64, :] = 2.0**124
        value_tensor[:, :, neg_offset::64, :] = -(2.0**124)

        prepared = backend.prepare(
            q,
            head_dim**-0.5,
            sparse_key_blocks=0,
            combined_key=key_tensor,
            combined_value=value_tensor,
            emit_summaries=False,
        )
        assert torch.isfinite(prepared.key_center_scale).all()
        assert torch.isfinite(prepared.value_mean).all()
        assert torch.equal(prepared.key_center, torch.zeros_like(prepared.key_center))
        assert torch.equal(prepared.value_mean, torch.zeros_like(prepared.value_mean))

    subnormal = torch.full((1, 1, 1024, head_dim), 2.0**-133, device="cuda", dtype=torch.bfloat16)
    sub_prepared = backend.prepare(
        q,
        head_dim**-0.5,
        sparse_key_blocks=0,
        combined_key=subnormal,
        combined_value=subnormal,
        emit_summaries=False,
    )
    expected_sub = torch.full_like(sub_prepared.value_mean, 2.0**-133)
    assert torch.isfinite(sub_prepared.value_mean).all()
    torch.testing.assert_close(sub_prepared.value_mean, expected_sub, atol=0, rtol=0)
