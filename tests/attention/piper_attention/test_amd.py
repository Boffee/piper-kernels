"""RDNA4 dense attention semantics, preparation, and compiler integration."""

import pytest
import torch
from _accelerators import rdna4_available
from _compile_capture import TargetCapturePass

from piper_kernels import PiperKVChunkPool, freeze_kv_chunks_, piper_attention
from piper_kernels.attention.piper_attention import dispatch
from piper_kernels.attention.piper_attention._amd import gluon as backend
from piper_kernels.attention.piper_attention.reference import reference_piper_attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not rdna4_available(),
        reason="requires Linux RDNA4 ROCm",
    ),
]


@pytest.fixture(autouse=True)
def require_native(monkeypatch):
    def no_fallback(*args, **kwargs):
        pytest.fail("RDNA4 dense attention unexpectedly used the portable fallback")

    monkeypatch.setattr(dispatch, "reference_piper_attention", no_fallback)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("length", [1, 31, 63, 64, 65, 127, 193, 257])
def test_matches_quantized_reference(head_dim, dtype, causal, length):
    torch.manual_seed(991 + length)
    query = torch.randn(2, 3, length, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(2, 1, length if causal else length + 38, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    actual = piper_attention(query, key, value, is_causal=causal, scale=0.17)
    expected = reference_piper_attention(
        query,
        key,
        value,
        0.17,
        causal,
        qk_quantization="per_warp",
    )
    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.006)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kind", ["zero", "constant", "varying_scale", "strided"])
def test_value_semantics_and_strides(head_dim, causal, kind):
    torch.manual_seed(992)
    inputs = [
        torch.randn(2, 131, 3, head_dim, device="cuda", dtype=torch.float16).transpose(1, 2)
        for _ in range(3)
    ]
    query, key, value = inputs
    if kind == "zero":
        query.zero_()
        key.zero_()
        value.zero_()
    elif kind == "constant":
        value.copy_(value[:, :, :1].clone())
    elif kind == "varying_scale":
        value *= torch.exp2(torch.linspace(-8, 8, 131, device="cuda"))[None, None, :, None]
    actual = piper_attention(query, key, value, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        causal,
        qk_quantization="per_warp",
    )
    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-30)
    assert torch.isfinite(actual).all()
    assert error < 0.005, error.item()
    if kind == "zero":
        assert torch.count_nonzero(actual) == 0
    if kind == "constant":
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_restores_large_constant_value(head_dim, causal, constant_value):
    query = torch.zeros(1, 2, 1089, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)
    actual = piper_attention(query, key, value, is_causal=causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, rtol=0, atol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_intra_chunk_weights_survive_large_k_bias(causal):
    query = torch.zeros(1, 1, 128, 64, device="cuda", dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    key[:, :, :64, 1] = 8.0
    key[:, :, 64:, 1] = -8.0
    value = torch.zeros_like(query)
    value[:, :, :64, 0] = 1.0
    actual = piper_attention(query, key, value, scale=1.0, is_causal=causal)
    assert torch.isfinite(actual).all()
    assert actual[0, 0, -1, 0].item() > 0.9


@pytest.mark.parametrize("causal", [False, True])
def test_multi_chunk_shifted_key_means_match_reference(causal):
    torch.manual_seed(993)
    query = torch.randn(1, 2, 1089, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :, :1024, 0] -= 1.0
    key[:, :, 1024:, 0] += 3.0
    value = torch.randn_like(query)
    value[:, :, 1024:] += 2.0
    actual = piper_attention(query, key, value, scale=0.125, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        0.125,
        causal,
        qk_quantization="per_warp",
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("zero_operand", ["query", "key"])
@pytest.mark.parametrize("mixed", [False, True])
def test_zero_scores_with_nonzero_values_at_tile_boundaries(
    head_dim, dtype, causal, zero_operand, mixed
):
    """Masked tails must not evaluate zero QK scales times negative infinity."""
    torch.manual_seed(995)
    query = torch.randn(1, 6, 193, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(1, 2, 193 if causal else 231, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    if zero_operand == "query":
        # A whole Q32 scale group exercises zero and nonzero scales in one Q64 tile.
        (query[:, 0, :32] if mixed else query).zero_()
    else:
        (key[:, 0] if mixed else key).zero_()
    actual = piper_attention(query, key, value, is_causal=causal)
    expected = reference_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        causal,
        qk_quantization="per_warp",
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.006)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_preparation_retains_per_token_scales_and_compact_gqa_storage(head_dim, causal):
    torch.manual_seed(993)
    query = torch.randn(2, 6, 65, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, 65, head_dim, device="cuda", dtype=query.dtype)
    value = torch.randn_like(key)
    prepared = backend.prepare_attention(query, key, value, head_dim**-0.5, causal)
    assert prepared.query.data.shape == (2, 6, 128, head_dim)
    assert prepared.query.shape == tuple(query.shape)
    assert prepared.query.dtype is query.dtype
    for tensor in (
        prepared.context.key,
        prepared.context.value,
        prepared.context.key_scale,
        prepared.context.value_scale_multiplier,
    ):
        assert tensor.shape[1] == 2
    assert prepared.context.value_log_scale.numel() == 1
    centered = value.float() - value.float().mean(2, keepdim=True)
    scale = centered.abs().amax(-1) / 127 + 1e-7
    torch.testing.assert_close(
        prepared.context.value_scale_multiplier[..., :65], scale * 255, rtol=2e-6, atol=1e-7
    )
    assert prepared.context.value_scale_multiplier.shape == (2, 2, 128)
    tokens = torch.arange(64, device="cuda")
    packed_tokens = (tokens & ~24) | ((tokens & 8) << 1) | ((tokens & 16) >> 1)
    unpacked = (
        prepared.context.value[..., packed_tokens].transpose(-1, -2).reshape(2, 2, 128, head_dim)
    )
    normalized = centered / scale[..., None]
    expected = (
        (normalized + torch.where(normalized >= 0, 0.5, -0.5)).clamp(-127, 127).to(torch.int8)
    )
    torch.testing.assert_close(unpacked[..., :65, :], expected, atol=0, rtol=0)
    assert torch.count_nonzero(unpacked[..., 65:, :]) == 0
    torch.testing.assert_close(
        backend.launch_attention(prepared),
        piper_attention(query, key, value, is_causal=causal),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_prepared_context_can_fill_independent_outputs_for_reused_queries(head_dim, causal):
    torch.manual_seed(994)
    key = torch.randn(2, 2, 65, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    context = backend.prepare_context(key, value, is_causal=causal)
    for query_length in (65, 65) if causal else (31, 97):
        query = torch.randn(2, 6, query_length, head_dim, device="cuda", dtype=key.dtype)
        prepared_query = backend.prepare_query(query, head_dim**-0.5)
        output = torch.empty_like(query)
        assert backend.launch_attention_into(context, prepared_query, output) is output
        expected = piper_attention(query, key, value, is_causal=causal)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        second_output = torch.empty_like(query)
        backend.launch_attention_into(context, prepared_query, second_output)
        torch.testing.assert_close(second_output, output, atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_causal_outputs_do_not_depend_on_future_values(head_dim):
    torch.manual_seed(994)
    query, key, value = [
        torch.randn(1, 2, 1057, head_dim, device="cuda", dtype=torch.float16) for _ in range(3)
    ]
    expected = piper_attention(query, key, value, is_causal=True)
    value[:, :, 1024:] *= 16
    actual = piper_attention(query, key, value, is_causal=True)
    torch.testing.assert_close(actual[:, :, :1024], expected[:, :, :1024], atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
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
            scale=64**-0.5 if head_dim == 64 else 128**-0.5,
        )

    compiled = torch.compile(
        attention, fullgraph=True, dynamic=True, options={"post_grad_custom_pre_pass": capture}
    )
    with torch.inference_mode():
        for length in (65, 193, 257):
            query = torch.randn(2, 6, length, head_dim, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(
                2, 2, length if causal else length + 12, head_dim, device="cuda", dtype=query.dtype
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
    backend._dense_piper_kernel.device_caches.clear()
    backend._prepare_query_kernel.device_caches.clear()
    backend._prepare_key_kernel.device_caches.clear()
    backend._prepare_value_kernel.device_caches.clear()

    with torch.inference_mode():
        for query_length, key_length, heads, kv_heads in (
            (65, 77, 6, 2),
            (193, 205, 6, 2),
            (257, 269, 6, 2),
            (193, 205, 3, 1),
            (1, 1, 3, 1),
        ):
            query = torch.randn(1, heads, query_length, 64, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(1, kv_heads, key_length, 64, device="cuda", dtype=query.dtype)
            piper_attention(query, key, torch.randn_like(key))
        torch.cuda.synchronize()

    assert sum(len(cache[0]) for cache in backend._dense_piper_kernel.device_caches.values()) == 1
    # Even heads (6 / 2) and odd heads (3 / 1) compile once per head-mask parity for D64.
    assert (
        1
        <= sum(len(cache[0]) for cache in backend._prepare_query_kernel.device_caches.values())
        <= 2
    )
    assert (
        1 <= sum(len(cache[0]) for cache in backend._prepare_key_kernel.device_caches.values()) <= 2
    )
    assert (
        1
        <= sum(len(cache[0]) for cache in backend._prepare_value_kernel.device_caches.values())
        <= 2
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quality_against_sdpa(head_dim, causal, dtype):
    torch.manual_seed(995)
    inputs = [torch.randn(1, 2, 1025, head_dim, device="cuda", dtype=dtype) for _ in range(3)]
    actual = piper_attention(*inputs, is_causal=causal).float()
    expected = torch.nn.functional.scaled_dot_product_attention(*inputs, is_causal=causal).float()
    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 0.03, relative_error.item()


def test_empty_batch():
    query = torch.empty(0, 2, 3, 64, device="cuda", dtype=torch.float16)
    prepared_query = backend.prepare_query(query, 64**-0.5)
    assert prepared_query.data.shape == (0, 2, 64, 64)
    assert prepared_query.scale is not None
    assert prepared_query.scale.shape == (0, 2, 2)
    assert prepared_query.shape == (0, 2, 3, 64)
    zero_len_query = torch.empty(2, 3, 0, 64, device="cuda", dtype=torch.bfloat16)
    q_int8, q_scale = backend.amd_quantization.prepare_query(
        zero_len_query, 64**-0.5, storage_sequence_length=64
    )
    assert q_int8.shape == (2, 3, 64, 64)
    assert torch.count_nonzero(q_int8) == 0
    assert torch.count_nonzero(q_scale) == 0
    output = piper_attention(query, query, query)
    assert output.shape == query.shape
    assert output.is_contiguous()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("layout", ["bhsd", "bshd", "padded_bshd"])
def test_query_windows_match_full_attention_with_strided_outputs(head_dim, causal, layout):
    torch.manual_seed(998)
    query = torch.randn(2, 6, 193, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, 193 if causal else 225, head_dim, device="cuda", dtype=query.dtype)
    prepared = backend.prepare_attention(query, key, torch.randn_like(key), head_dim**-0.5, causal)
    expected = backend.launch_attention(prepared).clone()
    for start, rows in ((0, 31), (64, 65), (128, 65)):
        if layout == "bhsd":
            output = torch.empty((2, 6, rows, head_dim), device=query.device, dtype=query.dtype)
        else:
            capacity = rows + (17 if layout == "padded_bshd" else 0)
            backing = torch.full(
                (2, capacity, 6, head_dim), float("nan"), device=query.device, dtype=query.dtype
            )
            output = backing[:, :rows].transpose(1, 2)
        backend.launch_attention_into(
            prepared.context, prepared.query, output, query_start=start, query_rows=rows
        )
        torch.testing.assert_close(output, expected[:, :, start : start + rows], atol=0, rtol=0)
        if layout == "padded_bshd":
            assert torch.isnan(backing[:, rows:]).all()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_fresh_query_chunks_keep_global_causal_positions(head_dim, causal):
    torch.manual_seed(999)
    query = torch.randn(2, 6, 257, head_dim, device="cuda", dtype=torch.float16)
    key = torch.randn(2, 2, 257 if causal else 293, head_dim, device="cuda", dtype=query.dtype)
    prepared = backend.prepare_attention(query, key, torch.randn_like(key), head_dim**-0.5, causal)
    expected = backend.launch_attention(prepared).clone()
    chunk = backend.prepare_query(query[:, :, 128:], head_dim**-0.5, global_row_offset=128)
    for local_start in (0, 64):
        rows = chunk.shape[2] - local_start
        output = torch.empty(
            (2, rows, 6, head_dim), device=query.device, dtype=query.dtype
        ).transpose(1, 2)
        backend.launch_attention_into(prepared.context, chunk, output, query_start=local_start)
        torch.testing.assert_close(output, expected[:, :, 128 + local_start :], atol=0, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_window_graph_replay_updates_live_query_data_and_strided_output(causal):
    torch.manual_seed(1000)
    query = torch.randn(2, 6, 193, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, 193, 64, device="cuda", dtype=query.dtype)
    context = backend.prepare_context(key, torch.randn_like(key), is_causal=causal)
    chunk = backend.prepare_query(query[:, :, 64:], 64**-0.5, global_row_offset=64)
    backing = torch.full((2, 96, 6, 64), float("nan"), device=query.device, dtype=query.dtype)
    output = backing[:, :65].transpose(1, 2)
    backend.launch_attention_into(context, chunk, output, query_start=64)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.launch_attention_into(context, chunk, output, query_start=64)
    chunk.data.zero_()
    backend.launch_attention_into(context, chunk, output, query_start=64)
    expected = output.clone()
    output.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert torch.isnan(backing[:, 65:]).all()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("outer_bias", [0.0, 1.0e9])
def test_three_chunk_negligible_middle_bias_preserves_weights(
    head_dim: int,
    outer_bias: float,
) -> None:
    query = torch.zeros((1, 1, 65, head_dim), device="cuda", dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros((1, 1, 3072, head_dim), device="cuda", dtype=torch.bfloat16)
    key[:, :, :1024, 0] = outer_bias
    key[:, :, 1024:2048, 0] = -(2.0**30)
    key[:, :, 2048:, 0] = outer_bias
    value = torch.zeros((1, 1, 3072, head_dim), device="cuda", dtype=torch.bfloat16)
    value[:, :, 2048:, :] = 1.0

    actual = piper_attention(query, key, value, scale=1.0, is_causal=False)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, 0.5),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["bhsd", "bshd", "unaligned"])
@pytest.mark.parametrize(
    ("heads", "length"), [(1, 1), (3, 31), (3, 63), (6, 64), (6, 65), (3, 193)]
)
def test_prepare_query_and_attention_edge_layouts(head_dim, dtype, layout, heads, length):
    torch.manual_seed(1201 + head_dim + heads + length)
    if layout == "bhsd":
        query = torch.randn((2, heads, length, head_dim), device="cuda", dtype=dtype)
    elif layout == "bshd":
        query = torch.randn((2, length, heads, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
    else:
        stride_elem = head_dim + 1
        flat = torch.randn((1 + 2 * length * heads * stride_elem,), device="cuda", dtype=dtype)
        query = flat[1:].view(2, length, heads, stride_elem)[..., :head_dim].transpose(1, 2)
        assert query.data_ptr() % 16 != 0
    key = torch.randn((2, 1 if heads % 2 else 2, length + 17, head_dim), device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    scale = 0.19
    prepared_query = backend.prepare_query(query, scale)
    storage_tiles = (length + 63) // 64
    assert prepared_query.data.shape == (2, heads, storage_tiles * 64, head_dim)
    assert prepared_query.scale is not None
    assert prepared_query.scale.shape == (2, heads, storage_tiles * 2)
    assert torch.count_nonzero(prepared_query.data[:, :, length:]) == 0
    if 0 < (length % 64) <= 32:
        assert (prepared_query.scale[:, :, -1] == 0).all()

    actual = piper_attention(query, key, value, scale=scale)
    if layout != "bhsd":
        torch.testing.assert_close(
            actual,
            piper_attention(query.contiguous(), key, value, scale=scale),
            atol=0,
            rtol=0,
        )
    expected = reference_piper_attention(
        query, key, value, scale=scale, is_causal=False, qk_quantization="per_warp"
    )
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_multi_chunk_dense_attention_and_lse_match_reference(
    head_dim: int,
    is_causal: bool,
    return_lse: bool,
) -> None:
    torch.manual_seed(1301 + head_dim + int(is_causal) + int(return_lse))
    length = 2049
    query = torch.randn((1, 4, length, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, 2, length, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, 2, length, head_dim), device="cuda", dtype=torch.bfloat16)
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
        qk_quantization="per_warp",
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


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("return_lse", [False, True])
def test_large_scores_with_large_value_scale_stay_finite_without_wraparound(
    head_dim: int,
    return_lse: bool,
) -> None:
    torch.manual_seed(1409 + head_dim + int(return_lse))
    query = torch.randn((1, 2, 129, head_dim), device="cuda", dtype=torch.bfloat16) * 1e5
    key = torch.randn((1, 1, 193, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.randn((1, 1, 193, head_dim), device="cuda", dtype=torch.bfloat16) * 100.0
    scale = head_dim**-0.5
    result = piper_attention(query, key, value, scale=scale, is_causal=False, return_lse=return_lse)
    expected = reference_piper_attention(
        query,
        key,
        value,
        scale=scale,
        is_causal=False,
        qk_quantization="per_warp",
        return_lse=return_lse,
    )
    if return_lse:
        actual_out, actual_lse = result
        expected_out, expected_lse = expected
        assert torch.isfinite(actual_out).all()
        assert torch.isfinite(actual_lse).all()
        torch.testing.assert_close(actual_out, expected_out, atol=0.5, rtol=0.02)
        torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.02)
    else:
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, expected, atol=0.5, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128])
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
    query = torch.randn((2, q_heads, length, head_dim), device="cuda", dtype=dtype)
    if layout == "bhsd":
        key = torch.randn((2, kv_heads, length, head_dim), device="cuda", dtype=dtype)
        value = torch.randn_like(key)
    elif layout == "bshd":
        key = torch.randn((2, length, kv_heads, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
        value = torch.randn((2, length, kv_heads, head_dim), device="cuda", dtype=dtype).transpose(
            1, 2
        )
    else:
        stride_elem = head_dim + 1
        key_flat = torch.randn(
            (1 + 2 * length * kv_heads * stride_elem,), device="cuda", dtype=dtype
        )
        val_flat = torch.randn_like(key_flat)
        key = key_flat[1:].view(2, length, kv_heads, stride_elem)[..., :head_dim].transpose(1, 2)
        value = val_flat[1:].view(2, length, kv_heads, stride_elem)[..., :head_dim].transpose(1, 2)
        assert key.data_ptr() % 16 != 0
        assert value.data_ptr() % 16 != 0

    context = backend.prepare_context(key, value, is_causal=False)
    assert context.value_log_scale.numel() == 1
    assert torch.count_nonzero(context.key[:, :, length:]) == 0

    scale = head_dim**-0.5
    actual = piper_attention(query, key, value, scale=scale, is_causal=False)
    if layout != "bhsd":
        torch.testing.assert_close(
            actual,
            piper_attention(
                query, key.contiguous(), value.contiguous(), scale=scale, is_causal=False
            ),
            atol=0,
            rtol=0,
        )
    expected = reference_piper_attention(
        query, key, value, scale=scale, is_causal=False, qk_quantization="per_warp"
    )
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("length", [65, 1025])
def test_prepare_context_extreme_constant_and_zero_inputs(head_dim: int, length: int) -> None:
    query = torch.zeros((1, 2, length, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((1, 1, length, head_dim), device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    actual_zero = piper_attention(query, key, value, scale=0.125, is_causal=False)
    assert torch.equal(actual_zero, torch.zeros_like(query))

    torch.manual_seed(1601 + head_dim + length)
    query = torch.randn((1, 2, length, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, 1, length, head_dim), device="cuda", dtype=torch.bfloat16)
    constant_value = torch.full(
        (1, 1, length, head_dim), 2.0**100, device="cuda", dtype=torch.bfloat16
    )
    actual = piper_attention(query, key, constant_value, scale=head_dim**-0.5, is_causal=True)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, constant_value.expand_as(actual), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_prepare_context_and_freeze_cancelling_extreme_values_stay_finite(head_dim: int) -> None:
    for neg_offset in (1, 8):
        tensor = torch.zeros((1, 1, 1024, head_dim), device="cuda", dtype=torch.bfloat16)
        tensor[:, :, 0::64, :] = 2.0**124
        tensor[:, :, neg_offset::64, :] = -(2.0**124)

        context = backend.prepare_context(tensor, tensor, is_causal=False)
        assert torch.isfinite(context.key_center).all()
        assert torch.isfinite(context.value_mean).all()
        assert torch.equal(context.key_center, torch.zeros_like(context.key_center))
        assert torch.equal(context.value_mean, torch.zeros_like(context.value_mean))

        pool = PiperKVChunkPool.empty(num_slots=1, kv_heads=1, head_dim=head_dim, device="cuda")
        slots = torch.tensor([0], device="cuda", dtype=torch.int32)
        with torch.inference_mode():
            freeze_kv_chunks_(tensor, tensor, pool, slots)
        assert torch.isfinite(pool.key_center).all()
        assert torch.isfinite(pool.value_mean).all()
        assert torch.equal(pool.key_center, torch.zeros_like(pool.key_center))
        assert torch.equal(pool.value_mean, torch.zeros_like(pool.value_mean))

    subnormal = torch.full((1, 1, 1024, head_dim), 2.0**-133, device="cuda", dtype=torch.bfloat16)
    sub_context = backend.prepare_context(subnormal, subnormal, is_causal=False)
    expected_sub = torch.full_like(sub_context.value_mean, 2.0**-133)
    assert torch.isfinite(sub_context.value_mean).all()
    torch.testing.assert_close(sub_context.value_mean, expected_sub, atol=0, rtol=0)
