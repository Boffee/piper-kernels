"""Vendor-neutral GPU parity, numerical-edge, and compiler tests for dense Piper Attention."""

from __future__ import annotations

import pytest
import torch
from _accelerators import piper_attention_native_available, rdna4_available
from _compile_capture import TargetCapturePass

from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._piper.reference import reference_piper_attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not piper_attention_native_available(),
        reason="requires native NVIDIA SM8x/SM12x or AMD RDNA4 Piper Attention backend",
    ),
]


def _bf16_constant_v_rtol() -> float:
    # NVIDIA's 1-term BF16 value_mean MMA trades <= 1 BF16 ULP on non-power-of-two denoms for speed.
    return 0.0 if rdna4_available() else 2.0**-7


@pytest.mark.parametrize(
    ("head_dim", "dtype", "causal", "length"),
    [
        (64, torch.bfloat16, False, 1),
        (64, torch.bfloat16, True, 63),
        (64, torch.float16, False, 65),
        (64, torch.float16, True, 257),
        (128, torch.bfloat16, False, 31),
        (128, torch.bfloat16, True, 64),
        (128, torch.bfloat16, False, 127),
        (128, torch.bfloat16, True, 193),
        (128, torch.float16, False, 63),
        (128, torch.float16, True, 257),
        (256, torch.bfloat16, False, 1),
        (256, torch.bfloat16, True, 65),
        (256, torch.bfloat16, False, 193),
        (256, torch.float16, True, 127),
    ],
)
def test_matches_quantized_reference(
    head_dim: int,
    dtype: torch.dtype,
    causal: bool,
    length: int,
) -> None:
    torch.manual_seed(991 + length)
    query = torch.randn(2, length, 3, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(2, length if causal else length + 38, 1, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=causal, scale=0.17)
        expected = reference_piper_attention(query, key, value, 0.17, causal)
    # Paired-K128 shares one UINT8 softmax scale across two K64 tiles, adding ~0.006 rel vs K64 ref.
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    ("dtype", "head_dim", "is_causal", "batch", "heads", "kv_heads", "query_length", "key_length"),
    [
        (torch.bfloat16, 64, False, 2, 6, 2, 130, 130),
        (torch.float16, 64, True, 2, 4, 1, 320, 320),
        (torch.bfloat16, 64, False, 1, 2, 2, 129, 65),
        (torch.bfloat16, 128, True, 2, 6, 2, 130, 130),
        (torch.float16, 128, False, 2, 4, 1, 320, 320),
        (torch.bfloat16, 128, False, 1, 2, 2, 300, 1100),
        (torch.float16, 128, False, 1, 2, 2, 129, 65),
        (torch.bfloat16, 256, True, 2, 6, 2, 130, 130),
        (torch.float16, 256, False, 2, 4, 1, 320, 320),
        (torch.bfloat16, 256, False, 1, 2, 2, 300, 1100),
    ],
)
def test_gqa_and_rectangular_shapes_match_reference(
    dtype: torch.dtype,
    head_dim: int,
    is_causal: bool,
    batch: int,
    heads: int,
    kv_heads: int,
    query_length: int,
    key_length: int,
) -> None:
    if is_causal and query_length != key_length:
        pytest.skip("causal attention is square")
    torch.manual_seed(101 + query_length + key_length + head_dim)
    query = torch.randn(batch, query_length, heads, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(batch, key_length, kv_heads, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=is_causal)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, is_causal)

    assert actual.shape == query.shape
    assert actual.dtype is dtype
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).abs()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("query_length", [128, 129])
def test_aligned_rectangular_key_tiles_do_not_require_square_attention(
    head_dim: int,
    query_length: int,
) -> None:
    torch.manual_seed(75 + head_dim + query_length)
    query = torch.randn(1, query_length, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 64, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, False)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize(
    ("key_length", "head_dim"),
    [
        (1, 64),
        (65, 64),
        (193, 64),
        (1, 128),
        (63, 128),
        (127, 128),
        (129, 128),
        (65, 256),
        (193, 256),
    ],
)
def test_noncausal_ragged_key_tail_matches_quantized_reference(
    key_length: int,
    head_dim: int,
) -> None:
    torch.manual_seed(81 + key_length + head_dim)
    query = torch.randn(1, 129, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, key_length, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, False)
    error = (actual.float() - expected.float()).abs()

    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.003
    assert error.max().item() < 0.12


@pytest.mark.parametrize(
    ("head_dim", "causal", "kind"),
    [
        (64, False, "zero"),
        (64, True, "constant"),
        (64, False, "strided"),
        (128, True, "zero"),
        (128, False, "constant"),
        (128, True, "varying_scale"),
        (128, False, "strided"),
        (256, False, "varying_scale"),
        (256, True, "strided"),
    ],
)
def test_value_semantics_and_strides(head_dim: int, causal: bool, kind: str) -> None:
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
    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=causal)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, causal)
    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-30)
    assert torch.isfinite(actual).all()
    assert error < 0.01, error.item()
    if kind == "zero":
        assert torch.count_nonzero(actual) == 0
    if kind == "constant":
        torch.testing.assert_close(actual, value, rtol=_bf16_constant_v_rtol(), atol=0.0)


@pytest.mark.parametrize(
    ("head_dim", "causal", "constant_value"),
    [
        (64, False, 2.0**100),
        (64, True, -(2.0**100)),
        (128, True, 2.0**100),
        (128, False, -(2.0**100)),
        (256, False, 2.0**100),
        (256, True, -(2.0**100)),
    ],
)
def test_restores_large_constant_value(
    head_dim: int,
    causal: bool,
    constant_value: float,
) -> None:
    query = torch.zeros(1, 1089, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)
    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, rtol=_bf16_constant_v_rtol(), atol=0.0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_intra_block_weights_survive_large_k_bias(head_dim: int, causal: bool) -> None:
    query = torch.zeros(1, 128, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    for start in (0, 64):
        key[:, start : start + 32, :, 1] = 128.0
        key[:, start + 32 : start + 64, :, 1] = -128.0
    value = torch.zeros_like(query)
    for start in (0, 64):
        value[:, start : start + 32, :, 0] = 1.0
    with torch.no_grad():
        actual = piper_attention(query, key, value, scale=0.0625, is_causal=causal)
    assert torch.isfinite(actual).all()
    assert actual[0, -1, 0, 0].item() > 0.9


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_multi_block_shifted_key_means_match_reference(head_dim: int, causal: bool) -> None:
    torch.manual_seed(993 + head_dim + int(causal))
    query = torch.randn(1, 1089, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    key[:, :1024, :, 0] -= 1.0
    key[:, 1024:, :, 0] += 3.0
    value = torch.randn_like(query)
    value[:, 1024:] += 2.0
    with torch.no_grad():
        actual = piper_attention(query, key, value, scale=0.125, is_causal=causal)
        expected = reference_piper_attention(query, key, value, 0.125, causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


@pytest.mark.parametrize(
    ("head_dim", "dtype", "causal", "zero_operand", "mixed"),
    [
        (64, torch.bfloat16, False, "query", False),
        (64, torch.float16, True, "key", True),
        (128, torch.bfloat16, False, "query", True),
        (128, torch.bfloat16, True, "query", False),
        (128, torch.float16, False, "key", False),
        (128, torch.float16, True, "key", True),
        (256, torch.bfloat16, True, "query", True),
        (256, torch.float16, False, "key", False),
    ],
)
def test_zero_scores_with_nonzero_values_at_tile_boundaries(
    head_dim: int,
    dtype: torch.dtype,
    causal: bool,
    zero_operand: str,
    mixed: bool,
) -> None:
    """Masked tails must not evaluate zero QK scales times negative infinity."""
    torch.manual_seed(995)
    query = torch.randn(1, 193, 6, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(1, 193 if causal else 231, 2, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    if zero_operand == "query":
        (query[:, :32, 0] if mixed else query).zero_()
    else:
        (key[:, :, 0] if mixed else key).zero_()
    with torch.no_grad():
        actual = piper_attention(query, key, value, is_causal=causal)
        expected = reference_piper_attention(query, key, value, head_dim**-0.5, causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("boundary", [64, 1024])
def test_causal_outputs_do_not_depend_on_future_values(head_dim: int, boundary: int) -> None:
    torch.manual_seed(994)
    query, key, value = [
        torch.randn(1, boundary + 33, 2, head_dim, device="cuda", dtype=torch.float16)
        for _ in range(3)
    ]
    with torch.no_grad():
        expected = piper_attention(query, key, value, is_causal=True)
        value[:, boundary:] *= 16
        actual = piper_attention(query, key, value, is_causal=True)
    torch.testing.assert_close(actual[:, :boundary], expected[:, :boundary], atol=0, rtol=0)


def test_large_value_scale_multiplier_remains_finite() -> None:
    query = torch.ones((1, 64, 1, 64), device="cuda", dtype=torch.float16)
    key = torch.ones_like(query)
    key[:, 0] = -1
    value = torch.ones_like(query)
    value[:, 0] = 40000

    backend = piper_dispatch.select_attention_backend(query)
    assert backend is not None
    with torch.no_grad():
        prepared = backend.prepare(
            query.transpose(1, 2),
            64**-0.5,
            sparse_key_blocks=0,
            combined_key=key.transpose(1, 2),
            combined_value=value.transpose(1, 2),
            emit_summaries=False,
        )
        actual = piper_attention(query, key, value)

    assert prepared.value_scale_multiplier.dtype is torch.float32
    assert torch.isfinite(prepared.value_scale_multiplier).all()
    assert torch.isfinite(actual).all()


def test_biased_value_quality() -> None:
    torch.manual_seed(57)
    sequence = 1024
    query = torch.randn(1, sequence, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    offset = torch.linspace(-8, 8, 128, device="cuda").reshape(1, 1, 1, 128)
    value = (offset + torch.randn_like(query.float()) * 0.25).to(torch.bfloat16)

    with torch.no_grad():
        actual = piper_attention(query, key, value)
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)

    mse = (actual.float() - expected.float()).square().mean()
    assert mse < 1e-3


@pytest.mark.parametrize(
    ("head_dim", "causal"),
    [(64, False), (128, True), (256, True)],
)
def test_dynamic_fullgraph_and_live_graph_capture(head_dim: int, causal: bool) -> None:
    torch._dynamo.reset()
    capture = TargetCapturePass()

    def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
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
        query = key = value = torch.empty(0, device="cuda")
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


@pytest.mark.parametrize(
    ("dtype", "causal", "contents"),
    [
        (torch.bfloat16, False, "random"),
        (torch.bfloat16, True, "zeros"),
        (torch.bfloat16, False, "constant"),
        (torch.float16, True, "random"),
        (torch.float16, False, "zeros"),
    ],
)
def test_d64_public_path_matches_backend_and_graph_replay(
    dtype: torch.dtype,
    causal: bool,
    contents: str,
) -> None:
    torch.manual_seed(763)
    key_rows = 4097
    query_bshd = torch.randn(2, key_rows if causal else 385, 4, 64, device="cuda", dtype=dtype)
    key_bshd = torch.randn(2, key_rows, 2, 64, device="cuda", dtype=dtype)
    value_bshd = torch.randn_like(key_bshd)
    if contents != "random":
        for operand in (query_bshd, key_bshd, value_bshd):
            operand.fill_(0.0 if contents == "zeros" else 0.5)

    with torch.no_grad():
        expected = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = piper_attention(query_bshd, key_bshd, value_bshd, is_causal=causal)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)

        # Replay must prepare the updated operands, including zero-scale guards.
        query_bshd.zero_()
        value_bshd.zero_()
        graph.replay()
        assert torch.count_nonzero(captured) == 0


def test_permuted_strided_layout_runs_under_torch_compile() -> None:
    torch.manual_seed(60)
    query_storage = torch.randn(128, 2, 3, 64, device="cuda", dtype=torch.float16)
    key_storage = torch.randn_like(query_storage)
    value_storage = torch.randn_like(query_storage)
    query = query_storage.permute(1, 0, 2, 3)
    key = key_storage.permute(1, 0, 2, 3)
    value = value_storage.permute(1, 0, 2, 3)

    def consumer(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        return -piper_attention(query, key, value)

    with torch.no_grad():
        expected = consumer(query, key, value)
        actual = torch.compile(consumer, fullgraph=True)(query, key, value)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("head_dim", "causal", "dtype"),
    [
        (64, False, torch.bfloat16),
        (64, True, torch.float16),
        (128, True, torch.bfloat16),
        (128, False, torch.float16),
        (256, False, torch.bfloat16),
        (256, True, torch.float16),
    ],
)
def test_quality_against_sdpa(head_dim: int, causal: bool, dtype: torch.dtype) -> None:
    torch.manual_seed(995)
    inputs = [torch.randn(1, 1025, 2, head_dim, device="cuda", dtype=dtype) for _ in range(3)]
    with torch.no_grad():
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


def test_empty_batch() -> None:
    query = torch.empty(0, 3, 2, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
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

    with torch.no_grad():
        actual = piper_attention(query, key, value, scale=1.0, is_causal=False)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, 0.5),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize(
    ("head_dim", "dtype", "layout", "heads", "length"),
    [
        (64, torch.bfloat16, "bhsd", 1, 1),
        (64, torch.bfloat16, "bshd", 3, 63),
        (64, torch.float16, "unaligned", 6, 65),
        (64, torch.bfloat16, "unaligned", 3, 193),
        (128, torch.bfloat16, "bhsd", 3, 31),
        (128, torch.bfloat16, "bshd", 6, 64),
        (128, torch.bfloat16, "unaligned", 6, 65),
        (128, torch.float16, "bhsd", 3, 193),
        (128, torch.float16, "unaligned", 1, 1),
        (256, torch.bfloat16, "bhsd", 6, 64),
        (256, torch.bfloat16, "bshd", 3, 193),
        (256, torch.float16, "unaligned", 3, 63),
    ],
)
def test_prepare_query_and_attention_edge_layouts(
    head_dim: int,
    dtype: torch.dtype,
    layout: str,
    heads: int,
    length: int,
) -> None:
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
    with torch.no_grad():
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


@pytest.mark.parametrize(
    ("head_dim", "is_causal", "return_lse"),
    [
        (64, False, True),
        (64, True, False),
        (128, True, True),
        (128, False, False),
        (256, False, True),
        (256, True, True),
    ],
)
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
    with torch.no_grad():
        if return_lse:
            actual_out, actual_lse = piper_attention(
                query, key, value, scale=scale, is_causal=is_causal, return_lse=True
            )
            expected_out, expected_lse = reference_piper_attention(
                query, key, value, scale=scale, is_causal=is_causal, return_lse=True
            )
            assert torch.isfinite(actual_out).all()
            assert torch.isfinite(actual_lse).all()
            torch.testing.assert_close(actual_out, expected_out, atol=0.03, rtol=0.03)
            torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.03)
        else:
            actual = piper_attention(
                query, key, value, scale=scale, is_causal=is_causal, return_lse=False
            )
            expected = reference_piper_attention(
                query, key, value, scale=scale, is_causal=is_causal, return_lse=False
            )
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)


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
    with torch.no_grad():
        if return_lse:
            actual_out, actual_lse = piper_attention(
                query, key, value, scale=scale, is_causal=False, return_lse=True
            )
            expected_out, expected_lse = reference_piper_attention(
                query, key, value, scale=scale, is_causal=False, return_lse=True
            )
            assert torch.isfinite(actual_out).all()
            assert torch.isfinite(actual_lse).all()
            torch.testing.assert_close(actual_out, expected_out, atol=1.0, rtol=0.03)
            torch.testing.assert_close(actual_lse, expected_lse, atol=0.05, rtol=0.02)
        else:
            actual = piper_attention(
                query, key, value, scale=scale, is_causal=False, return_lse=False
            )
            expected = reference_piper_attention(
                query, key, value, scale=scale, is_causal=False, return_lse=False
            )
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=1.0, rtol=0.03)


@pytest.mark.parametrize(
    ("head_dim", "dtype", "layout", "kv_heads", "length"),
    [
        (64, torch.bfloat16, "bhsd", 1, 1),
        (64, torch.bfloat16, "bshd", 3, 65),
        (64, torch.float16, "unaligned", 2, 1025),
        (128, torch.bfloat16, "bhsd", 3, 63),
        (128, torch.bfloat16, "bshd", 2, 1025),
        (128, torch.bfloat16, "unaligned", 3, 65),
        (128, torch.float16, "unaligned", 1, 1),
        (256, torch.bfloat16, "bhsd", 3, 65),
        (256, torch.bfloat16, "bshd", 3, 63),
        (256, torch.float16, "unaligned", 2, 1025),
    ],
)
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
    with torch.no_grad():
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
    with torch.no_grad():
        actual_zero = piper_attention(query, key, value, scale=0.125, is_causal=False)
    assert torch.equal(actual_zero, torch.zeros_like(query))

    torch.manual_seed(1601 + head_dim + length)
    query = torch.randn((1, length, 2, head_dim), device="cuda", dtype=torch.bfloat16)
    key = torch.randn((1, length, 1, head_dim), device="cuda", dtype=torch.bfloat16)
    constant_value = torch.full(
        (1, length, 1, head_dim), 2.0**100, device="cuda", dtype=torch.bfloat16
    )
    with torch.no_grad():
        actual = piper_attention(query, key, constant_value, scale=head_dim**-0.5, is_causal=True)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, constant_value.expand_as(actual), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_prepare_context_cancelling_extreme_values_stay_finite(head_dim: int) -> None:
    q = torch.zeros((1, 1, 1024, head_dim), device="cuda", dtype=torch.bfloat16)
    backend = piper_dispatch.select_attention_backend(q)
    assert backend is not None
    with torch.no_grad():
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

        subnormal = torch.full(
            (1, 1, 1024, head_dim), 2.0**-133, device="cuda", dtype=torch.bfloat16
        )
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
