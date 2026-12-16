"""Shared K/V heads must preserve per-query-head attention and routing."""

import pytest
import torch
from _compile_capture import TargetCapturePass
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention import SparsePiperConfig, piper_attention, sparse_piper_attention


@pytest.fixture(params=[pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    return request.param


@pytest.mark.parametrize(("kv_heads", "groups"), [(1, 4), (2, 3), (2, 1)])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_dense_gqa_matches_repeated_kv(device, kv_heads, groups, head_dim, causal):
    torch.manual_seed(814)
    query = torch.randn(2, 65, kv_heads * groups, head_dim, device=device, dtype=torch.float16)
    key = torch.randn(
        2, 65 if causal else 131, kv_heads, head_dim, device=device, dtype=query.dtype
    )
    value = torch.randn_like(key)
    actual = piper_attention(query, key, value, is_causal=causal)
    expected = piper_attention(
        query,
        key.repeat_interleave(groups, 2),
        value.repeat_interleave(groups, 2),
        is_causal=causal,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("kv_heads", "groups"), [(1, 4), (2, 3)])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("layout", ["ragged", "padded", "full_keep"])
def test_sparse_gqa_matches_repeated_kv(device, kv_heads, groups, head_dim, routing, layout):
    torch.manual_seed(815)
    heads = kv_heads * groups
    sequence = 256 if layout == "padded" else 227
    query = torch.randn(2, sequence, heads, head_dim, device=device, dtype=torch.bfloat16)
    key = torch.randn(2, sequence, kv_heads, head_dim, device=device, dtype=query.dtype)
    value = torch.randn_like(key)
    # Different query heads sharing one KV head must retain independent routing budgets.
    ratios = [1.0] * heads if layout == "full_keep" else [0.34, 0.67, 1.0] * heads
    config = SparsePiperConfig(ratios[:heads], routing=routing)
    lengths = (
        torch.tensor([43, 64, 17, 35], dtype=torch.int32, device=device)
        if layout == "padded"
        else None
    )
    kwargs = {"sparse_key_blocks": 3, "sparse_query_blocks": 2, "block_lengths": lengths}
    actual = sparse_piper_attention(query, key, value, config, **kwargs)
    expected = sparse_piper_attention(
        query,
        key.repeat_interleave(groups, 2),
        value.repeat_interleave(groups, 2),
        config,
        **kwargs,
    )
    if lengths is not None:
        valid = (torch.arange(64, device=device)[None] < lengths[:, None]).flatten()
        actual, expected = actual[:, valid], expected[:, valid]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("query_heads", "key_heads", "value_heads"),
    [(3, 2, 2), (2, 4, 4), (4, 2, 1), (4, 0, 0), (0, 2, 2)],
)
@pytest.mark.parametrize("sparse", [False, True])
def test_gqa_invalid_heads_rejected_without_tensor_contents(
    query_heads, key_heads, value_heads, sparse
):
    with FakeTensorMode():
        tensors = [
            torch.empty(1, 128, heads, 64, dtype=torch.bfloat16)
            for heads in (query_heads, key_heads, value_heads)
        ]
        if sparse:
            config = SparsePiperConfig([0.5] * max(query_heads, 1))
            with pytest.raises(ValueError, match="head"):
                sparse_piper_attention(*tensors, config, sparse_key_blocks=2)
        else:
            with pytest.raises(ValueError, match="head"):
                piper_attention(*tensors)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_dense_gqa_compile():
    torch._dynamo.reset()

    # Keep semantic scalars inside the graph, as in an architecture processor.
    def dense_attention(query, key, value):
        return piper_attention(query, key, value, scale=128**-0.5)

    capture = TargetCapturePass()
    compiled = torch.compile(
        dense_attention,
        fullgraph=True,
        dynamic=True,
        options={"post_grad_custom_pre_pass": capture},
    )
    with torch.inference_mode():
        for query_length in (193, 257, 320):
            query = torch.randn(2, query_length, 8, 128, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(2, 256, 2, 128, device="cuda", dtype=query.dtype)
            value = torch.randn_like(key)
            torch.testing.assert_close(
                compiled(query, key, value),
                piper_attention(query, key, value),
                rtol=0,
                atol=0,
            )
    assert capture.calls == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(("kv_heads", "groups"), [(1, 4), (2, 3)])
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_sparse_gqa_compile(head_dim, kv_heads, groups, routing):
    torch.manual_seed(816)
    torch._dynamo.reset()
    heads = kv_heads * groups
    config = SparsePiperConfig([0.5] * heads, routing=routing)

    def sparse_attention(query, key, value, sparse_key_blocks):
        # Keep the structural scale constant inside the graph, as in the dense test.
        return sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=sparse_key_blocks,
            scale=64**-0.5 if head_dim == 64 else 128**-0.5,
        )

    capture = TargetCapturePass()
    compiled = torch.compile(
        sparse_attention,
        fullgraph=True,
        dynamic=True,
        options={"post_grad_custom_pre_pass": capture},
    )
    with torch.inference_mode():
        for sequence, sparse_key_blocks in ((193, 2), (257, 3), (320, 4)):
            query = torch.randn(2, sequence, heads, head_dim, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(2, sequence, kv_heads, head_dim, device="cuda", dtype=query.dtype)
            value = torch.randn_like(key)
            torch.testing.assert_close(
                compiled(query, key, value, sparse_key_blocks),
                sparse_piper_attention(
                    query, key, value, config, sparse_key_blocks=sparse_key_blocks
                ),
                rtol=0,
                atol=0,
            )
    assert capture.calls == 1
