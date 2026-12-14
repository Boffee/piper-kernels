"""Policy-independent Sparse Piper coarse-attention residual and portable reference tests."""

import pytest
import torch

from piper_kernels.attention import SparsePiperAttention, sparse_piper_coarse_residual
from piper_kernels.attention._sparse_piper import _budget, _routing, contracts
from piper_kernels.attention._sparse_piper.reference import (
    coarse_attention_residual,
    mean_pool_block_values,
    reference_exact_sparse_attention,
    reference_sparse_piper_attention,
)


def test_sparse_piper_coarse_residual_matches_explicit_mean_composition() -> None:
    generator = torch.Generator().manual_seed(918)
    shape = (1, 385 * 64 + 1, 2, 8)
    query = torch.randn(shape, generator=generator)
    key = torch.randn(shape, generator=generator)
    value = torch.randn(shape, generator=generator)
    coarse_gate = torch.randn(shape, generator=generator)
    coarse_key_blocks = 2
    coarse_scale = shape[-1] ** -0.5

    query_mean = mean_pool_block_values(query.transpose(1, 2))
    key_mean = mean_pool_block_values(key.transpose(1, 2))[:, :, :coarse_key_blocks]
    pooled_value = mean_pool_block_values(value.transpose(1, 2))[:, :, :coarse_key_blocks]
    expected = coarse_attention_residual(
        (query_mean @ key_mean.mT) * coarse_scale,
        pooled_value,
        coarse_gate.transpose(1, 2),
    ).transpose(1, 2)
    actual = sparse_piper_coarse_residual(
        query,
        key,
        value,
        coarse_gate,
        routing="mean",
        coarse_key_blocks=coarse_key_blocks,
        coarse_scale=coarse_scale,
    )

    torch.testing.assert_close(actual, expected)


def test_coarse_residual_rejects_non_rank_four_layout_before_accessing_dimensions() -> None:
    tensors = [torch.zeros(1) for _ in range(4)]

    with pytest.raises(ValueError, match=r"\[batch,sequence,heads,features\]"):
        sparse_piper_coarse_residual(
            *tensors,
            routing="mean",
            coarse_scale=1.0,
        )


def test_sparse_piper_coarse_residual_rejects_unknown_routing() -> None:
    tensors = [torch.zeros((1, 64, 1, 4)) for _ in range(4)]

    with pytest.raises(ValueError, match="routing must be 'mean' or 'minmax'"):
        sparse_piper_coarse_residual(
            *tensors,
            routing="median",  # type: ignore[arg-type]
            coarse_scale=0.5,
        )


def test_sparse_piper_coarse_residual_supports_valid_front_padded_blocks() -> None:
    generator = torch.Generator().manual_seed(919)
    block_lengths = torch.tensor([64, 17, 51], dtype=torch.int32)
    shape = (1, 3 * 64, 2, 8)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    coarse_key_blocks = 3
    coarse_scale = shape[-1] ** -0.5

    query_mean = mean_pool_block_values(query.transpose(1, 2), block_lengths)
    key_mean = mean_pool_block_values(key.transpose(1, 2), block_lengths)
    pooled_value = mean_pool_block_values(value.transpose(1, 2), block_lengths)
    expected = coarse_attention_residual(
        (query_mean @ key_mean.mT) * coarse_scale,
        pooled_value,
        coarse_gate.transpose(1, 2),
    ).transpose(1, 2)
    actual = sparse_piper_coarse_residual(
        query,
        key,
        value,
        coarse_gate,
        routing="mean",
        coarse_key_blocks=coarse_key_blocks,
        coarse_scale=coarse_scale,
        block_lengths=block_lengths,
    )

    torch.testing.assert_close(actual, expected)


def test_sparse_piper_coarse_residual_can_include_a_partial_block() -> None:
    generator = torch.Generator().manual_seed(922)
    shape = (1, 129, 1, 4)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    coarse_scale = shape[-1] ** -0.5

    query_mean = mean_pool_block_values(query.transpose(1, 2))
    key_mean = mean_pool_block_values(key.transpose(1, 2))
    pooled_value = mean_pool_block_values(value.transpose(1, 2))
    expected = coarse_attention_residual(
        (query_mean @ key_mean.mT) * coarse_scale,
        pooled_value,
        coarse_gate.transpose(1, 2),
    ).transpose(1, 2)
    actual = sparse_piper_coarse_residual(
        query,
        key,
        value,
        coarse_gate,
        routing="mean",
        coarse_key_blocks=3,
        coarse_scale=coarse_scale,
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("coarse_key_blocks", [0, 4])
def test_sparse_piper_coarse_residual_rejects_invalid_coarse_scope(
    coarse_key_blocks: int,
) -> None:
    tensors = [torch.zeros((1, 3 * 64, 1, 4)) for _ in range(4)]

    with pytest.raises(ValueError, match="coarse_key_blocks"):
        sparse_piper_coarse_residual(
            *tensors,
            routing="mean",
            coarse_key_blocks=coarse_key_blocks,
            coarse_scale=0.5,
        )


@pytest.mark.parametrize("compile_function", [False, True])
def test_sparse_piper_coarse_residual_preserves_gradients(
    compile_function: bool,
) -> None:
    generator = torch.Generator().manual_seed(920)
    shape = (1, 65, 1, 4)
    tensors = [torch.randn(shape, generator=generator, requires_grad=True) for _ in range(4)]
    query, key, value, coarse_gate = tensors

    residual = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    output = residual(
        query,
        key,
        value,
        coarse_gate,
        routing="mean",
        coarse_scale=shape[-1] ** -0.5,
    )
    output.square().sum().backward()

    for tensor in tensors:
        assert tensor.grad is not None
        assert bool(torch.all(torch.isfinite(tensor.grad)))


def test_sparse_piper_coarse_residual_compiles_with_dynamic_block_lengths() -> None:
    generator = torch.Generator().manual_seed(921)
    shape = (1, 2 * 64, 1, 4)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    captured_graphs = []

    def capture_backend(graph, _example_inputs):
        captured_graphs.append(graph)
        return graph.forward

    def run(candidate_block_lengths):
        return sparse_piper_coarse_residual(
            query,
            key,
            value,
            coarse_gate,
            routing="mean",
            coarse_scale=shape[-1] ** -0.5,
            block_lengths=candidate_block_lengths,
        )

    compiled = torch.compile(run, backend=capture_backend, fullgraph=True)
    first = compiled(torch.tensor([64, 17], dtype=torch.int32))
    second = compiled(torch.tensor([63, 18], dtype=torch.int32))

    assert len(captured_graphs) == 1
    assert not torch.equal(first, second)
    torch.testing.assert_close(first, run(torch.tensor([64, 17], dtype=torch.int32)))
    torch.testing.assert_close(second, run(torch.tensor([63, 18], dtype=torch.int32)))


def test_pooling_policies_feed_the_same_coarse_attention_contract() -> None:
    generator = torch.Generator().manual_seed(804)
    shape = (1, 3 * 64, 2, 8)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]

    mean_output = sparse_piper_coarse_residual(
        query, key, value, coarse_gate, routing="mean", coarse_scale=8**-0.5
    )
    minmax_output = sparse_piper_coarse_residual(
        query, key, value, coarse_gate, routing="minmax", coarse_scale=8**-0.5
    )

    assert mean_output.shape == minmax_output.shape == shape
    assert not torch.equal(mean_output, minmax_output)


def test_zero_gate_produces_exact_bfloat16_zero_residual() -> None:
    generator = torch.Generator().manual_seed(802)
    shape = (1, 65, 2, 8)
    query, key, value = [
        torch.randn(shape, generator=generator, dtype=torch.bfloat16) for _ in range(3)
    ]
    coarse_gate = torch.zeros(shape, dtype=torch.bfloat16)

    actual = sparse_piper_coarse_residual(
        query, key, value, coarse_gate, routing="mean", coarse_scale=8**-0.5
    )
    assert torch.count_nonzero(actual) == 0


def test_noncontiguous_gate_produces_contiguous_residual() -> None:
    generator = torch.Generator().manual_seed(803)
    shape = (1, 65, 2, 4)
    query, key, value = [
        torch.randn(shape, generator=generator, dtype=torch.bfloat16) for _ in range(3)
    ]
    coarse_gate = (
        torch.arange(1 * 2 * 65 * 4, dtype=torch.bfloat16).reshape(1, 2, 65, 4).transpose(1, 2)
    )
    assert not coarse_gate.is_contiguous()

    actual = sparse_piper_coarse_residual(
        query, key, value, coarse_gate, routing="mean", coarse_scale=4**-0.5
    )
    expected = sparse_piper_coarse_residual(
        query, key, value, coarse_gate.contiguous(), routing="mean", coarse_scale=4**-0.5
    )
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("compile_function", [False, True])
def test_sparse_piper_coarse_residual_rejects_noncontiguous_block_lengths(
    routing: str,
    device: str,
    compile_function: bool,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    shape = (1, 2 * 64, 2, 64)
    tensors = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(4)]
    strided_lengths = torch.tensor([64, 17, 64, 17], dtype=torch.int32, device=device)[::2]
    assert not strided_lengths.is_contiguous()
    fn = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    expected_error = torch._dynamo.exc.Unsupported if compile_function else ValueError
    with pytest.raises(expected_error, match="contiguous"):
        fn(
            *tensors,
            routing=routing,  # type: ignore[arg-type]
            coarse_scale=shape[-1] ** -0.5,
            block_lengths=strided_lengths,
        )


@pytest.mark.parametrize("compile_function", [False, True])
@pytest.mark.parametrize("bad_operand", ["query", "key"])
def test_sparse_piper_coarse_residual_rejects_noncontiguous_feature_stride(
    compile_function: bool,
    bad_operand: str,
) -> None:
    shape = (1, 64, 2, 16)
    query, key, value, coarse_gate = [torch.randn(shape) for _ in range(4)]
    strided = torch.randn(1, 64, 2, 32)[..., ::2]
    if bad_operand == "query":
        query = strided
    else:
        key = strided
    fn = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    expected_error = torch._dynamo.exc.Unsupported if compile_function else ValueError
    with pytest.raises(expected_error, match="features must be contiguous"):
        fn(query, key, value, coarse_gate, routing="minmax", coarse_scale=0.25)


@pytest.mark.parametrize("compile_function", [False, True])
@pytest.mark.parametrize("shape", [(1, 0, 2, 16), (1, 64, 0, 16)])
def test_sparse_piper_coarse_residual_rejects_empty_sequence_or_zero_heads(
    compile_function: bool,
    shape: tuple[int, int, int, int],
) -> None:
    tensors = [torch.empty(shape) for _ in range(4)]
    fn = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    expected_error = torch._dynamo.exc.Unsupported if compile_function else ValueError
    with pytest.raises(expected_error, match="nonempty sequence and head dimensions"):
        fn(*tensors, routing="mean", coarse_scale=0.25)


def test_routing_rejects_invalid_routing_mode() -> None:
    tensor = torch.zeros((1, 2 * 64, 1, 16))
    with pytest.raises(ValueError, match="routing"):
        sparse_piper_coarse_residual(
            tensor,
            tensor,
            tensor,
            tensor,
            routing="invalid",  # type: ignore[arg-type]
            coarse_scale=1.0,
        )
    with pytest.raises(ValueError, match="routing"):
        SparsePiperAttention((0.5,), routing="invalid")


@pytest.mark.gpu
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("padded", [False, True])
def test_sparse_piper_coarse_residual_inductor_dynamic_sequence_single_compile(
    routing: str,
    padded: bool,
) -> None:
    """Coarse residual compiles once under Inductor across dynamic sequence lengths."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    inductor = torch._dynamo.lookup_backend("inductor")
    compile_count = 0

    def counting_inductor(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return inductor(gm, example_inputs)

    @torch.compile(backend=counting_inductor, fullgraph=True, dynamic=True)
    def run_compiled(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
        block_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        return sparse_piper_coarse_residual(
            query,
            key,
            value,
            gate,
            routing=routing,  # type: ignore[arg-type]
            coarse_scale=128**-0.5,
            block_lengths=block_lengths,
        )

    torch.manual_seed(920)
    torch._dynamo.reset()
    try:
        with torch.inference_mode():
            lengths_cases: list[tuple[int, torch.Tensor | None]] = (
                [
                    (192, torch.tensor([64, 33, 51], dtype=torch.int32, device="cuda")),
                    (192, torch.tensor([64, 17, 45], dtype=torch.int32, device="cuda")),
                    (256, torch.tensor([64, 48, 20, 31], dtype=torch.int32, device="cuda")),
                ]
                if padded
                else [(192, None), (192, None), (150, None)]
            )
            for seq, block_lengths in lengths_cases:
                q, k, v, g = (
                    torch.randn(1, seq, 2, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(4)
                )
                expected = sparse_piper_coarse_residual(
                    q,
                    k,
                    v,
                    g,
                    routing=routing,  # type: ignore[arg-type]
                    coarse_scale=128**-0.5,
                    block_lengths=block_lengths,
                )
                actual = run_compiled(q, k, v, g, block_lengths)
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        assert compile_count == 1
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    ("device", "amp_dtype"),
    [
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.float16, marks=pytest.mark.gpu),
        pytest.param("cuda", torch.bfloat16, marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_sparse_piper_coarse_residual_preserves_fp32_contract_under_autocast(
    device: str,
    amp_dtype: torch.dtype,
    routing: str,
    requires_grad: bool,
) -> None:
    """Coarse block scoring and attention stay FP32 under CPU/CUDA autocast (eager & compiled)."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    torch.manual_seed(921)
    shape = (1, 128, 2, 64)
    base = [torch.randn(shape, device=device, dtype=torch.float32) for _ in range(4)]
    scale = shape[-1] ** -0.5

    with torch.no_grad():
        reference = sparse_piper_coarse_residual(
            *base,
            routing=routing,  # type: ignore[arg-type]
            coarse_scale=scale,
        )

    def run_under_autocast(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device, dtype=amp_dtype):
            return sparse_piper_coarse_residual(
                query,
                key,
                value,
                gate,
                routing=routing,  # type: ignore[arg-type]
                coarse_scale=scale,
            )

    eager_inputs = [t.clone().requires_grad_(requires_grad) for t in base]
    compiled_inputs = [t.clone().requires_grad_(requires_grad) for t in base]

    # Outside autocast (wrapping eager) and inside autocast (wrapping compiled).
    with torch.autocast(device, dtype=amp_dtype):
        eager_out = sparse_piper_coarse_residual(
            *eager_inputs,
            routing=routing,  # type: ignore[arg-type]
            coarse_scale=scale,
        )

    torch._dynamo.reset()
    try:
        backend = "eager" if requires_grad or device == "cpu" else "inductor"
        compiled = torch.compile(
            run_under_autocast,
            backend=backend,
            fullgraph=True,
            dynamic=True,
        )
        compiled_out = compiled(*compiled_inputs)
        if requires_grad:
            eager_out.square().sum().backward()
            compiled_out.square().sum().backward()
            for e_in, c_in in zip(eager_inputs, compiled_inputs, strict=True):
                assert e_in.grad is not None
                assert c_in.grad is not None
                torch.testing.assert_close(c_in.grad, e_in.grad, rtol=1e-4, atol=1e-4)
    finally:
        torch._dynamo.reset()

    assert eager_out.dtype is torch.float32
    assert compiled_out.dtype is torch.float32
    torch.testing.assert_close(eager_out.detach(), reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(compiled_out.detach(), reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize(
    ("device", "dtype", "head_dim"),
    [
        ("cpu", torch.float32, 16),
        pytest.param("cuda", torch.bfloat16, 128, marks=pytest.mark.gpu),
    ],
)
def test_sparse_piper_coarse_residual_gqa_matches_repeated_kv(
    routing: str,
    kv_heads: int,
    padded: bool,
    device: str,
    dtype: torch.dtype,
    head_dim: int,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    q_heads = 4
    repeat = q_heads // kv_heads
    torch.manual_seed(931)
    block_lengths = torch.tensor([64, 17, 51], dtype=torch.int32, device=device) if padded else None
    seq = 3 * 64 if padded else 193
    coarse_key_blocks = 2 if not padded else 3
    query = torch.randn((2, seq, q_heads, head_dim), device=device, dtype=dtype)
    key = torch.randn((2, seq, kv_heads, head_dim), device=device, dtype=dtype)
    value = torch.randn((2, seq, kv_heads, head_dim), device=device, dtype=dtype)
    coarse_gate = torch.randn((2, seq, q_heads, head_dim), device=device, dtype=dtype)
    scale = head_dim**-0.5

    actual = sparse_piper_coarse_residual(
        query,
        key,
        value,
        coarse_gate,
        routing=routing,  # type: ignore[arg-type]
        coarse_key_blocks=coarse_key_blocks,
        coarse_scale=scale,
        block_lengths=block_lengths,
    )
    expected = sparse_piper_coarse_residual(
        query,
        key.repeat_interleave(repeat, dim=2).contiguous(),
        value.repeat_interleave(repeat, dim=2).contiguous(),
        coarse_gate,
        routing=routing,  # type: ignore[arg-type]
        coarse_key_blocks=coarse_key_blocks,
        coarse_scale=scale,
        block_lengths=block_lengths,
    )
    assert actual.shape == query.shape
    tol = 1e-5 if dtype is torch.float32 else 1e-2
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("compile_function", [False, True])
def test_sparse_piper_coarse_residual_gqa_preserves_gradients(
    routing: str,
    compile_function: bool,
) -> None:
    generator = torch.Generator().manual_seed(932)
    q_heads, kv_heads, head_dim = 4, 2, 8
    query = torch.randn((1, 129, q_heads, head_dim), generator=generator, requires_grad=True)
    key = torch.randn((1, 129, kv_heads, head_dim), generator=generator, requires_grad=True)
    value = torch.randn((1, 129, kv_heads, head_dim), generator=generator, requires_grad=True)
    coarse_gate = torch.randn((1, 129, q_heads, head_dim), generator=generator, requires_grad=True)

    fn = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    output = fn(
        query,
        key,
        value,
        coarse_gate,
        routing=routing,  # type: ignore[arg-type]
        coarse_key_blocks=2,
        coarse_scale=head_dim**-0.5,
    )
    output.square().sum().backward()

    for tensor in (query, key, value, coarse_gate):
        assert tensor.grad is not None
        assert bool(torch.all(torch.isfinite(tensor.grad)))


def test_sparse_piper_coarse_residual_gqa_rejects_invalid_head_counts() -> None:
    q = torch.randn(1, 64, 4, 8)
    g = torch.randn(1, 64, 4, 8)
    k_bad = torch.randn(1, 64, 3, 8)
    v_bad = torch.randn(1, 64, 3, 8)
    with pytest.raises(ValueError, match="divisible by KV heads"):
        sparse_piper_coarse_residual(q, k_bad, v_bad, g, routing="mean", coarse_scale=0.25)

    k_ok = torch.randn(1, 64, 2, 8)
    v_ok = torch.randn(1, 64, 2, 8)
    with pytest.raises(ValueError, match="gate must match query shape"):
        sparse_piper_coarse_residual(
            q, k_ok, v_ok, torch.randn(1, 64, 2, 8), routing="mean", coarse_scale=0.25
        )
    with pytest.raises(ValueError, match="matching K/V shapes"):
        sparse_piper_coarse_residual(
            q, k_ok, torch.randn(1, 64, 4, 8), g, routing="mean", coarse_scale=0.25
        )


@pytest.mark.gpu
def test_sparse_piper_coarse_residual_gqa_inductor_dynamic_sequence_single_compile() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    inductor = torch._dynamo.lookup_backend("inductor")
    compile_count = 0

    def counting_inductor(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return inductor(gm, example_inputs)

    @torch.compile(backend=counting_inductor, fullgraph=True, dynamic=True)
    def run_compiled(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return sparse_piper_coarse_residual(
            query,
            key,
            value,
            gate,
            routing="minmax",
            coarse_scale=128**-0.5,
        )

    torch.manual_seed(933)
    torch._dynamo.reset()
    try:
        with torch.inference_mode():
            for seq in (192, 150, 256):
                q = torch.randn(1, seq, 4, 128, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(1, seq, 2, 128, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(1, seq, 2, 128, device="cuda", dtype=torch.bfloat16)
                g = torch.randn(1, seq, 4, 128, device="cuda", dtype=torch.bfloat16)
                expected = sparse_piper_coarse_residual(
                    q, k, v, g, routing="minmax", coarse_scale=128**-0.5
                )
                actual = run_compiled(q, k, v, g)
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        assert compile_count == 1
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("requires_grad", [False, True])
def test_sparse_piper_coarse_residual_empty_batch_returns_empty_output(
    requires_grad: bool,
) -> None:
    """Empty batches stay valid no-ops without ZeroDivisionError in score chunking."""
    q = torch.empty((0, 65, 1, 4), dtype=torch.float32, requires_grad=requires_grad)
    k = torch.empty((0, 65, 1, 4), dtype=torch.float32, requires_grad=requires_grad)
    v = torch.empty((0, 65, 1, 4), dtype=torch.float32, requires_grad=requires_grad)
    gate = torch.empty((0, 65, 1, 4), dtype=torch.float32, requires_grad=requires_grad)
    out = sparse_piper_coarse_residual(q, k, v, gate, routing="mean", coarse_scale=0.5)
    assert out.shape == q.shape
    assert out.dtype is q.dtype


# --- Portable Sparse Piper reference tests ---


def _reference_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    _routing.PackedRoutes,
]:
    generator = torch.Generator().manual_seed(55)
    shape = (1, 3 * 64, 2, 128)
    query = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    key = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    value = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    layout = _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios((0.5, 1.0)),
        2,
        torch.device("cpu"),
    )
    sparse_key = key[:, :128]
    routes = _routing.packed_routes_from_sequences(
        query.transpose(1, 2),
        sparse_key.transpose(1, 2),
        layout,
        contracts.MINMAX_ROUTING,
    )
    return query, key, value, routes


def test_quantized_reference_stays_within_the_selected_exact_quality_gate() -> None:
    query, key, value, routes = _reference_inputs()

    actual = reference_sparse_piper_attention(
        query,
        key,
        value,
        routes,
        sparse_key_blocks=2,
        scale=128**-0.5,
    )
    exact = reference_exact_sparse_attention(
        query,
        key,
        value,
        routes,
        sparse_key_blocks=2,
        scale=128**-0.5,
    )

    relative_l2 = (actual.float() - exact.float()).norm() / exact.float().norm()
    assert relative_l2 < 0.025


def test_quantized_reference_restores_constant_value_exactly() -> None:
    query, key, value, routes = _reference_inputs()
    value_row = value[:, :1]
    value = value_row.expand_as(value).contiguous()

    actual = reference_sparse_piper_attention(
        query,
        key,
        value,
        routes,
        sparse_key_blocks=2,
        scale=128**-0.5,
    )

    torch.testing.assert_close(actual, value, atol=0, rtol=0)


def test_quantized_reference_restores_large_constant_value() -> None:
    layout = _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios((1.0,)), 2, torch.device("cpu")
    )
    query = torch.zeros((1, 128, 1, 64), dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    routes = _routing.packed_routes_from_sequences(
        query.transpose(1, 2),
        key.transpose(1, 2),
        layout,
        contracts.MINMAX_ROUTING,
    )
    for constant in (2.0**100, -(2.0**100)):
        value = torch.full_like(query, constant)
        actual = reference_sparse_piper_attention(
            query,
            key,
            value,
            routes,
            sparse_key_blocks=2,
            scale=64**-0.5,
        )
        torch.testing.assert_close(actual, value, atol=0, rtol=0)
