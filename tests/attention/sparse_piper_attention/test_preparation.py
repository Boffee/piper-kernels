"""Shared preparation preserves quantization, routing, per-operand, and padding semantics."""

import math

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available, sparse_piper_native_available
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches

from piper_kernels._triton.grid import select_block_grid
from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention
from piper_kernels.attention._kernels.piper.reference import quantize_tile_centered_query_key
from piper_kernels.attention._piper import contracts, dispatch
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper.reference import mean_pool_block_values


def test_select_block_grid_respects_strides_and_cuda_grid_y_limit():
    sequence_major = torch.empty((2, 128, 8, 64), device="meta").transpose(1, 2)
    head_major = torch.empty((2, 8, 128, 64), device="meta")
    single_head = torch.empty((2, 128, 1, 64), device="meta").transpose(1, 2)

    assert select_block_grid(sequence_major, 65_535) == ((8, 65_535, 2), 1)
    assert select_block_grid(sequence_major, 65_536) == ((65_536, 8, 2), 0)
    assert select_block_grid(head_major, 64) == ((64, 8, 2), 0)
    assert select_block_grid(single_head, 64) == ((64, 1, 2), 0)
    assert select_block_grid(sequence_major, 65_535, cols_per_program=2) == ((4, 65_535, 2), 1)
    assert select_block_grid(head_major, 64, cols_per_program=2) == ((64, 4, 2), 0)
    assert select_block_grid(single_head, 64, cols_per_program=2) == ((64, 1, 2), 0)


@pytest.fixture
def preparation():
    pytest.importorskip("triton")
    if not sm80_plus_available():
        pytest.skip("requires native NVIDIA sparse attention")
    return nv_backend.BACKEND


def _assert_prepared_matches_reference(
    fused: contracts.PreparedAttentionOperands,
    masked_query: torch.Tensor,
    masked_key: torch.Tensor,
    masked_value: torch.Tensor,
    *,
    head_dim: int,
    rows: int,
    storage: int,
    lengths: torch.Tensor | None,
    valid_rows: torch.Tensor | None,
) -> None:
    pad_rows = storage - rows
    ref_q = torch.nn.functional.pad(masked_query, (0, 0, 0, pad_rows)) if pad_rows else masked_query
    ref_k = torch.nn.functional.pad(masked_key, (0, 0, 0, pad_rows)) if pad_rows else masked_key
    ref_valid = valid_rows
    if ref_valid is None and pad_rows:
        ref_valid = (torch.arange(storage, device="cuda") < rows).reshape(storage // 64, 64)
    (
        ref_q_i8,
        ref_k_i8,
        ref_q_scale,
        ref_k_scale,
        ref_k_center,
        ref_k_center_scale,
    ) = quantize_tile_centered_query_key(
        ref_q,
        ref_k,
        tile_rows=64,
        valid_key_rows=ref_valid,
    )
    expected_q_scale = ref_q_scale * (head_dim**-0.5 * math.log2(math.e))
    if valid_rows is not None:
        valid = valid_rows.reshape(1, 1, rows, 1)
        expected_q_scale[:, :, :rows].masked_fill_(~valid[..., 0], 0.0)
        ref_q_i8[:, :, :rows].masked_fill_(~valid, 0)
    elif pad_rows:
        expected_q_scale[:, :, rows:].zero_()
        ref_q_i8[:, :, rows:].zero_()
    # Dequantized Q and K match reference within 1 LSB (FP32 rounding in Hadamard reduction).
    q_diff = (
        fused.query.float() * fused.query_scale[..., None]
        - ref_q_i8.float() * expected_q_scale[..., None]
    ).abs()
    assert bool((q_diff <= expected_q_scale[..., None] + 1e-4).all())
    k_diff = (
        fused.key.float() * fused.key_scale[..., None] - ref_k_i8.float() * ref_k_scale[..., None]
    ).abs()
    assert bool((k_diff <= ref_k_scale[..., None] + 1e-3).all())
    center_deq = (
        fused.key_center[..., 0, :].float() * fused.key_center_scale[..., 0:1]
        + fused.key_center[..., 1, :].float() * fused.key_center_scale[..., 1:2]
    )
    ref_center_deq = (
        ref_k_center[..., 0, :].float() * ref_k_center_scale[..., 0:1]
        + ref_k_center[..., 1, :].float() * ref_k_center_scale[..., 1:2]
    )
    torch.testing.assert_close(center_deq, ref_center_deq, atol=2e-3, rtol=2e-3)
    expected_v_mean = mean_pool_block_values(masked_value, lengths).to(torch.bfloat16)
    torch.testing.assert_close(fused.value_mean, expected_v_mean, atol=1e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "dtype", "padded", "sparse_key_blocks", "head_major"),
    [
        (64, torch.bfloat16, False, 1, False),
        (64, torch.bfloat16, True, None, True),
        (64, torch.float16, False, None, True),
        (64, torch.float32, True, 1, False),
        (128, torch.bfloat16, False, None, False),
        (128, torch.bfloat16, True, 1, True),
        (128, torch.float16, True, None, False),
        (128, torch.float32, False, 1, True),
        (256, torch.bfloat16, False, 1, True),
        (256, torch.bfloat16, True, None, False),
        (256, torch.float16, True, 1, True),
        (256, torch.float32, False, None, False),
    ],
)
def test_unified_preparation_matches_per_operand_and_reference(
    preparation, head_dim, dtype, padded, sparse_key_blocks, head_major
):
    # Cross a K64 tile boundary, with GQA and both sequence-major and head-major strides.
    rows = 17 * 64 if padded else 17 * 64 + 5
    storage = (rows + 63) // 64 * 64
    sparse_key_blocks = rows // 64 if sparse_key_blocks is None else sparse_key_blocks
    generator = torch.Generator(device="cuda").manual_seed(606)

    def make_operand(heads: int) -> torch.Tensor:
        if head_major:
            return torch.randn(2, heads, rows, head_dim, device="cuda", generator=generator).to(
                dtype
            )
        return (
            torch.randn(2, rows, heads, head_dim, device="cuda", generator=generator)
            .to(dtype)
            .transpose(1, 2)
        )

    query = make_operand(4)
    key = make_operand(2) + 5
    value = torch.randn_like(key)
    lengths = None
    masked_query, masked_key, masked_value = query, key, value
    valid_rows = None
    if padded:
        lengths = torch.tensor(([64, 17, 1] * 6)[:17], device="cuda", dtype=torch.int32)
        valid_rows = torch.arange(64, device="cuda")[None, :] < lengths[:, None]
        valid = valid_rows.reshape(1, 1, rows, 1)
        # Invalid storage must never affect statistics, even with non-finite padding.
        query, key, value = (
            torch.where(valid, tensor, float("nan")) for tensor in (query, key, value)
        )
        masked_query, masked_key, masked_value = (
            torch.where(valid, tensor, 0) for tensor in (query, key, value)
        )

    key_prefix = masked_key[:, :, : sparse_key_blocks * 64]
    summarize = dispatch.select_sequence_summaries(masked_query, key_prefix, lengths)
    assert summarize is not None
    expected_summaries = summarize(
        masked_query,
        key_prefix,
        contracts.MINMAX_ROUTING,
        lengths,
    )
    options = {
        "sparse_key_blocks": sparse_key_blocks,
        "combined_key": key,
        "combined_value": value,
        "block_lengths": lengths,
    }
    fused = preparation.prepare(query, head_dim**-0.5, emit_summaries=True, **options)
    dense = preparation.prepare(query, head_dim**-0.5, **options)
    q_only = preparation.prepare_query(
        query,
        head_dim**-0.5,
        block_lengths=lengths,
    )
    k_only = preparation.prepare_key(
        key,
        block_lengths=lengths,
    )
    v_only = preparation.prepare_value(value, block_lengths=lengths)

    # Dense vs sparse emit_summaries and full vs per-operand calls must be bit-exact.
    for name in (
        "query",
        "query_scale",
        "key",
        "key_scale",
        "key_center",
        "key_center_scale",
        "value",
        "value_mean",
        "value_scale_multiplier",
    ):
        torch.testing.assert_close(
            getattr(fused, name), getattr(dense, name), atol=0, rtol=0, msg=name
        )
    torch.testing.assert_close(q_only.data, fused.query, atol=0, rtol=0)
    torch.testing.assert_close(q_only.scale, fused.query_scale, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key, fused.key, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_scale, fused.key_scale, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_center, fused.key_center, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_center_scale, fused.key_center_scale, atol=0, rtol=0)
    torch.testing.assert_close(v_only.value, fused.value, atol=0, rtol=0)
    torch.testing.assert_close(v_only.value_mean, fused.value_mean, atol=0, rtol=0)
    torch.testing.assert_close(
        v_only.value_scale_multiplier, fused.value_scale_multiplier, atol=0, rtol=0
    )

    for name, expected in zip(
        ("query_summary", "key_summary", "key_aux"), expected_summaries, strict=True
    ):
        torch.testing.assert_close(getattr(fused, name), expected, atol=0, rtol=0, msg=name)
    for summary in (fused.key_summary, fused.key_aux):
        assert summary.shape == (2, 2, sparse_key_blocks, head_dim)
        # A prefix view of a full-sequence allocation would retain the wasted storage.
        assert summary.untyped_storage().nbytes() == summary.numel() * summary.element_size()

    _assert_prepared_matches_reference(
        fused,
        masked_query,
        masked_key,
        masked_value,
        head_dim=head_dim,
        rows=rows,
        storage=storage,
        lengths=lengths,
        valid_rows=valid_rows,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("seq_q", "seq_kv", "is_causal", "window_left", "window_right", "use_special_sinks"),
    [
        pytest.param(197, 197, True, None, None, False, id="causal-ragged"),
        pytest.param(197, 131, False, 40, 30, False, id="cross-window-ragged"),
        pytest.param(197, 131, False, None, 0, False, id="cross-right0-q-gt-kv"),
        pytest.param(195, 65, False, 0, 0, True, id="empty-window-special-sinks"),
    ],
)
def test_per_operand_dense_preparation_chunked_launch_matches_full(
    head_dim,
    seq_q,
    seq_kv,
    is_causal,
    window_left,
    window_right,
    use_special_sinks,
):
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(700 + head_dim + seq_q)
    q = torch.randn(2, seq_q, 4, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, seq_kv, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, seq_kv, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    sinks = (
        torch.tensor([1.0, float("nan"), float("inf"), -math.inf], device="cuda")
        if use_special_sinks
        else torch.tensor([0.5, -1.0, 2.0, -math.inf], device="cuda")
    )

    backend = dispatch.select_attention_backend(q)
    assert backend is not None
    expected = dispatch.run_dense_k64_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=sinks,
    )
    assert isinstance(expected, torch.Tensor)

    prep_k = backend.prepare_key(k.transpose(1, 2))
    prep_v = backend.prepare_value(v.transpose(1, 2))
    context = dispatch.build_dense_context(prep_k, prep_v, num_query_heads=4, backend=backend)
    actual = torch.empty_like(q)
    chunk_q = 64
    for q_start in range(0, seq_q, chunk_q):
        q_end = min(q_start + chunk_q, seq_q)
        prep_q = backend.prepare_query(
            q[:, q_start:q_end].transpose(1, 2),
            head_dim**-0.5,
            global_block_offset=q_start // 64,
        )
        dense_launch = dispatch.resolve_dense_launch_inputs(
            query_end=q_end,
            key_length=seq_kv,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
        )
        backend.launch_attention(
            context.kernel_context,
            prep_q,
            actual[:, q_start:q_end].transpose(1, 2),
            sinks=sinks,
            dense=dense_launch,
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=use_special_sinks)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_prepare_query_slices_block_lengths_and_dense_context_rejects_block_lengths(head_dim):
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(750 + head_dim)
    q = torch.randn(1, 2, 192, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 192, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 192, head_dim, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([64, 17, 33], device="cuda", dtype=torch.int32)
    backend = dispatch.select_attention_backend(q)
    assert backend is not None

    full_q = backend.prepare_query(q, head_dim**-0.5, block_lengths=lengths)
    chunk_q = backend.prepare_query(
        q[:, :, 64:192],
        head_dim**-0.5,
        global_block_offset=1,
        block_lengths=lengths,
    )
    torch.testing.assert_close(chunk_q.data, full_q.data[:, :, 64:192], atol=0, rtol=0)
    torch.testing.assert_close(chunk_q.scale, full_q.scale[:, :, 64:192], atol=0, rtol=0)
    assert torch.count_nonzero(chunk_q.scale[:, :, 17:64]) == 0
    assert torch.count_nonzero(chunk_q.scale[:, :, 64 + 33 :]) == 0

    with pytest.raises(ValueError, match="global_block_offset must be non-negative"):
        backend.prepare_query(q[:, :, :64], head_dim**-0.5, global_block_offset=-1)
    with pytest.raises(ValueError, match="block_lengths must cover"):
        backend.prepare_query(
            q[:, :, 64:192], head_dim**-0.5, global_block_offset=2, block_lengths=lengths
        )

    prep_k = backend.prepare_key(k, block_lengths=lengths)
    prep_v = backend.prepare_value(v, block_lengths=lengths)
    with pytest.raises(ValueError, match="does not support block_lengths"):
        dispatch.build_dense_context(prep_k, prep_v, num_query_heads=2, backend=backend)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("padded", [False, True])
def test_public_fused_preparation_runs_and_matches_graph(head_dim, padded):
    if not sparse_piper_native_available():
        pytest.skip("requires native sparse attention")

    rows = 2048 if padded else 2051
    query = torch.randn(1, rows, 4, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, rows, 2, head_dim, device="cuda", dtype=torch.bfloat16) + 4
    value = torch.randn_like(key)
    lengths = (
        torch.tensor([64, 17, 1, 64] * 8, device="cuda", dtype=torch.int32) if padded else None
    )
    # Mix per-head budgets and route a small prefix before a long dense suffix.
    config = SparsePiperConfig((0.25, 0.5, 1.0, 0.25))
    options = {"sparse_key_blocks": 4, "block_lengths": lengths, "sparse_query_blocks": 16}

    with capture_triton_launches() as launched:
        fused = sparse_piper_attention(query, key, value, config, **options)

    expected_query_kernel = (
        "piper_prepare_query_amd_kernel" if rdna4_available() else "piper_prepare_query_kernel"
    )
    assert any(expected_query_kernel in name for name in launched), launched
    assert not any("sparse_piper_block_summary_kernel" in name for name in launched), launched
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sparse_piper_attention(query, key, value, config, **options)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = sparse_piper_attention(query, key, value, config, **options)
    graph.replay()
    torch.testing.assert_close(captured, fused, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_unified_qk_compilation_is_reused_across_sequence_shapes(preparation, head_dim):
    with capture_triton_launch_metadata() as records:
        for batch, heads, rows, sparse_key_blocks, head_major in (
            (1, 4, 1024, 16, False),
            (1, 6, 1024, 1, True),
            (1, 4, 1024, 3, False),
            (2, 8, 2048, 32, True),
            (1, 4, 4096, 5, False),
        ):
            if head_major:
                query = torch.zeros(
                    batch, heads, rows, head_dim, device="cuda", dtype=torch.bfloat16
                )
                key = torch.zeros(
                    batch, heads // 2, rows, head_dim, device="cuda", dtype=torch.bfloat16
                )
            else:
                query = torch.zeros(
                    batch, rows, heads, head_dim, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)
                key = torch.zeros(
                    batch, rows, heads // 2, head_dim, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)
            value = torch.zeros_like(key)
            prepared_ops = preparation.prepare(
                query,
                head_dim**-0.5,
                sparse_key_blocks=sparse_key_blocks,
                combined_key=key,
                combined_value=value,
                emit_summaries=True,
            )
            preparation.prepare_query(query, head_dim**-0.5)
            preparation.prepare_key(key)
            summarize = dispatch.select_sequence_summaries(query, key)
            assert summarize is not None
            summarize(query, key, contracts.MINMAX_ROUTING, None)
            assert torch.count_nonzero(prepared_ops.query) == 0
            assert torch.count_nonzero(prepared_ops.key) == 0
            assert torch.count_nonzero(prepared_ops.key_center) == 0
            assert torch.isfinite(prepared_ops.query_scale).all()
            assert torch.isfinite(prepared_ops.key_scale).all()
            assert torch.isfinite(prepared_ops.key_center_scale).all()
            assert torch.count_nonzero(prepared_ops.query_summary) == 0
            assert torch.count_nonzero(prepared_ops.key_summary) == 0
            assert torch.count_nonzero(prepared_ops.key_aux) == 0
        torch.cuda.synchronize()

    for kernel_name, max_binaries in (
        ("piper_prepare_value_kernel", 1),
        ("piper_prepare_query_kernel", 2),  # emit_summaries=False + emit_summaries=True
        ("piper_prepare_key_kernel", 2),  # emit_summaries=False + emit_summaries=True
        ("sparse_piper_block_summary_kernel", 2),
    ):
        functions = [info["function"] for info in records if info.get("name") == kernel_name]
        assert len(functions) >= 5, (kernel_name, functions)
        assert 1 <= len(set(functions)) <= max_binaries, (kernel_name, functions)
