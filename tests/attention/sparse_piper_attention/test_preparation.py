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
from piper_kernels.attention._piper.validation import validate_qk_prep_inputs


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
def test_prepare_query_slices_block_lengths_and_dense_context_validates_block_lengths(head_dim):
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
    dense_bl_ctx = dispatch.build_dense_context(prep_k, prep_v, num_query_heads=2, backend=backend)
    assert dense_bl_ctx.kernel_context.block_lengths is lengths
    prep_v_no_bl = backend.prepare_value(v)
    with pytest.raises(ValueError, match="block_lengths must match"):
        dispatch.build_dense_context(prep_k, prep_v_no_bl, num_query_heads=2, backend=backend)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("routing", ["minmax", "mean"])
def test_public_fused_preparation_runs_and_matches_graph(head_dim, padded, routing):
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
    config = SparsePiperConfig((0.25, 0.5, 1.0, 0.25), routing=routing)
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


def _apply_qk_transform_reference(
    tensor: torch.Tensor,
    transform: contracts.QKPrepInputs | None,
) -> torch.Tensor:
    """Apply FP32 RMSNorm + split-half RoPE reference to a ``[B, H, S, D]`` tensor."""
    out = tensor.float()
    if transform is None:
        return out
    if transform.norm_eps is not None:
        inv_rms = torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + transform.norm_eps)
        out = out * inv_rms
        if transform.norm_weight is not None:
            out = out * transform.norm_weight.float()[None, None, None, :]
    if transform.cos is not None:
        assert transform.sin is not None
        seq_len = out.shape[2]
        rotary_dim = transform.rotary_dim
        cos = transform.cos[:seq_len].float()[None, None, :, :]
        sin = transform.sin[:seq_len].float()[None, None, :, :]
        rotary = out[..., :rotary_dim]
        lo, hi = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-hi, lo), dim=-1)
        applied = rotary * cos + rotated * sin
        out = (
            applied
            if rotary_dim == out.shape[-1]
            else torch.cat((applied, out[..., rotary_dim:]), dim=-1)
        )
    return out


def _make_rope_pair(
    seq_len: int,
    rotary_dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    angles = torch.randn(seq_len, rotary_dim, generator=gen, dtype=torch.float32) * 0.7
    return (
        torch.cos(angles).to(device=device, dtype=dtype).contiguous(),
        torch.sin(angles).to(device=device, dtype=dtype).contiguous(),
    )


def test_validate_qk_prep_inputs_rejects_invalid_specs():
    dev = torch.device("meta")
    w = torch.empty(128, device=dev, dtype=torch.bfloat16)
    cos = torch.empty(64, 96, device=dev, dtype=torch.bfloat16)
    sin = torch.empty(64, 96, device=dev, dtype=torch.bfloat16)

    assert (
        validate_qk_prep_inputs(None, head_dim=128, logical_sequence_length=64, device=dev) is None
    )
    assert (
        validate_qk_prep_inputs(
            contracts.QKPrepInputs(), head_dim=128, logical_sequence_length=64, device=dev
        )
        is None
    )
    ok = contracts.QKPrepInputs(norm_weight=w, norm_eps=1e-6, cos=cos, sin=sin)
    assert validate_qk_prep_inputs(ok, head_dim=128, logical_sequence_length=64, device=dev) is ok

    bad_cases: list[tuple[type[Exception], str, object]] = [
        (TypeError, "QKPrepInputs instance", "bad"),
        (ValueError, "norm_weight requires norm_eps", contracts.QKPrepInputs(norm_weight=w)),
        (ValueError, "norm_eps must be finite and positive", contracts.QKPrepInputs(norm_eps=0.0)),
        (
            ValueError,
            "norm_eps must be finite and positive",
            contracts.QKPrepInputs(norm_eps=-1e-5),
        ),
        (
            ValueError,
            "norm_weight must be a contiguous 1-D",
            contracts.QKPrepInputs(
                norm_weight=torch.empty(64, device=dev, dtype=torch.bfloat16), norm_eps=1e-5
            ),
        ),
        (
            ValueError,
            "norm_weight must be a contiguous 1-D",
            contracts.QKPrepInputs(
                norm_weight=torch.empty(256, device=dev, dtype=torch.bfloat16)[::2], norm_eps=1e-5
            ),
        ),
        (
            ValueError,
            "negated or conjugated",
            contracts.QKPrepInputs(norm_weight=torch.ops.aten._neg_view(w), norm_eps=1e-5),
        ),
        (ValueError, "cos and sin must both be provided", contracts.QKPrepInputs(cos=cos)),
        (
            ValueError,
            "cos/sin must be matching contiguous 2-D",
            contracts.QKPrepInputs(
                cos=cos, sin=torch.empty(64, 96, device=dev, dtype=torch.float16)
            ),
        ),
        (
            ValueError,
            "rotary_dim must be an even integer",
            contracts.QKPrepInputs(
                cos=torch.empty(64, 95, device=dev, dtype=torch.bfloat16),
                sin=torch.empty(64, 95, device=dev, dtype=torch.bfloat16),
            ),
        ),
        (
            ValueError,
            "rotary_dim must be an even integer",
            contracts.QKPrepInputs(
                cos=torch.empty(64, 130, device=dev, dtype=torch.bfloat16),
                sin=torch.empty(64, 130, device=dev, dtype=torch.bfloat16),
            ),
        ),
        (
            ValueError,
            "must cover logical_sequence_length",
            contracts.QKPrepInputs(
                cos=torch.empty(63, 96, device=dev, dtype=torch.bfloat16),
                sin=torch.empty(63, 96, device=dev, dtype=torch.bfloat16),
            ),
        ),
    ]
    for exc, pat, spec in bad_cases:
        with pytest.raises(exc, match=pat):
            validate_qk_prep_inputs(
                spec,  # type: ignore[arg-type]
                head_dim=128,
                logical_sequence_length=64,
                device=dev,
            )


def _build_qk_prep_inputs(
    *,
    head_dim: int,
    rows: int,
    dtype: torch.dtype,
    norm_kind: str,
    rotary_dim: int,
    seed_offset: int,
) -> contracts.QKPrepInputs:
    nw = None
    eps = None
    if norm_kind == "weightless":
        eps = 1e-6
    elif norm_kind == "weighted":
        eps = 1e-5
        nw = (torch.randn(head_dim, device="cuda", dtype=dtype) * 0.2 + 1.0).contiguous()
    elif norm_kind == "weight_offset":
        eps = 1e-6
        raw_w = torch.randn(head_dim, device="cuda", dtype=dtype) * 0.2
        nw = (raw_w.float() + 1.0).contiguous()
    cos, sin = (
        _make_rope_pair(rows, rotary_dim, device="cuda", dtype=dtype, seed=900 + seed_offset)
        if rotary_dim > 0
        else (None, None)
    )
    return contracts.QKPrepInputs(norm_weight=nw, norm_eps=eps, cos=cos, sin=sin)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "dtype", "norm_kind", "rotary_dim", "padded", "emit_summaries"),
    [
        pytest.param(
            64, torch.bfloat16, "weight_offset", 64, False, False, id="d64-bf16-off-r64-dense"
        ),
        pytest.param(
            64, torch.float16, "weightless", 48, True, True, id="d64-fp16-wl-r48-sparse-pad"
        ),
        pytest.param(64, torch.bfloat16, "weighted", 0, False, True, id="d64-bf16-w-nope-sparse"),
        pytest.param(
            128, torch.bfloat16, "weight_offset", 128, False, False, id="d128-bf16-off-r128-dense"
        ),
        pytest.param(
            128, torch.bfloat16, "weighted", 96, True, True, id="d128-bf16-w-r96-sparse-pad"
        ),
        pytest.param(128, torch.float16, "none", 48, False, True, id="d128-fp16-nonorm-r48-sparse"),
        pytest.param(
            128, torch.bfloat16, "weightless", 64, False, False, id="d128-bf16-wl-r64-dense"
        ),
        pytest.param(
            256, torch.bfloat16, "weight_offset", 256, False, False, id="d256-bf16-off-r256-dense"
        ),
        pytest.param(
            256, torch.bfloat16, "weighted", 192, True, True, id="d256-bf16-w-r192-sparse-pad"
        ),
        pytest.param(
            256, torch.float16, "weightless", 96, False, True, id="d256-fp16-wl-r96-sparse"
        ),
        pytest.param(
            256, torch.bfloat16, "none", 48, True, False, id="d256-bf16-nonorm-r48-dense-pad"
        ),
    ],
)
def test_fused_qk_norm_rope_preparation_matches_fp32_reference(
    head_dim: int,
    dtype: torch.dtype,
    norm_kind: str,
    rotary_dim: int,
    padded: bool,
    emit_summaries: bool,
):
    """Verify fused RMSNorm + full/partial split-half RoPE Q/K prep matches FP32 reference."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(951 + head_dim + rotary_dim)
    rows = 3 * 64 if padded else 3 * 64 + 5
    storage = (rows + 63) // 64 * 64
    sparse_key_blocks = 2

    query = torch.randn(2, rows, 4, head_dim, device="cuda", dtype=dtype).transpose(1, 2)
    key = torch.randn(2, rows, 2, head_dim, device="cuda", dtype=dtype).transpose(1, 2) + 2.0
    value = torch.randn_like(key)
    lengths = None
    valid_rows = None
    masked_query, masked_key, masked_value = query, key, value
    if padded:
        lengths = torch.tensor([64, 17, 1], device="cuda", dtype=torch.int32)
        valid_rows = torch.arange(64, device="cuda")[None, :] < lengths[:, None]
        valid = valid_rows.reshape(1, 1, rows, 1)
        query, key, value = (
            torch.where(valid, tensor, float("nan")) for tensor in (query, key, value)
        )
        masked_query, masked_key, masked_value = (
            torch.where(valid, tensor, 0.0) for tensor in (query, key, value)
        )

    q_transform = _build_qk_prep_inputs(
        head_dim=head_dim,
        rows=rows,
        dtype=dtype,
        norm_kind=norm_kind,
        rotary_dim=rotary_dim,
        seed_offset=1,
    )
    k_transform = _build_qk_prep_inputs(
        head_dim=head_dim,
        rows=rows,
        dtype=dtype,
        norm_kind=norm_kind,
        rotary_dim=rotary_dim,
        seed_offset=2,
    )

    backend = dispatch.select_attention_backend(query)
    assert backend is not None
    fused = backend.prepare(
        query,
        head_dim**-0.5,
        sparse_key_blocks=sparse_key_blocks,
        combined_key=key,
        combined_value=value,
        block_lengths=lengths,
        emit_summaries=emit_summaries,
        query_transform=q_transform,
        key_transform=k_transform,
    )
    q_only = backend.prepare_query(
        query, head_dim**-0.5, block_lengths=lengths, transform=q_transform
    )
    k_only = backend.prepare_key(key, block_lengths=lengths, transform=k_transform)

    # Full prepare() vs standalone prepare_query()/prepare_key() must be bit-exact.
    torch.testing.assert_close(q_only.data, fused.query, atol=0, rtol=0)
    torch.testing.assert_close(q_only.scale, fused.query_scale, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key, fused.key, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_scale, fused.key_scale, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_center, fused.key_center, atol=0, rtol=0)
    torch.testing.assert_close(k_only.key_center_scale, fused.key_center_scale, atol=0, rtol=0)

    # Compute exact FP32 transformed Q/K reference and re-mask padded rows to 0.0.
    ref_q_trans = _apply_qk_transform_reference(masked_query, q_transform)
    ref_k_trans = _apply_qk_transform_reference(masked_key, k_transform)
    if valid_rows is not None:
        valid = valid_rows.reshape(1, 1, rows, 1)
        ref_q_trans = torch.where(valid, ref_q_trans, 0.0)
        ref_k_trans = torch.where(valid, ref_k_trans, 0.0)

    if emit_summaries:
        key_prefix = ref_k_trans[:, :, : sparse_key_blocks * 64]
        summarize = dispatch.select_sequence_summaries(ref_q_trans, key_prefix, lengths)
        assert summarize is not None
        exp_q_sum, exp_k_sum, exp_k_aux = summarize(
            ref_q_trans, key_prefix, contracts.MINMAX_ROUTING, lengths
        )
        assert fused.query_summary is not None
        assert fused.key_summary is not None
        assert fused.key_aux is not None
        torch.testing.assert_close(fused.query_summary, exp_q_sum, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(fused.key_summary, exp_k_sum, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(fused.key_aux, exp_k_aux, atol=1e-4, rtol=1e-4)

    _assert_prepared_matches_reference(
        fused,
        ref_q_trans,
        ref_k_trans,
        masked_value,
        head_dim=head_dim,
        rows=rows,
        storage=storage,
        lengths=lengths,
        valid_rows=valid_rows,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_fused_qk_prep_chunked_offset_unequal_seq_and_cache_reuse(head_dim: int):
    """Verify global_block_offset chunking, unequal seq_q != seq_kv, and binary cache reuse."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(980 + head_dim)
    seq_q, seq_kv = 197, 133
    q = torch.randn(1, 4, seq_q, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, seq_kv, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    rotary_dim = 48 if head_dim == 64 else 96
    qw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    kw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    q_cos, q_sin = _make_rope_pair(seq_q, rotary_dim, device="cuda", dtype=torch.bfloat16, seed=11)
    k_cos, k_sin = _make_rope_pair(seq_kv, rotary_dim, device="cuda", dtype=torch.bfloat16, seed=12)
    q_tr = contracts.QKPrepInputs(norm_weight=qw, norm_eps=1e-6, cos=q_cos, sin=q_sin)
    k_tr = contracts.QKPrepInputs(norm_weight=kw, norm_eps=1e-6, cos=k_cos, sin=k_sin)

    backend = dispatch.select_attention_backend(q)
    assert backend is not None

    # 1) Unequal seq_q != seq_kv through prepare() + dense attention matches chunked prepare_query.
    full = backend.prepare(
        q,
        head_dim**-0.5,
        sparse_key_blocks=0,
        combined_key=k,
        combined_value=v,
        query_transform=q_tr,
        key_transform=k_tr,
    )
    assert full.query_logical_sequence_length == seq_q
    assert full.logical_sequence_length == seq_kv
    for q_start in range(0, seq_q, 64):
        q_end = min(q_start + 64, seq_q)
        chunk_tr = contracts.QKPrepInputs(
            norm_weight=qw,
            norm_eps=1e-6,
            cos=q_cos[q_start:q_end],
            sin=q_sin[q_start:q_end],
        )
        chunk_q = backend.prepare_query(
            q[:, :, q_start:q_end],
            head_dim**-0.5,
            global_block_offset=q_start // 64,
            transform=chunk_tr,
        )
        pad_end = q_start + ((q_end - q_start + 63) // 64) * 64
        torch.testing.assert_close(chunk_q.data, full.query[:, :, q_start:pad_end], atol=0, rtol=0)
        torch.testing.assert_close(
            chunk_q.scale, full.query_scale[:, :, q_start:pad_end], atol=0, rtol=0
        )

    # 2) Varying seq_len, norm_eps, and div16 partial rotary_dim reuse a single compiled binary.
    if not rdna4_available():
        partial_dims = (16, 32, 48) if head_dim == 64 else (32, 48, 64, 96)
        with capture_triton_launch_metadata() as records:
            for idx, rdim in enumerate(partial_dims):
                s = 128 + idx * 33
                qi = torch.randn(1, 4, s, head_dim, device="cuda", dtype=torch.bfloat16)
                ki = torch.randn(1, 2, s, head_dim, device="cuda", dtype=torch.bfloat16)
                c, sn = _make_rope_pair(s, rdim, device="cuda", dtype=torch.bfloat16, seed=20 + idx)
                tr = contracts.QKPrepInputs(
                    norm_weight=qw, norm_eps=1e-6 * (idx + 1), cos=c, sin=sn
                )
                backend.prepare_query(qi, head_dim**-0.5, transform=tr)
                backend.prepare_key(ki, transform=tr)
            torch.cuda.synchronize()
        for kname in ("piper_prepare_query_kernel", "piper_prepare_key_kernel"):
            fns = [info["function"] for info in records if info.get("name") == kname]
            assert len(fns) == len(partial_dims), (kname, fns)
            assert len(set(fns)) == 1, (kname, fns)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "rotary_dim", "q_heads", "kv_heads"),
    [
        pytest.param(64, 6, 3, 1, id="d64-r6-odd-heads"),
        pytest.param(128, 50, 4, 2, id="d128-r50-non-div16"),
        pytest.param(256, 130, 2, 1, id="d256-r130-non-div16"),
    ],
)
def test_fused_qk_prep_edge_cases_non_pow2_rope_odd_heads_and_oversized_fp32_rope(
    head_dim: int,
    rotary_dim: int,
    q_heads: int,
    kv_heads: int,
):
    """Verify non-div16 even rotary_dim, odd D=64 heads, and oversized FP32 cos/sin tables."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(990 + head_dim + rotary_dim)
    rows = 133
    storage = ((rows + 63) // 64) * 64
    sparse_key_blocks = 2
    q = torch.randn(2, rows, q_heads, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(2, rows, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    v = torch.randn_like(k)
    qw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.2 + 1.0).contiguous()
    kw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.2 + 1.0).contiguous()
    # Oversized FP32 cos/sin (seq_len > logical_length) with BF16 Q/K.
    cos, sin = _make_rope_pair(rows + 37, rotary_dim, device="cuda", dtype=torch.float32, seed=77)
    q_tr = contracts.QKPrepInputs(norm_weight=qw, norm_eps=1e-6, cos=cos, sin=sin)
    k_tr = contracts.QKPrepInputs(norm_weight=kw, norm_eps=1e-5, cos=cos, sin=sin)

    backend = dispatch.select_attention_backend(q)
    assert backend is not None
    fused = backend.prepare(
        q,
        head_dim**-0.5,
        sparse_key_blocks=sparse_key_blocks,
        combined_key=k,
        combined_value=v,
        emit_summaries=True,
        query_transform=q_tr,
        key_transform=k_tr,
    )
    ref_q_tr = contracts.QKPrepInputs(norm_weight=qw, norm_eps=1e-6, cos=cos[:rows], sin=sin[:rows])
    ref_k_tr = contracts.QKPrepInputs(norm_weight=kw, norm_eps=1e-5, cos=cos[:rows], sin=sin[:rows])
    ref_q = _apply_qk_transform_reference(q, ref_q_tr)
    ref_k = _apply_qk_transform_reference(k, ref_k_tr)

    key_prefix = ref_k[:, :, : sparse_key_blocks * 64]
    summarize = dispatch.select_sequence_summaries(ref_q, key_prefix, None)
    assert summarize is not None
    exp_q_sum, exp_k_sum, exp_k_aux = summarize(ref_q, key_prefix, contracts.MINMAX_ROUTING, None)
    assert fused.query_summary is not None
    assert fused.key_summary is not None
    assert fused.key_aux is not None
    torch.testing.assert_close(fused.query_summary, exp_q_sum, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fused.key_summary, exp_k_sum, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fused.key_aux, exp_k_aux, atol=1e-4, rtol=1e-4)

    _assert_prepared_matches_reference(
        fused,
        ref_q,
        ref_k,
        v,
        head_dim=head_dim,
        rows=rows,
        storage=storage,
        lengths=None,
        valid_rows=None,
    )


def _assert_mean_pool_summary_parity(
    backend: contracts.SparsePiperBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    masked_q: torch.Tensor,
    masked_k: torch.Tensor,
    full: contracts.PreparedAttentionOperands,
    *,
    q_tr: contracts.QKPrepInputs,
    k_tr: contracts.QKPrepInputs,
    lengths: torch.Tensor | None,
    sparse_key_blocks: int,
) -> None:
    rows, head_dim = q.shape[2], q.shape[3]
    assert full.query_summary is not None
    assert full.key_summary is not None
    assert full.key_aux is not None
    assert full.key_aux.shape == (2, 2, 0, head_dim)
    ref_q = _apply_qk_transform_reference(masked_q, q_tr)
    ref_k = _apply_qk_transform_reference(masked_k, k_tr)
    if lengths is not None:
        valid = (torch.arange(64, device="cuda")[None, :] < lengths[:, None]).reshape(1, 1, rows, 1)
        ref_q = torch.where(valid, ref_q, 0.0)
        ref_k = torch.where(valid, ref_k, 0.0)
    key_prefix = ref_k[:, :, : sparse_key_blocks * 64]
    summarize = dispatch.select_sequence_summaries(ref_q, key_prefix, lengths)
    assert summarize is not None
    exp_q_sum, exp_k_sum, exp_k_aux = summarize(ref_q, key_prefix, contracts.MEAN_ROUTING, lengths)
    torch.testing.assert_close(full.query_summary, exp_q_sum, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(full.key_summary, exp_k_sum, atol=1e-4, rtol=1e-4)
    assert full.key_aux.shape == exp_k_aux.shape

    plain_q = backend.prepare_query(
        q, head_dim**-0.5, block_lengths=lengths, emit_summaries=True, mean_pool_summary=True
    )
    plain_k = backend.prepare_key(
        k,
        sparse_key_blocks=sparse_key_blocks,
        block_lengths=lengths,
        emit_summaries=True,
        mean_pool_summary=True,
    )
    assert plain_q.query_summary is not None
    assert plain_k.key_summary is not None
    torch.testing.assert_close(
        plain_q.query_summary, mean_pool_block_values(masked_q, lengths), atol=1e-4, rtol=1e-4
    )
    k_bl = None if lengths is None else lengths[:sparse_key_blocks]
    torch.testing.assert_close(
        plain_k.key_summary,
        mean_pool_block_values(masked_k[:, :, : sparse_key_blocks * 64], k_bl),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("mean_pool", [False, True], ids=["minmax", "mean"])
def test_per_operand_sparse_summaries_and_mean_pool_match_full(
    head_dim: int, padded: bool, mean_pool: bool
):
    """Verify per-operand prepare_key/prepare_query emit_summaries (minmax & mean) match full."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(995 + head_dim + int(padded) + int(mean_pool) * 17)
    rows = 3 * 64 if padded else 3 * 64 + 7
    sparse_key_blocks = 2
    q = torch.randn(2, rows, 4, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(2, rows, 2, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    v = torch.randn_like(k)
    lengths = torch.tensor([64, 19, 7], device="cuda", dtype=torch.int32) if padded else None
    masked_q, masked_k = q, k
    if lengths is not None:
        valid = (torch.arange(64, device="cuda")[None, :] < lengths[:, None]).reshape(1, 1, rows, 1)
        q, k = torch.where(valid, q, float("nan")), torch.where(valid, k, float("nan"))
        masked_q, masked_k = torch.where(valid, q, 0.0), torch.where(valid, k, 0.0)
    rotary_dim = 48 if head_dim == 64 else 96
    qw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    kw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    cos, sin = _make_rope_pair(rows, rotary_dim, device="cuda", dtype=torch.bfloat16, seed=31)
    q_tr = contracts.QKPrepInputs(norm_weight=qw, norm_eps=1e-6, cos=cos, sin=sin)
    k_tr = contracts.QKPrepInputs(norm_weight=kw, norm_eps=1e-5, cos=cos, sin=sin)

    backend = dispatch.select_attention_backend(q)
    assert backend is not None
    full = backend.prepare(
        q,
        head_dim**-0.5,
        sparse_key_blocks=sparse_key_blocks,
        combined_key=k,
        combined_value=v,
        block_lengths=lengths,
        emit_summaries=True,
        mean_pool_summary=mean_pool,
        query_transform=q_tr,
        key_transform=k_tr,
    )
    k_only = backend.prepare_key(
        k,
        sparse_key_blocks=sparse_key_blocks,
        block_lengths=lengths,
        emit_summaries=True,
        mean_pool_summary=mean_pool,
        transform=k_tr,
    )
    for lhs, rhs in (
        (k_only.key, full.key),
        (k_only.key_scale, full.key_scale),
        (k_only.key_center, full.key_center),
        (k_only.key_center_scale, full.key_center_scale),
        (k_only.key_summary, full.key_summary),
        (k_only.key_aux, full.key_aux),
    ):
        assert lhs is not None
        assert rhs is not None
        torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
    if mean_pool:
        _assert_mean_pool_summary_parity(
            backend,
            q,
            k,
            masked_q,
            masked_k,
            full,
            q_tr=q_tr,
            k_tr=k_tr,
            lengths=lengths,
            sparse_key_blocks=sparse_key_blocks,
        )

    for q_start in range(0, rows, 64):
        q_end = min(q_start + 64, rows)
        blk = q_start // 64
        chunk_tr = contracts.QKPrepInputs(
            norm_weight=qw, norm_eps=1e-6, cos=cos[q_start:q_end], sin=sin[q_start:q_end]
        )
        q_chunk = backend.prepare_query(
            q[:, :, q_start:q_end],
            head_dim**-0.5,
            global_block_offset=blk,
            block_lengths=lengths,
            emit_summaries=True,
            mean_pool_summary=mean_pool,
            transform=chunk_tr,
        )
        assert q_chunk.query_summary is not None
        assert full.query_summary is not None
        torch.testing.assert_close(
            q_chunk.data, full.query[:, :, q_start : q_start + 64], atol=0, rtol=0
        )
        torch.testing.assert_close(
            q_chunk.scale, full.query_scale[:, :, q_start : q_start + 64], atol=0, rtol=0
        )
        torch.testing.assert_close(
            q_chunk.query_summary, full.query_summary[:, :, blk : blk + 1], atol=0, rtol=0
        )

    with pytest.raises(ValueError, match="sparse_key_blocks must be a non-negative integer"):
        backend.prepare_key(k, sparse_key_blocks=-1)
    with pytest.raises(ValueError, match="cannot exceed key tile count"):
        backend.prepare_key(k, sparse_key_blocks=10, emit_summaries=True)
    if lengths is not None:
        with pytest.raises(ValueError, match="block_lengths must cover key tile count"):
            backend.prepare_key(k, block_lengths=lengths[:-1])


def _assert_chunked_kv_validation_errors(
    backend: contracts.SparsePiperBackend,
    k: torch.Tensor,
    v: torch.Tensor,
    out_k: contracts.PreparedKeyOperands,
    out_v: contracts.PreparedValueOperands,
) -> None:
    with pytest.raises(ValueError, match="global_block_offset must be non-negative"):
        backend.prepare_key(k[:, :, :64], out=out_k, global_block_offset=-1)
    with pytest.raises(ValueError, match="global_block_offset requires preallocated out"):
        backend.prepare_key(k[:, :, :64], global_block_offset=1)
    with pytest.raises(ValueError, match="global_block_offset requires preallocated out"):
        backend.prepare_value(v[:, :, :64], global_block_offset=1)
    with pytest.raises(ValueError, match="exceed out tile count"):
        backend.prepare_key(k[:, :, :64], out=out_k, global_block_offset=4)
    with pytest.raises(ValueError, match="exceed out tile count"):
        backend.prepare_value(v[:, :, :64], out=out_v, global_block_offset=4)
    with pytest.raises(ValueError, match="interior key chunk must be K64-aligned"):
        backend.prepare_key(k[:, :, :50], out=out_k, global_block_offset=0)
    with pytest.raises(ValueError, match="interior value chunk must be K64-aligned"):
        backend.prepare_value(v[:, :, :50], out=out_v, global_block_offset=0)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("padded", "mean_pool", "partial_rope"),
    [
        pytest.param(False, False, False, id="ragged-minmax-fullrope"),
        pytest.param(True, False, True, id="blklen-minmax-partialrope"),
        pytest.param(False, True, True, id="ragged-mean-partialrope"),
        pytest.param(True, True, False, id="blklen-mean-fullrope"),
    ],
)
def test_chunked_prepare_key_and_value_out_match_unchunked_bit_exact(
    head_dim: int,
    padded: bool,
    mean_pool: bool,
    partial_rope: bool,
) -> None:
    """Verify chunked prepare_key/prepare_value via out=+global_block_offset are bit-exact."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Piper attention")
    torch.manual_seed(1024 + head_dim + int(padded) * 3 + int(mean_pool) * 7 + int(partial_rope))
    batch, kv_heads = 2, 3  # odd kv_heads exercises AMD D=64 mask_heads too
    rows = 4 * 64 if padded else 3 * 64 + 13
    sparse_key_blocks = 2  # strictly < total_tiles (4) to test prefix-only summaries
    k = torch.randn(batch, rows, kv_heads, head_dim, device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    v = torch.randn_like(k)
    lengths = torch.tensor([64, 19, 64, 7], device="cuda", dtype=torch.int32) if padded else None
    if lengths is not None:
        valid = (torch.arange(64, device="cuda")[None, :] < lengths[:, None]).reshape(1, 1, rows, 1)
        k = torch.where(valid, k, float("nan"))
        v = torch.where(valid, v, float("nan"))
    rotary_dim = (head_dim // 4) * 3 if partial_rope else head_dim
    kw = (torch.randn(head_dim, device="cuda", dtype=torch.float32) * 0.1 + 1.0).contiguous()
    cos, sin = _make_rope_pair(rows, rotary_dim, device="cuda", dtype=torch.bfloat16, seed=47)
    k_tr = contracts.QKPrepInputs(norm_weight=kw, norm_eps=1e-5, cos=cos, sin=sin)

    backend = dispatch.select_attention_backend(k)
    assert backend is not None

    ref_k = backend.prepare_key(
        k,
        sparse_key_blocks=sparse_key_blocks,
        block_lengths=lengths,
        emit_summaries=True,
        mean_pool_summary=mean_pool,
        transform=k_tr,
    )
    ref_v = backend.prepare_value(v, block_lengths=lengths)

    # Stream in mixed chunk sizes (128, 64, ragged tail) into preallocated full-sequence storage.
    out_k = dispatch.allocate_key_operands(
        batch=batch,
        kv_heads=kv_heads,
        logical_sequence_length=rows,
        head_dim=head_dim,
        device=k.device,
        sparse_key_blocks=sparse_key_blocks,
        block_lengths=lengths,
        emit_summaries=True,
        mean_pool_summary=mean_pool,
    )
    out_v = dispatch.allocate_value_operands(
        batch=batch,
        kv_heads=kv_heads,
        logical_sequence_length=rows,
        head_dim=head_dim,
        device=v.device,
        block_lengths=lengths,
    )
    chunk_bounds = ((0, 128), (128, 192), (192, rows))
    with capture_triton_launch_metadata() as records:
        for start, stop in chunk_bounds:
            offset = start // 64
            chunk_tr = contracts.QKPrepInputs(
                norm_weight=kw,
                norm_eps=1e-5,
                cos=cos[start:stop],
                sin=sin[start:stop],
            )
            got_k = backend.prepare_key(
                k[:, :, start:stop],
                sparse_key_blocks=sparse_key_blocks,
                block_lengths=lengths,
                emit_summaries=True,
                mean_pool_summary=mean_pool,
                out=out_k,
                global_block_offset=offset,
                transform=chunk_tr,
            )
            got_v = backend.prepare_value(
                v[:, :, start:stop],
                block_lengths=lengths,
                out=out_v,
                global_block_offset=offset,
            )
            assert got_k is out_k
            assert got_v is out_v
        torch.cuda.synchronize()

    for lhs, rhs in (
        (out_k.key, ref_k.key),
        (out_k.key_scale, ref_k.key_scale),
        (out_k.key_center, ref_k.key_center),
        (out_k.key_center_scale, ref_k.key_center_scale),
        (out_k.key_summary, ref_k.key_summary),
        (out_k.key_aux, ref_k.key_aux),
        (out_v.value, ref_v.value),
        (out_v.value_scale_multiplier, ref_v.value_scale_multiplier),
        (out_v.value_mean, ref_v.value_mean),
    ):
        assert lhs is not None
        assert rhs is not None
        torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)

    # Verify single binary reuse across global_block_offset=0, 2, 3 (no extra specializations).
    if not rdna4_available():
        for name in ("piper_prepare_key_kernel", "piper_prepare_value_kernel"):
            fns = [rec["function"] for rec in records if rec.get("name") == name]
            assert len(fns) == len(chunk_bounds), (name, fns)
            assert len(set(fns)) == 1, (name, fns)

    if head_dim == 128 and not padded and not mean_pool and not partial_rope:
        _assert_chunked_kv_validation_errors(backend, k, v, out_k, out_v)
