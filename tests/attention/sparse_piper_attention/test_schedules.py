"""Numerical, chunk-boundary, paired-PV, and large-address checks for NVIDIA schedules."""

from dataclasses import replace

import pytest
import torch
from _accelerators import exact_sm120_available
from _triton_inspection import capture_triton_launches
from lib.sparse_piper import reference_prepared_query

from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention
from piper_kernels.attention._piper import contracts, dispatch
from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts as projection_contracts,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    dispatch as projection_dispatch,
)

requires_sm120 = pytest.mark.skipif(
    not exact_sm120_available(), reason="requires exact NVIDIA SM120"
)


def _prepared(
    sequence,
    ratios,
    *,
    head_dim=64,
    kv_heads=None,
    block_lengths=None,
    sparse_query_blocks=None,
):
    torch.manual_seed(331 + sequence + head_dim)
    resolved_kv_heads = len(ratios) if kv_heads is None else kv_heads
    query_operand = torch.randn(
        1, sequence, len(ratios), head_dim, device="cuda", dtype=torch.bfloat16
    )
    key_operand, value_operand = (
        torch.randn(1, sequence, resolved_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    operands = [query_operand, key_operand, value_operand]
    query, key, value = (x.transpose(1, 2) for x in operands)
    blocks = sequence // 64
    backend = dispatch.require_attention_backend(query)
    ops = backend.prepare(
        query,
        head_dim**-0.5,
        sparse_key_blocks=blocks,
        combined_key=key,
        combined_value=value,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        emit_summaries=True,
    )
    assert ops.query_summary is not None
    assert ops.key_summary is not None
    assert ops.key_aux is not None
    quantized_context = dispatch.prepare_quantized_sparse_piper_context(
        ops.key,
        ops.key_scale,
        ops.key_center,
        ops.key_center_scale,
        ops.key_summary,
        ops.key_aux,
        ops.value,
        ops.value_scale_multiplier,
        ops.value_mean,
        SparsePiperConfig(ratios)._ratio_profile,
        blocks,
        sequence,
        contracts.MINMAX_ROUTING,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        backend=backend,
    )
    prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
        quantized_context,
        ops.query,
        ops.query_scale,
        ops.query_summary,
        global_block_offset=0,
    )
    return operands, prepared


def _assert_sampled_matches_fp64(prepared, output, blocks, *, coarse=None):
    """Verify sampled query blocks across every head against bounded FP64 math."""
    heads = prepared.query.data.shape[1]
    lengths = prepared.context.block_lengths
    for head in range(heads):
        for block in blocks:
            expected = reference_prepared_query(
                prepared, 0, head, block, output_dtype=torch.float64
            )
            rows = expected.shape[0]
            if coarse is not None:
                coarse_output, coarse_gate = coarse
                expected = expected + (
                    coarse_gate[0, block * 64 : block * 64 + rows, head].double()
                    * coarse_output[0, head, block].double()
                )
            actual = output[0, block * 64 : block * 64 + rows, head]
            if lengths is not None:
                valid = int(lengths[block])
                actual, expected = actual[:valid], expected[:valid]
            assert torch.isfinite(actual).all()
            error = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)
            assert error < 0.015, (head, block, error.item())


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("sequence", [65, 193, 1797, 8193, 32833])
def test_skip_dense_routing_matches_materialized_routes(sequence):
    operands, prepared = _prepared(sequence, [1.0, 1.0])
    sparse_blocks = sequence // 64
    actual = sparse_piper_attention(
        *operands, SparsePiperConfig([1.0, 1.0]), sparse_key_blocks=sparse_blocks
    )
    expected_head0 = sparse_piper_attention(
        *operands, SparsePiperConfig([1.0, 0.5]), sparse_key_blocks=sparse_blocks
    )[:, :, :1]
    expected_head1 = sparse_piper_attention(
        *operands, SparsePiperConfig([0.5, 1.0]), sparse_key_blocks=sparse_blocks
    )[:, :, 1:]
    torch.testing.assert_close(actual[:, :, :1], expected_head0, atol=0, rtol=0)
    torch.testing.assert_close(actual[:, :, 1:], expected_head1, atol=0, rtol=0)

    assert prepared.context.routes_per_query == 0
    graph = torch.cuda.CUDAGraph()
    dispatch.launch_quantized_sparse_piper_attention(prepared, actual.transpose(1, 2))
    with torch.cuda.graph(graph):
        dispatch.launch_quantized_sparse_piper_attention(prepared, actual.transpose(1, 2))
    expected_graph = actual.clone()
    actual.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(actual, expected_graph, atol=0, rtol=0)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("coarse", [False, True])
def test_two_warps_preserve_mixed_routes_dense_suffix_and_coarse(coarse):
    operands, prepared = _prepared(8193, [0.25, 0.5, 1.0], sparse_query_blocks=80)
    actual = torch.empty_like(operands[0])
    kwargs = {}
    if coarse:
        kwargs = {
            "coarse_output": torch.randn(1, 3, 129, 64, device="cuda"),
            "coarse_gate": torch.randn_like(operands[0]),
        }
    dispatch.launch_quantized_sparse_piper_attention(prepared, actual.transpose(1, 2), **kwargs)
    coarse_terms = (kwargs["coarse_output"], kwargs["coarse_gate"]) if coarse else None
    _assert_sampled_matches_fp64(prepared, actual, (0, 79, 80, 128), coarse=coarse_terms)


@pytest.mark.gpu
@requires_sm120
def test_large_tile_preserves_odd_query_ranges_and_output_guards():
    sequence = 32833
    operands, prepared = _prepared(sequence, [1.0, 1.0])
    sparse_blocks = sequence // 64
    expected = sparse_piper_attention(
        *operands, SparsePiperConfig([1.0, 1.0]), sparse_key_blocks=sparse_blocks
    )
    expected_head0 = sparse_piper_attention(
        *operands, SparsePiperConfig([1.0, 0.5]), sparse_key_blocks=sparse_blocks
    )[:, :, :1]
    torch.testing.assert_close(expected[:, :, :1], expected_head0, atol=0, rtol=0)

    assert prepared.context.routes_per_query == 0
    rows = sequence - 64
    guarded = torch.full((1, rows + 2, 2, 64), 123.0, device="cuda", dtype=torch.bfloat16)
    dispatch.launch_quantized_sparse_piper_attention(
        prepared, guarded[:, 1:-1].transpose(1, 2), query_block_offset=1
    )
    torch.testing.assert_close(guarded[:, 1:-1], expected[:, 64:], atol=0, rtol=0)
    assert torch.all(guarded[:, (0, -1)] == 123.0)

    local = replace(
        prepared,
        query=contracts.PreparedQueryOperands(
            data=prepared.query.data[:, :, 64:].contiguous(),
            scale=prepared.query.scale[:, :, 64:].contiguous(),
            routes=prepared.query.routes[:, 1:].contiguous(),
            global_block_offset=1,
        ),
    )
    dispatch.launch_quantized_sparse_piper_attention(local, guarded[:, 1:-1].transpose(1, 2))
    torch.testing.assert_close(guarded[:, 1:-1], expected[:, 64:], atol=0, rtol=0)
    assert torch.all(guarded[:, (0, -1)] == 123.0)


@pytest.mark.gpu
@requires_sm120
def test_large_tile_preserves_internally_padded_blocks():
    sequence = 32832
    lengths = torch.full((sequence // 64,), 64, device="cuda", dtype=torch.int32)
    lengths[::3] = 17
    lengths[-1] = 51
    operands, _ = _prepared(sequence, [1.0, 1.0], block_lengths=lengths)
    sparse_blocks = sequence // 64
    actual = sparse_piper_attention(
        *operands,
        SparsePiperConfig([1.0, 1.0]),
        sparse_key_blocks=sparse_blocks,
        block_lengths=lengths,
    )
    expected_head0 = sparse_piper_attention(
        *operands,
        SparsePiperConfig([1.0, 0.5]),
        sparse_key_blocks=sparse_blocks,
        block_lengths=lengths,
    )[:, :, :1]
    expected_head1 = sparse_piper_attention(
        *operands,
        SparsePiperConfig([0.5, 1.0]),
        sparse_key_blocks=sparse_blocks,
        block_lengths=lengths,
    )[:, :, 1:]
    valid = torch.arange(sequence, device="cuda") % 64 < lengths.repeat_interleave(64)
    torch.testing.assert_close(actual[:, valid, :1], expected_head0[:, valid], atol=0, rtol=0)
    torch.testing.assert_close(actual[:, valid, 1:], expected_head1[:, valid], atol=0, rtol=0)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("sequence", [2048, 2049, 3101])
@pytest.mark.parametrize("coarse", [False, True])
def test_d128_chunked_value_mean_and_dense_suffix_match_fp64(sequence, coarse):
    ratios = (0.25, 0.5, 0.75, 1.0)
    heads = len(ratios)
    query_blocks = (sequence + 63) // 64
    sparse_query_blocks = (sequence // 64) // 2
    operands, prepared = _prepared(
        sequence,
        ratios,
        head_dim=128,
        kv_heads=2,
        sparse_query_blocks=sparse_query_blocks,
    )
    output = torch.empty_like(operands[0])
    kwargs = {}
    if coarse:
        kwargs = {
            "coarse_output": torch.randn(1, heads, query_blocks, 128, device="cuda"),
            "coarse_gate": torch.randn_like(operands[0]),
        }
    dispatch.launch_quantized_sparse_piper_attention(prepared, output.transpose(1, 2), **kwargs)
    coarse_terms = (kwargs["coarse_output"], kwargs["coarse_gate"]) if coarse else None
    sampled = sorted({0, sparse_query_blocks - 1, sparse_query_blocks, query_blocks - 1})
    _assert_sampled_matches_fp64(prepared, output, sampled, coarse=coarse_terms)

    rows = sequence - 64
    guarded = torch.full((1, rows + 2, heads, 128), 123.0, device="cuda", dtype=torch.bfloat16)
    window_kwargs = (
        {"coarse_output": kwargs["coarse_output"], "coarse_gate": kwargs["coarse_gate"][:, 64:]}
        if coarse
        else {}
    )
    dispatch.launch_quantized_sparse_piper_attention(
        prepared,
        guarded[:, 1:-1].transpose(1, 2),
        query_block_offset=1,
        **window_kwargs,
    )
    window_coarse = (kwargs["coarse_output"], kwargs["coarse_gate"]) if coarse else None
    _assert_sampled_matches_fp64(
        prepared,
        torch.cat((output[:, :64], guarded[:, 1:-1]), dim=1),
        [block for block in sampled if block >= 1],
        coarse=window_coarse,
    )
    assert torch.all(guarded[:, (0, -1)] == 123.0)


def _assert_manual_routes_match_fp64(
    total_tiles: int, selected: list[int], generator: torch.Generator, *, head_dim: int = 128
) -> None:
    """Verify manually routed tiles with NaN-poisoned unselected V means."""
    sequence = total_tiles * 64
    route_count = len(selected)
    value_mean = torch.full(
        (1, 1, total_tiles, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    value_mean[0, 0, selected] = torch.randn(
        (route_count, head_dim), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    key = torch.randint(
        -31, 32, (1, 1, sequence, head_dim), device="cuda", dtype=torch.int8, generator=generator
    )
    key_center = torch.randint(
        -31,
        32,
        (1, 1, total_tiles, 2, head_dim),
        device="cuda",
        dtype=torch.int8,
        generator=generator,
    )
    value = torch.randint(
        -128,
        128,
        (1, 1, total_tiles, head_dim, 64),
        device="cuda",
        dtype=torch.int8,
        generator=generator,
    )
    context = contracts.PreparedContextOperands(
        key=key,
        value=value,
        key_scale=torch.full((1, 1, sequence), 0.05, device="cuda"),
        key_center=key_center,
        key_center_scale=(
            torch.tensor([0.04, 0.002], device="cuda").expand(1, 1, total_tiles, 2).contiguous()
        ),
        value_scale_multiplier=torch.exp2(
            torch.empty((1, 1, sequence), device="cuda").uniform_(-8, 8, generator=generator)
        ),
        value_mean=value_mean,
        route_head_offsets=torch.tensor([0, route_count], device="cuda", dtype=torch.int32),
        head_keep_blocks=torch.tensor([route_count], device="cuda", dtype=torch.int32),
        routes_per_query=route_count,
        block_lengths=None,
        sparse_key_blocks=total_tiles,
        sparse_query_blocks=None,
        logical_sequence_length=sequence,
        num_query_heads=1,
    )
    routes = torch.tensor(selected, device="cuda", dtype=torch.uint16).expand(1, 1, route_count)
    query = contracts.PreparedQueryOperands(
        data=torch.randint(
            -31, 32, (1, 1, 64, head_dim), device="cuda", dtype=torch.int8, generator=generator
        ),
        scale=torch.full((1, 1, 64), 0.05, device="cuda"),
        routes=routes.contiguous(),
    )
    manual_prepared = contracts.PreparedSparseOperands(context, query)
    manual_output = torch.empty((1, 1, 64, head_dim), device="cuda", dtype=torch.bfloat16)
    dispatch.launch_quantized_sparse_piper_attention(manual_prepared, manual_output)
    expected = reference_prepared_query(manual_prepared, 0, 0, 0, output_dtype=torch.float64)
    actual = manual_output[0, 0]
    assert torch.isfinite(actual).all()
    error = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)
    assert error < 0.015, (head_dim, route_count, error.item())


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("head_dim", [128, 256])
def test_padded_blocks_and_unselected_value_means_match_fp64(head_dim):
    sequence = 2304
    tiles = sequence // 64
    lengths = torch.full((tiles,), 64, device="cuda", dtype=torch.int32)
    lengths[::3] = 17
    lengths[-1] = 51
    operands, prepared = _prepared(
        sequence, (0.25, 0.5, 0.75, 1.0), head_dim=head_dim, kv_heads=2, block_lengths=lengths
    )
    output = torch.empty_like(operands[0])
    dispatch.launch_quantized_sparse_piper_attention(prepared, output.transpose(1, 2))
    _assert_sampled_matches_fp64(prepared, output, (0, 17, tiles - 1))

    generator = torch.Generator(device="cuda").manual_seed(911 + head_dim)
    for selected in ([3, 7, 15, 22, 31], list(range(1, 35))):
        _assert_manual_routes_match_fp64(tiles, selected, generator, head_dim=head_dim)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("tile_count", [1, 2, 15, 16, 17, 32, 33, 49])
def test_smem_chunk_boundaries_match_fp64(head_dim, tile_count):
    total_tiles = 52
    generator = torch.Generator(device="cuda").manual_seed(977 + tile_count + head_dim)
    selected = torch.randperm(total_tiles, device="cuda", generator=generator)[:tile_count].tolist()
    _assert_manual_routes_match_fp64(total_tiles, selected, generator, head_dim=head_dim)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_output_dtypes_and_cuda_graph_match_fp64(head_dim, dtype):
    sequence = 33 * 64
    _operands, prepared = _prepared(sequence, (0.25, 0.5, 0.75, 1.0), head_dim=head_dim, kv_heads=2)
    output = torch.empty(
        (1, prepared.query.data.shape[1], sequence, head_dim), device="cuda", dtype=dtype
    )
    dispatch.launch_quantized_sparse_piper_attention(prepared, output)
    _assert_sampled_matches_fp64(prepared, output.transpose(1, 2), (0, 16, 32))

    replayed = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    dispatch.launch_quantized_sparse_piper_attention(prepared, replayed)
    with torch.cuda.graph(graph):
        dispatch.launch_quantized_sparse_piper_attention(prepared, replayed)
    replayed.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(replayed, output, atol=0, rtol=0)


# --- 64-bit operand offset addressing regression tests ---


def _run_large_address_projection(
    backend,
    kind: str,
    storage_length: int,
    *,
    heads: int,
    head_dim: int,
    inputs: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    input_qdata, input_scale, weight_qdata, weight_scale, norm_weight, cos, sin = inputs
    storage_tiles = storage_length // 64
    if kind == "query":
        data = torch.full((1, heads, storage_length, head_dim), -7, device="cuda", dtype=torch.int8)
        scales = torch.empty((1, heads, storage_length), device="cuda", dtype=torch.float32)
        summary = torch.empty(
            (1, heads, storage_tiles, head_dim), device="cuda", dtype=torch.float32
        )
        backend.project_query(
            projection_contracts.SparseQueryOperands(
                input_qdata=input_qdata,
                input_scale=input_scale,
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                norm_weight=norm_weight,
                cos=cos,
                sin=sin,
                norm_epsilon=1e-5,
                softmax_scale=head_dim**-0.5,
                routing_mode=contracts.MEAN_ROUTING,
                block_lengths=None,
                chunk_start=0,
                chunk_rows=64,
                out=(data, scales, summary),
            )
        )
        return data
    if kind == "key":
        data = torch.full((1, heads, storage_length, head_dim), -7, device="cuda", dtype=torch.int8)
        scales = torch.empty((1, heads, storage_length), device="cuda", dtype=torch.float32)
        centers = torch.empty(
            (1, heads, storage_tiles, 2, head_dim), device="cuda", dtype=torch.int8
        )
        center_scales = torch.empty(
            (1, heads, storage_tiles, 2), device="cuda", dtype=torch.float32
        )
        summary = torch.empty(
            (1, heads, storage_tiles, head_dim), device="cuda", dtype=torch.float32
        )
        aux = torch.empty((1, heads, 0, head_dim), device="cuda", dtype=torch.float32)
        backend.project_key(
            projection_contracts.SparseKeyOperands(
                input_qdata=input_qdata,
                input_scale=input_scale,
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                norm_weight=norm_weight,
                cos=cos,
                sin=sin,
                norm_epsilon=1e-5,
                routing_mode=contracts.MEAN_ROUTING,
                block_lengths=None,
                out=(data, scales, centers, center_scales, summary, aux),
                start_row_block=0,
                num_row_blocks=1,
            )
        )
        return data
    data = torch.full((1, heads, storage_tiles, head_dim, 64), -7, device="cuda", dtype=torch.int8)
    scales = torch.empty((1, heads, storage_length), device="cuda", dtype=torch.float32)
    means = torch.empty((1, heads, storage_tiles, head_dim), device="cuda", dtype=torch.bfloat16)
    backend.project_value(
        projection_contracts.SparseValueOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            block_lengths=None,
            out=(data, scales, means),
            start_row_block=0,
            num_row_blocks=1,
        )
    )
    return data


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["query", "key", "value"])
def test_store_last_head_uses_full_address(kind):
    heads = 56
    head_dim = 128
    length = 400_000
    tiles = length // 64
    probe = torch.empty((1,), device="cuda", dtype=torch.int8)
    backend = projection_dispatch.select_projection_backend(probe, head_dim=head_dim)
    if backend is None:
        pytest.skip("requires native sparse projection backend")
    required = heads * length * head_dim + 1024 * 1024**2
    if torch.cuda.mem_get_info()[0] < required:
        pytest.skip("Not enough free device memory for the large-address regression")

    # input_features=32 selects the shared Triton projection kernel exercising store_*_tile.
    generator = torch.Generator(device="cuda").manual_seed(911)
    inputs = (
        torch.randint(-32, 32, (1, 128, 32), device="cuda", dtype=torch.int8, generator=generator),
        torch.full((1, 128), 0.05, device="cuda", dtype=torch.float32),
        torch.randint(
            -32, 32, (heads * head_dim, 32), device="cuda", dtype=torch.int8, generator=generator
        ),
        torch.full((heads * head_dim, 1), 0.05, device="cuda", dtype=torch.float32),
        torch.ones((head_dim,), device="cuda", dtype=torch.bfloat16),
        torch.ones((128, 64), device="cuda", dtype=torch.float32),
        torch.zeros((128, 64), device="cuda", dtype=torch.float32),
    )

    assert (heads - 1) * tiles * 64 * head_dim > (1 << 31)
    with capture_triton_launches() as launched:
        data = _run_large_address_projection(
            backend, kind, length, heads=heads, head_dim=head_dim, inputs=inputs
        )
    torch.cuda.synchronize()
    assert any(f"int8_piper_project_{kind}_kernel" in name for name in launched), launched
    reference = _run_large_address_projection(
        backend, kind, 128, heads=heads, head_dim=head_dim, inputs=inputs
    )
    torch.cuda.synchronize()
    if kind == "value":
        written = data[0, 55, 0]
        expected = reference[0, 55, 0]
        untouched = data[0, 55, 2]
        prev_tail = data[0, 54, -1]
    else:
        written = data[0, 55, :64]
        expected = reference[0, 55, :64]
        untouched = data[0, 55, 128:192]
        prev_tail = data[0, 54, -64:]
    torch.testing.assert_close(written, expected, rtol=0, atol=0)
    assert bool((untouched == -7).all())
    assert bool((prev_tail == -7).all())
