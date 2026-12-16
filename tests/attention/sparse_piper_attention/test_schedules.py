"""Numerical, chunk-boundary, paired-PV, and large-address checks for NVIDIA schedules."""

from dataclasses import replace

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import exact_sm120_available, sm8x_available
from lib.sparse_piper import reference_prepared_query
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.mixed_int8 import install_uint8_int8_dot_hook
from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention
from piper_kernels.attention._kernels.sparse_piper import kernels as primitives
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._sparse_piper import contracts, dispatch
from piper_kernels.attention._sparse_piper._nvidia.kernels._recurrence import piper_pv_pair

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

    graph = torch.cuda.CUDAGraph()
    # Prepared operands also exercise replay without rebuilding CPU metadata.
    direct = replace(
        prepared,
        launch=dispatch.require_attention_backend(prepared.context.key).bind_context(
            replace(prepared.context, routes_per_query=0)
        ),
        query=replace(prepared.query, routes=prepared.query.routes[:, :, :0].contiguous()),
    )
    direct.launch(direct.query, actual.transpose(1, 2))
    with torch.cuda.graph(graph):
        direct.launch(direct.query, actual.transpose(1, 2))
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
    prepared.launch(prepared.query, actual.transpose(1, 2), **kwargs)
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

    context = replace(prepared.context, routes_per_query=0)
    routes = prepared.query.routes[:, :, :0].contiguous()
    direct = replace(
        prepared,
        launch=dispatch.require_attention_backend(prepared.context.key).bind_context(context),
        query=replace(prepared.query, routes=routes),
    )
    rows = sequence - 64
    guarded = torch.full((1, rows + 2, 2, 64), 123.0, device="cuda", dtype=torch.bfloat16)
    direct.launch(direct.query, guarded[:, 1:-1].transpose(1, 2), query_block_offset=1)
    torch.testing.assert_close(guarded[:, 1:-1], expected[:, 64:], atol=0, rtol=0)
    assert torch.all(guarded[:, (0, -1)] == 123.0)

    local = replace(
        direct,
        query=contracts.PreparedQueryOperands(
            data=prepared.query.data[:, :, 64:].contiguous(),
            scale=prepared.query.scale[:, :, 2:].contiguous(),
            routes=routes[:, 1:].contiguous(),
            global_block_offset=1,
        ),
    )
    local.launch(local.query, guarded[:, 1:-1].transpose(1, 2))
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
    prepared.launch(prepared.query, output.transpose(1, 2), **kwargs)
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
    prepared.launch(
        prepared.query,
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


def _assert_manual_d128_routes_match_fp64(
    total_tiles: int, selected: list[int], generator: torch.Generator
) -> None:
    """Verify manually routed D128 tiles with NaN-poisoned unselected V means."""
    sequence = total_tiles * 64
    route_count = len(selected)
    value_mean = torch.full(
        (1, 1, total_tiles, 128), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    value_mean[0, 0, selected] = torch.randn(
        (route_count, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    key = torch.randint(
        -31, 32, (1, 1, sequence, 128), device="cuda", dtype=torch.int8, generator=generator
    )
    key_center = torch.randint(
        -31,
        32,
        (1, 1, total_tiles, 2, 128),
        device="cuda",
        dtype=torch.int8,
        generator=generator,
    )
    value = torch.randint(
        -128, 128, (1, 1, 128, sequence), device="cuda", dtype=torch.int8, generator=generator
    )
    context = contracts.PreparedContextOperands(
        key=key,
        value=value,
        value_format=ValueFormat.TRANSPOSED,
        key_scale=torch.full((1, 1, total_tiles), 0.05, device="cuda"),
        key_center=key_center,
        key_center_scale=(
            torch.tensor([0.04, 0.002], device="cuda").expand(1, 1, total_tiles, 2).contiguous()
        ),
        value_scale_multiplier=torch.exp2(
            torch.empty((1, 1, total_tiles, 1), device="cuda").uniform_(-8, 8, generator=generator)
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
            -31, 32, (1, 1, 64, 128), device="cuda", dtype=torch.int8, generator=generator
        ),
        scale=torch.full((1, 1, 2), 0.05, device="cuda"),
        routes=routes.contiguous(),
    )
    manual_prepared = contracts.PreparedBoundOperands(
        dispatch.require_attention_backend(context.key).bind_context(context), query
    )
    manual_output = torch.empty((1, 1, 64, 128), device="cuda", dtype=torch.bfloat16)
    manual_prepared.launch(manual_prepared.query, manual_output)
    expected = reference_prepared_query(manual_prepared, 0, 0, 0, output_dtype=torch.float64)
    actual = manual_output[0, 0]
    assert torch.isfinite(actual).all()
    error = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)
    assert error < 0.015, (route_count, error.item())


@pytest.mark.gpu
@requires_sm120
def test_d128_padded_blocks_and_unselected_value_means_match_fp64():
    sequence = 2304
    tiles = sequence // 64
    lengths = torch.full((tiles,), 64, device="cuda", dtype=torch.int32)
    lengths[::3] = 17
    lengths[-1] = 51
    operands, prepared = _prepared(
        sequence, (0.25, 0.5, 0.75, 1.0), head_dim=128, kv_heads=2, block_lengths=lengths
    )
    output = torch.empty_like(operands[0])
    prepared.launch(prepared.query, output.transpose(1, 2))
    _assert_sampled_matches_fp64(prepared, output, (0, 17, tiles - 1))

    generator = torch.Generator(device="cuda").manual_seed(911)
    for selected in ([3, 7, 15, 22, 31], list(range(1, 35))):
        _assert_manual_d128_routes_match_fp64(tiles, selected, generator)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("tile_count", [1, 2, 15, 16, 17, 32, 33, 49])
def test_d128_smem_alias_chunk_boundaries_match_fp64(tile_count):
    total_tiles = 52
    generator = torch.Generator(device="cuda").manual_seed(977 + tile_count)
    selected = torch.randperm(total_tiles, device="cuda", generator=generator)[:tile_count].tolist()
    _assert_manual_d128_routes_match_fp64(total_tiles, selected, generator)


@pytest.mark.gpu
@requires_sm120
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_d128_output_dtypes_and_cuda_graph_match_fp64(dtype):
    sequence = 33 * 64
    _operands, prepared = _prepared(sequence, (0.25, 0.5, 0.75, 1.0), head_dim=128, kv_heads=2)
    output = torch.empty(
        (1, prepared.query.data.shape[1], sequence, 128), device="cuda", dtype=dtype
    )
    prepared.launch(prepared.query, output)
    _assert_sampled_matches_fp64(prepared, output.transpose(1, 2), (0, 16, 32))

    replayed = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    prepared.launch(prepared.query, replayed)
    with torch.cuda.graph(graph):
        prepared.launch(prepared.query, replayed)
    replayed.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(replayed, output, atol=0, rtol=0)


# --- Paired PV integer accumulation tests (SM8x and SM120) ---


@gluon.jit
def _paired_pv_kernel(
    probability_0_ptr,
    probability_1_ptr,
    value_0_ptr,
    value_1_ptr,
    old_weight_ptr,
    output_ptr,
    head_dim: gl.constexpr,
    query_rows: gl.constexpr,
    mma_warps: gl.constexpr,
):
    blocked: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [mma_warps, 1], [1, 0])
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[mma_warps, 1], instr_shape=[16, 8]
    )
    probability_layout: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=4)
    value_layout: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=4)
    shared_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([head_dim, 64], gl.int8)
    m = gl.arange(0, query_rows, gl.SliceLayout(1, blocked))
    k = gl.arange(0, 64, gl.SliceLayout(0, blocked))
    d = gl.arange(0, head_dim, gl.SliceLayout(1, blocked))
    probability_offsets = m[:, None] * 64 + k[None, :]
    probability_0 = gl.load(probability_0_ptr + probability_offsets)
    probability_1 = gl.load(probability_1_ptr + probability_offsets)
    probabilities = gl.reshape(
        gl.permute(gl.join(probability_0, probability_1), [0, 2, 1]), [query_rows, 128]
    )
    probabilities = gl.convert_layout(probabilities, probability_layout)
    value_offsets = d[:, None] + k[None, :] * head_dim
    values = gl.allocate_shared_memory(gl.int8, [2, head_dim, 64], shared_layout)
    values.index(0).store(gl.load(value_0_ptr + value_offsets))
    values.index(1).store(gl.load(value_1_ptr + value_offsets))
    gl.barrier()
    output_m = gl.arange(0, query_rows, gl.SliceLayout(1, mma))
    output = piper_pv_pair(
        probabilities,
        values,
        gl.full([query_rows, head_dim], 0.25, gl.float32, mma),
        gl.load(old_weight_ptr + output_m),
        gl.full([query_rows], 1.0 / 1024, gl.float32, gl.SliceLayout(1, mma)),
        mma,
        value_layout,
    )
    output_d = gl.arange(0, head_dim, gl.SliceLayout(0, mma))
    gl.store(output_ptr + output_m[:, None] * head_dim + output_d[None, :], output)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (exact_sm120_available() or sm8x_available()),
    reason="requires NVIDIA SM8x or exact SM120",
)
@pytest.mark.parametrize(
    "value_extremes",
    [
        pytest.param(None, id="random"),
        pytest.param((127, 127), id="positive_limit"),
        pytest.param((-128, -128), id="negative_limit"),
        pytest.param((127, -128), id="opposing_limits"),
    ],
)
@pytest.mark.parametrize("weight_pattern", ["changed", "unchanged", "mixed"])
@pytest.mark.parametrize(
    ("head_dim", "query_rows", "warps"),
    [(64, 64, 4), (128, 64, 4), (64, 64, 2), (64, 128, 4)],
)
def test_paired_pv_accumulation_matches_int64_products(
    value_extremes, weight_pattern, head_dim, query_rows, warps
):
    generator = torch.Generator().manual_seed(631)
    probabilities = [
        torch.randint(0, 256, (query_rows, 64), dtype=torch.uint8, generator=generator)
        for _ in range(2)
    ]
    values = [
        torch.randint(-128, 128, (64, head_dim), dtype=torch.int8, generator=generator)
        for _ in range(2)
    ]
    if value_extremes is not None:
        for probability in probabilities:
            probability.fill_(255)
        for value, extreme in zip(values, value_extremes, strict=True):
            value.fill_(extreme)
    old_weight = torch.full((query_rows,), 0.5)
    if weight_pattern == "unchanged":
        old_weight.fill_(1)
    elif weight_pattern == "mixed":
        old_weight[::3] = 1
    expected = (
        probabilities[0].long() @ values[0].long() + probabilities[1].long() @ values[1].long()
    ).float() / 1024 + 0.25 * old_weight[:, None]
    operands = [tensor.cuda() for tensor in (*probabilities, *values, old_weight)]
    actual = torch.empty((query_rows, head_dim), dtype=torch.float32, device="cuda")
    install_uint8_int8_dot_hook()
    _paired_pv_kernel[(1,)](*operands, actual, head_dim, query_rows, warps, num_warps=warps)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


# --- 64-bit operand offset addressing regression tests ---


@triton.jit
def _store_last_head(
    data,
    scales,
    centers,
    center_scales,
    summary,
    means,
    length: tl.constexpr,
    kind: tl.constexpr,
):
    head = tl.full((1,), 55, tl.int32)
    rows = tl.arange(0, 64)
    values = tl.full((64, 1, 128), 1.0, tl.float32)
    if kind == "key":
        primitives.store_key_tile(
            values,
            data,
            scales,
            centers,
            center_scales,
            summary,
            summary,
            scales,
            0,
            56,
            head,
            rows,
            length,
            length,
            0,
            True,
            False,
            1,
            128,
            64,
            64,
        )
    elif kind == "value":
        primitives.store_value_tile(
            values,
            data,
            scales,
            means,
            scales,
            0,
            56,
            head,
            rows,
            length,
            length,
            0,
            False,
            1,
            128,
            64,
            64,
        )
    else:
        primitives.store_query_tile(
            values,
            data,
            scales,
            summary,
            scales,
            0,
            56,
            head,
            rows,
            rows,
            length,
            length,
            0,
            0,
            1.0,
            True,
            False,
            False,
            1,
            128,
            64,
            16,
        )


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["query", "key", "value"])
def test_store_last_head_uses_full_address(kind):
    length = 400_000
    required = 56 * length * 128 + 256 * 1024**2
    if torch.cuda.mem_get_info()[0] < required:
        pytest.skip("Not enough free device memory for the large-address regression")
    data = torch.full((56, length * 128), -7, device="cuda", dtype=torch.int8)
    scales = torch.empty((56, length // 16), device="cuda", dtype=torch.float32)
    centers = torch.empty((56, length // 64, 2, 128), device="cuda", dtype=torch.int8)
    center_scales = torch.empty((56, length // 64, 2), device="cuda", dtype=torch.float32)
    summary = torch.empty((56, length // 64, 128), device="cuda")
    means = torch.empty((56, length // 64, 128), device="cuda", dtype=torch.bfloat16)
    _store_last_head[(1,)](data, scales, centers, center_scales, summary, means, length, kind)
    torch.cuda.synchronize()
    if kind == "value":
        written = data[55].view(128, length)[:, :64]
        untouched = data[55].view(128, length)[:, 64:128]
    else:
        written = data[55, : 64 * 128]
        untouched = data[55, 64 * 128 : 128 * 128]
    reference = torch.full((56, 128 * 128), -7, device="cuda", dtype=torch.int8)
    _store_last_head[(1,)](reference, scales, centers, center_scales, summary, means, 128, kind)
    expected = (
        reference[55].view(128, 128)[:, :64] if kind == "value" else reference[55, : 64 * 128]
    )
    torch.testing.assert_close(written, expected, rtol=0, atol=0)
    assert (untouched == -7).all().item()
    assert (data[54, -128:] == -7).all().item()
