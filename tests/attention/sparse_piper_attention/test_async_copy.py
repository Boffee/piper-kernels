"""Numerical, range, and addressing checks for the SM8x ``cp.async`` kernel."""

import math
from dataclasses import replace

import pytest
import torch
from _accelerators import sm8x_available
from _triton_inspection import capture_triton_launch_metadata

from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._sparse_piper import contracts, dispatch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not sm8x_available(),
        reason="requires NVIDIA SM8x",
    ),
]


def _prepare(
    head_dim,
    sequence,
    ratios,
    *,
    kv_heads=None,
    routing=contracts.MINMAX_ROUTING,
    dtype=torch.bfloat16,
    block_lengths=None,
    sparse_query_blocks=None,
    skip_dense_routing=False,
    seed=0,
):
    heads = len(ratios)
    kv_heads = heads if kv_heads is None else kv_heads
    generator = torch.Generator(device="cuda").manual_seed(8900 + seed)
    query = torch.randn(
        1, sequence, heads, head_dim, device="cuda", dtype=dtype, generator=generator
    )
    key, value = (
        torch.randn(
            1, sequence, kv_heads, head_dim, device="cuda", dtype=dtype, generator=generator
        )
        for _ in range(2)
    )
    blocks = sequence // 64
    head_major = [tensor.transpose(1, 2) for tensor in (query, key, value)]
    backend = dispatch.require_attention_backend(head_major[0])
    ops = backend.prepare(
        head_major[0],
        head_dim**-0.5,
        sparse_key_blocks=blocks,
        combined_key=head_major[1],
        combined_value=head_major[2],
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
    )
    attention = SparsePiperConfig(ratios)
    if not skip_dense_routing and attention.resolve_head_keep_blocks(blocks) == (blocks,) * heads:
        query_blocks = (sequence + 63) // 64
        routes = torch.empty(
            (1, query_blocks, heads * blocks), dtype=torch.uint16, device=query.device
        )
        dispatch.fill_full_keep_routes(routes, blocks)
        head_keep_blocks = torch.full((heads,), blocks, dtype=torch.int32, device=query.device)
        route_head_offsets = torch.arange(
            0, (heads + 1) * blocks, blocks, dtype=torch.int32, device=query.device
        )
        prepared = ops.with_routes(
            routes, head_keep_blocks, route_head_offsets, bind=backend.bind_context
        )
        return (query, key, value), prepared
    sparse_key = head_major[1][:, :, : blocks * 64]
    summarize = dispatch.select_sequence_summaries(head_major[0], sparse_key, block_lengths)
    assert summarize is not None
    query_summary, key_summary, key_aux = summarize(
        head_major[0], sparse_key, routing, block_lengths
    )
    quantized_context = dispatch.prepare_quantized_sparse_piper_context(
        ops.key,
        ops.key_scale,
        ops.key_center,
        ops.key_center_scale,
        key_summary,
        key_aux,
        ops.value,
        ops.value_scale_multiplier,
        ops.value_mean,
        attention._ratio_profile,
        blocks,
        sequence,
        routing,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        backend=backend,
    )
    prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
        quantized_context, ops.query, ops.query_scale, query_summary, global_block_offset=0
    )
    return (query, key, value), prepared


def _launch(prepared, output, **kwargs):
    """Launch the SM8x kernel."""
    prepared.launch(prepared.query, output, **kwargs)


def _fp64_query_block(prepared, head, query_block):
    """Independent FP64 paired attention on the kernel's own quantized operands."""
    query, context = prepared.query, prepared.context
    device = query.data.device
    kv_head = head // (query.data.shape[1] // context.key.shape[1])
    global_block = query.global_block_offset + query_block
    stored_blocks = context.key.shape[2] // 64
    use_routes = context.sparse_query_blocks is None or global_block < context.sparse_query_blocks
    if use_routes and context.routes_per_query != 0:
        start, stop = context.route_head_offsets[head : head + 2].tolist()
        tiles = query.routes[0, query_block, start:stop].long()
    else:
        tiles = torch.arange(context.sparse_key_blocks, device=device)
    tiles = torch.cat(
        (tiles, torch.arange(context.sparse_key_blocks, stored_blocks, device=device))
    )
    tile_count = tiles.numel()
    if tile_count % 2:
        tiles = torch.cat((tiles, tiles[-1:]))
    offsets = torch.arange(64, device=device)
    indices = (tiles[:, None] * 64 + offsets).flatten()
    if context.block_lengths is None:
        valid = indices < context.logical_sequence_length
        rows = min(64, context.logical_sequence_length - global_block * 64)
    else:
        valid = (offsets < context.block_lengths[tiles, None]).flatten()
        rows = 64
    valid &= torch.arange(indices.numel(), device=device) < tile_count * 64
    pairs = tiles.numel() // 2
    q = query.data[0, head, query_block * 64 : query_block * 64 + rows].double()
    q_scale = (
        query.scale[0, head, query_block * 2 : query_block * 2 + 2].repeat_interleave(32).double()
    )
    k = context.key[0, kv_head].index_select(0, indices).double()
    k_scale = context.key_scale[0, kv_head, tiles].repeat_interleave(64).double()
    key_center = context.key_center[0, kv_head, tiles]
    key_center_scale = context.key_center_scale[0, kv_head, tiles]
    rotated_center = (
        key_center[:, 0].double() * key_center_scale[:, 0, None].double()
        + key_center[:, 1].double() * key_center_scale[:, 1, None].double()
    )
    k_bias = ((q @ rotated_center.T) * q_scale[:rows, None]).repeat_interleave(64, dim=-1)
    multiplier = context.value_scale_multiplier[0, kv_head, tiles, 0].repeat_interleave(64)
    scores = (q @ k.T) * q_scale[:rows, None] * k_scale[None, :] + k_bias
    scores = scores.masked_fill(~valid[None, :], -torch.inf)
    scores = scores.reshape(rows, pairs, 128).transpose(0, 1)
    multipliers = multiplier.double().reshape(pairs, 1, 128)
    # The kernel shifts by a conservative log2(multiplier / 255) bound read from
    # the FP32 bits; mirroring it keeps both on the same UINT8 code grid.
    log_bound = multiplier.view(torch.int32).double() / 2**23 - (127 + math.log2(255) - 0.086085)
    pair_max = (scores + log_bound.reshape(pairs, 1, 128)).amax(dim=-1)
    probabilities = torch.exp2(scores - pair_max[:, :, None])
    codes = (probabilities * multipliers + 0.5).floor().clamp(0, 255)
    values = context.value[0, kv_head].index_select(1, indices).T.reshape(pairs, 128, -1)
    products = torch.bmm(codes, values.double())
    weights = torch.exp2(pair_max - pair_max.amax(dim=0))
    tile_masses = (
        probabilities.reshape(pairs, rows, 2, 64).sum(dim=-1) * weights[:, :, None] * 255.0
    )
    tile_means = context.value_mean[0, kv_head, tiles].reshape(pairs, 2, -1).double()
    numerator = (products * weights[:, :, None]).sum(dim=0) + (
        tile_masses.transpose(0, 1).reshape(rows, pairs * 2) @ tile_means.reshape(pairs * 2, -1)
    )
    denominator = (probabilities.sum(dim=-1) * weights).sum(dim=0)
    return numerator / (denominator.clamp_min(1e-30)[:, None] * 255)


def _assert_matches_fp64(prepared, output, coarse=None, limit=0.005, blocks=None):
    """Check every (or each listed) query block of every head against FP64."""
    heads, sequence = output.shape[1], output.shape[2]
    lengths = prepared.context.block_lengths
    for head in range(heads):
        for block in range((sequence + 63) // 64) if blocks is None else blocks:
            expected = _fp64_query_block(prepared, head, block)
            rows = expected.shape[0]
            if coarse is not None:
                gate, coarse_output = coarse
                expected = expected + (
                    gate[0, block * 64 : block * 64 + rows, head].double()
                    * coarse_output[0, head, block].double()
                )
            actual = output[0, head, block * 64 : block * 64 + rows]
            if lengths is not None:
                valid = int(lengths[block])
                actual, expected = actual[:valid], expected[:valid]
            assert torch.isfinite(actual).all()
            error = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)
            assert error < limit, (head, block, error.item())


_FEATURE_CASES = {
    "routed": {"sequence": 320, "ratios": (0.5, 0.5)},
    "mixed_ratios_gqa": {"sequence": 1061, "ratios": (0.25, 1.0, 0.5, 0.75), "kv_heads": 2},
    "multi_query": {"sequence": 193, "ratios": (0.5, 0.5, 1.0), "kv_heads": 1},
    "ragged_tail": {"sequence": 193, "ratios": (0.5, 1.0)},
    "single_block": {"sequence": 64, "ratios": (1.0, 1.0)},
    "partial_single_block": {"sequence": 100, "ratios": (1.0,)},
    "full_keep_routes": {"sequence": 448, "ratios": (1.0, 1.0)},
    "padded_blocks": {"sequence": 448, "ratios": (0.5, 1.0), "padded": True},
    "dense_suffix": {"sequence": 705, "ratios": (0.25, 0.5), "sparse_query_blocks": 5},
    "padded_dense_suffix": {
        "sequence": 512,
        "ratios": (0.5, 0.5),
        "padded": True,
        "sparse_query_blocks": 3,
    },
}


@pytest.mark.parametrize("case", sorted(_FEATURE_CASES))
@pytest.mark.parametrize(
    "routing", [contracts.MEAN_ROUTING, contracts.MINMAX_ROUTING], ids=["mean", "minmax"]
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_matches_fp64_attention_on_prepared_operands(case, routing, head_dim):
    options = dict(_FEATURE_CASES[case])
    sequence = options.pop("sequence")
    ratios = options.pop("ratios")
    block_lengths = None
    if options.pop("padded", False):
        lengths = torch.full((sequence // 64,), 64, dtype=torch.int32)
        lengths[1::3] = 17
        lengths[2::5] = 1
        block_lengths = lengths.cuda()
    _operands, prepared = _prepare(
        head_dim,
        sequence,
        ratios,
        routing=routing,
        block_lengths=block_lengths,
        seed=len(case),
        **options,
    )
    output = torch.full(
        (1, len(ratios), sequence, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    _launch(prepared, output)
    _assert_matches_fp64(prepared, output)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_supported_dtypes_match_fp64_attention(dtype, head_dim):
    _operands, prepared = _prepare(head_dim, 257, (0.5, 1.0), dtype=dtype, seed=3)
    output = torch.empty(1, 2, 257, head_dim, device="cuda", dtype=dtype)
    _launch(prepared, output)
    _assert_matches_fp64(prepared, output)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_coarse_residual_is_added_before_rounding(head_dim):
    sequence = 449
    _operands, prepared = _prepare(head_dim, sequence, (0.5, 1.0), seed=5)
    coarse_output = torch.randn(1, 2, 8, head_dim, device="cuda")
    gate = torch.randn(1, sequence, 2, head_dim, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(1, 2, sequence, head_dim, device="cuda", dtype=torch.bfloat16)
    _launch(prepared, output, coarse_output=coarse_output, coarse_gate=gate)
    _assert_matches_fp64(prepared, output, coarse=(gate, coarse_output))


@pytest.mark.parametrize(
    ("head_dim", "ratios", "skip_dense_routing"),
    [(64, (0.25, 1.0), False), (64, (1.0, 1.0), True), (128, (0.25, 1.0), False)],
)
def test_long_sequences_match_fp64_samples(head_dim, ratios, skip_dense_routing):
    """128k rows exercise 2,048 K64 tiles per head, long pair loops, and a ragged tail.

    Two heads keep each operand near 64 MB. First, middle, and last query blocks of
    every head are checked, since a full FP64 sweep would take minutes.
    """
    sequence = 131072 + 17
    _operands, prepared = _prepare(
        head_dim, sequence, ratios, skip_dense_routing=skip_dense_routing, seed=17
    )
    output = torch.full(
        (1, len(ratios), sequence, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    _launch(prepared, output)
    last = (sequence + 63) // 64 - 1
    _assert_matches_fp64(prepared, output, blocks=(0, last // 2, last))


@pytest.mark.parametrize("sequence", [64, 129, 1797, 8193])
@pytest.mark.parametrize(
    ("head_dim", "ratios", "skip_dense_routing"),
    [
        (64, (0.25, 1.0, 0.5), False),
        (64, (1.0, 1.0), True),
    ],
)
def test_d64_sparse_and_full_keep_match_fp64(sequence, head_dim, ratios, skip_dense_routing):
    """Exercise D64 sparse-routed and full-keep SM8x regimes against FP64."""
    _operands, prepared = _prepare(
        head_dim, sequence, ratios, skip_dense_routing=skip_dense_routing, seed=sequence
    )
    if skip_dense_routing:
        assert prepared.context.routes_per_query == 0
    expected = torch.empty(
        (1, len(ratios), sequence, head_dim), device="cuda", dtype=torch.bfloat16
    )
    _launch(prepared, expected)
    _assert_matches_fp64(prepared, expected)


@pytest.mark.parametrize("coarse", [False, True])
def test_dense_suffix_and_coarse_residual_match_fp64(coarse):
    sequence = 8193
    _operands, prepared = _prepare(64, sequence, (0.25, 0.5, 1.0), sparse_query_blocks=80)
    kwargs = {}
    if coarse:
        kwargs = {
            "coarse_output": torch.randn(1, 3, 129, 64, device="cuda"),
            "coarse_gate": torch.randn(1, sequence, 3, 64, device="cuda", dtype=torch.bfloat16),
        }
    expected = torch.empty(1, 3, sequence, 64, device="cuda", dtype=torch.bfloat16)
    _launch(prepared, expected, **kwargs)
    coarse_terms = (kwargs["coarse_gate"], kwargs["coarse_output"]) if coarse else None
    _assert_matches_fp64(prepared, expected, coarse=coarse_terms)


@pytest.mark.parametrize("skip_dense_routing", [False, True])
def test_query_ranges_local_storage_and_graph_replay(skip_dense_routing):
    sequence = 4161
    ratios = (1.0, 1.0) if skip_dense_routing else (0.5, 1.0)
    _operands, prepared = _prepare(64, sequence, ratios, skip_dense_routing=skip_dense_routing)
    expected = torch.empty(1, 2, sequence, 64, device="cuda", dtype=torch.bfloat16)
    _launch(prepared, expected)
    _assert_matches_fp64(prepared, expected)

    rows = sequence - 64 * 3
    guarded = torch.full((1, 2, rows + 2, 64), 123.0, device="cuda", dtype=torch.bfloat16)
    _launch(prepared, guarded[:, :, 1:-1], query_block_offset=3)
    torch.testing.assert_close(guarded[:, :, 1:-1], expected[:, :, 192:], atol=0, rtol=0)
    assert torch.all(guarded[:, :, (0, -1)] == 123.0)

    local = replace(
        prepared,
        query=contracts.PreparedQueryOperands(
            data=prepared.query.data[:, :, 192:].contiguous(),
            scale=prepared.query.scale[:, :, 6:].contiguous(),
            routes=prepared.query.routes[:, 3:].contiguous(),
            global_block_offset=3,
        ),
    )
    guarded.fill_(123.0)
    _launch(local, guarded[:, :, 1:-1])
    torch.testing.assert_close(guarded[:, :, 1:-1], expected[:, :, 192:], atol=0, rtol=0)
    assert torch.all(guarded[:, :, (0, -1)] == 123.0)

    replayed = torch.empty_like(expected)
    _launch(prepared, replayed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(prepared, replayed)
    replayed.zero_()
    graph.replay()
    torch.testing.assert_close(replayed, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("head_dim", "ratios", "sequences"),
    [
        (64, (0.25, 0.25), (1000, 4088)),
        (64, (1.0, 1.0), (4096, 8192)),
        (128, (0.25, 0.25), (1000, 4088)),
        (128, (1.0, 1.0), (4096, 8192)),
    ],
)
def test_sm8x_sequence_lengths_share_specialization(head_dim, ratios, sequences):
    """Varying sequence lengths within the same alignment regime share one SM8x kernel."""
    attention = SparsePiperConfig(ratios)
    generator = torch.Generator(device="cuda").manual_seed(head_dim + sequences[0])

    def make_inputs(length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (1, length, len(ratios), head_dim)
        return (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator),
            torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator),
            torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator),
        )

    with capture_triton_launch_metadata() as records, torch.no_grad():
        sparse_piper_attention(
            *make_inputs(sequences[0]), attention, sparse_key_blocks=sequences[0] // 64
        )
        sparse_piper_attention(
            *make_inputs(sequences[1]), attention, sparse_key_blocks=sequences[1] // 64
        )
        torch.cuda.synchronize()

    launched = [
        info["function"]
        for info in records
        if info.get("name") == "sparse_piper_attention_nvidia_kernel"
    ]
    assert len(launched) >= 2
    assert len(set(launched)) == 1


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize("head_dim", [64, 128])
def test_last_head_addresses_beyond_signed_32_bit_offsets(head_dim):
    """Pointer-based copies must address K/V storage past 2**31 bytes."""
    # Many short heads keep the allocation near 2**31 bytes per operand and the
    # tile count within UINT16 routes, while the last head starts past 2**31.
    kv_heads = 16
    storage = ((1 << 31) // (head_dim * (kv_heads - 1)) + 64 + 63) // 64 * 64
    required = 2 * kv_heads * storage * head_dim + 512 * 1024**2
    if torch.cuda.mem_get_info()[0] < required:
        pytest.skip("not enough free device memory for the large-offset regression")
    tiles = storage // 64
    generator = torch.Generator(device="cuda").manual_seed(31)
    key = torch.empty((1, kv_heads, storage, head_dim), device="cuda", dtype=torch.int8)
    value = torch.empty((1, kv_heads, head_dim, storage), device="cuda", dtype=torch.int8)
    # Only the final K64 tile is ever read; place it beyond the 32-bit limit.
    last = slice(storage - 64, storage)
    key[0, -1, last] = torch.randint(
        -127, 128, (64, head_dim), device="cuda", dtype=torch.int8, generator=generator
    )
    value[0, -1, :, last] = torch.randint(
        -127, 128, (head_dim, 64), device="cuda", dtype=torch.int8, generator=generator
    )
    assert (kv_heads - 1) * storage * head_dim + (storage - 64) * head_dim > 1 << 31
    context = contracts.PreparedContextOperands(
        key=key,
        value=value,
        value_format=ValueFormat.TRANSPOSED,
        key_scale=torch.full((1, kv_heads, tiles), 0.01, device="cuda"),
        key_center=torch.zeros((1, kv_heads, tiles, 2, head_dim), device="cuda", dtype=torch.int8),
        key_center_scale=torch.zeros((1, kv_heads, tiles, 2), device="cuda"),
        value_scale_multiplier=torch.full((1, kv_heads, tiles, 1), 255.0, device="cuda"),
        value_mean=torch.zeros((1, kv_heads, tiles, head_dim), device="cuda", dtype=torch.bfloat16),
        route_head_offsets=torch.arange(kv_heads + 1, device="cuda", dtype=torch.int32),
        head_keep_blocks=torch.ones(kv_heads, device="cuda", dtype=torch.int32),
        routes_per_query=kv_heads,
        block_lengths=None,
        sparse_key_blocks=tiles,
        sparse_query_blocks=None,
        logical_sequence_length=storage,
        num_query_heads=kv_heads,
    )
    query = contracts.PreparedQueryOperands(
        data=torch.randint(
            -127,
            128,
            (1, kv_heads, 64, head_dim),
            device="cuda",
            dtype=torch.int8,
            generator=generator,
        ),
        scale=torch.full((1, kv_heads, 2), 0.01, device="cuda"),
        routes=torch.full((1, 1, kv_heads), tiles - 1, device="cuda", dtype=torch.uint16),
        global_block_offset=tiles - 1,
    )
    prepared = contracts.PreparedBoundOperands(
        dispatch.require_attention_backend(context.key).bind_context(context), query
    )
    output = torch.empty(1, kv_heads, 64, head_dim, device="cuda", dtype=torch.bfloat16)
    _launch(prepared, output)
    expected = _fp64_query_block(prepared, kv_heads - 1, 0)
    actual = output[0, -1]
    error = (actual.double() - expected).norm() / expected.norm()
    assert error < 0.005
