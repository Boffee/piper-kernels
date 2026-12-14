"""Exact dense/sparse RDNA4 fragments and sparse packed-context lifetime."""

import pytest
import torch
import triton
from _accelerators import rdna4_available
from lib.sparse_piper import reference_value_storage
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd import fragments as amd_fragments
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._sparse_piper import _prepared, contracts
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend

_MMA_LAYOUT = amd_fragments.MMA_LAYOUT
_pack_probabilities = amd_fragments._pack_probabilities
_pack_scaled_probabilities = amd_fragments.pack_scaled_probabilities
_pv_tiles = amd_fragments.pv_tiles
_qk_tiles = amd_fragments.qk_tiles
_query_fragments = amd_fragments.query_fragments
_rescale_numerator = amd_fragments.rescale_numerator

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not rdna4_available(),
        reason="requires an RDNA4 ROCm GPU",
    ),
]


@gluon.jit
def _pack_probability_kernel(probability_ptr, output_ptr, columns: gl.constexpr):
    rows = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, _MMA_LAYOUT)))
    cols = gl.arange(0, columns, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT)))
    codes = gl.load(probability_ptr + rows[None, :, None] * columns + cols[None, None, :])
    words = _pack_probabilities(codes.to(gl.float32))
    packed_rows = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, words.type.layout)))
    packed_cols = gl.arange(
        0, columns // 8, gl.SliceLayout(0, gl.SliceLayout(1, words.type.layout))
    )
    gl.store(
        output_ptr + packed_rows[None, :, None] * (columns // 8) + packed_cols[None, None, :], words
    )


@pytest.mark.parametrize("columns", [16, 32, 64, 128])
def test_probability_packing_preserves_every_byte(columns):
    codes = torch.arange(64 * columns, device="cuda").reshape(64, columns).to(torch.uint8)
    output = torch.empty((64, columns // 8), dtype=torch.uint64, device="cuda")
    _pack_probability_kernel[(1,)](codes, output, columns, num_warps=4)
    torch.testing.assert_close(output.view(torch.uint8), codes, rtol=0, atol=0)


@pytest.mark.parametrize("columns", [16, 32, 64, 128])
def test_probability_packing_rounds_fp32_ties_to_even_and_saturates(columns):
    boundaries = torch.arange(255, dtype=torch.float32) + 0.5
    below = torch.nextafter(boundaries, torch.full_like(boundaries, -torch.inf))
    above = torch.nextafter(boundaries, torch.full_like(boundaries, torch.inf))
    limits = torch.tensor(
        [
            -torch.finfo(torch.float32).max,
            -256,
            -1,
            -0.0,
            0,
            255,
            255.5,
            256,
            torch.finfo(torch.float32).max,
        ],
        dtype=torch.float32,
    )
    values = torch.cat((below, boundaries, above, limits))
    # Exercise every boundary in every packed byte position. This checks the
    # AMD conversion instruction, not cross-backend bit-exact attention.
    values = values.repeat_interleave(8)
    codes = values.repeat((64 * 128 + values.numel() - 1) // values.numel())[: 64 * 128]
    codes = codes.reshape(64, 128)
    expected = codes.double().round().clamp(0, 255).to(torch.uint8)
    output = torch.empty((64, columns // 8), dtype=torch.uint64, device="cuda")
    for start in range(0, 128, columns):
        chunk = codes[:, start : start + columns].contiguous().cuda()
        _pack_probability_kernel[(1,)](chunk, output, columns, num_warps=4)
        torch.testing.assert_close(
            output.view(torch.uint8).cpu(), expected[:, start : start + columns], rtol=0, atol=0
        )


@gluon.jit
def _pack_scaled_probability_kernel(
    probability_ptr,
    multiplier_ptr,
    active_ptr,
    output_ptr,
    columns: gl.constexpr,
    use_active: gl.constexpr,
):
    row_layout: gl.constexpr = gl.SliceLayout(2, _MMA_LAYOUT)
    rows = gl.arange(0, 64, gl.SliceLayout(0, row_layout))
    cols = gl.arange(0, columns, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT)))
    probs = gl.load(probability_ptr + rows[None, :, None] * columns + cols[None, None, :])
    mult = gl.load(multiplier_ptr + cols)[None, :]
    active = None
    if use_active:
        row_active = gl.load(active_ptr + rows) != 0
        active = row_active[None, :, None]
    words = _pack_scaled_probabilities(probs, mult[:, None, :], active)
    packed_rows = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, words.type.layout)))
    packed_cols = gl.arange(
        0, columns // 8, gl.SliceLayout(0, gl.SliceLayout(1, words.type.layout))
    )
    gl.store(
        output_ptr + packed_rows[None, :, None] * (columns // 8) + packed_cols[None, None, :],
        words,
    )


@pytest.mark.parametrize("columns", [16, 32, 64, 128])
def test_scaled_probability_packing_preserves_every_byte(columns):
    codes = torch.arange(64 * columns, device="cuda").reshape(64, columns).remainder(256)
    divisors = 2.0 ** (torch.arange(columns, device="cuda") % 5 - 2)
    probs = (codes.float() * divisors[None, :]).contiguous()
    mult = (1.0 / divisors).float().contiguous()
    output = torch.empty((64, columns // 8), dtype=torch.uint64, device="cuda")
    dummy_active = torch.ones((64,), dtype=torch.int32, device="cuda")
    _pack_scaled_probability_kernel[(1,)](
        probs, mult, dummy_active, output, columns, False, num_warps=4
    )
    torch.testing.assert_close(output.view(torch.uint8), codes.to(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("columns", [16, 32, 64, 128])
def test_scaled_probability_packing_rounds_ties_saturates_and_masks_inactive_rows(columns):
    boundaries = torch.arange(255, dtype=torch.float32) + 0.5
    below = torch.nextafter(boundaries, torch.full_like(boundaries, -torch.inf))
    above = torch.nextafter(boundaries, torch.full_like(boundaries, torch.inf))
    limits = torch.tensor(
        [0.0, 0.25, 255.0, 255.5, 256.0, 1e6, torch.finfo(torch.float32).max, float("inf")],
        dtype=torch.float32,
    )
    values = torch.cat((below, boundaries, above, limits)).repeat_interleave(8)
    codes = values.repeat((64 * 128 + values.numel() - 1) // values.numel())[: 64 * 128].reshape(
        64, 128
    )
    expected = codes.double().round().clamp(0, 255).to(torch.uint8)
    mult = torch.ones((columns,), dtype=torch.float32, device="cuda")
    output = torch.empty((64, columns // 8), dtype=torch.uint64, device="cuda")
    dummy_active = torch.ones((64,), dtype=torch.int32, device="cuda")
    for start in range(0, 128, columns):
        chunk = codes[:, start : start + columns].contiguous().cuda()
        _pack_scaled_probability_kernel[(1,)](
            chunk, mult, dummy_active, output, columns, False, num_warps=4
        )
        torch.testing.assert_close(
            output.view(torch.uint8).cpu(), expected[:, start : start + columns], rtol=0, atol=0
        )

    # Inactive rows must zero out even when probabilities or multipliers contain NaN/+inf.
    row_active = torch.arange(64, device="cuda") % 2
    bad_probs = torch.full((64, columns), 13.0, dtype=torch.float32, device="cuda")
    bad_probs[0::2, ::2] = float("nan")
    bad_probs[0::2, 1::2] = float("inf")
    bad_mult = torch.full((columns,), 1.0, dtype=torch.float32, device="cuda")
    _pack_scaled_probability_kernel[(1,)](
        bad_probs, bad_mult, row_active.to(torch.int32), output, columns, True, num_warps=4
    )
    unpacked = output.view(torch.uint8)
    assert torch.count_nonzero(unpacked[0::2]) == 0
    assert torch.all(unpacked[1::2] == 13)

    finite_probs = torch.full((64, columns), 7.0, dtype=torch.float32, device="cuda")
    poison_mult = torch.where(
        torch.arange(columns, device="cuda") % 2 == 0,
        torch.tensor(float("nan"), device="cuda"),
        torch.tensor(float("inf"), device="cuda"),
    )
    inactive_all = torch.zeros((64,), dtype=torch.int32, device="cuda")
    _pack_scaled_probability_kernel[(1,)](
        finite_probs, poison_mult, inactive_all, output, columns, True, num_warps=4
    )
    assert torch.count_nonzero(output.view(torch.uint8)) == 0


@gluon.jit
def _pv_tiles_probe(
    probability_ptr,
    value_ptr,
    numerator_ptr,
    weight_ptr,
    output_ptr,
    start_0,
    start_1,
    head_dim: gl.constexpr,
    two_tiles: gl.constexpr,
):
    block_m: gl.constexpr = 64
    rows = gl.arange(0, block_m, gl.SliceLayout(0, gl.SliceLayout(2, _MMA_LAYOUT)))
    columns = gl.arange(
        0, 128 if two_tiles else 64, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT))
    )
    offsets = rows[None, :, None] * 128 + columns[None, None, :]
    probability = _pack_probabilities(gl.load(probability_ptr + offsets).to(gl.float32))
    features = gl.arange(0, head_dim, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT)))
    offsets = rows[None, :, None] * head_dim + features[None, None, :]
    block_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, _MMA_LAYOUT))
    result = _pv_tiles(
        probability,
        value_ptr,
        gl.full([1], start_0 // 64, gl.int32, block_layout),
        gl.full([1], start_1 // 64, gl.int32, block_layout),
        gl.load(numerator_ptr + offsets),
        gl.load(weight_ptr + rows[None, :]),
        False,
        two_tiles=two_tiles,
    )
    gl.store(output_ptr + offsets, result)


@pytest.mark.parametrize("starts", [(0, 64), (192, 64), (128, 128)])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("recurrence", [False, True])
@pytest.mark.parametrize("two_tiles", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        "random",
        "positive_limit",
        "negative_limit",
        "opposing_limits",
        "signed_boundary",
        "all_bytes",
    ],
)
def test_pv_tiles_match_exact_reference(starts, values, recurrence, head_dim, two_tiles):
    generator = torch.Generator().manual_seed(952)
    block_m = 64
    probability = torch.randint(0, 256, (block_m, 128), dtype=torch.uint8, generator=generator)
    value = torch.randint(-128, 128, (256, head_dim), dtype=torch.int8, generator=generator)
    if values in ("positive_limit", "negative_limit", "opposing_limits"):
        probability.fill_(255)
        value.fill_(-128 if values == "negative_limit" else 127)
        if values == "opposing_limits":
            value[starts[1] : starts[1] + 64] = -128
    elif values == "signed_boundary":
        probability.copy_(torch.tensor([0, 127, 128, 255], dtype=torch.uint8).repeat(block_m, 32))
        value.copy_(torch.tensor([-128, -1, 0, 127], dtype=torch.int8).repeat(256, head_dim // 4))
    elif values == "all_bytes":
        probability.copy_(torch.arange(block_m * 128).reshape(block_m, 128).to(torch.uint8))
        value.zero_()
        value[starts[0] + torch.arange(64), torch.arange(64)] = 1
        value[starts[1] + torch.arange(64), (64 + torch.arange(64)) % head_dim] = 1
    expected = probability[:, :64].long() @ value[starts[0] : starts[0] + 64].long()
    if two_tiles:
        expected += probability[:, 64:].long() @ value[starts[1] : starts[1] + 64].long()
    numerator = torch.zeros((block_m, head_dim), dtype=torch.float32)
    weight = torch.ones(block_m)
    if recurrence:
        numerator.copy_(torch.randint(-1000, 1001, numerator.shape, generator=generator))
        weight.copy_(torch.arange(block_m).remainder(3) * 0.5)
    # INT64 dot products followed by independent FP64 recurrence arithmetic.
    expected = (expected.double() * weight[:, None].double() + numerator.double()).float()
    storage = torch.full((block_m * head_dim + 16,), -12345, dtype=torch.float32, device="cuda")
    output = storage[8:-8].view(block_m, head_dim)
    packed_value = reference_value_storage(
        value.T.contiguous()[None, None].cuda(), ValueFormat.AMD_WMMA
    )
    _pv_tiles_probe[(1,)](
        probability.cuda(),
        packed_value,
        numerator.cuda(),
        weight.cuda(),
        output,
        *starts,
        head_dim,
        two_tiles,
        num_warps=4,
    )
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
    assert (storage[:8] == -12345).all()
    assert (storage[-8:] == -12345).all()


@gluon.jit
def _qk_probe(
    query_ptr, key_ptr, output_ptr, tile_0, tile_1, head_dim: gl.constexpr, two_tiles: gl.constexpr
):
    block_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, _MMA_LAYOUT))
    query = _query_fragments(query_ptr, gl.full([1], 0, gl.int32, block_layout), False, head_dim)
    result = _qk_tiles(
        query,
        key_ptr,
        gl.full([1], tile_0, gl.int32, block_layout),
        gl.full([1], tile_1, gl.int32, block_layout),
        False,
        head_dim,
        two_tiles=two_tiles,
    )
    rows = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, _MMA_LAYOUT)))
    width: gl.constexpr = 128 if two_tiles else 64
    cols = gl.arange(0, width, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT)))
    gl.store(output_ptr + rows[None, :, None] * width + cols[None, None, :], result)


@pytest.mark.parametrize("tiles", [(0, 1), (3, 1), (2, 2)])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("values", ["random", "minimum", "maximum", "opposing", "all_bytes"])
@pytest.mark.parametrize("two_tiles", [False, True])
def test_qk_bias_recovers_exact_full_range_int8_products(tiles, values, head_dim, two_tiles):
    generator = torch.Generator().manual_seed(751)
    query = torch.randint(-128, 128, (64, head_dim), dtype=torch.int8, generator=generator)
    key = torch.randint(-128, 128, (256, head_dim), dtype=torch.int8, generator=generator)
    if values != "random":
        query.fill_(-128 if values == "minimum" else 127)
        key.fill_(-128 if values in ("minimum", "opposing") else 127)
        if values == "all_bytes":
            query.copy_(torch.arange(query.numel()).view_as(query).to(torch.int8))
            key.copy_(torch.eye(head_dim, dtype=torch.int8).repeat(256 // head_dim, 1))
    selected = torch.cat(
        [key[tile * 64 : (tile + 1) * 64] for tile in (tiles if two_tiles else tiles[:1])]
    )
    expected = query.long() @ selected.long().T
    actual = torch.empty((64, 128 if two_tiles else 64), dtype=torch.float32, device="cuda")
    _qk_probe[(1,)](query.cuda(), key.cuda(), actual, *tiles, head_dim, two_tiles, num_warps=4)
    torch.testing.assert_close(actual.cpu().double(), expected.double(), rtol=0, atol=0)


@gluon.jit
def _rescale_probe(numerator_ptr, weight_ptr, output_ptr, head_dim: gl.constexpr):
    rows = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, _MMA_LAYOUT)))
    cols = gl.arange(0, head_dim, gl.SliceLayout(0, gl.SliceLayout(1, _MMA_LAYOUT)))
    offsets = rows[None, :, None] * head_dim + cols[None, None, :]
    numerator = gl.load(numerator_ptr + offsets)
    weight = gl.load(weight_ptr + rows[None, :])
    gl.store(output_ptr + offsets, _rescale_numerator(numerator, weight))


@pytest.mark.parametrize("head_dim", [64, 128])
def test_rescale_is_exact_for_every_row_predicate_and_layout_mapping(head_dim):
    generator = torch.Generator(device="cuda").manual_seed(1945)
    numerator = torch.randn((64, head_dim), device="cuda", generator=generator) * 1024
    numerator[:, ::7] = 0
    actual = torch.empty_like(numerator)
    cases = [torch.full((64,), value, device="cuda") for value in (0.0, 0.5, 1.0)]
    cases += [torch.nextafter(cases[-1], cases[0]), torch.arange(1, 65, device="cuda").float()]
    cases += [torch.arange(64, device="cuda").remainder(2).float() * 0.5 + 0.5]
    for row in range(64):
        changed = torch.ones(64, device="cuda")
        changed[row] = 0.5
        unchanged = torch.full((64,), 0.5, device="cuda")
        unchanged[row] = 1.0
        cases.extend((changed, unchanged))
    for weight in cases:
        _rescale_probe[(1,)](numerator, weight, actual, head_dim, num_warps=4)
        torch.testing.assert_close(actual, numerator * weight[:, None], rtol=0, atol=0)


def _constant_context(batch, heads, sequence, head_dim=128):
    storage = (sequence + 63) // 64 * 64
    tiles = storage // 64
    # One allocation backs both INT8 K and V. Query=0 makes scores uniform;
    # distinct per-head V constants exercise global addressing independently.
    value = torch.empty(
        ValueFormat.AMD_WMMA.shape(batch, heads, storage, head_dim), dtype=torch.int8, device="cuda"
    )
    constants = torch.arange(batch * heads, device="cuda").remainder(127).to(torch.int8)
    value.copy_(constants.view(batch, heads, 1, 1, 1))
    context = _prepared._prepare_sparse_piper_context_from_quantized(
        value.view(batch, heads, storage, head_dim),
        torch.ones((batch, heads, tiles), device="cuda"),
        torch.zeros((batch, heads, tiles, 2, head_dim), dtype=torch.int8, device="cuda"),
        torch.zeros((batch, heads, tiles, 2), device="cuda"),
        value,
        torch.full((batch, heads, tiles, 1), 255.0, device="cuda"),
        torch.zeros((batch, heads, tiles, head_dim), dtype=torch.bfloat16, device="cuda"),
        torch.ones(heads, dtype=torch.int32, device="cuda"),
        torch.arange(heads + 1, dtype=torch.int32, device="cuda"),
        sparse_key_blocks=sequence // 64,
        routes_per_query=heads,
        value_format=ValueFormat.AMD_WMMA,
        logical_sequence_length=sequence,
    )
    query = _prepared._prepare_sparse_piper_query_from_quantized(
        torch.zeros((batch, heads, 64, head_dim), dtype=torch.int8, device="cuda"),
        torch.ones((batch, heads, 2), device="cuda"),
        torch.full((batch, 1, heads), sequence // 64 - 1, dtype=torch.uint16, device="cuda"),
        context,
    )
    return contracts.PreparedBoundOperands(
        amd_backend.BACKEND.bind_context(context), query
    ), constants.view(batch, heads, 1, 1)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_bound_context_owns_final_value_buffer_and_reuses_parameters(head_dim):
    prepared, constants = _constant_context(2, 3, 193, head_dim)
    # Warm binding above has compiled parameter preparation. Rebinding can
    # allocate the small scale table, but must not allocate another V tensor.
    before = torch.cuda.memory_allocated()
    bound = amd_backend.BACKEND.bind_context(prepared.context)
    torch.cuda.synchronize()
    extra = torch.cuda.memory_allocated() - before
    expected_parameters_bytes = prepared.context.key_scale.numel() * 4 * torch.float32.itemsize
    assert expected_parameters_bytes < prepared.context.value.nbytes
    assert extra <= expected_parameters_bytes + 512
    assert bound.context.value is prepared.context.value
    launched_kernels: list[str] = []

    def record_launch(metadata: object) -> None:
        launched_kernels.append(metadata.get()["name"])

    output = torch.empty((2, 3, 64, head_dim), dtype=torch.bfloat16, device="cuda")
    triton.knobs.runtime.launch_enter_hook.add(record_launch)
    try:
        for _ in range(2):
            prepared.launch(prepared.query, output)
            torch.testing.assert_close(
                output, constants.expand_as(output).to(output.dtype), rtol=0, atol=0
            )
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(record_launch)
    assert len(launched_kernels) >= 2
    assert all("prepare_parameters" not in name for name in launched_kernels)
    prepared.context.value.fill_(7)
    amd_backend.BACKEND.bind_context(prepared.context)(prepared.query, output)
    torch.testing.assert_close(output, torch.full_like(output, 7), rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["output", "range", "coarse"])
def test_invalid_launch_is_rejected_before_execution(invalid):
    prepared, _ = _constant_context(1, 1, 64)
    launched_kernels: list[str] = []

    def record_launch(metadata: object) -> None:
        launched_kernels.append(metadata.get()["name"])

    output = torch.empty((1, 1, 64, 128), dtype=torch.bfloat16, device="cuda")
    triton.knobs.runtime.launch_enter_hook.add(record_launch)
    try:
        if invalid == "output":
            with pytest.raises(ValueError, match="output must match"):
                prepared.launch(prepared.query, output.double())
        elif invalid == "range":
            with pytest.raises(ValueError, match="query block range"):
                prepared.launch(prepared.query, output, query_block_count=2)
        else:
            with pytest.raises(ValueError, match="supplied together"):
                prepared.launch(prepared.query, output, coarse_output=output.float())
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(record_launch)
    assert launched_kernels == []


@pytest.mark.parametrize("operand", ["query_scale", "key_scale"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_zero_scales_with_a_routed_partial_tile_are_finite(operand, mixed, head_dim):
    prepared, constants = _constant_context(2, 3, 193, head_dim)
    scale = prepared.query.scale if operand == "query_scale" else prepared.context.key_scale
    if mixed:
        scale[:, 0] = 0
    else:
        scale.zero_()
    output = torch.empty((2, 3, 64, head_dim), dtype=torch.bfloat16, device="cuda")
    amd_backend.BACKEND.bind_context(prepared.context)(prepared.query, output)
    torch.testing.assert_close(output, constants.expand_as(output).to(output.dtype), rtol=0, atol=0)


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize(("batch", "head_dim"), [(8, 64), (4, 128)])
def test_large_batch_local_query_uses_offsets_beyond_signed_int32(batch, head_dim):
    heads, sequence = 56, 100000
    bytes_per_tensor = batch * heads * head_dim * 100032
    assert bytes_per_tensor > 2**31
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < bytes_per_tensor + (1 << 30):
        pytest.skip("requires memory for a >2-GiB INT8 context tensor")
    prepared, constants = _constant_context(batch, heads, sequence, head_dim)
    output = torch.empty((batch, heads, 64, head_dim), dtype=torch.bfloat16, device="cuda")
    amd_backend.BACKEND.bind_context(prepared.context)(prepared.query, output)
    torch.testing.assert_close(output, constants.expand_as(output).to(output.dtype), rtol=0, atol=0)
