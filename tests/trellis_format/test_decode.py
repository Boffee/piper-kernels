"""Tests for decoding trellis-coded blocks."""

import pytest
import torch

from piper_kernels.trellis import TrellisLayout
from piper_kernels.trellis import _reference as trellis_reference
from trellis_format._vectors import RESEARCH_VECTORS, ResearchVector

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


def _vector_tensors(
    vector: ResearchVector,
) -> tuple[TrellisLayout, torch.Tensor, torch.Tensor, torch.Tensor]:
    layout = TrellisLayout(vector.block_size, vector.block_bits)
    bitstreams = torch.frombuffer(bytearray.fromhex(vector.bitstream_hex), dtype=torch.uint8)
    scales = torch.tensor([vector.scale_code], dtype=torch.uint8)
    values = torch.frombuffer(bytearray.fromhex(vector.values_hex), dtype=torch.int8)
    return layout, bitstreams[None], scales, values[None]


def _random_storage(
    layout: TrellisLayout, num_blocks: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Arbitrary streams (every bit pattern is a valid walk) and full-range UE4M4 scales."""
    generator = torch.Generator().manual_seed(seed)
    shape = (num_blocks, layout.bytes_per_block)
    bitstreams = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
    codes = torch.randint(0, 256, (num_blocks,), dtype=torch.uint8, generator=generator)
    return bitstreams, codes


@pytest.mark.parametrize("vector", RESEARCH_VECTORS, ids=lambda v: f"{v.block_bits}")
def test_reference_matches_research_encodings(vector: ResearchVector) -> None:
    layout, bitstreams, scales, expected = _vector_tensors(vector)

    assert torch.equal(trellis_reference.decode_reference(bitstreams, scales, layout), expected)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("vector", RESEARCH_VECTORS, ids=lambda v: f"{v.block_bits}")
def test_triton_matches_research_encodings(vector: ResearchVector) -> None:
    from piper_kernels.trellis.triton import decode_int8_out  # noqa: PLC0415

    layout, bitstreams, scales, expected = _vector_tensors(vector)
    values = torch.empty(1, layout.block_size, dtype=torch.int8, device="cuda")

    decode_int8_out(bitstreams.cuda(), scales.cuda(), layout, values)

    assert torch.equal(values.cpu(), expected)


def test_ue4m4_roundtrip_and_zero_behavior() -> None:
    codes = torch.arange(256, dtype=torch.uint8)
    vals = trellis_reference.decode_ue4m4(codes)
    assert vals[0].item() == 0.0
    assert vals[-1].item() == pytest.approx(1.9375)
    assert bool(torch.isfinite(vals).all())
    assert bool((vals[1:] > vals[:-1]).all())
    assert torch.equal(trellis_reference.encode_ue4m4(vals), codes)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("num_blocks", [1, 1036, 1037], ids=["single", "u32-aligned", "tail"])
@pytest.mark.parametrize(
    "layout",
    [
        TrellisLayout(256, 512),
        TrellisLayout(256, 640),
        TrellisLayout(256, 768),
        TrellisLayout(256, 1120),
        TrellisLayout(224, 992),
        TrellisLayout(256, 1408),
        TrellisLayout(256, 1536),
        TrellisLayout(16, 32),
        TrellisLayout(16, 64),  # every window near the wrap
        TrellisLayout(200, 1088),  # a partial step tile
    ],
    ids=str,
)
def test_triton_matches_reference_on_arbitrary_streams(
    layout: TrellisLayout, num_blocks: int
) -> None:
    from piper_kernels.trellis.triton import decode_fp32_out, decode_int8_out  # noqa: PLC0415

    bitstreams, scales = _random_storage(layout, num_blocks, seed=layout.block_bits)
    values = torch.empty(num_blocks, layout.block_size, dtype=torch.int8, device="cuda")
    fp32_values = torch.empty(num_blocks, layout.block_size, dtype=torch.float32, device="cuda")

    decode_int8_out(bitstreams.cuda(), scales.cuda(), layout, values)
    decode_fp32_out(bitstreams.cuda(), scales.cuda(), layout, fp32_values)

    assert torch.equal(values.cpu(), trellis_reference.decode_reference(bitstreams, scales, layout))
    torch.testing.assert_close(
        fp32_values.cpu(),
        trellis_reference.decode_reference(bitstreams, scales, layout, round_int8=False),
        rtol=0,
        atol=0,
    )


@pytest.mark.gpu
@_gpu
def test_triton_all_256_ue4m4_codes_match_reference() -> None:
    from piper_kernels.trellis.triton import decode_fp32_out, decode_int8_out  # noqa: PLC0415

    layout = TrellisLayout(256, 1120)
    bitstreams, _ = _random_storage(layout, 256, seed=99)
    scales = torch.arange(256, dtype=torch.uint8)
    values = torch.empty(256, layout.block_size, dtype=torch.int8, device="cuda")
    fp32_values = torch.empty(256, layout.block_size, dtype=torch.float32, device="cuda")

    decode_int8_out(bitstreams.cuda(), scales.cuda(), layout, values)
    decode_fp32_out(bitstreams.cuda(), scales.cuda(), layout, fp32_values)

    assert torch.equal(values.cpu(), trellis_reference.decode_reference(bitstreams, scales, layout))
    torch.testing.assert_close(
        fp32_values.cpu(),
        trellis_reference.decode_reference(bitstreams, scales, layout, round_int8=False),
        rtol=0,
        atol=0,
    )


def test_little_endian_wrap_guard_bytes_semantics() -> None:
    layout = TrellisLayout(16, 32)  # 4 code bytes + 4 trailing wrap guard bytes
    raw = torch.tensor([[0x34, 0x12, 0x78, 0x56]], dtype=torch.uint8)
    valid = torch.cat((raw, raw[:, :4]), dim=1)
    corrupted_guard = valid.clone()
    corrupted_guard[0, 4] ^= 0xFF
    scales = torch.tensor([0x80], dtype=torch.uint8)  # mult = 2^-7
    mult = float(trellis_reference.decode_ue4m4(scales)[0].item())

    ref_valid = trellis_reference.decode_reference(valid, scales, layout, round_int8=False)
    ref_bad = trellis_reference.decode_reference(corrupted_guard, scales, layout, round_int8=False)

    # First 9 steps lie strictly inside the 4 code bytes; steps 9..15 cross into guard byte 4.
    assert torch.equal(ref_valid[:, :9], ref_bad[:, :9])
    assert not torch.equal(ref_valid[:, 9:], ref_bad[:, 9:])

    # Explicit LE check: step t reads bits [2*t .. 2*t + 15] across code bytes + wrap guard bytes.
    stream_u64 = 0
    for idx, byte in enumerate(valid[0].tolist()):
        stream_u64 |= byte << (8 * idx)
    states_expected = [(stream_u64 >> (2 * t)) & 0xFFFF for t in range(16)]
    expected_vals = []
    for st in states_expected:
        x = (st * 0x009E3779) & 0xFFFFFFFF
        num = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24) - 510
        expected_vals.append(num * mult)
    torch.testing.assert_close(
        ref_valid[0], torch.tensor(expected_vals, dtype=torch.float32), rtol=1e-6, atol=1e-6
    )


def _row_offsets_from_widths(widths: list[int]) -> torch.Tensor:
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    return torch.tensor(offsets, dtype=torch.int32)


def _random_variable_storage(
    block_size: int, widths: list[int], blocks_per_row: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    rows = len(widths)
    row_offsets = _row_offsets_from_widths(widths)
    total_bytes = blocks_per_row * int(row_offsets[-1].item())
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=generator)
    codes = torch.randint(0, 256, (rows, blocks_per_row), dtype=torch.uint8, generator=generator)
    # Validate row widths through TrellisLayout on host to catch fixture typos.
    for width in widths:
        TrellisLayout.from_storage(block_size, width)
    return bitstreams, codes, row_offsets


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("block_size", "widths", "blocks_per_row"),
    [
        # 39 blocks (% 8 != 0) across 4-byte-aligned row widths
        (256, [68, 84, 100, 116, 132, 144, 164, 180, 196, 140, 148, 68, 196], 3),
        (256, [68, 84, 100, 140, 148, 196, 116, 144], 4),
        (224, [60, 72, 88, 100, 116, 128, 144, 156, 172], 3),
        (200, [56, 80, 104, 140, 152, 100], 3),
        (200, [56, 80, 104, 140, 152, 100], 4),
        (16, [8, 12, 16, 8, 12, 16, 8, 12, 16], 3),
        (256, [144], 5),
        (256, [], 2),
    ],
    ids=lambda val: str(val) if not isinstance(val, list) else f"rows{len(val)}",
)
def test_triton_variable_rows_matches_reference(
    block_size: int, widths: list[int], blocks_per_row: int
) -> None:
    from piper_kernels.trellis.triton import (  # noqa: PLC0415
        decode_variable_rows_fp32_out,
        decode_variable_rows_int8_out,
    )

    bitstreams, scales, row_offsets = _random_variable_storage(
        block_size, widths, blocks_per_row, seed=block_size + len(widths)
    )
    values = torch.empty(len(widths), blocks_per_row * block_size, dtype=torch.int8, device="cuda")
    fp32_values = torch.empty(
        len(widths), blocks_per_row * block_size, dtype=torch.float32, device="cuda"
    )

    decode_variable_rows_int8_out(
        bitstreams.cuda(),
        scales.cuda(),
        row_offsets.cuda(),
        block_size,
        values,
    )
    decode_variable_rows_fp32_out(
        bitstreams.cuda(),
        scales.cuda(),
        row_offsets.cuda(),
        block_size,
        fp32_values,
    )

    expected = trellis_reference.decode_variable_rows_reference(
        bitstreams, scales, row_offsets, block_size
    )
    assert torch.equal(values.cpu(), expected)
    expected_fp32 = trellis_reference.decode_variable_rows_reference(
        bitstreams, scales, row_offsets, block_size, round_int8=False
    )
    torch.testing.assert_close(fp32_values.cpu(), expected_fp32, rtol=0, atol=0)


def test_variable_rows_reference_handles_strided_and_rejects_bad_shapes() -> None:
    bitstreams, scales, row_offsets = _random_variable_storage(256, [68, 144, 196], 2, seed=17)
    strided = torch.stack((bitstreams, bitstreams), dim=1)[:, 0]
    expected = trellis_reference.decode_variable_rows_reference(
        bitstreams, scales, row_offsets, 256
    )
    assert torch.equal(
        trellis_reference.decode_variable_rows_reference(strided, scales, row_offsets, 256),
        expected,
    )

    pad = 13
    packed = torch.cat(
        (
            torch.full((pad,), 0xA5, dtype=torch.uint8),
            bitstreams,
            torch.full((5,), 0x5A, dtype=torch.uint8),
        )
    )
    assert torch.equal(
        trellis_reference.decode_variable_rows_reference(
            packed, scales, row_offsets, 256, base_offset=torch.tensor(pad, dtype=torch.int64)
        ),
        expected,
    )
    zero_expected = trellis_reference.decode_variable_rows_reference(
        torch.empty((0,), dtype=torch.uint8), scales, row_offsets, 256
    )
    assert torch.equal(
        trellis_reference.decode_variable_rows_reference(
            bitstreams, scales, row_offsets, 256, base_offset=torch.tensor(-5, dtype=torch.int64)
        ),
        zero_expected,
    )
    assert torch.equal(
        trellis_reference.decode_variable_rows_reference(
            bitstreams,
            scales,
            row_offsets,
            256,
            base_offset=torch.tensor(bitstreams.numel() + 7, dtype=torch.int64),
        ),
        zero_expected,
    )
    with pytest.raises(ValueError, match="invalid variable-row trellis reference input shapes"):
        trellis_reference.decode_variable_rows_reference(bitstreams, scales, row_offsets[:2], 256)
    with pytest.raises(ValueError, match="base_offset must be a 0-D tensor"):
        trellis_reference.decode_variable_rows_reference(
            bitstreams, scales, row_offsets, 256, base_offset=torch.tensor([0], dtype=torch.int64)
        )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("block_size", "width", "num_bytes"),
    [(16, 8, 0), (16, 8, 1), (64, 28, 4)],
    ids=["bs16-0B", "bs16-1B", "bs64-4B"],
)
def test_triton_variable_rows_bounds_clamp_handles_truncated_bitstreams(
    block_size: int, width: int, num_bytes: int
) -> None:
    from piper_kernels.trellis.triton import decode_variable_rows_int8_out  # noqa: PLC0415

    bitstreams = torch.arange(1, 1 + num_bytes, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, 1), 0xC0, dtype=torch.uint8, device="cuda")
    row_offsets = torch.tensor([0, width], dtype=torch.int32, device="cuda")
    values = torch.empty(1, block_size, dtype=torch.int8, device="cuda")

    decode_variable_rows_int8_out(bitstreams, scales, row_offsets, block_size, values)
    expected = trellis_reference.decode_variable_rows_reference(
        bitstreams.cpu(), scales.cpu(), row_offsets.cpu(), block_size
    )
    assert torch.equal(values.cpu(), expected)
