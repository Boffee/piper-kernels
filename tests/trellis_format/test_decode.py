"""Tests for decoding Trellis v4 (V=2, L=18, Fix8+Rnd, guard-free) blocks."""

import pytest
import torch

from piper_kernels.weights.trellis import TrellisLayout
from piper_kernels.weights.trellis import _reference as trellis_reference
from trellis_format._vectors import RESEARCH_VECTORS, ResearchVector

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


def _decode_variable_rows_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
) -> None:
    from piper_kernels.weights.trellis._decode.dispatch import (  # noqa: PLC0415
        decode_variable_rows_int8_out,
    )

    decode_variable_rows_int8_out(bitstreams, block_scales, row_offsets, block_size, out)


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
    """Arbitrary streams (every bit pattern is a valid walk) and full-range uint8 scale bytes."""
    generator = torch.Generator().manual_seed(seed)
    shape = (num_blocks, layout.bytes_per_block)
    bitstreams = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
    codes = torch.randint(0, 256, (num_blocks,), dtype=torch.uint8, generator=generator)
    return bitstreams, codes


@pytest.mark.parametrize("vector", RESEARCH_VECTORS, ids=lambda v: f"{v.block_size}x{v.block_bits}")
def test_reference_matches_research_encodings(vector: ResearchVector) -> None:
    layout, bitstreams, scales, expected = _vector_tensors(vector)

    assert torch.equal(trellis_reference.decode_reference(bitstreams, scales, layout), expected)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("vector", RESEARCH_VECTORS, ids=lambda v: f"{v.block_size}x{v.block_bits}")
def test_triton_matches_research_encodings(vector: ResearchVector) -> None:
    layout, bitstreams, scales, expected = _vector_tensors(vector)
    row_offsets = torch.tensor([0, layout.bytes_per_block], dtype=torch.int32, device="cuda")
    values = torch.empty(1, layout.block_size, dtype=torch.int8, device="cuda")

    _decode_variable_rows_out(
        bitstreams.reshape(-1).cuda(),
        scales.unsqueeze(1).cuda(),
        row_offsets,
        layout.block_size,
        values,
    )

    assert torch.equal(values.cpu(), expected)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("layout", "num_blocks"),
    [
        (TrellisLayout(256, 256), 1),
        (TrellisLayout(256, 384), 1036),
        (TrellisLayout(256, 512), 1037),
        (TrellisLayout(256, 640), 1),
        (TrellisLayout(256, 768), 1036),
        (TrellisLayout(256, 896), 1037),
        (TrellisLayout(256, 1024), 1),
        (TrellisLayout(256, 1152), 1036),
        (TrellisLayout(256, 1408), 1037),
        (TrellisLayout(256, 1536), 1037),
        (TrellisLayout(128, 128), 1),
        (TrellisLayout(128, 192), 1036),
        (TrellisLayout(128, 320), 1037),
        (TrellisLayout(128, 576), 1036),
        (TrellisLayout(64, 64), 1),
        (TrellisLayout(64, 96), 1036),
        (TrellisLayout(64, 160), 1037),
        (TrellisLayout(32, 32), 1),  # 1 word/block at 1.0 bpw: circular wrap on same word
        (TrellisLayout(32, 96), 1037),
        (TrellisLayout(16, 32), 1036),  # 1 word/block: circular wrap on same word
        (TrellisLayout(16, 64), 1037),  # 2 words/block: every window near wrap
    ],
    ids=str,
)
def test_triton_matches_reference_on_arbitrary_streams(
    layout: TrellisLayout, num_blocks: int
) -> None:
    bitstreams, scales = _random_storage(layout, num_blocks, seed=layout.block_bits)
    row_offsets = (
        torch.arange(num_blocks + 1, dtype=torch.int32, device="cuda") * layout.bytes_per_block
    )
    values = torch.empty(num_blocks, layout.block_size, dtype=torch.int8, device="cuda")

    _decode_variable_rows_out(
        bitstreams.reshape(-1).cuda(),
        scales.unsqueeze(1).cuda(),
        row_offsets,
        layout.block_size,
        values,
    )

    assert torch.equal(values.cpu(), trellis_reference.decode_reference(bitstreams, scales, layout))


@pytest.mark.gpu
@_gpu
def test_triton_all_256_scale_codes_match_reference() -> None:
    layout = TrellisLayout(256, 1152)
    bitstreams, _ = _random_storage(layout, 256, seed=99)
    scales = torch.arange(256, dtype=torch.uint8)
    row_offsets = torch.arange(257, dtype=torch.int32, device="cuda") * layout.bytes_per_block
    values = torch.empty(256, layout.block_size, dtype=torch.int8, device="cuda")

    _decode_variable_rows_out(
        bitstreams.reshape(-1).cuda(),
        scales.unsqueeze(1).cuda(),
        row_offsets,
        layout.block_size,
        values,
    )
    expected = trellis_reference.decode_reference(bitstreams, scales, layout)

    assert torch.equal(values.cpu(), expected)
    # Top 2 scale bits are masked (m_b = code & 63), so code 0, 64, 128, 192 all yield zero.
    assert bool((expected[0::64] == 0).all())
    assert int(expected.min().item()) >= -126
    assert int(expected.max().item()) <= 125


def test_circular_wrap_and_fixedpt_scale_semantics() -> None:
    layout = TrellisLayout(16, 32)  # 4 guard-free bytes (1 word), 8 V=2 steps of 4 bits each
    raw = torch.tensor([[0x34, 0x12, 0x78, 0x56]], dtype=torch.uint8)
    # Test top-2-bit masking: 0xC0 | 37 == 37 & 63.
    scales_lo = torch.tensor([37], dtype=torch.uint8)
    scales_hi = torch.tensor([0xC0 | 37], dtype=torch.uint8)

    ref_lo = trellis_reference.decode_reference(raw, scales_lo, layout)
    ref_hi = trellis_reference.decode_reference(raw, scales_hi, layout)
    assert torch.equal(ref_lo, ref_hi)

    # Explicit circular LE check: step t reads bits (4*t + 0..17) mod 32.
    word = 0x56781234
    expected_vals: list[int] = []
    for t in range(8):
        shift = 4 * t
        win = ((word >> shift) | ((word << (32 - shift)) if shift else 0)) & 0xFFFFFFFF
        st = win & 0x3FFFF
        h0 = (st * 0x009E3779) & 0xFFFFFFFF
        h1 = (st * 0x00DA9423) & 0xFFFFFFFF
        h0_s = h0 ^ 0x80808080
        h1_s = h1 ^ 0x80808080
        n0 = (h0_s & 255) + ((h0_s >> 8) & 255) + ((h0_s >> 16) & 255) + (h0_s >> 24) - 512
        n1 = (h1_s & 255) + ((h1_s >> 8) & 255) + ((h1_s >> 16) & 255) + (h1_s >> 24) - 512
        expected_vals.append((n0 * 37 + 128) >> 8)
        expected_vals.append((n1 * 37 + 128) >> 8)
    assert torch.equal(ref_lo[0], torch.tensor(expected_vals, dtype=torch.int8))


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
    for width in widths:
        TrellisLayout.from_storage(block_size, width)
    return bitstreams, codes, row_offsets


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("block_size", "widths", "blocks_per_row"),
    [
        # Guard-free constant-stride row widths spanning the full 1.0..6.0 bpw range
        (256, [32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 48, 32], 3),
        (256, [32, 48, 64, 80, 96, 112, 144, 192, 128, 160], 4),
        (128, [16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96], 3),
        (64, [8, 12, 16, 20, 24, 32, 40, 48], 3),
        (32, [4, 8, 12, 16, 20, 24, 4, 16], 4),
        (16, [4, 8, 12, 4, 8, 12, 4, 8, 12], 3),
        (256, [144], 5),
        (256, [], 2),
    ],
    ids=lambda val: str(val) if not isinstance(val, list) else f"rows{len(val)}",
)
def test_triton_variable_rows_matches_reference(
    block_size: int, widths: list[int], blocks_per_row: int
) -> None:
    bitstreams, scales, row_offsets = _random_variable_storage(
        block_size, widths, blocks_per_row, seed=block_size + len(widths)
    )
    values = torch.empty(len(widths), blocks_per_row * block_size, dtype=torch.int8, device="cuda")

    _decode_variable_rows_out(
        bitstreams.cuda(),
        scales.cuda(),
        row_offsets.cuda(),
        block_size,
        values,
    )

    expected = trellis_reference.decode_variable_rows_reference(
        bitstreams, scales, row_offsets, block_size
    )
    assert torch.equal(values.cpu(), expected)


def test_variable_rows_reference_handles_strided_and_rejects_bad_shapes() -> None:
    bitstreams, scales, row_offsets = _random_variable_storage(256, [64, 144, 192], 2, seed=17)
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
    [(16, 4, 0), (64, 24, 4), (64, 24, 8)],
    ids=["bs16-0B", "bs64-4B", "bs64-8B"],
)
def test_triton_variable_rows_bounds_clamp_handles_truncated_bitstreams(
    block_size: int, width: int, num_bytes: int
) -> None:
    bitstreams = torch.arange(1, 1 + num_bytes, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, 1), 0x30, dtype=torch.uint8, device="cuda")
    row_offsets = torch.tensor([0, width], dtype=torch.int32, device="cuda")
    values = torch.empty(1, block_size, dtype=torch.int8, device="cuda")

    _decode_variable_rows_out(bitstreams, scales, row_offsets, block_size, values)
    expected = trellis_reference.decode_variable_rows_reference(
        bitstreams.cpu(), scales.cpu(), row_offsets.cpu(), block_size
    )
    assert torch.equal(values.cpu(), expected)


@pytest.mark.gpu
@_gpu
def test_triton_variable_rows_rejects_unaligned_bitstreams() -> None:
    raw = torch.zeros(16, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, 1), 0x30, dtype=torch.uint8, device="cuda")
    row_offsets = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
    values = torch.empty(1, 16, dtype=torch.int8, device="cuda")

    with pytest.raises(ValueError, match="4-byte-aligned"):
        _decode_variable_rows_out(raw[1:5], scales, row_offsets, 16, values)
