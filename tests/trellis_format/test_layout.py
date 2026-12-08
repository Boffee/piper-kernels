"""Tests for the Trellis v4 (V=2, L=18, guard-free) block layout."""

import pytest

from piper_kernels.weights.trellis import (
    TrellisLayout,
    resolve_block_size,
    supported_code_bits,
)

LAYOUTS = [
    TrellisLayout(256, 256),
    TrellisLayout(256, 384),
    TrellisLayout(256, 512),
    TrellisLayout(256, 640),
    TrellisLayout(256, 768),
    TrellisLayout(256, 896),
    TrellisLayout(256, 1024),
    TrellisLayout(256, 1152),
    TrellisLayout(256, 1280),
    TrellisLayout(256, 1408),
    TrellisLayout(256, 1536),
    TrellisLayout(128, 128),
    TrellisLayout(128, 192),
    TrellisLayout(128, 320),
    TrellisLayout(128, 576),
    TrellisLayout(64, 64),
    TrellisLayout(64, 96),
    TrellisLayout(64, 160),
    TrellisLayout(64, 288),
    TrellisLayout(32, 32),
    TrellisLayout(32, 96),
    TrellisLayout(16, 32),
    TrellisLayout(16, 64),
    TrellisLayout(16, 96),
]


@pytest.mark.parametrize("layout", LAYOUTS, ids=str)
def test_layout_step_bits_and_byte_sizes_are_consistent(layout: TrellisLayout) -> None:
    assert layout.num_steps == layout.block_size // 2
    assert layout.num_steps * layout.step_bits == layout.block_bits
    assert 2 <= layout.step_bits <= 12
    assert layout.code_bits == layout.step_bits / 2
    assert layout.code_bits in supported_code_bits(layout.block_size)
    assert TrellisLayout.from_code_bits(layout.block_size, layout.code_bits) == layout
    assert layout.code_bytes == layout.bytes_per_block == layout.block_bits // 8


def test_supported_code_bits_and_from_code_bits_rungs() -> None:
    assert supported_code_bits(16) == (2.0, 4.0, 6.0)
    assert supported_code_bits(32) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    expected_half_steps = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
    for block_size in (64, 128, 256):
        assert supported_code_bits(block_size) == expected_half_steps
        for rate in expected_half_steps:
            layout = TrellisLayout.from_code_bits(block_size, rate)
            assert layout.block_size == block_size
            assert layout.code_bits == rate
            assert layout.bytes_per_block == int(rate * block_size) // 8
    assert TrellisLayout.from_code_bits(256, 1) == TrellisLayout(256, 256)
    assert TrellisLayout.from_code_bits(256, 1.5) == TrellisLayout(256, 384)
    assert TrellisLayout.from_code_bits(256, 4) == TrellisLayout(256, 1024)
    assert TrellisLayout.from_code_bits(256, 4.5) == TrellisLayout(256, 1152)
    assert TrellisLayout.from_code_bits(32, 1) == TrellisLayout(32, 32)
    assert TrellisLayout.from_code_bits(16, 4) == TrellisLayout(16, 64)


def test_rate_follows_from_the_stored_bytes() -> None:
    layout = TrellisLayout.from_storage(256, 144)

    assert layout == TrellisLayout(256, 1152)
    assert (
        layout.num_steps,
        layout.step_bits,
        layout.code_bytes,
        layout.bytes_per_block,
    ) == (
        128,
        9,
        144,
        144,
    )
    assert TrellisLayout.from_storage(256, 32) == TrellisLayout(256, 256)
    assert TrellisLayout.from_storage(256, 48) == TrellisLayout(256, 384)
    assert TrellisLayout.from_storage(256, 64) == TrellisLayout(256, 512)
    assert TrellisLayout.from_storage(256, 192) == TrellisLayout(256, 1536)
    assert TrellisLayout(256, 256).step_bits == 2
    assert TrellisLayout(256, 1536).step_bits == 12


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((15, 64), "power of two in"),
        ((17, 64), "power of two in"),
        ((18, 64), "power of two in"),
        ((48, 192), "power of two in"),
        ((192, 768), "power of two in"),
        ((224, 896), "power of two in"),
        ((257, 1024), "power of two in"),
        ((256, 128), "take 32 to 192 code bytes in multiples of 16"),
        ((256, 320), "take 32 to 192 code bytes in multiples of 16"),
        ((256, 576), "take 32 to 192 code bytes in multiples of 16"),
        ((256, 1120), "take 32 to 192 code bytes in multiples of 16"),
        ((256, 1568), "take 32 to 192 code bytes in multiples of 16"),
        ((128, 544), "take 16 to 96 code bytes in multiples of 8"),
        ((64, 152), "take 8 to 48 code bytes in multiples of 4"),
        ((32, 16), "take 4 to 24 code bytes in multiples of 4"),
        ((16, 16), "take 4 to 12 code bytes in multiples of 4"),
    ],
)
def test_layout_rejects_unsupported_rates(arguments: tuple[int, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TrellisLayout(*arguments)
    with pytest.raises(ValueError, match="take 32 to 192 code bytes in multiples of 16"):
        TrellisLayout.from_storage(256, 16)
    with pytest.raises(ValueError, match="take 32 to 192 code bytes in multiples of 16"):
        TrellisLayout.from_storage(256, 60)
    with pytest.raises(ValueError, match="take 32 to 192 code bytes in multiples of 16"):
        TrellisLayout.from_storage(256, 132)
    with pytest.raises(ValueError, match="take 32 to 192 code bytes in multiples of 16"):
        TrellisLayout.from_storage(256, 140)
    with pytest.raises(ValueError, match="take 32 to 192 code bytes in multiples of 16"):
        TrellisLayout.from_storage(256, 196)


def test_layout_requires_integers() -> None:
    with pytest.raises(TypeError, match="block_size must be an integer"):
        TrellisLayout(True, 1024)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes_per_block must be an integer"):
        TrellisLayout.from_storage(256, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bytes_per_block must be an integer"):
        TrellisLayout.from_storage(256, 140.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_width", [False, 256.0])
def test_resolve_block_size_rejects_non_integers(bad_width: object) -> None:
    with pytest.raises(TypeError, match="in_features must be an integer"):
        resolve_block_size(bad_width)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_width", [0, -256])
def test_resolve_block_size_rejects_non_positive_widths(bad_width: int) -> None:
    with pytest.raises(ValueError, match="positive multiple of 16 wide"):
        resolve_block_size(bad_width)


@pytest.mark.parametrize("bad_rate", [False, True, "4.5", None, 4 + 0j])
def test_from_code_bits_rejects_non_real_rates(bad_rate: object) -> None:
    with pytest.raises(TypeError, match="code_bits must be a real number"):
        TrellisLayout.from_code_bits(256, bad_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_rate", [float("inf"), float("-inf"), float("nan")])
def test_from_code_bits_rejects_non_finite_rates(bad_rate: float) -> None:
    with pytest.raises(ValueError, match="code_bits must be finite"):
        TrellisLayout.from_code_bits(256, bad_rate)


@pytest.mark.parametrize(
    ("block_size", "bad_rate"),
    [
        (256, 0.5),
        (256, 1.25),
        (256, 2.25),
        (256, 4.125),
        (256, 4.3),
        (256, 6.5),
        (64, 0.5),
        (64, 3.25),
        (32, 0.5),
        (32, 1.5),
        (32, 2.5),
        (32, 4.5),
        (16, 1.0),
        (16, 1.5),
        (16, 3.0),
        (16, 5.0),
    ],
)
def test_from_code_bits_rejects_non_exact_or_out_of_range_rungs(
    block_size: int, bad_rate: float
) -> None:
    with pytest.raises(ValueError, match=f"code_bits for block size {block_size} must be one of"):
        TrellisLayout.from_code_bits(block_size, bad_rate)


def test_supported_code_bits_validates_block_size() -> None:
    with pytest.raises(ValueError, match="power of two in"):
        supported_code_bits(48)
    with pytest.raises(TypeError, match="block_size must be an integer"):
        supported_code_bits(True)  # type: ignore[arg-type]
