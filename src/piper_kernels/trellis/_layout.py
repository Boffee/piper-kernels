"""Block layout and decode constants of Trellis v4 coded weights.

The format is described in this package's README. This module owns the parameters
that vary per tensor (``TrellisLayout``) and the constants the format fixes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

VECTOR_DIM = 2
"""Weights decoded per trellis state: each state produces a pair ``(w_{2t}, w_{2t+1})``."""

STATE_BITS = 18
"""Bits in a trellis state: each step decodes from an 18-bit circular window of its stream."""

STATE_MASK = (1 << STATE_BITS) - 1
"""Bitmask isolating an 18-bit trellis state (``0x3FFFF``)."""

MIN_BITS_PER_WEIGHT = 2
MAX_BITS_PER_WEIGHT = 6
"""Nominal code bits per weight; each V=2 step shifts in between 4 and 12 new bits."""

MIN_STEP_BITS = MIN_BITS_PER_WEIGHT * VECTOR_DIM
MAX_STEP_BITS = MAX_BITS_PER_WEIGHT * VECTOR_DIM
"""Minimum and maximum code bits shifted in per trellis step."""

MIN_BLOCK_SIZE = 16
MAX_BLOCK_SIZE = 256
"""Weights per block (even, 16..256). At least 16 (32 code bits >= 18), so windows wrap once."""

BLOCK_SCALE_BITS = 8
"""Each block stores one uint8 fixed-point scale byte whose low 6 bits hold ``m_b in [0, 63]``."""

BLOCK_SCALE_MASK = 63
"""Low 6-bit mask applied to ``block_scales`` bytes (``m_b = code & 63``; top 2 bits reserved)."""

BLOCK_SCALE_SHIFT = 8
"""Fixed-point arithmetic right shift applied after ``n * m_b + BLOCK_SCALE_ROUND``."""

BLOCK_SCALE_ROUND = 128
"""Round-to-nearest half-up offset added before ``>> 8`` (exact byte 1 of int32)."""

WRAP_GUARD_BYTES = 0
"""Trellis v4 wraps circularly in registers/index arithmetic with zero trailing guard bytes."""

BLOCK_ALIGN_BYTES = 4
"""Per-block storage alignment in bytes (code bytes and stored bytes are multiples of 4)."""

BLOCK_OVERHEAD_BITS = BLOCK_SCALE_BITS + 8 * WRAP_GUARD_BYTES
"""Total non-code metadata overhead bits per block (one uint8 scale byte = 8 bits)."""

LCG_MULTIPLIER = 0x009E3779
LCG_MULTIPLIER_2 = 0x006B43A9
LCG_INCREMENT = 0
"""Chained 24-bit zero-increment 1MAD code:
``h0 = (0x009E3779 · state) mod 2^32``,
``h1 = (0x006B43A9 · (h0 & 0xFFFFFF)) mod 2^32``.
"""

CODE_OFFSET = 510
"""Each code numerator is the sum of ``h``'s four bytes minus 510, in ``[-510, 510]``."""

CODE_DIVISOR = 147.800537109375
"""QTIP's 1MAD normalizer, exact in FP32: the unit-variance code value is ``numerator / 147.8``."""

CODE_RECIPROCAL = float.fromhex("0x1.bb688ep-8")
"""FP32 value nearest ``1 / CODE_DIVISOR``, exact in FP32."""


@dataclass(frozen=True, slots=True)
class TrellisLayout:
    """How each block of a Trellis v4 matrix stores its code bits.

    A ``[N, K]`` matrix is cut into ``K / block_size`` blocks per row, each
    encoding ``block_bits`` code bits in ``block_bits // 8`` stored bytes (a multiple
    of 4, with no trailing wrap guard bytes): ``num_steps = block_size // 2`` steps
    per block, each decoding 2 weights and shifting in ``step_bits`` or ``step_bits + 1``
    bits with ``step_bits = block_bits // num_steps`` in ``[4, 12]``. Steps of both
    widths are interleaved by a fixed rule, so these two numbers determine every step's
    width. ``block_size`` is even in ``[16, 256]``, and ``block_bits`` is a multiple of
    32 from 2 to 6 code bits per weight.
    """

    block_size: int
    block_bits: int

    def __post_init__(self) -> None:
        size = validate_block_size(self.block_size)
        if isinstance(self.block_bits, bool) or not isinstance(self.block_bits, int):
            raise TypeError(f"trellis block_bits must be an integer, got {self.block_bits!r}")
        lowest, highest = _code_bits_bounds(size)
        if self.block_bits % 32 or not lowest <= self.block_bits <= highest:
            min_stored, max_stored = stored_bytes_bounds(size)
            raise ValueError(
                f"trellis blocks of {size} weights take {min_stored} to {max_stored} "
                f"code bytes in multiples of 4 ({MIN_BITS_PER_WEIGHT} to "
                f"{MAX_BITS_PER_WEIGHT} bits per weight), got {self.block_bits} bits"
            )

    @classmethod
    def from_storage(cls, block_size: int, bytes_per_block: int) -> TrellisLayout:
        """The layout of streams holding ``bytes_per_block`` stored bytes per block."""
        if isinstance(bytes_per_block, bool) or not isinstance(bytes_per_block, int):
            raise TypeError(f"trellis bytes_per_block must be an integer, got {bytes_per_block!r}")
        return cls(block_size, 8 * (bytes_per_block - WRAP_GUARD_BYTES))

    @property
    def num_steps(self) -> int:
        """Number of V=2 trellis steps (18-bit state windows) per block."""
        return self.block_size // VECTOR_DIM

    @property
    def step_bits(self) -> int:
        """Bits shifted in at a narrow V=2 step; wide steps shift in one more."""
        return self.block_bits // self.num_steps

    @property
    def num_wide_steps(self) -> int:
        """Steps that shift in ``step_bits + 1`` bits."""
        return self.block_bits - self.step_bits * self.num_steps

    @property
    def code_bytes(self) -> int:
        """Payload code bytes per block."""
        return self.block_bits // 8

    @property
    def bytes_per_block(self) -> int:
        """Stored bytes per block (equal to ``code_bytes`` in Trellis v4)."""
        return self.code_bytes + WRAP_GUARD_BYTES

    def compute_step_widths(self) -> tuple[int, ...]:
        """Bits shifted in at each step: ``step_bits`` plus one at evenly spaced steps.

        Step ``t`` (``0 <= t < num_steps``) is wide when ``⌊(t + 1)·w / S⌋ > ⌊t·w / S⌋``
        for ``w`` wide steps among ``S = num_steps``.
        """
        steps, wide, narrow = self.num_steps, self.num_wide_steps, self.step_bits
        return tuple(narrow + (t + 1) * wide // steps - t * wide // steps for t in range(steps))

    def compute_state_offsets(self) -> tuple[int, ...]:
        """Circular bit offset of each step's 18-bit state window in the block's stream.

        ``offset_t`` is the sum of the widths of steps ``1..t`` (``offset_0 = 0``):
        ``step_bits·t + ⌊(t + 1)·w / S⌋`` for ``0 <= t < S = num_steps``.
        """
        steps, wide, narrow = self.num_steps, self.num_wide_steps, self.step_bits
        return tuple(narrow * t + (t + 1) * wide // steps for t in range(steps))


def _code_bits_bounds(size: int) -> tuple[int, int]:
    """Return 32-bit-aligned inclusive ``(lowest_bits, highest_bits)`` for validated ``size``."""
    lowest = ((MIN_BITS_PER_WEIGHT * size + 31) // 32) * 32
    highest = ((MAX_BITS_PER_WEIGHT * size) // 32) * 32
    return lowest, highest


def stored_bytes_bounds(block_size: int) -> tuple[int, int]:
    """Return inclusive ``(min_stored_bytes, max_stored_bytes)`` per block."""
    size = validate_block_size(block_size)
    lowest, highest = _code_bits_bounds(size)
    return (
        lowest // 8 + WRAP_GUARD_BYTES,
        highest // 8 + WRAP_GUARD_BYTES,
    )


def validate_block_size(block_size: int) -> int:
    """Validate that ``block_size`` is an even integer in ``[16, 256]`` and return it."""
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError(f"trellis block_size must be an integer, got {block_size!r}")
    if not MIN_BLOCK_SIZE <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError(
            f"trellis blocks hold {MIN_BLOCK_SIZE} to {MAX_BLOCK_SIZE} weights, got {block_size}"
        )
    if block_size % VECTOR_DIM != 0:
        raise ValueError(f"trellis block_size must be a multiple of {VECTOR_DIM}, got {block_size}")
    return block_size


def resolve_block_size(in_features: int) -> int:
    """The encoder's block size for ``in_features``-wide rows: the largest multiple
    of 16, up to 256, that divides it. Raises ``TypeError`` or ``ValueError`` when invalid."""
    if isinstance(in_features, bool) or not isinstance(in_features, int):
        raise TypeError(f"trellis in_features must be an integer, got {in_features!r}")
    if in_features <= 0:
        raise ValueError(f"trellis rows must be a positive multiple of 16 wide, got {in_features}")
    for block_size in range(MAX_BLOCK_SIZE, 0, -16):
        if in_features % block_size == 0:
            return block_size
    raise ValueError(f"trellis rows must be a positive multiple of 16 wide, got {in_features}")


def resolve_layout(in_features: int, bits_per_weight: float) -> TrellisLayout:
    """The layout that encodes ``in_features``-wide rows in at most ``bits_per_weight``.

    ``bits_per_weight`` counts each block's code bits and its 8-bit scale; a block of
    ``resolve_block_size(in_features)`` weights takes the most 4-byte-aligned code
    bytes within it. Raises ``ValueError`` when that leaves a block outside 2 to 6
    code bits per weight.
    """
    block_size = resolve_block_size(in_features)
    if isinstance(bits_per_weight, bool) or not isinstance(bits_per_weight, (int, float)):
        raise TypeError(f"trellis bits_per_weight must be a real number, got {bits_per_weight!r}")
    try:
        budget = math.floor(Fraction(bits_per_weight) * block_size) - BLOCK_OVERHEAD_BITS
    except (OverflowError, ValueError) as error:
        raise ValueError(
            f"trellis bits_per_weight must be finite, got {bits_per_weight!r}"
        ) from error
    block_bits = budget - budget % 32
    lowest, highest = _code_bits_bounds(block_size)
    if not lowest <= block_bits <= highest:
        low = (lowest + BLOCK_OVERHEAD_BITS) / block_size
        high = (highest + BLOCK_OVERHEAD_BITS) / block_size
        raise ValueError(
            f"trellis rows {in_features} wide take blocks of {block_size} weights, which "
            f"store {low:g} to {high:g} bits per weight with their scales, "
            f"got {bits_per_weight}"
        )
    return TrellisLayout(block_size, block_bits)


def default_layout_for_block_size(
    block_size: int, bytes_per_block: int | None = None
) -> TrellisLayout:
    """Return ``TrellisLayout`` for ``block_size`` from explicit bytes or a ~4.5 bpw default."""
    size = validate_block_size(block_size)
    if bytes_per_block is not None:
        return TrellisLayout.from_storage(size, bytes_per_block)
    lowest, _ = _code_bits_bounds(size)
    return TrellisLayout(size, max(lowest, ((9 * size) // 2 - BLOCK_OVERHEAD_BITS) & ~31))


__all__ = [
    "BLOCK_ALIGN_BYTES",
    "BLOCK_OVERHEAD_BITS",
    "BLOCK_SCALE_BITS",
    "BLOCK_SCALE_MASK",
    "BLOCK_SCALE_ROUND",
    "BLOCK_SCALE_SHIFT",
    "CODE_DIVISOR",
    "CODE_OFFSET",
    "CODE_RECIPROCAL",
    "LCG_INCREMENT",
    "LCG_MULTIPLIER",
    "LCG_MULTIPLIER_2",
    "MAX_BITS_PER_WEIGHT",
    "MAX_BLOCK_SIZE",
    "MAX_STEP_BITS",
    "MIN_BITS_PER_WEIGHT",
    "MIN_BLOCK_SIZE",
    "MIN_STEP_BITS",
    "STATE_BITS",
    "STATE_MASK",
    "VECTOR_DIM",
    "WRAP_GUARD_BYTES",
    "TrellisLayout",
    "resolve_block_size",
    "resolve_layout",
    "stored_bytes_bounds",
    "validate_block_size",
]
