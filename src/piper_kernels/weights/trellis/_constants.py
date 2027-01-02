"""Frozen bit-format and hash constants of Trellis v4 coded weights.

Kept separate from ``_layout.py`` (host validation and stride helpers) so GPU kernel
modules import only immutable format constants without pulling host-side validation edits
into autotune kernel-closure hashes.
"""

from __future__ import annotations

VECTOR_DIM = 2
"""Weights decoded per trellis state: each state produces a pair ``(w_{2t}, w_{2t+1})``."""

STATE_BITS = 18
"""Bits in a trellis state: each step decodes from an 18-bit circular window of its stream."""

STATE_MASK = (1 << STATE_BITS) - 1
"""Bitmask isolating an 18-bit trellis state (``0x3FFFF``)."""

MIN_BITS_PER_WEIGHT = 1
MAX_BITS_PER_WEIGHT = 6
"""Nominal code bits per weight (1.0..6.0 for ``T >= 32``, 2.0..6.0 for ``T = 16``);
each V=2 step shifts in between 2 and 12 new bits."""

MIN_STEP_BITS = MIN_BITS_PER_WEIGHT * VECTOR_DIM
MAX_STEP_BITS = MAX_BITS_PER_WEIGHT * VECTOR_DIM
"""Minimum and maximum code bits shifted in per trellis step."""

MIN_BLOCK_SIZE = 16
MAX_BLOCK_SIZE = 256
VALID_BLOCK_SIZES = (16, 32, 64, 128, 256)
"""Weights per block (power of two in 16..256; every valid block stores >= 32 code bits)."""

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

HASH_MULTIPLIER_0 = 0x009E3779
HASH_MULTIPLIER_1 = 0x00DA9423
"""Parallel 24-bit multiplicative hash constants:
``h0 = (0x009E3779 · state) mod 2^32``,
``h1 = (0x00DA9423 · state) mod 2^32``.
Each code numerator is the sum of ``h``'s four signed int8 bytes, in ``[-512, 508]``.
"""

CODE_DIVISOR = 147.800537109375
"""4-byte-sum standard deviation (``sqrt(21845)``), exact in FP32 (``numerator / 147.8``)."""

CODE_RECIPROCAL = float.fromhex("0x1.bb688ep-8")
"""FP32 value nearest ``1 / CODE_DIVISOR``, exact in FP32."""

__all__ = [
    "BLOCK_ALIGN_BYTES",
    "BLOCK_OVERHEAD_BITS",
    "BLOCK_SCALE_BITS",
    "BLOCK_SCALE_MASK",
    "BLOCK_SCALE_ROUND",
    "BLOCK_SCALE_SHIFT",
    "CODE_DIVISOR",
    "CODE_RECIPROCAL",
    "HASH_MULTIPLIER_0",
    "HASH_MULTIPLIER_1",
    "MAX_BITS_PER_WEIGHT",
    "MAX_BLOCK_SIZE",
    "MAX_STEP_BITS",
    "MIN_BITS_PER_WEIGHT",
    "MIN_BLOCK_SIZE",
    "MIN_STEP_BITS",
    "STATE_BITS",
    "STATE_MASK",
    "VALID_BLOCK_SIZES",
    "VECTOR_DIM",
    "WRAP_GUARD_BYTES",
]
