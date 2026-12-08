"""Block layout and decode constants of Trellis v4 coded weights.

The format is described in this package's README. This module owns the parameters
that vary per tensor (``TrellisLayout``) and the constants the format fixes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._validation import validate_finite_float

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


@dataclass(frozen=True, slots=True)
class TrellisLayout:
    """How each block of a Trellis v4 matrix stores its code bits.

    A ``[N, K]`` matrix is cut into ``K / block_size`` blocks per row, where
    ``block_size`` is a power of two in ``{16, 32, 64, 128, 256}``. Each block has
    ``num_steps = block_size // 2`` V=2 trellis steps, every step decoding 2 weights
    and shifting in the exact same ``step_bits = block_bits // num_steps`` bits in
    ``[2, 12]`` (``[4, 12]`` for ``block_size = 16`` to keep >= 4-byte blocks). Stored
    block byte width is a multiple of ``block_width_step(block_size) = max(4, block_size // 16)``
    (16 bytes for ``block_size = 256``, 8 bytes for ``128``, 4 bytes for ``16..64``).
    """

    block_size: int
    block_bits: int

    def __post_init__(self) -> None:
        size = validate_block_size(self.block_size)
        if isinstance(self.block_bits, bool) or not isinstance(self.block_bits, int):
            raise TypeError(f"trellis block_bits must be an integer, got {self.block_bits!r}")
        lowest, highest = _code_bits_bounds(size)
        step_bytes = block_width_step(size)
        step_bits_unit = 8 * step_bytes
        if self.block_bits % step_bits_unit or not lowest <= self.block_bits <= highest:
            min_stored, max_stored = stored_bytes_bounds(size)
            min_bpw = lowest // size
            raise ValueError(
                f"trellis blocks of {size} weights take {min_stored} to {max_stored} "
                f"code bytes in multiples of {step_bytes} ({min_bpw} to "
                f"{MAX_BITS_PER_WEIGHT} bits per weight), got {self.block_bits} bits"
            )

    @classmethod
    def from_storage(cls, block_size: int, bytes_per_block: int) -> TrellisLayout:
        """The layout of streams holding ``bytes_per_block`` stored bytes per block."""
        if isinstance(bytes_per_block, bool) or not isinstance(bytes_per_block, int):
            raise TypeError(f"trellis bytes_per_block must be an integer, got {bytes_per_block!r}")
        return cls(block_size, 8 * (bytes_per_block - WRAP_GUARD_BYTES))

    @classmethod
    def from_code_bits(cls, block_size: int, code_bits: float) -> TrellisLayout:
        """The layout encoding ``block_size`` weights at exact payload rate ``code_bits``."""
        size = validate_block_size(block_size)
        rate = validate_finite_float(
            code_bits,
            "trellis code_bits must be finite",
            type_message="trellis code_bits must be a real number",
        )
        supported = supported_code_bits(size)
        if rate not in supported:
            raise ValueError(
                f"trellis code_bits for block size {size} must be one of {supported}, "
                f"got {code_bits!r}"
            )
        return cls(size, int(rate * size))

    @property
    def num_steps(self) -> int:
        """Number of V=2 trellis steps (18-bit state windows) per block."""
        return self.block_size // VECTOR_DIM

    @property
    def step_bits(self) -> int:
        """Constant code bits shifted in at every V=2 step (in ``[2, 12]``)."""
        return self.block_bits // self.num_steps

    @property
    def code_bits(self) -> float:
        """Payload code bits per weight (``step_bits / 2``, in ``[1.0, 6.0]``)."""
        return self.step_bits / VECTOR_DIM

    @property
    def code_bytes(self) -> int:
        """Payload code bytes per block."""
        return self.block_bits // 8

    @property
    def bytes_per_block(self) -> int:
        """Stored bytes per block (equal to ``code_bytes`` in Trellis v4)."""
        return self.code_bytes + WRAP_GUARD_BYTES


def block_width_step(block_size: int) -> int:
    """Return required stored byte width multiple for validated ``block_size``."""
    size = validate_block_size(block_size)
    return max(BLOCK_ALIGN_BYTES, size // (8 * VECTOR_DIM))


def _code_bits_bounds(size: int) -> tuple[int, int]:
    """Return inclusive ``(lowest_bits, highest_bits)`` for validated power-of-two ``size``."""
    return max(MIN_BITS_PER_WEIGHT * size, 8 * BLOCK_ALIGN_BYTES), MAX_BITS_PER_WEIGHT * size


def stored_bytes_bounds(block_size: int) -> tuple[int, int]:
    """Return inclusive ``(min_stored_bytes, max_stored_bytes)`` per block."""
    size = validate_block_size(block_size)
    lowest, highest = _code_bits_bounds(size)
    return (
        lowest // 8 + WRAP_GUARD_BYTES,
        highest // 8 + WRAP_GUARD_BYTES,
    )


def validate_block_size(block_size: int) -> int:
    """Validate that ``block_size`` is a power of two in ``{16, 32, 64, 128, 256}``."""
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError(f"trellis block_size must be an integer, got {block_size!r}")
    if block_size not in VALID_BLOCK_SIZES:
        raise ValueError(
            f"trellis block_size must be a power of two in {VALID_BLOCK_SIZES}, got {block_size}"
        )
    return block_size


def resolve_block_size(in_features: int) -> int:
    """The encoder's block size for ``in_features``-wide rows: the largest power of two
    in ``{16, 32, 64, 128, 256}`` that divides it."""
    if isinstance(in_features, bool) or not isinstance(in_features, int):
        raise TypeError(f"trellis in_features must be an integer, got {in_features!r}")
    if in_features <= 0:
        raise ValueError(f"trellis rows must be a positive multiple of 16 wide, got {in_features}")
    for block_size in reversed(VALID_BLOCK_SIZES):
        if in_features % block_size == 0:
            return block_size
    raise ValueError(f"trellis rows must be a positive multiple of 16 wide, got {in_features}")


def _step_bits_unit(size: int) -> int:
    """Required integer multiple of ``step_bits`` for validated ``block_size``."""
    return (8 * block_width_step(size)) // (size // VECTOR_DIM)


def supported_code_bits(block_size: int) -> tuple[float, ...]:
    """Exact payload ``code_bits`` rungs supported for ``block_size``.

    Each V=2 trellis step shifts a constant integer ``step_bits`` in ``[2, 12]``
    aligned to 4-byte block storage (>= 32 bits per block), yielding 0.5-bit steps
    in ``1.0..6.0`` for block sizes ``64..256``, 1.0-bit steps in ``1.0..6.0`` for
    ``32``, and 2.0-bit steps in ``2.0..6.0`` for ``16``.
    """
    size = validate_block_size(block_size)
    lowest, highest = _code_bits_bounds(size)
    num_steps = size // VECTOR_DIM
    unit = _step_bits_unit(size)
    return tuple(
        step / VECTOR_DIM for step in range(lowest // num_steps, highest // num_steps + 1, unit)
    )


def _validate_code_bits_tensor(
    code_bits: torch.Tensor,
    *,
    expected_shape: tuple[int, ...],
    weight_device: torch.device,
) -> None:
    if code_bits.layout is not torch.strided:
        raise ValueError("trellis code_bits tensor must use strided layout")
    if code_bits.device.type == "meta":
        raise ValueError("trellis code_bits tensor cannot reside on a meta device")
    if code_bits.device.type != "cpu" and code_bits.device != weight_device:
        raise ValueError(
            f"trellis code_bits tensor device {code_bits.device} must be cpu or match "
            f"weight device {weight_device}"
        )
    if code_bits.dtype is torch.bool or code_bits.is_complex():
        raise ValueError(
            f"trellis code_bits tensor must have real numeric dtype, got {code_bits.dtype}"
        )
    if tuple(code_bits.shape) != expected_shape:
        raise ValueError(
            f"trellis code_bits tensor must have shape {expected_shape}, "
            f"got {tuple(code_bits.shape)}"
        )


def resolve_code_bits_widths(
    code_bits: float | torch.Tensor,
    *,
    block_size: int,
    expected_shape: tuple[int, ...],
    weight_device: torch.device,
) -> tuple[int | None, torch.Tensor | None]:
    """Validate scalar or per-row ``code_bits`` and convert to per-block stored byte widths.

    Returns ``(uniform_width, None)`` for a scalar rate or ``(None, row_widths_cpu)``
    with CPU ``int32`` widths of shape ``expected_shape`` for a tensor rate.
    """
    size = validate_block_size(block_size)
    if not isinstance(code_bits, bool) and isinstance(code_bits, (int, float)):
        return TrellisLayout.from_code_bits(size, code_bits).bytes_per_block, None
    if not isinstance(code_bits, torch.Tensor):
        raise TypeError(
            "trellis code_bits must be a real number or torch.Tensor, "
            f"got {type(code_bits).__name__}"
        )
    _validate_code_bits_tensor(
        code_bits, expected_shape=expected_shape, weight_device=weight_device
    )
    if code_bits.numel() == 0:
        return None, torch.empty(expected_shape, dtype=torch.int32)
    supported = supported_code_bits(size)
    vals = code_bits.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(vals).all()):
        raise ValueError("trellis code_bits tensor must be finite")
    if not bool(torch.isin(vals, torch.tensor(supported, dtype=torch.float64)).all()):
        raise ValueError(
            f"trellis code_bits for block size {size} must contain only values in {supported}"
        )
    return None, (vals * (size // 8)).to(torch.int32).contiguous()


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
    "TrellisLayout",
    "block_width_step",
    "resolve_block_size",
    "resolve_code_bits_widths",
    "stored_bytes_bounds",
    "supported_code_bits",
    "validate_block_size",
]
