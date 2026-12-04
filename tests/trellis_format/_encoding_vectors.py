"""Encoder vectors: portable outlier-bearing inputs and SQNR quality floors.

``build_rows`` makes ConvRot-like rows from integer hashing, including 1% 4x
outliers and row magnitudes spanning two octaves, so the inputs are identical across
devices and PyTorch versions. ``min_sqnr_db`` bounds the post-decode rotated-basis
SQNR achieved with peak-anchored Stage 1 seeding across bit rates and block sizes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_MASK = 0xFFFFFFFF


def _hash(index: torch.Tensor, salt: int) -> torch.Tensor:
    """A 32-bit integer hash of ``index`` (int64, below 2^31); products stay below 2^63."""
    h = (index * 0x9E3779B1 + salt) & _MASK
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & _MASK
    h ^= h >> 12
    h = (h * 0x297A2D39) & _MASK
    return h ^ (h >> 15)


def build_rows(rows: int, cols: int, seed: int) -> torch.Tensor:
    """FP32 ``[rows, cols]`` rows like ConvRot-rotated weights: a sum of four uniforms
    per weight, 1% of weights four times larger, and row magnitudes over two octaves."""
    index = torch.arange(rows * cols, dtype=torch.int64)
    total = torch.zeros(rows * cols, dtype=torch.float64)
    for draw in range(4):
        total += _hash(index, seed * 7919 + draw).double() / 2**32
    values = (total - 2.0) * 3**0.5
    outlier = _hash(index, seed * 7919 + 4) % 100 == 0
    values = torch.where(outlier, 4 * values, values).view(rows, cols)
    magnitude = 0.02 * 2.0 ** ((torch.arange(rows, dtype=torch.float64) % 5 - 2) / 2)
    return (values * magnitude[:, None]).float()


@dataclass(frozen=True)
class EncoderVector:
    rows: int
    cols: int
    block_bits: int
    seed: int
    min_sqnr_db: float


# Cases, as (rows, cols, block_bits, seed, min_sqnr_db); block_size = resolve_block_size(cols),
# covering constant-stride step_bits in 4..12 across block sizes 256, 128, 64, and 16.
ENCODER_VECTORS = (
    EncoderVector(6, 512, 1152, 1, 22.0),
    EncoderVector(6, 384, 576, 2, 23.5),
    EncoderVector(6, 512, 1024, 3, 22.0),
    EncoderVector(6, 512, 896, 4, 17.5),
    EncoderVector(6, 512, 768, 5, 15.1),
    EncoderVector(6, 512, 1408, 6, 30.0),
    EncoderVector(6, 512, 1536, 7, 30.5),
    EncoderVector(4, 320, 288, 8, 22.0),
    EncoderVector(6, 512, 640, 9, 12.0),
    EncoderVector(6, 512, 512, 10, 9.2),
)
