"""Bit-exact PyTorch reference for Triton's Philox4x32-10 uniform generator.

Keep this module strictly free of Triton imports so portable CPU reference
oracles can verify Triton ``tl.randint4x`` + ``tl.random.uint_to_uniform_float``
parity without importing the compiler stack.
"""

from __future__ import annotations

import torch

_PHILOX_KEY_A = 0x9E3779B9
_PHILOX_KEY_B = 0xBB67AE85
_PHILOX_ROUND_A = 0xD2511F53
_PHILOX_ROUND_B = 0xCD9E8D57
_PHILOX_SCALE = 4.6566127342e-10
_MASK32 = 0xFFFFFFFF


def _umul32_lo_hi(x: torch.Tensor, const: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unsigned 32x32->64 multiply using overflow-free signed int64 halves."""
    p_lo = (x & 0xFFFF) * const
    p_hi = ((x >> 16) & 0xFFFF) * const
    mid = p_lo + ((p_hi & 0xFFFF) << 16)
    return mid & _MASK32, ((p_hi >> 16) + (mid >> 32)) & _MASK32


def _word_to_uniform(word: torch.Tensor) -> torch.Tensor:
    signed = torch.where(word >= (1 << 31), word - (1 << 32), word)
    nonneg = torch.where(signed < 0, ~signed, signed)
    return (nonneg.to(torch.float32) * _PHILOX_SCALE).to(torch.float32)


def philox4x32_10_uniforms(
    seed: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute lanes 0 and 1 of Triton's Philox4x32-10 ``uint_to_uniform_float`` bit-for-bit."""
    s = seed.to(torch.int64)
    p = pos.to(torch.int64)
    k0, k1 = s & _MASK32, (s >> 32) & _MASK32
    c0, c1 = p & _MASK32, (p >> 32) & _MASK32
    c2, c3 = torch.zeros_like(c0), torch.zeros_like(c0)
    for _ in range(10):
        lo0, hi0 = _umul32_lo_hi(c0, _PHILOX_ROUND_A)
        lo2, hi2 = _umul32_lo_hi(c2, _PHILOX_ROUND_B)
        c0 = (hi2 ^ c1 ^ k0) & _MASK32
        c2 = (hi0 ^ c3 ^ k1) & _MASK32
        c1, c3 = lo2, lo0
        k0 = (k0 + _PHILOX_KEY_A) & _MASK32
        k1 = (k1 + _PHILOX_KEY_B) & _MASK32
    return _word_to_uniform(c0), _word_to_uniform(c1)


__all__ = ["philox4x32_10_uniforms"]
