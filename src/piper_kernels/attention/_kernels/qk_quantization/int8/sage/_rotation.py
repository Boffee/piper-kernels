"""Portable signed-Hadamard rotation for attention heads."""

import math

import torch

SUPPORTED_HEAD_DIMS = (64, 128, 256)

# All 256 bits of SHA-256("piper-kernels/signed-hadamard/v1"), frozen as eight
# compact big-endian uint32 bit masks. D64 uses the first 2 words, D128 the
# first 4 words, and D256 all 8 words — deterministic without allocating a sign tensor.
SIGNED_HADAMARD_MASK = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)


def rotate_signed_hadamard_heads(value: torch.Tensor) -> torch.Tensor:
    """Apply a fixed signed, normalized Hadamard to D64, D128, or D256 heads."""
    head_dim = value.shape[-1]
    if head_dim not in SUPPORTED_HEAD_DIMS:
        supported = ", ".join(map(str, SUPPORTED_HEAD_DIMS))
        raise ValueError(
            f"signed Hadamard head dimension must be one of {supported}, got {head_dim}"
        )

    offsets = torch.arange(head_dim, device=value.device)
    word_index = offsets // 32
    selected = torch.full_like(word_index, SIGNED_HADAMARD_MASK[-1], dtype=torch.int64)
    for index in range(len(SIGNED_HADAMARD_MASK) - 2, -1, -1):
        selected = torch.where(word_index == index, SIGNED_HADAMARD_MASK[index], selected)
    signs = 2 * ((selected >> (offsets % 32)) & 1) - 1
    rotated = value.float() * signs
    butterfly_distance = 1
    while butterfly_distance < head_dim:
        grouped = rotated.reshape(
            *rotated.shape[:-1],
            -1,
            2,
            butterfly_distance,
        )
        low, high = grouped.unbind(dim=-2)
        rotated = torch.stack((low + high, low - high), dim=-2).flatten(-3)
        butterfly_distance *= 2
    return rotated * (1.0 / math.sqrt(head_dim))
