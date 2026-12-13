"""AMD RDNA4 wave32 grid-padding helpers dodging gfx1201 2048-wave occupancy cliffs."""

from __future__ import annotations

import torch

_GFX1201_WAVE_GRID_PERIOD = 2048
_GFX1201_WAVE_GRID_CLIFF_LO = 2033


def rdna4_wave32_grid_x(rows: int | torch.SymInt, num_warps: int) -> int | torch.SymInt:
    """Dodge gfx1201 exact multiples of 2048 waves with a branchless SymInt-safe grid."""
    step = 2048 // num_warps
    return rows + (step - 1 - (rows % step)) // (step - 1)


def dodge_rdna4_wave_cliff(
    ctas: int,
    waves_per_cta: int,
    *,
    pad_ctas: int | None = None,
) -> int:
    """Pad ``ctas`` past gfx1201's 2048-wave occupancy-multiple stall cliffs."""
    waves = ctas * waves_per_cta
    lead = _GFX1201_WAVE_GRID_PERIOD - _GFX1201_WAVE_GRID_CLIFF_LO
    shifted = waves + lead
    pad = max(2, (32 + waves_per_cta - 1) // waves_per_cta) if pad_ctas is None else pad_ctas
    if waves >= _GFX1201_WAVE_GRID_CLIFF_LO and (
        shifted % _GFX1201_WAVE_GRID_PERIOD < lead + pad * waves_per_cta
    ):
        cliff_waves = (shifted // _GFX1201_WAVE_GRID_PERIOD) * _GFX1201_WAVE_GRID_PERIOD
        return (cliff_waves + waves_per_cta - 1) // waves_per_cta + pad
    return ctas


__all__ = [
    "dodge_rdna4_wave_cliff",
    "rdna4_wave32_grid_x",
]
