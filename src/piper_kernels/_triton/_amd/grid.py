"""AMD RDNA4 wave32 grid-padding helpers dodging full-chip wave-multiple occupancy cliffs."""

from __future__ import annotations

import torch

from ..targets import (
    AcceleratorTarget,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
)

_GFX1201_TARGET = AcceleratorTarget("hip", "gfx1201")
_RDNA4_WAVES_PER_WGP = resolve_max_warps_per_mp(_GFX1201_TARGET)
# Empirically observed pre-cliff lead on RDNA4 (2033..2048 waves on 32-WGP gfx1201).
_WAVE_CLIFF_LEAD = 15


def _resolve_rdna4_wgps(target: AcceleratorTarget | None, num_wgps: int) -> int:
    if target is not None and not target.is_amd_hip:
        raise ValueError(f"RDNA4 wave grid helper requires an AMD HIP target, got {target!r}")
    if num_wgps > 0:
        return num_wgps
    if target is not None and target.default_multiprocessor_count is not None:
        return target.default_multiprocessor_count
    return resolve_multiprocessor_count(_GFX1201_TARGET)


def rdna4_wave32_grid_x(
    rows: int | torch.SymInt,
    num_warps: int,
    *,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int | torch.SymInt:
    """Dodge RDNA4 exact full-chip wave-multiple cliffs with a branchless SymInt-safe grid."""
    period = _resolve_rdna4_wgps(target, num_wgps) * _RDNA4_WAVES_PER_WGP
    step = period // num_warps
    if step <= 1:
        return rows
    return rows + (step - 1 - (rows % step)) // (step - 1)


def dodge_rdna4_wave_cliff(
    ctas: int,
    waves_per_cta: int,
    *,
    pad_ctas: int | None = None,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int:
    """Pad ``ctas`` past RDNA4 full-chip wave-occupancy-multiple stall cliffs."""
    wgps = _resolve_rdna4_wgps(target, num_wgps)
    period = wgps * _RDNA4_WAVES_PER_WGP
    if waves_per_cta <= 0 or waves_per_cta % period == 0:
        return ctas
    cliff_lo = period - _WAVE_CLIFF_LEAD
    waves = ctas * waves_per_cta
    shifted = waves + _WAVE_CLIFF_LEAD
    pad = max(2, (wgps + waves_per_cta - 1) // waves_per_cta) if pad_ctas is None else pad_ctas
    if waves >= cliff_lo and (shifted % period < _WAVE_CLIFF_LEAD + pad * waves_per_cta):
        cliff_waves = (shifted // period) * period
        return (cliff_waves + waves_per_cta - 1) // waves_per_cta + pad
    return ctas


__all__ = [
    "dodge_rdna4_wave_cliff",
    "rdna4_wave32_grid_x",
]
