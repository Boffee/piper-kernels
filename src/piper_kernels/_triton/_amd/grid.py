"""AMD RDNA4 wave32 grid-padding helper dodging full-chip wave-multiple dispatch cliffs."""

from __future__ import annotations

from typing import overload

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..targets import (
    AcceleratorTarget,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
)

_GFX1201_TARGET = AcceleratorTarget("hip", "gfx1201")
# Silicon-measured RDNA4 pre-cliff window: max(15, 4 * waves_per_cta - 1) waves below a
# full-chip period (covering both the 16-wave window at nw=1..4 and 4-SE round-robin at nw=8..16).
_WAVE_CLIFF_MIN_LEAD = 15
_WAVE_CLIFF_SE_CTAS = 4


@overload
def dodge_rdna4_wave_cliff(
    grid_x: int,
    waves_per_cta: int,
    *,
    grid_other: int = 1,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int: ...


@overload
def dodge_rdna4_wave_cliff(
    grid_x: torch.SymInt,
    waves_per_cta: int,
    *,
    grid_other: int = 1,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> torch.SymInt: ...


@overload
def dodge_rdna4_wave_cliff(
    grid_x: int | torch.SymInt,
    waves_per_cta: int,
    *,
    grid_other: int = 1,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int | torch.SymInt: ...


def dodge_rdna4_wave_cliff(
    grid_x: int | torch.SymInt,
    waves_per_cta: int,
    *,
    grid_other: int = 1,
    target: AcceleratorTarget | None = None,
    num_wgps: int = 0,
) -> int | torch.SymInt:
    """Pad ``grid_x`` past RDNA4 full-chip wave-multiple dispatch cliffs (SymInt-safe).

    Returns ``grid_x`` unchanged on non-RDNA4 targets so cross-vendor dispatchers can call this
    unconditionally. For known AMD RDNA4 targets (or ``target=None`` in AMD-only launchers),
    detects total wave counts in ``[k * period - lead .. k * period]`` across 1-D/2-D grids
    and pads ``grid_x`` to ``k * period + wgps`` waves (1 extra wave/WGP) via a branchless
    expression.
    """
    if target is not None and not (target.is_amd_hip and target.is_known_architecture):
        return grid_x
    eff_target = _GFX1201_TARGET if target is None else target
    wgps = resolve_multiprocessor_count(eff_target, num_wgps)
    period = wgps * resolve_max_warps_per_mp(eff_target)
    if waves_per_cta <= 0 or grid_other <= 0:
        return grid_x
    w = waves_per_cta * grid_other
    lead = max(_WAVE_CLIFF_MIN_LEAD, _WAVE_CLIFF_SE_CTAS * waves_per_cta - 1)
    if w >= period - lead or 2 * lead >= period - 1:
        return grid_x
    if statically_known_true(grid_x <= 0):
        return grid_x
    threshold = period - 1 - lead
    rem = (grid_x * w - 1) % period
    in_cliff = rem // threshold
    if not statically_known_true(grid_x > 0):
        in_cliff = in_cliff * torch.sym_max(torch.sym_min(grid_x, 1), 0)
    gap_waves = (period - 1) - rem
    bump_ctas = (gap_waves + wgps + w - 1) // w
    return grid_x + in_cliff * bump_ctas


__all__ = [
    "dodge_rdna4_wave_cliff",
]
