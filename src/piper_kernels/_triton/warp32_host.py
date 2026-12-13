"""Host grid-padding and launch-configuration helpers for 32-lane warp/wave32 kernels."""

from __future__ import annotations

import torch

from .amd_compiler_workarounds import lds_only_fence_options
from .targets import AcceleratorTarget

_GFX1201_WAVE_GRID_PERIOD = 2048
_GFX1201_WAVE_GRID_CLIFF_LO = 2033

_WARP32_GROUP_SIZES = (16, 64, 256)
_WARP32_BLOCK_ELEMS = 256
_MAX_WARP32_BLOCK_ELEMS = 4096
_MAX_WARP32_ROW_CHUNKS = 8
_MAX_WARP32_ROW_WIDTH = 8192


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


def supports_warp32_rotation(
    target: AcceleratorTarget,
    block_size: int,
    group_size: int,
) -> bool:
    """Return whether ``block_size`` maps 1:1 to 32-lane warp/wave ConvRot on ``target``."""
    return (
        target.is_known_architecture
        and group_size in _WARP32_GROUP_SIZES
        and _WARP32_BLOCK_ELEMS <= block_size <= _MAX_WARP32_BLOCK_ELEMS
        and (block_size & (block_size - 1)) == 0
    )


def warp32_row_chunks(
    target: AcceleratorTarget,
    hidden_size: int,
    num_warps: int,
    group_size: int,
) -> int:
    """Return single-pass chunk count ``1..8`` for ``convrot_quantize_row_warp32``, or ``0``."""
    block_size = num_warps * _WARP32_BLOCK_ELEMS
    if (
        group_size <= 0
        or hidden_size <= 0
        or hidden_size > _MAX_WARP32_ROW_WIDTH
        or not supports_warp32_rotation(target, block_size, group_size)
    ):
        return 0
    chunks = (hidden_size + block_size - 1) // block_size
    return chunks if chunks <= _MAX_WARP32_ROW_CHUNKS else 0


def warp32_num_warps(block_size: int) -> int:
    """Return concrete ``block_size // 256`` warps (literal ints for Dynamo tracing)."""
    if block_size <= 256:
        return 1
    if block_size <= 512:
        return 2
    if block_size <= 1024:
        return 4
    if block_size <= 2048:
        return 8
    return 16


def warp32_launch_config(
    target: AcceleratorTarget,
    rows: int | torch.SymInt,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
) -> tuple[bool, int, int | torch.SymInt, dict[str, object]]:
    """Resolve ``(use_warp32, num_warps, grid_x, compiler_options)`` for 1-CTA/row launches."""
    if not supports_warp32_rotation(target, block_size, group_size):
        return False, default_num_warps, rows, {}
    num_warps = warp32_num_warps(block_size)
    if target.is_amd_hip:
        return (
            True,
            num_warps,
            rdna4_wave32_grid_x(rows, num_warps),
            lds_only_fence_options(True),
        )
    return True, num_warps, rows, {}


__all__ = [
    "dodge_rdna4_wave_cliff",
    "rdna4_wave32_grid_x",
    "supports_warp32_rotation",
    "warp32_launch_config",
    "warp32_num_warps",
    "warp32_row_chunks",
]
