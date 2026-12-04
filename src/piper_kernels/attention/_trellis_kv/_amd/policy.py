"""AMD RDNA4 execution policies for Trellis V=1 L=11 KV decode and per-query sparse attention.

Kept Triton-free so schedule selection can be inspected and unit-tested without importing
Triton. Mirrors ``_nvidia/policy.py`` under the repo's per-accelerator policy boundary.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget


@dataclass(frozen=True, slots=True)
class TrellisKVRdna4DecodeSchedule:
    """Resolved AMD RDNA4 launch schedule for paged / 4-token sparse Trellis attention."""

    mode: int
    block_m: int
    num_warps: int
    tile_tokens: int
    target_ctas_per_wgp: int
    max_splits: int
    tail_block_m: int
    tail_block_n: int
    tail_num_warps: int
    reduce_min_splits_16: int = 16
    reduce_min_splits_32: int = 32


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native AMD RDNA4 (gfx1200/gfx1201) Trellis KV kernels."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def _select_tail_block_m(tail_m_real: int) -> int:
    if tail_m_real <= 16:
        return 16
    if tail_m_real <= 32:
        return 32
    return 64


def select_decode_schedule(
    _target: AcceleratorTarget,
    *,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> TrellisKVRdna4DecodeSchedule:
    """Resolve RDNA4 Split-N (MODE 0) vs Cooperative (MODE 1) and live-tail tiling.

    ``target_ctas_per_wgp`` reflects hardware WGP residency (each RDNA4 WGP contains 2 CUs;
    MODE 0 compiles to <=192 VGPRs / 8 KB LDS -> 4 CTAs/CU = 8 CTAs/WGP; MODE 1 uses 32 KB
    LDS -> 2 CTAs/CU = 4 CTAs/WGP at bm=64, 1 CTA/CU = 2 CTAs/WGP at bm=128, or 64 KB LDS /
    16 warps -> 1 CTA/WGP at bm=256).
    """
    eff_tail_m = m_real if tail_m_real is None else tail_m_real
    if m_real <= 16:
        mode, block_m, num_warps, ctas_per_wgp, max_splits = 0, 16, 4, 8, 128
    elif m_real <= 64:
        mode, block_m, num_warps, ctas_per_wgp, max_splits = 1, 64, 4, 4, 64
    elif m_real <= 128:
        mode, block_m, num_warps, ctas_per_wgp, max_splits = 1, 128, 8, 2, 64
    else:
        mode, block_m, num_warps, ctas_per_wgp, max_splits = 1, 256, 16, 1, 64
    return TrellisKVRdna4DecodeSchedule(
        mode=mode,
        block_m=block_m,
        num_warps=num_warps,
        tile_tokens=64,
        target_ctas_per_wgp=ctas_per_wgp,
        max_splits=max_splits,
        tail_block_m=_select_tail_block_m(eff_tail_m),
        tail_block_n=32 if head_dim == 256 else 64,
        tail_num_warps=4,
    )


def select_split_k(
    *,
    base_ctas: int,
    total_tiles: int,
    num_wgps: int,
    bytes_per_split: int,
    schedule: TrellisKVRdna4DecodeSchedule,
) -> int:
    """Compute residency-aware Split-KV count bounded by tile work and 64 MiB workspace."""
    target_ctas = max(1, num_wgps * schedule.target_ctas_per_wgp)
    one_per_cu = max(1, num_wgps * 2)
    mem_cap_splits = max(1, (64 * 1024 * 1024) // max(1, bytes_per_split))
    if base_ctas <= 0 or total_tiles <= 1 or base_ctas >= target_ctas:
        return 1
    # Require >=2 tiles/split up to 1 CTA/CU and >=4 tiles/split when filling deeper WGP
    # residency so launch, LDS merge epilogue, and Split-KV reduce overhead stay amortized.
    splits_for_cu = min(max(1, total_tiles // 2), max(1, one_per_cu // base_ctas))
    splits_for_full = min(max(1, total_tiles // 4), max(1, target_ctas // base_ctas))
    max_splits = min(total_tiles, schedule.max_splits, mem_cap_splits)
    desired = min(max(1, max_splits), max(splits_for_cu, splits_for_full))
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


def select_reduce_config(
    has_frozen: bool,
    eff_split_k: int,
    *,
    schedule: TrellisKVRdna4DecodeSchedule | None = None,
) -> tuple[int, int]:
    """Select ``(BLOCK_S, num_warps)`` for ``_split_kv_reduce_unrotate_kernel`` on RDNA4."""
    min_16 = 16 if schedule is None else schedule.reduce_min_splits_16
    min_32 = 32 if schedule is None else schedule.reduce_min_splits_32
    if has_frozen and eff_split_k >= min_32:
        return 32, 4
    if has_frozen and eff_split_k >= min_16:
        return 16, 4
    return 1, 1


__all__ = [
    "TrellisKVRdna4DecodeSchedule",
    "select_decode_schedule",
    "select_reduce_config",
    "select_split_k",
    "supports_target",
]
