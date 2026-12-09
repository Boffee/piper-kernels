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
    tail_num_stages: int = 1


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native AMD RDNA4 (gfx1200/gfx1201) Trellis KV kernels."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def _select_tail_schedule(head_dim: int, tail_m_real: int) -> tuple[int, int, int, int]:
    """Choose zero-spill ``(block_m, block_n, num_warps, num_stages)`` for RDNA4 live tail."""
    if head_dim == 256:
        return 16, 16, 4, 1
    if tail_m_real <= 128:
        return 16, 32, 8, 1
    return 32, 32, 4, 1


def select_decode_schedule(
    _target: AcceleratorTarget,
    *,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> TrellisKVRdna4DecodeSchedule:
    """Resolve RDNA4 Split-D (MODE 0) vs Cooperative (MODE 1) and live-tail tiling.

    ``target_ctas_per_wgp`` reflects hardware WGP residency (each RDNA4 WGP contains 2 CUs;
    MODE 0 compiles to <=168 VGPRs with 32 tok/tile and zero epilogue barriers using 1 warp /
    2 KB LDS at D=128 (0 barriers) and 2-warp Split-D / 8 KB LDS at D=256 -> 8 CTAs/WGP;
    MODE 1 uses 32 KB LDS -> 2 CTAs/CU = 4 CTAs/WGP at bm=64, 1 CTA/CU = 2 CTAs/WGP at bm=128,
    or 64 KB LDS / 16 warps -> 1 CTA/WGP at bm=256).
    """
    eff_tail_m = m_real if tail_m_real is None else tail_m_real
    tail_bm, tail_bn, tail_nw, tail_stg = _select_tail_schedule(head_dim, eff_tail_m)
    if m_real <= 16:
        mode, block_m, num_warps, tile_tokens, ctas_per_wgp, max_splits = (
            0,
            16,
            head_dim // 128,
            32,
            8,
            128,
        )
    elif m_real <= 64:
        mode, block_m, num_warps, tile_tokens, ctas_per_wgp, max_splits = 1, 64, 4, 64, 4, 64
    elif m_real <= 128:
        mode, block_m, num_warps, tile_tokens, ctas_per_wgp, max_splits = 1, 128, 8, 64, 2, 64
    else:
        mode, block_m, num_warps, tile_tokens, ctas_per_wgp, max_splits = 1, 256, 16, 64, 1, 64
    return TrellisKVRdna4DecodeSchedule(
        mode=mode,
        block_m=block_m,
        num_warps=num_warps,
        tile_tokens=tile_tokens,
        target_ctas_per_wgp=ctas_per_wgp,
        max_splits=max_splits,
        tail_block_m=tail_bm,
        tail_block_n=tail_bn,
        tail_num_warps=tail_nw,
        tail_num_stages=tail_stg,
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
    max_splits = min(total_tiles, schedule.max_splits, mem_cap_splits)
    if schedule.mode == 0:
        # Unified MODE 0 (1w D=128 / 2w Split-D D=256) has zero epilogue barriers and
        # 32 tok/tile, so 1 tile/split up to full WGP residency cleanly saturates CUs.
        desired = min(max(1, max_splits), max(1, target_ctas // base_ctas))
    else:
        # MODE 1 cooperative prefill amortizes LDS setup across >=2 tiles/split up to 1 CTA/CU
        # (>=4 for deeper residency).
        splits_for_cu = min(max(1, total_tiles // 2), max(1, one_per_cu // base_ctas))
        splits_for_full = min(max(1, total_tiles // 4), max(1, target_ctas // base_ctas))
        desired = min(max(1, max_splits), max(splits_for_cu, splits_for_full))
    tiles_per_split = (total_tiles + desired - 1) // desired
    return max(1, (total_tiles + tiles_per_split - 1) // tiles_per_split)


def select_sparse_union_schedule(
    _target: AcceleratorTarget,
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
) -> tuple[int, int, int] | None:
    """Return ``(group_q, block_m, max_union_ratio)`` for RDNA4 MODE 1 sparse union/windowing."""
    del head_dim
    max_pad = 8192
    min_seq_q = 16 if per_query else 2
    max_blk_limit = (max_pad // 2) if per_query else max_pad
    if seq_q < min_seq_q or gqa < 1 or gqa > 16 or max_blocks < 1 or max_blocks > max_blk_limit:
        return None
    if seq_q >= 256 and (not per_query or max_blocks <= 640):
        group_q = min(32, 256 // gqa, seq_q)
        if group_q >= 2 and (per_query or (seq_q * gqa) > 16):
            prod = group_q * gqa
            block_m = 64 if prod <= 64 else (128 if prod <= 128 else 256)
            return group_q, block_m, (min(group_q, 4) if per_query else 1)
    target_bm = 128 if seq_q >= 128 else 64
    pad_q_cap = (max_pad // max_blocks) if per_query else 16
    group_q = min(16, target_bm // gqa, seq_q, pad_q_cap)
    if group_q < 2 or (not per_query and (seq_q * gqa) <= 16):
        return None
    block_m = 64 if (target_bm == 64 or (group_q * gqa <= 64)) else 128
    ratio_div = 3 if block_m == 128 else 2
    max_ratio = min(group_q, max(2, group_q // ratio_div)) if per_query else 1
    return group_q, block_m, max_ratio


__all__ = [
    "TrellisKVRdna4DecodeSchedule",
    "select_decode_schedule",
    "select_sparse_union_schedule",
    "select_split_k",
    "supports_target",
]
