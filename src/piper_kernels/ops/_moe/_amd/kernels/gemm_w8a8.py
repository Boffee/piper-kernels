"""Pure AMD RDNA4 Gluon LDS W8A8 WMMA grouped MoE kernel (ConvRot Trellis)."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._amd.b64 import load_validated_slot_base
from piper_kernels.weights.trellis._amd.gemm_w8a8 import (
    gemm_w8a8_tile_accumulate,
    gemm_w8a8_tile_epilogue,
)

from ...kernels._tile_helpers import _gluon_unpack_2d_tile_pid


@gluon.constexpr_function
def _partial_tile_levels(block_m: int, block_n: int, num_warps: int) -> int:
    """Count power-of-2 M sub-levels from non-redundant ``min_bm`` up to ``block_m``."""
    min_bm = max(16, (256 * num_warps) // block_n)
    return 1 if block_m <= min_bm else (block_m // min_bm).bit_length()


@gluon.jit(
    do_not_specialize=[
        "max_tiles",
        "out_features",
        "blocks_per_row",
        "bscale_slot_stride",
        "rscale_slot_stride",
        "roff_slot_stride",
        "slot_byte_stride",
        "uniform_bpb",
        "top_k",
    ]
)
def moe_trellis_w8a8_gemm_amd_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    slot_offsets_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    out_ptr,
    compact_to_pair_ptr,
    max_tiles,
    out_features,
    blocks_per_row,
    bscale_slot_stride,
    rscale_slot_stride,
    roff_slot_stride,
    slot_byte_stride,
    uniform_bpb,
    top_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    accumulator_seed: gl.constexpr,
    gather_free: gl.constexpr = False,
    num_stages: gl.constexpr = 1,
    has_row_offsets: gl.constexpr = True,
):
    """Decode variable-row MoE Trellis blocks into LDS and accumulate INT8 WMMAs."""
    n_tiles = (out_features + block_n - 1) // block_n
    pid_n, pid_tile = _gluon_unpack_2d_tile_pid(n_tiles)
    if pid_tile >= max_tiles:
        return
    slot = gl.load(tile_slots_ptr + pid_tile).to(gl.int64)
    tile_len = gl.where(slot >= 0, gl.load(tile_m_len_ptr + pid_tile), 0)
    if tile_len <= 0:
        return
    m_start = gl.load(tile_m_start_ptr + pid_tile)
    safe_slot = gl.maximum(slot, 0)
    sob, _, valid_slot, slot_base_bytes = load_validated_slot_base(
        slot_offsets_ptr,
        row_offsets_ptr,
        safe_slot,
        roff_slot_stride,
        0,
        True,
        block_size,
        slot_byte_stride=slot_byte_stride,
        has_row_offsets=has_row_offsets,
        check_bounds=False,
        load_boff=False,
    )
    slot_roff_ptr = (row_offsets_ptr + sob) if has_row_offsets else None
    slot_bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32)) + (slot_base_bytes >> 2)
    blk_end = gl.where(valid_slot, blocks_per_row, 0)
    slot_bscale_ptr = b_scale_ptr + safe_slot * bscale_slot_stride

    # Narrow M-tile height down to the smallest non-redundant min_bm so partial tail tiles
    # skip unused A loads and WMMAs without replicating 16-column N-tiles across warps.
    n_levels: gl.constexpr = _partial_tile_levels(block_m, block_n, num_warps_cfg)
    for lvl in gl.static_range(n_levels):
        if (tile_len > (0 if lvl == 0 else (block_m >> (n_levels - lvl)))) & (
            (lvl == n_levels - 1) | (tile_len <= (block_m >> (n_levels - 1 - lvl)))
        ):
            sub_bm: gl.constexpr = block_m >> (n_levels - 1 - lvl)
            sub_wm: gl.constexpr = warps_m if lvl == n_levels - 1 else min(warps_m, sub_bm // 16)
            acc = gemm_w8a8_tile_accumulate(
                a_ptr,
                slot_bs_u32_ptr,
                slot_bscale_ptr,
                slot_roff_ptr,
                pid_n,
                m_start,
                tile_len,
                out_features,
                blocks_per_row,
                0,
                blk_end,
                compact_to_pair_ptr,
                top_k,
                block_m=sub_bm,
                block_n=block_n,
                block_k=block_k,
                warps_m=sub_wm,
                num_warps_cfg=num_warps_cfg,
                block_size=block_size,
                accumulator_seed=accumulator_seed,
                gather_free=gather_free,
                num_stages=num_stages,
                evict_b=True,
                uniform_bpb=uniform_bpb,
                has_row_offsets=has_row_offsets,
            )
            slot_rscale_ptr = r_scale_ptr + safe_slot * rscale_slot_stride
            gemm_w8a8_tile_epilogue(
                acc,
                a_scale_ptr,
                slot_rscale_ptr,
                None,
                out_ptr,
                compact_to_pair_ptr,
                pid_n,
                m_start,
                tile_len,
                out_features,
                top_k,
                block_m=sub_bm,
                block_n=block_n,
                warps_m=sub_wm,
                num_warps_cfg=num_warps_cfg,
                has_bias=False,
                accumulator_seed=accumulator_seed,
                gather_free=gather_free,
            )
