"""Pure AMD Gluon LDS W8A8 WMMA GPU kernel for ConvRot Trellis linear."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._amd.gemm_w8a8 import (
    gemm_w8a8_tile_accumulate,
    gemm_w8a8_tile_epilogue,
)

_GROUP_M = gl.constexpr(4)


@gluon.jit
def _swizzle_2d_pid(pid, num_pid_m, num_pid_n):
    num_pid_in_group = _GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * _GROUP_M
    actual_group_m = gl.minimum(num_pid_m - first_pid_m, _GROUP_M)
    pid_in_group = pid - group_id * num_pid_in_group
    return first_pid_m + (pid_in_group % actual_group_m), pid_in_group // actual_group_m


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "split_k",
        "uniform_bpb",
    ]
)
def trellis_w8a8_gemm_amd_kernel(
    a_ptr,
    a_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    partial_ptr,
    done_cnt_ptr,
    m,
    n,
    blocks_per_row,
    split_k,
    uniform_bpb,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr = False,
    num_stages: gl.constexpr = 1,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis blocks into LDS and accumulate INT8 WMMAs."""
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    pid = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0
    pid_m, pid_n = _swizzle_2d_pid(pid, num_pid_m, num_pid_n)

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    if is_splitk:
        blk_per_split = (blocks_per_row + split_k - 1) // split_k
        blk_start = pid_k * blk_per_split
        blk_end = gl.minimum(blk_start + blk_per_split, blocks_per_row)
        split_stride = m.to(gl.int64) * n.to(gl.int64)
    else:
        blk_start = 0
        blk_end = blocks_per_row
        split_stride = 0
    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        row_offsets_ptr,
        pid_n,
        m_start,
        tile_len,
        n,
        blocks_per_row,
        blk_start,
        blk_end,
        None,
        1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=False,
        num_stages=num_stages,
        evict_b=False,
        pid_k=pid_k,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )
    gemm_w8a8_tile_epilogue(
        acc,
        a_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        None,
        pid_n,
        m_start,
        tile_len,
        n,
        1,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        has_bias=has_bias,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=False,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid if is_splitk else 0,
        split_stride=split_stride,
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n0",
        "ubpb0",
        "n1",
        "ubpb1",
        "n2",
        "ubpb2",
        "n3",
        "ubpb3",
        "blocks_per_row",
        "split_k",
    ]
)
def trellis_w8a8_multi_gemm_amd_kernel(
    a_ptr,
    a_scale_ptr,
    bs0_ptr,
    bscale0_ptr,
    rscale0_ptr,
    bias0_ptr,
    roff0_ptr,
    out0_ptr,
    n0,
    ubpb0,
    bs1_ptr,
    bscale1_ptr,
    rscale1_ptr,
    bias1_ptr,
    roff1_ptr,
    out1_ptr,
    n1,
    ubpb1,
    bs2_ptr,
    bscale2_ptr,
    rscale2_ptr,
    bias2_ptr,
    roff2_ptr,
    out2_ptr,
    n2,
    ubpb2,
    bs3_ptr,
    bscale3_ptr,
    rscale3_ptr,
    bias3_ptr,
    roff3_ptr,
    out3_ptr,
    n3,
    ubpb3,
    partial_ptr,
    done_cnt_ptr,
    m,
    blocks_per_row,
    split_k,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    block_size: gl.constexpr,
    bias_mask: gl.constexpr,
    accumulator_seed: gl.constexpr,
    is_splitk: gl.constexpr = False,
    num_stages: gl.constexpr = 1,
    has_row_offsets: gl.constexpr = True,
):
    """Fused AMD Gluon LDS W8A8 WMMA GEMM across 2..4 sibling Trellis weights."""
    num_pid_m = (m + block_m - 1) // block_m
    t0 = (n0 + block_n - 1) // block_n
    t01 = t0 + (n1 + block_n - 1) // block_n
    t012 = t01 + (n2 + block_n - 1) // block_n
    num_pid_n = t012 + (n3 + block_n - 1) // block_n

    pid = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0
    pid_m, global_pid_n = _swizzle_2d_pid(pid, num_pid_m, num_pid_n)

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    # Select only K-loop weight operands before accumulation and pack (local_pid_n, proj_id) into
    # one i32 so the live set across the WMMA inner loop matches single-GEMM SGPR/VGPR count.
    if global_pid_n >= t012:
        proj_id = gl.full((), 3, gl.int32)
        local_pid_n = global_pid_n - t012
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs3_ptr, bscale3_ptr, roff3_ptr
        n_k, uniform_bpb = n3, ubpb3
    elif global_pid_n >= t01:
        proj_id = gl.full((), 2, gl.int32)
        local_pid_n = global_pid_n - t01
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs2_ptr, bscale2_ptr, roff2_ptr
        n_k, uniform_bpb = n2, ubpb2
    elif global_pid_n >= t0:
        proj_id = gl.full((), 1, gl.int32)
        local_pid_n = global_pid_n - t0
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs1_ptr, bscale1_ptr, roff1_ptr
        n_k, uniform_bpb = n1, ubpb1
    else:
        proj_id = gl.full((), 0, gl.int32)
        local_pid_n = global_pid_n
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs0_ptr, bscale0_ptr, roff0_ptr
        n_k, uniform_bpb = n0, ubpb0

    pid_n_proj = (local_pid_n << 2) | proj_id
    if is_splitk:
        blk_per_split = (blocks_per_row + split_k - 1) // split_k
        blk_start = pid_k * blk_per_split
        blk_end = gl.minimum(blk_start + blk_per_split, blocks_per_row)
    else:
        blk_start = 0
        blk_end = blocks_per_row

    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        row_offsets_ptr,
        local_pid_n,
        m_start,
        tile_len,
        n_k,
        blocks_per_row,
        blk_start,
        blk_end,
        None,
        1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=False,
        num_stages=num_stages,
        evict_b=False,
        pid_k=pid_k,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )

    ep_pid_n = pid_n_proj >> 2
    ep_proj = pid_n_proj & 3
    if ep_proj == 3:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = rscale3_ptr, bias3_ptr, out3_ptr, n3
        has_bias_p = (bias_mask & 8) != 0
        n_prefix = n0 + n1 + n2
    elif ep_proj == 2:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = rscale2_ptr, bias2_ptr, out2_ptr, n2
        has_bias_p = (bias_mask & 4) != 0
        n_prefix = n0 + n1
    elif ep_proj == 1:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = rscale1_ptr, bias1_ptr, out1_ptr, n1
        has_bias_p = (bias_mask & 2) != 0
        n_prefix = n0
    else:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = rscale0_ptr, bias0_ptr, out0_ptr, n0
        has_bias_p = (bias_mask & 1) != 0
        n_prefix = gl.full((), 0, gl.int32)

    if is_splitk:
        split_stride = m.to(gl.int64) * n_ep.to(gl.int64)
        proj_partial_ptr = partial_ptr + split_k.to(gl.int64) * m.to(gl.int64) * n_prefix.to(
            gl.int64
        )
    else:
        split_stride = 0
        proj_partial_ptr = None

    gemm_w8a8_tile_epilogue(
        acc,
        a_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        None,
        ep_pid_n,
        m_start,
        tile_len,
        n_ep,
        1,
        block_m=block_m,
        block_n=block_n,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        has_bias=(bias_mask != 0),
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=False,
        partial_ptr=proj_partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid if is_splitk else 0,
        split_stride=split_stride,
        has_bias_active=has_bias_p,
    )


__all__ = [
    "trellis_w8a8_gemm_amd_kernel",
    "trellis_w8a8_multi_gemm_amd_kernel",
]
