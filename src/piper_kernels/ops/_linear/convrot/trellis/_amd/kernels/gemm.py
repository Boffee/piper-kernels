"""Pure AMD Gluon LDS W8A8 WMMA GPU kernel for ConvRot Trellis linear."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._amd.gemm_w8a8 import gemm_w8a8_tile_matmul

_GROUP_M = gl.constexpr(4)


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
    num_pid_in_group = _GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * _GROUP_M
    actual_group_m = gl.minimum(num_pid_m - first_pid_m, _GROUP_M)
    pid_in_group = pid - group_id * num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % actual_group_m)
    pid_n = pid_in_group // actual_group_m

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
    gemm_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        row_offsets_ptr,
        pid_n,
        m_start,
        tile_len,
        n,
        blocks_per_row,
        blk_start,
        blk_end,
        out_ptr,
        1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        num_warps_cfg=num_warps_cfg,
        block_size=block_size,
        has_bias=has_bias,
        accumulator_seed=accumulator_seed,
        is_splitk=is_splitk,
        gather_free=False,
        num_stages=num_stages,
        evict_b=False,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid if is_splitk else 0,
        split_stride=split_stride,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )


__all__ = ["trellis_w8a8_gemm_amd_kernel"]
