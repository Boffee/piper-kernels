"""Pure NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` GPU kernel for Trellis v4 linear."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._nvidia.gemm_w8a8 import gemm_w8a8_tile_matmul

_GROUP_M = gl.constexpr(8)


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bitstreams_bytes",
        "split_k",
        "uniform_bpb",
    ]
)
def trellis_w8a8_gemm_nvidia_kernel(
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
    bitstreams_bytes,
    split_k,
    uniform_bpb,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    warps_m: gl.constexpr,
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Decode uniform or variable-row Trellis v4 blocks via ``shfl.sync`` and run ``mma_v2``."""
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    if is_splitk:
        pid_k = gl.program_id(0)
        pid = gl.program_id(1)
    else:
        pid_k = 0
        pid = gl.program_id(0)
    num_pid_in_group = _GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * _GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, _GROUP_M)
    pid_in_group = pid - group_id * num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row
    split_stride = m.to(gl.int64) * n.to(gl.int64) if is_splitk else 0

    gemm_w8a8_tile_matmul(
        a_ptr,
        a_scale_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        r_scale_ptr,
        bias_ptr,
        out_ptr,
        row_offsets_ptr,
        None,
        pid_n,
        m_start,
        tile_len,
        n,
        blocks_per_row,
        bitstreams_bytes,
        b_start,
        b_end,
        1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps_m=warps_m,
        warps_n=warps_n,
        block_size=block_size,
        has_bias=has_bias,
        is_splitk=is_splitk,
        gather_free=False,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid,
        split_stride=split_stride,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )


__all__ = ["trellis_w8a8_gemm_nvidia_kernel"]
