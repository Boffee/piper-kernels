"""Pure NVIDIA SM80+ Gluon SMEM W8A8 ``mma_v2`` GPU kernel for Trellis v4 linear."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.weights.trellis._nvidia.gemm_w8a8 import (
    gemm_w8a8_tile_accumulate,
    gemm_w8a8_tile_epilogue,
)

_GROUP_M = gl.constexpr(8)


@gluon.jit
def _swizzle_2d_pid(pid, num_pid_m, num_pid_n):
    num_pid_in_group = _GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * _GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, _GROUP_M)
    pid_in_group = pid - group_id * num_pid_in_group
    return first_pid_m + (pid_in_group % group_size_m), pid_in_group // group_size_m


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
    pid = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0
    pid_m, pid_n = _swizzle_2d_pid(pid, num_pid_m, num_pid_n)

    m_start = pid_m * block_m
    tile_len = m - m_start
    if tile_len <= 0:
        return

    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row
    split_stride = m.to(gl.int64) * n.to(gl.int64) if is_splitk else 0

    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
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
        gather_free=False,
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
        warps_n=warps_n,
        has_bias=has_bias,
        is_splitk=is_splitk,
        gather_free=False,
        partial_ptr=partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid,
        split_stride=split_stride,
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n0",
        "bs0_bytes",
        "ubpb0",
        "n1",
        "bs1_bytes",
        "ubpb1",
        "n2",
        "bs2_bytes",
        "ubpb2",
        "n3",
        "bs3_bytes",
        "ubpb3",
        "blocks_per_row",
        "split_k",
    ]
)
def trellis_w8a8_multi_gemm_nvidia_kernel(
    a_ptr,
    a_scale_ptr,
    bs0_ptr,
    b_scale0_ptr,
    r_scale0_ptr,
    row_offsets0_ptr,
    bias0_ptr,
    out0_ptr,
    n0,
    bs0_bytes,
    ubpb0,
    bs1_ptr,
    b_scale1_ptr,
    r_scale1_ptr,
    row_offsets1_ptr,
    bias1_ptr,
    out1_ptr,
    n1,
    bs1_bytes,
    ubpb1,
    bs2_ptr,
    b_scale2_ptr,
    r_scale2_ptr,
    row_offsets2_ptr,
    bias2_ptr,
    out2_ptr,
    n2,
    bs2_bytes,
    ubpb2,
    bs3_ptr,
    b_scale3_ptr,
    r_scale3_ptr,
    row_offsets3_ptr,
    bias3_ptr,
    out3_ptr,
    n3,
    bs3_bytes,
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
    warps_n: gl.constexpr,
    block_size: gl.constexpr,
    bias_mask: gl.constexpr,
    is_splitk: gl.constexpr,
    has_row_offsets: gl.constexpr = True,
):
    """Fused SM80+ Gluon SMEM W8A8 ``mma_v2`` GEMM across 2..4 sibling Trellis weights."""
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
    # one i32 so the live set across the MMA inner loop matches single-GEMM register count.
    if global_pid_n >= t012:
        proj_id = gl.full((), 3, gl.int32)
        local_pid_n = global_pid_n - t012
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs3_ptr, b_scale3_ptr, row_offsets3_ptr
        n_k, bitstreams_bytes, uniform_bpb = n3, bs3_bytes, ubpb3
    elif global_pid_n >= t01:
        proj_id = gl.full((), 2, gl.int32)
        local_pid_n = global_pid_n - t01
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs2_ptr, b_scale2_ptr, row_offsets2_ptr
        n_k, bitstreams_bytes, uniform_bpb = n2, bs2_bytes, ubpb2
    elif global_pid_n >= t0:
        proj_id = gl.full((), 1, gl.int32)
        local_pid_n = global_pid_n - t0
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs1_ptr, b_scale1_ptr, row_offsets1_ptr
        n_k, bitstreams_bytes, uniform_bpb = n1, bs1_bytes, ubpb1
    else:
        proj_id = gl.full((), 0, gl.int32)
        local_pid_n = global_pid_n
        bs_ptr, b_scale_ptr, row_offsets_ptr = bs0_ptr, b_scale0_ptr, row_offsets0_ptr
        n_k, bitstreams_bytes, uniform_bpb = n0, bs0_bytes, ubpb0

    pid_n_proj = (local_pid_n << 2) | proj_id
    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else 0
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row

    acc = gemm_w8a8_tile_accumulate(
        a_ptr,
        bs_ptr.to(gl.pointer_type(gl.uint32)),
        b_scale_ptr,
        row_offsets_ptr,
        None,
        local_pid_n,
        m_start,
        tile_len,
        n_k,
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
        gather_free=False,
        uniform_bpb=uniform_bpb,
        has_row_offsets=has_row_offsets,
    )

    ep_pid_n = pid_n_proj >> 2
    ep_proj = pid_n_proj & 3
    if ep_proj == 3:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = r_scale3_ptr, bias3_ptr, out3_ptr, n3
        has_bias_p = (bias_mask & 8) != 0
        n_prefix = n0 + n1 + n2
    elif ep_proj == 2:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = r_scale2_ptr, bias2_ptr, out2_ptr, n2
        has_bias_p = (bias_mask & 4) != 0
        n_prefix = n0 + n1
    elif ep_proj == 1:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = r_scale1_ptr, bias1_ptr, out1_ptr, n1
        has_bias_p = (bias_mask & 2) != 0
        n_prefix = n0
    else:
        r_scale_ptr, bias_ptr, out_ptr, n_ep = r_scale0_ptr, bias0_ptr, out0_ptr, n0
        has_bias_p = (bias_mask & 1) != 0
        n_prefix = gl.full((), 0, gl.int32)

    split_stride = m.to(gl.int64) * n_ep.to(gl.int64) if is_splitk else 0
    proj_partial_ptr = (
        partial_ptr + split_k.to(gl.int64) * m.to(gl.int64) * n_prefix.to(gl.int64)
        if is_splitk
        else None
    )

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
        warps_n=warps_n,
        has_bias=(bias_mask != 0),
        is_splitk=is_splitk,
        gather_free=False,
        partial_ptr=proj_partial_ptr,
        done_cnt_ptr=done_cnt_ptr,
        pid_k=pid_k,
        split_k=split_k,
        tile_id=pid,
        split_stride=split_stride,
        has_bias_active=has_bias_p,
    )


__all__ = [
    "trellis_w8a8_gemm_nvidia_kernel",
    "trellis_w8a8_multi_gemm_nvidia_kernel",
]
