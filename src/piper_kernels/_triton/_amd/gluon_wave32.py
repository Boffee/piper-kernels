"""Format-independent RDNA4 Gluon wave32 layout, fence, and LDS staging primitives.

Layer 0 primitives shared across multi-warp RDNA4 Gluon kernels (linear, MoE, etc.)
with zero weight-format coupling.
"""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def gluon_wave32_basis(nw: gl.constexpr):
    """Return shared ``(nw, 32)`` wave32 coordinates and zero tensors."""
    acc_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    t_layout: gl.constexpr = gl.SliceLayout(0, acc_layout)
    w_layout: gl.constexpr = gl.SliceLayout(1, acc_layout)
    z_i32 = gl.zeros((nw, 32), dtype=gl.int32, layout=acc_layout)
    z_i64 = gl.zeros((nw, 32), dtype=gl.int64, layout=acc_layout)
    z_u8 = gl.zeros((nw, 32), dtype=gl.uint8, layout=acc_layout)
    z_u64 = gl.zeros((nw, 32), dtype=gl.uint64, layout=acc_layout)
    t_1d = gl.arange(0, 32, layout=t_layout)
    w_ids = gl.arange(0, nw, layout=w_layout)
    return t_1d, t_1d[None, :] + z_i32, w_ids, w_ids[:, None] + z_i32, z_i32, z_i64, z_u8, z_u64


@gluon.jit
def fence_i32(acc):
    """Zero-instruction scheduling barrier bounding VGPR live ranges across K-blocks."""
    return gl.inline_asm_elementwise(
        asm="; fence",
        constraints="=v,0",
        args=[acc],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def fence_accs(acc0, acc1, acc2, acc3, block_m: gl.constexpr):
    """Apply scheduling fences across active batch accumulators to bound VGPR lifetimes."""
    acc0 = fence_i32(acc0)
    if block_m >= 2:
        acc1 = fence_i32(acc1)
    if block_m >= 3:
        acc2 = fence_i32(acc2)
    if block_m >= 4:
        acc3 = fence_i32(acc3)
    return acc0, acc1, acc2, acc3


@gluon.jit
def _store_xq_smem_lane(
    smem_xq,
    xq_u64,
    m_i,
    off_t,
    dst_row: gl.constexpr,
    nw: gl.constexpr,
    k_u64: gl.constexpr,
):
    val = gl.load(xq_u64 + m_i.to(gl.int64) * k_u64 + off_t)
    smem_xq.slice(dst_row, nw, dim=0).store(val)


@gluon.jit
def load_xq_smem_m(
    smem_xq,
    xq_u64,
    m0,
    m1,
    m2,
    m3,
    w_2d,
    t_2d,
    bpr: gl.constexpr,
    smem_bpr: gl.constexpr,
    nw: gl.constexpr,
    active_m: gl.constexpr,
    dst_m_offset: gl.constexpr = 0,
):
    """Cooperatively stage up to 4 rows of packed ``uint64`` activation blocks into LDS."""
    k_u64: gl.constexpr = bpr * 32
    b_passes: gl.constexpr = (bpr + nw - 1) // nw
    needs_clamp: gl.constexpr = (bpr % nw) != 0
    m_base: gl.constexpr = dst_m_offset * smem_bpr
    for bp in gl.static_range(b_passes):
        xb_raw = bp * nw + w_2d
        xb = gl.minimum(xb_raw, bpr - 1).to(gl.int64) if needs_clamp else xb_raw.to(gl.int64)
        off_t = xb * 32 + t_2d.to(gl.int64)
        _store_xq_smem_lane(smem_xq, xq_u64, m0, off_t, m_base + bp * nw, nw, k_u64)
        if active_m >= 2:
            _store_xq_smem_lane(smem_xq, xq_u64, m1, off_t, m_base + smem_bpr + bp * nw, nw, k_u64)
        if active_m >= 3:
            _store_xq_smem_lane(
                smem_xq, xq_u64, m2, off_t, m_base + 2 * smem_bpr + bp * nw, nw, k_u64
            )
        if active_m >= 4:
            _store_xq_smem_lane(
                smem_xq, xq_u64, m3, off_t, m_base + 3 * smem_bpr + bp * nw, nw, k_u64
            )


__all__ = [
    "fence_accs",
    "fence_i32",
    "gluon_wave32_basis",
    "load_xq_smem_m",
]
