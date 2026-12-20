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
def fence_accs(accs, block_m: gl.constexpr):
    """Apply scheduling fences across all ``block_m`` batch accumulators to bound VGPR lifetimes."""
    out = ()
    for mi in gl.static_range(block_m):
        out += (fence_i32(accs[mi]),)
    return out


@gluon.jit
def _fence_u64(v):
    """Zero-instruction scheduling barrier bounding simultaneous ``uint64`` loads."""
    lo = fence_i32(v.to(gl.int32)).to(gl.uint32).to(gl.uint64)
    hi = fence_i32((v >> 32).to(gl.int32)).to(gl.uint32).to(gl.uint64)
    return lo | (hi << 32)


@gluon.jit
def load_xq_smem_m(
    smem_xq,
    xq_u64,
    m_safes,
    w_2d,
    t_2d,
    bpr,
    smem_bpr: gl.constexpr,
    nw: gl.constexpr,
    active_m: gl.constexpr,
    kb_start=0,
    n_blks: gl.constexpr = 0,
    clamp_bpr: gl.constexpr = False,
    fence_step: gl.constexpr = 0,
):
    """Cooperatively stage ``active_m`` rows of packed ``uint64`` activation blocks into LDS."""
    k_u64 = bpr * 32
    stage_blks: gl.constexpr = bpr if n_blks == 0 else n_blks
    b_passes: gl.constexpr = (stage_blks + nw - 1) // nw
    needs_clamp: gl.constexpr = (stage_blks % nw) != 0
    for bp in gl.static_range(b_passes):
        xb_raw = bp * nw + w_2d
        if clamp_bpr:
            xb = gl.minimum((kb_start + xb_raw).to(gl.int64), bpr.to(gl.int64) - 1)
            off_t = xb * 32 + t_2d.to(gl.int64)
        else:
            xb = (
                gl.minimum(xb_raw, stage_blks - 1).to(gl.int64)
                if needs_clamp
                else xb_raw.to(gl.int64)
            )
            off_t = (kb_start + xb) * 32 + t_2d.to(gl.int64)
        for mi in gl.static_range(active_m):
            val = gl.load(xq_u64 + m_safes[mi].to(gl.int64) * k_u64 + off_t)
            if fence_step > 0 and ((mi + 1) % fence_step == 0):
                val = _fence_u64(val)
            smem_xq.slice(mi * smem_bpr + bp * nw, nw, dim=0).store(val)


__all__ = [
    "fence_accs",
    "fence_i32",
    "gluon_wave32_basis",
    "load_xq_smem_m",
]
