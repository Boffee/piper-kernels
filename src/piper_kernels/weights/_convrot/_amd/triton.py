"""RDNA4 wave32 ``ds_bpermute_b32`` ConvRot H4 transform for 1-D Triton tiles.

Each wave32 lane owns 8 contiguous floats (32 lanes x 8 = 256 elements/wave),
performing all ConvRot H4 stages for ``group_size`` in ``(16, 64, 256)`` purely
in registers with zero LDS round-trips and zero cross-warp barriers.

Callers must launch with ``num_warps == block_size // 256`` (guaranteed by
``supports_rdna4_wave32_rotation`` and ``rdna4_wave32_num_warps``) so
``tl.arange(0, block_size // 8)`` maps 1:1 to hardware wave32 lanes.
"""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and
# its inline-asm / static_range helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

_WAVE32_GROUP_SIZES = (16, 64, 256)
_WAVE32_BLOCK_ELEMS = 256
_MAX_WAVE32_BLOCK_ELEMS = 4096


@triton.jit
def _h4_quartet(a, b, c, d, normalize: tl.constexpr = False):
    if normalize:
        a = a * 0.5
        b = b * 0.5
        c = c * 0.5
        d = d * 0.5
    p = a + b
    q = a - b
    r = c + d
    s = c - d
    return p + s, p - s, q + r, r - q


@triton.jit
def _bperm4_f32(v0, v1, v2, v3, lane_idx):
    addr = lane_idx << 2
    return tl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $8, $4;\n\t"
            "ds_bpermute_b32 $1, $8, $5;\n\t"
            "ds_bpermute_b32 $2, $8, $6;\n\t"
            "ds_bpermute_b32 $3, $8, $7;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[v0, v1, v2, v3, addr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _swap_halves_4(v0, v1, v2, v3, v4, v5, v6, v7, lane, bit: tl.constexpr):
    mask = (lane & bit) != 0
    s0, s1, s2, s3 = _bperm4_f32(
        tl.where(mask, v0, v4),
        tl.where(mask, v1, v5),
        tl.where(mask, v2, v6),
        tl.where(mask, v3, v7),
        lane ^ bit,
    )
    return (
        tl.where(mask, s0, v0),
        tl.where(mask, s1, v1),
        tl.where(mask, s2, v2),
        tl.where(mask, s3, v3),
        tl.where(mask, v4, s0),
        tl.where(mask, v5, s1),
        tl.where(mask, v6, s2),
        tl.where(mask, v7, s3),
    )


@triton.jit
def rotate_hadamard_wave32(
    values,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
):
    """Apply grouped ConvRot H4 in-register across wave32 lanes (8 floats/lane).

    Precondition: launched on RDNA4 wave32 with ``num_warps == block_size // 256``.
    """
    n_threads: tl.constexpr = tl.constexpr(block_size // 8)
    lane = tl.arange(0, n_threads) & 31

    ev, od = tl.split(tl.reshape(values, (n_threads, 4, 2)))
    e04, e26 = tl.split(tl.reshape(ev, (n_threads, 2, 2)))
    o15, o37 = tl.split(tl.reshape(od, (n_threads, 2, 2)))
    v0, v4 = tl.split(e04)
    v2, v6 = tl.split(e26)
    v1, v5 = tl.split(o15)
    v3, v7 = tl.split(o37)

    v0, v1, v2, v3 = _h4_quartet(v0, v1, v2, v3, normalize)
    v4, v5, v6, v7 = _h4_quartet(v4, v5, v6, v7, normalize)
    cross_stages: tl.constexpr = tl.constexpr(
        1 if group_size == 16 else (2 if group_size == 64 else 3)
    )
    for shift in tl.static_range(cross_stages):  # pyright: ignore[reportGeneralTypeIssues]
        if shift > 0:
            v0, v1, v2, v3, v4, v5, v6, v7 = _swap_halves_4(
                v0, v1, v2, v3, v4, v5, v6, v7, lane, 1 << (2 * shift - 1)
            )
        pbit = 1 << (2 * shift)
        pm = (lane & pbit) != 0
        r0, r1, r2, r3 = _bperm4_f32(
            tl.where(pm, v0, v2),
            tl.where(pm, v1, v3),
            tl.where(pm, v4, v6),
            tl.where(pm, v5, v7),
            lane ^ pbit,
        )
        qa0, qb0, qc0, qd0 = _h4_quartet(
            tl.where(pm, r0, v0),
            tl.where(pm, r2, v4),
            tl.where(pm, v2, r0),
            tl.where(pm, v6, r2),
            normalize,
        )
        qa1, qb1, qc1, qd1 = _h4_quartet(
            tl.where(pm, r1, v1),
            tl.where(pm, r3, v5),
            tl.where(pm, v3, r1),
            tl.where(pm, v7, r3),
            normalize,
        )
        ib0, ib1, ib2, ib3 = _bperm4_f32(
            tl.where(pm, qa0, qc0),
            tl.where(pm, qa1, qc1),
            tl.where(pm, qb0, qd0),
            tl.where(pm, qb1, qd1),
            lane ^ pbit,
        )
        v0, v1 = tl.where(pm, ib0, qa0), tl.where(pm, ib1, qa1)
        v2, v3 = tl.where(pm, qc0, ib0), tl.where(pm, qc1, ib1)
        v4, v5 = tl.where(pm, ib2, qb0), tl.where(pm, ib3, qb1)
        v6, v7 = tl.where(pm, qd0, ib2), tl.where(pm, qd1, ib3)
        if shift > 0:
            v0, v1, v2, v3, v4, v5, v6, v7 = _swap_halves_4(
                v0, v1, v2, v3, v4, v5, v6, v7, lane, 1 << (2 * shift - 1)
            )

    j_ev = tl.reshape(tl.join(tl.join(v0, v4), tl.join(v2, v6)), (n_threads, 4))
    j_od = tl.reshape(tl.join(tl.join(v1, v5), tl.join(v3, v7)), (n_threads, 4))
    return tl.reshape(tl.join(j_ev, j_od), (block_size,))


def supports_rdna4_wave32_rotation(
    target: AcceleratorTarget,
    block_size: int,
    group_size: int,
) -> bool:
    """Return whether ``block_size`` maps 1:1 to RDNA4 wave32 lanes (8 floats/lane)."""
    return (
        target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        and group_size in _WAVE32_GROUP_SIZES
        and _WAVE32_BLOCK_ELEMS <= block_size <= _MAX_WAVE32_BLOCK_ELEMS
        and (block_size & (block_size - 1)) == 0
    )


def rdna4_wave32_num_warps(block_size: int) -> int:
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


def rdna4_wave32_grid_x(rows: int | torch.SymInt, num_warps: int) -> int | torch.SymInt:
    """Dodge gfx1201 exact multiples of 2048 waves with a branchless SymInt-safe grid."""
    step = 2048 // num_warps
    return rows + (step - 1 - (rows % step)) // (step - 1)
