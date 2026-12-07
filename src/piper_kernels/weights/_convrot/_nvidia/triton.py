"""NVIDIA SM80+ warp32 ``shfl.sync.bfly.b32`` ConvRot H4 transform for 1-D Triton tiles.

Each 32-lane warp owns 256 contiguous floats (8 floats/lane), performing all
ConvRot H4 stages for ``group_size`` in ``(16, 64, 256)`` purely in registers
with zero rotation SMEM and zero cross-warp barriers.

Exploiting H4's pair-sum/difference structure
``(y0, y1) = (p + s, p - s)``, ``(y2, y3) = (r + q, r - q)`` collapses:
- stride=1 into pure in-register quartets (0 shuffles),
- stride=4 into 1 shuffle round (4 ``shfl.sync.bfly.b32``, zero predication),
- stride=16 and stride=64 into 2 shuffle rounds each (16 shuffles per stage),

for 36 shuffles across 5 sequential rounds total (bit-exact IEEE-754 parity
with :func:`piper_kernels.weights._convrot.triton.rotate_hadamard_stage`).

Callers must launch with ``num_warps == block_size // 256`` (guaranteed by
``supports_nvidia_warp32_rotation`` and ``warp32_num_warps``) so
``tl.arange(0, block_size // 8)`` maps 1:1 to hardware warp32 lanes.
"""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and
# its inline-asm helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.targets import AcceleratorTarget

_WARP32_GROUP_SIZES = (16, 64, 256)
_WARP32_BLOCK_ELEMS = 256
_MAX_WARP32_BLOCK_ELEMS = 4096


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
def _shfl_bfly4_f32(v0, v1, v2, v3, xor_mask: tl.constexpr):
    return tl.inline_asm_elementwise(
        asm=(
            f"shfl.sync.bfly.b32 $0, $4, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $1, $5, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $2, $6, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $3, $7, {xor_mask}, 0x1f, 0xffffffff;"
        ),
        constraints="=f,=f,=f,=f,f,f,f,f",
        args=[v0, v1, v2, v3],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _h4_lane_stage4(
    x0,
    x1,
    x2,
    x3,
    t0,
    b0: tl.constexpr,
    b1: tl.constexpr,
    normalize: tl.constexpr,
):
    """Apply one cross-lane H4 stage on 4 register slots in 2 shuffle rounds."""
    if normalize:
        x0 = x0 * 0.5
        x1 = x1 * 0.5
        x2 = x2 * 0.5
        x3 = x3 * 0.5
    p0, p1, p2, p3 = _shfl_bfly4_f32(x0, x1, x2, x3, b0)
    u0, u1, u2, u3 = x0 + p0, x1 + p1, x2 + p2, x3 + p3
    d0 = tl.where(t0, p0 - x0, x0 - p0)
    d1 = tl.where(t0, p1 - x1, x1 - p1)
    d2 = tl.where(t0, p2 - x2, x2 - p2)
    d3 = tl.where(t0, p3 - x3, x3 - p3)
    q0, q1, q2, q3 = _shfl_bfly4_f32(d0, d1, d2, d3, b1)
    return (
        tl.where(t0, u0 - q0, u0 + q0),
        tl.where(t0, u1 - q1, u1 + q1),
        tl.where(t0, u2 - q2, u2 + q2),
        tl.where(t0, u3 - q3, u3 + q3),
    )


@triton.jit
def rotate_hadamard_warp32(
    values,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
):
    """Apply grouped ConvRot H4 in-register across NVIDIA warp32 lanes (8 floats/lane).

    Precondition: launched on NVIDIA SM80+ with ``num_warps == block_size // 256``.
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

    # Stage 0 (stride=1): pure in-register H4 on (v0..v3) and (v4..v7).
    v0, v1, v2, v3 = _h4_quartet(v0, v1, v2, v3, normalize)
    v4, v5, v6, v7 = _h4_quartet(v4, v5, v6, v7, normalize)

    # Stage 1 (stride=4): 1 round, 4 shuffles across lane ^ 1, zero predication.
    if normalize:
        v0, v1, v2, v3 = v0 * 0.5, v1 * 0.5, v2 * 0.5, v3 * 0.5
        v4, v5, v6, v7 = v4 * 0.5, v5 * 0.5, v6 * 0.5, v7 * 0.5
    u0, u1, u2, u3 = v0 + v4, v1 + v5, v2 + v6, v3 + v7
    d0, d1, d2, d3 = v0 - v4, v1 - v5, v2 - v6, v3 - v7
    s0, s1, s2, s3 = _shfl_bfly4_f32(d0, d1, d2, d3, 1)
    v0, v1, v2, v3 = u0 + s0, u1 + s1, u2 + s2, u3 + s3
    v4, v5, v6, v7 = u0 - s0, u1 - s1, u2 - s2, u3 - s3

    # Stage 2 (stride=16): 2 rounds across lane ^ 2 and lane ^ 4.
    if group_size >= 64:
        t0 = (lane & 2) != 0
        v0, v1, v2, v3 = _h4_lane_stage4(v0, v1, v2, v3, t0, 2, 4, normalize)
        v4, v5, v6, v7 = _h4_lane_stage4(v4, v5, v6, v7, t0, 2, 4, normalize)

    # Stage 3 (stride=64): 2 rounds across lane ^ 8 and lane ^ 16.
    if group_size >= 256:
        t0 = (lane & 8) != 0
        v0, v1, v2, v3 = _h4_lane_stage4(v0, v1, v2, v3, t0, 8, 16, normalize)
        v4, v5, v6, v7 = _h4_lane_stage4(v4, v5, v6, v7, t0, 8, 16, normalize)

    j_ev = tl.reshape(tl.join(tl.join(v0, v4), tl.join(v2, v6)), (n_threads, 4))
    j_od = tl.reshape(tl.join(tl.join(v1, v5), tl.join(v3, v7)), (n_threads, 4))
    return tl.reshape(tl.join(j_ev, j_od), (block_size,))


def supports_nvidia_warp32_rotation(
    target: AcceleratorTarget,
    block_size: int,
    group_size: int,
) -> bool:
    """Return whether ``block_size`` maps 1:1 to NVIDIA SM80+ warp32 lanes (8 floats/lane)."""
    return (
        target.cuda_capability_at_least(8, 0)
        and group_size in _WARP32_GROUP_SIZES
        and _WARP32_BLOCK_ELEMS <= block_size <= _MAX_WARP32_BLOCK_ELEMS
        and (block_size & (block_size - 1)) == 0
    )
