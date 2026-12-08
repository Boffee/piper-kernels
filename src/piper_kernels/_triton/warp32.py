"""Shared Layer 0 32-lane warp shuffle and ConvRot H4 primitives (NVIDIA SM80+ & AMD RDNA4).

Each 32-lane warp/wave owns 256 floats (8 floats/lane), performing all ConvRot H4
stages for ``group_size`` in ``(16, 64, 256)`` purely in registers with zero rotation
shared memory/LDS and zero cross-warp barriers.

Exploiting H4's pair-sum/difference structure
``(y0, y1) = (p + s, p - s)``, ``(y2, y3) = (r + q, r - q)`` collapses every 256-wide
transform (both contiguous 8-per-lane and coalesced strided layouts for ``head_dim`` in
``(128, 256)``) to 36 shuffles across 5 sequential rounds, bit-exact in IEEE-754 FP32.

Callers must launch with ``num_warps == block_size // 256`` (guaranteed by
:func:`warp32_launch_config`) so ``tl.arange(0, block_size // 8)`` maps 1:1
to hardware 32-lane warp/wave lanes.
"""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and
# its inline-asm / tl.static_range helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportInvalidTypeForm=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._amd.warp32 import (
    bperm_bfly4_f32,
    dot4_i8_s32_amd,
    pack4_i8_u32_amd,
    rdna4_wave32_grid_x,
)
from ._nvidia.warp32 import dp4a_s32_nvidia, pack4_i8_u32_nvidia, shfl_bfly4_f32
from .amd_compiler_workarounds import lds_only_fence_options
from .primitives import int8_scale_from_max, normalize_for_int8, round_to_int8
from .targets import GFX120X_ARCHITECTURES, AcceleratorTarget

_WARP32_GROUP_SIZES = (16, 64, 256)
_WARP32_BLOCK_ELEMS = 256
_MAX_WARP32_BLOCK_ELEMS = 4096
_MAX_WARP32_ROW_CHUNKS = 8
_MAX_WARP32_ROW_WIDTH = 8192


@triton.jit
def pack4_i8_u32(v0, v1, v2, v3, inv_scale, accelerator_backend: tl.constexpr):
    """Scale, round-nearest-even, saturate to ``[-128, 127]``, and pack 4 INT8s into u32."""
    if accelerator_backend == "hip":
        return pack4_i8_u32_amd(v0, v1, v2, v3, inv_scale)
    return pack4_i8_u32_nvidia(v0, v1, v2, v3, inv_scale)


@triton.jit
def dot4_i8_s32(a_u32, b_u32, acc_i32, accelerator_backend: tl.constexpr):
    """Accumulate signed 4xINT8 dot product via ``dp4a.s32.s32`` or ``v_dot4_i32_i8``."""
    if accelerator_backend == "hip":
        return dot4_i8_s32_amd(a_u32, b_u32, acc_i32)
    return dp4a_s32_nvidia(a_u32, b_u32, acc_i32)


@triton.jit
def warp_bfly4_f32(
    v0,
    v1,
    v2,
    v3,
    lane,
    xor_mask: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Butterfly-shuffle 4 FP32 registers across ``lane ^ xor_mask`` in a 32-lane warp/wave."""
    if accelerator_backend == "hip":
        return bperm_bfly4_f32(v0, v1, v2, v3, lane, xor_mask)
    return shfl_bfly4_f32(v0, v1, v2, v3, xor_mask)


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
def _h4_pair_bfly4(
    a0,
    a1,
    a2,
    a3,
    b0,
    b1,
    b2,
    b3,
    lane,
    xor_mask: tl.constexpr,
    normalize: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Apply one unpredicated 1-round H4 butterfly across ``lane ^ xor_mask`` (4 shuffles)."""
    if normalize:
        a0, a1, a2, a3 = a0 * 0.5, a1 * 0.5, a2 * 0.5, a3 * 0.5
        b0, b1, b2, b3 = b0 * 0.5, b1 * 0.5, b2 * 0.5, b3 * 0.5
    u0, u1, u2, u3 = a0 + b0, a1 + b1, a2 + b2, a3 + b3
    d0, d1, d2, d3 = a0 - b0, a1 - b1, a2 - b2, a3 - b3
    s0, s1, s2, s3 = warp_bfly4_f32(d0, d1, d2, d3, lane, xor_mask, accelerator_backend)
    return u0 + s0, u1 + s1, u2 + s2, u3 + s3, u0 - s0, u1 - s1, u2 - s2, u3 - s3


@triton.jit
def _h4_lane_stage4(
    x0,
    x1,
    x2,
    x3,
    lane,
    t0,
    b0: tl.constexpr,
    b1: tl.constexpr,
    normalize: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Apply one cross-lane H4 stage on 4 register slots in 2 shuffle rounds."""
    if normalize:
        x0 = x0 * 0.5
        x1 = x1 * 0.5
        x2 = x2 * 0.5
        x3 = x3 * 0.5
    p0, p1, p2, p3 = warp_bfly4_f32(x0, x1, x2, x3, lane, b0, accelerator_backend)
    u0, u1, u2, u3 = x0 + p0, x1 + p1, x2 + p2, x3 + p3
    d0 = tl.where(t0, p0 - x0, x0 - p0)
    d1 = tl.where(t0, p1 - x1, x1 - p1)
    d2 = tl.where(t0, p2 - x2, x2 - p2)
    d3 = tl.where(t0, p3 - x3, x3 - p3)
    q0, q1, q2, q3 = warp_bfly4_f32(d0, d1, d2, d3, lane, b1, accelerator_backend)
    return (
        tl.where(t0, u0 - q0, u0 + q0),
        tl.where(t0, u1 - q1, u1 + q1),
        tl.where(t0, u2 - q2, u2 + q2),
        tl.where(t0, u3 - q3, u3 + q3),
    )


@triton.jit
def rotate_hadamard_warp32_8reg(
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    lane,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Apply grouped ConvRot H4(16|64|256) on 8 contiguous floats/lane (0 B LDS)."""
    tl.static_assert(
        accelerator_backend == "cuda" or accelerator_backend == "hip",  # noqa: PLR1714
        "rotate_hadamard_warp32_8reg requires accelerator_backend 'cuda' or 'hip'",
    )
    tl.static_assert(
        group_size == 16 or group_size == 64 or group_size == 256,  # noqa: PLR1714
        "rotate_hadamard_warp32_8reg requires group_size in (16, 64, 256)",
    )

    # Stage 0 (stride=1): pure in-register H4 on (v0..v3) and (v4..v7).
    v0, v1, v2, v3 = _h4_quartet(v0, v1, v2, v3, normalize)
    v4, v5, v6, v7 = _h4_quartet(v4, v5, v6, v7, normalize)

    # Stage 1 (stride=4): 1 round, 4 shuffles across lane ^ 1, zero predication.
    v0, v1, v2, v3, v4, v5, v6, v7 = _h4_pair_bfly4(
        v0, v1, v2, v3, v4, v5, v6, v7, lane, 1, normalize, accelerator_backend
    )

    # Stage 2 (stride=16): 2 rounds across lane ^ 2 and lane ^ 4.
    if group_size >= 64:
        t0 = (lane & 2) != 0
        v0, v1, v2, v3 = _h4_lane_stage4(
            v0, v1, v2, v3, lane, t0, 2, 4, normalize, accelerator_backend
        )
        v4, v5, v6, v7 = _h4_lane_stage4(
            v4, v5, v6, v7, lane, t0, 2, 4, normalize, accelerator_backend
        )

    # Stage 3 (stride=64): 2 rounds across lane ^ 8 and lane ^ 16.
    if group_size >= 256:
        t0 = (lane & 8) != 0
        v0, v1, v2, v3 = _h4_lane_stage4(
            v0, v1, v2, v3, lane, t0, 8, 16, normalize, accelerator_backend
        )
        v4, v5, v6, v7 = _h4_lane_stage4(
            v4, v5, v6, v7, lane, t0, 8, 16, normalize, accelerator_backend
        )

    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def rotate_hadamard_warp32(
    values,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "",
):
    """Apply grouped ConvRot H4 in-register across 32-lane warps/waves (8 contiguous floats/lane).

    Precondition: launched with ``num_warps == block_size // 256`` on NVIDIA
    SM80+ (``"cuda"``) or AMD RDNA4 wave32 (``"hip"``).
    """
    tl.static_assert(
        256 <= block_size <= 4096 and (block_size & (block_size - 1)) == 0,
        "rotate_hadamard_warp32 requires power-of-2 block_size in [256, 4096]",
    )

    n_threads: tl.constexpr = tl.constexpr(block_size // 8)
    lane = tl.arange(0, n_threads) & 31

    ev, od = tl.split(tl.reshape(values, (n_threads, 4, 2)))
    e04, e26 = tl.split(tl.reshape(ev, (n_threads, 2, 2)))
    o15, o37 = tl.split(tl.reshape(od, (n_threads, 2, 2)))
    v0, v4 = tl.split(e04)
    v2, v6 = tl.split(e26)
    v1, v5 = tl.split(o15)
    v3, v7 = tl.split(o37)

    v0, v1, v2, v3, v4, v5, v6, v7 = rotate_hadamard_warp32_8reg(
        v0, v1, v2, v3, v4, v5, v6, v7, lane, group_size, normalize, accelerator_backend
    )

    j_ev = tl.reshape(tl.join(tl.join(v0, v4), tl.join(v2, v6)), (n_threads, 4))
    j_od = tl.reshape(tl.join(tl.join(v1, v5), tl.join(v3, v7)), (n_threads, 4))
    return tl.reshape(tl.join(j_ev, j_od), (block_size,))


@triton.jit
def rotate_hadamard_warp32_strided(
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    lane,
    head_dim: tl.constexpr,
    group_size: tl.constexpr,
    normalize: tl.constexpr = True,
    accelerator_backend: tl.constexpr = "",
):
    """Apply ConvRot H4(16|64|256) in coalesced strided warp32 lane layout (0 B LDS).

    Supports both:
    - ``head_dim == 256`` (1 head/warp, stride 32): lane ``l`` holds ``x[l + 32 * k]``.
    - ``head_dim == 128`` (2 heads/warp, stride 16): lane ``l`` holds
      ``x[(l >> 4) * 128 + (l & 15) + 16 * k]``.

    Both layouts use 36 shuffles across 5 rounds total, bit-exact with
    :func:`rotate_hadamard_warp32`.
    """
    tl.static_assert(
        accelerator_backend == "cuda" or accelerator_backend == "hip",  # noqa: PLR1714
        "rotate_hadamard_warp32_strided requires accelerator_backend 'cuda' or 'hip'",
    )
    tl.static_assert(
        head_dim == 128 or head_dim == 256,  # noqa: PLR1714
        "rotate_hadamard_warp32_strided requires head_dim in (128, 256)",
    )
    tl.static_assert(
        group_size == 16 or group_size == 64 or group_size == 256,  # noqa: PLR1714
        "rotate_hadamard_warp32_strided requires group_size in (16, 64, 256)",
    )

    # Stage 0 (stride=1): lane ^ 1, lane ^ 2 (2 rounds, 16 shuffles).
    t0 = (lane & 1) != 0
    v0, v1, v2, v3 = _h4_lane_stage4(v0, v1, v2, v3, lane, t0, 1, 2, normalize, accelerator_backend)
    v4, v5, v6, v7 = _h4_lane_stage4(v4, v5, v6, v7, lane, t0, 1, 2, normalize, accelerator_backend)

    # Stage 1 (stride=4): lane ^ 4, lane ^ 8 (2 rounds, 16 shuffles).
    t1 = (lane & 4) != 0
    v0, v1, v2, v3 = _h4_lane_stage4(v0, v1, v2, v3, lane, t1, 4, 8, normalize, accelerator_backend)
    v4, v5, v6, v7 = _h4_lane_stage4(v4, v5, v6, v7, lane, t1, 4, 8, normalize, accelerator_backend)

    if head_dim == 256:
        # Stage 2 (stride=16): 1 round, 4 shuffles across lane ^ 16, zero predication.
        if group_size >= 64:
            v0, v2, v4, v6, v1, v3, v5, v7 = _h4_pair_bfly4(
                v0, v2, v4, v6, v1, v3, v5, v7, lane, 16, normalize, accelerator_backend
            )

        # Stage 3 (stride=64): pure in-register H4 quartets (0 shuffles).
        if group_size >= 256:
            v0, v2, v4, v6 = _h4_quartet(v0, v2, v4, v6, normalize)
            v1, v3, v5, v7 = _h4_quartet(v1, v3, v5, v7, normalize)
    else:
        # Stage 2 (stride=16): pure in-register H4 quartets (0 shuffles).
        if group_size >= 64:
            v0, v1, v2, v3 = _h4_quartet(v0, v1, v2, v3, normalize)
            v4, v5, v6, v7 = _h4_quartet(v4, v5, v6, v7, normalize)

        # Stage 3 (stride=64): 1 round, 4 shuffles across lane ^ 16, zero predication.
        if group_size >= 256:
            v0, v1, v2, v3, v4, v5, v6, v7 = _h4_pair_bfly4(
                v0, v1, v2, v3, v4, v5, v6, v7, lane, 16, normalize, accelerator_backend
            )

    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def _load_rot_chunk_warp32(
    x_row_ptr,
    chunk_idx: tl.constexpr,
    hidden_size,
    stride_xk,
    group_size: tl.constexpr,
    block_size: tl.constexpr,
    normalize: tl.constexpr,
    k_contiguous: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Load one masked ``block_size`` chunk of ``x[row]`` and apply warp32 ConvRot H4."""
    k_idx = chunk_idx * block_size + tl.arange(0, block_size)
    k_off = k_idx if k_contiguous else k_idx.to(tl.int64) * stride_xk
    vals = tl.load(x_row_ptr + k_off, mask=k_idx < hidden_size, other=0.0).to(tl.float32)
    return rotate_hadamard_warp32(vals, block_size, group_size, normalize, accelerator_backend)


@triton.jit
def _store_quant_chunk_warp32(
    q_row_ptr,
    chunk_idx: tl.constexpr,
    hidden_size,
    rot,
    scale,
    block_size: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Quantize one rotated ``block_size`` chunk to INT8 and store to ``q_row_ptr``."""
    k_idx = chunk_idx * block_size + tl.arange(0, block_size)
    tl.store(
        q_row_ptr + k_idx,
        round_to_int8(normalize_for_int8(rot, scale), accelerator_backend),
        mask=k_idx < hidden_size,
    )


@triton.jit
def _quant_chunks_warp32_rec(
    x_row_ptr,
    q_row_ptr,
    hidden_size,
    stride_xk,
    row_max,
    chunk_idx: tl.constexpr,
    num_chunks: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_group: tl.constexpr,
    block_size: tl.constexpr,
    k_contiguous: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Recursively rotate ``num_chunks`` in registers, compute row scale, and store INT8."""
    rot = _load_rot_chunk_warp32(
        x_row_ptr,
        chunk_idx,
        hidden_size,
        stride_xk,
        group_size=group_size,
        block_size=block_size,
        normalize=False,
        k_contiguous=k_contiguous,
        accelerator_backend=accelerator_backend,
    )
    row_max = tl.maximum(row_max, tl.max(tl.abs(rot), axis=0))
    if chunk_idx + 1 < num_chunks:
        q_scale = _quant_chunks_warp32_rec(
            x_row_ptr,
            q_row_ptr,
            hidden_size,
            stride_xk,
            row_max,
            chunk_idx + 1,
            num_chunks,
            group_size,
            inv_sqrt_group,
            block_size,
            k_contiguous,
            accelerator_backend,
        )
    else:
        q_scale = tl.maximum(
            int8_scale_from_max(row_max, accelerator_backend == "hip"),
            1e-30 / inv_sqrt_group,
        )
    _store_quant_chunk_warp32(
        q_row_ptr,
        chunk_idx,
        hidden_size,
        rot,
        q_scale,
        block_size=block_size,
        accelerator_backend=accelerator_backend,
    )
    return q_scale


@triton.jit
def convrot_quantize_row_warp32(
    x_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    hidden_size,
    stride_xm,
    stride_xk,
    group_size: tl.constexpr,
    block_size: tl.constexpr,
    num_chunks: tl.constexpr,
    has_static_scale: tl.constexpr,
    k_contiguous: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Rotate and quantize one global row ``[hidden_size]`` in a single warp32 register pass.

    Bit-exact with ``prepare_input`` (0 B rotation LDS, zero runtime loops). Precondition:
    launched with ``num_warps == block_size // 256`` and ``1 <= num_chunks <= 8`` covering
    ``hidden_size <= num_chunks * block_size`` (validated via :func:`warp32_row_chunks`).
    """
    tl.static_assert(
        1 <= num_chunks <= 8,
        "convrot_quantize_row_warp32 requires 1 <= num_chunks <= 8",
    )
    inv_sqrt_group: tl.constexpr = (
        tl.constexpr(0.25)
        if group_size == 16
        else (tl.constexpr(0.125) if group_size == 64 else tl.constexpr(0.0625))
    )
    x_row_ptr = x_ptr + row * stride_xm
    q_row_ptr = q_ptr + row * tl.cast(hidden_size, tl.int64)
    if has_static_scale:
        scale = tl.load(static_scale_ptr).to(tl.float32)
        for chunk_idx in tl.static_range(0, num_chunks):
            rot = _load_rot_chunk_warp32(
                x_row_ptr,
                chunk_idx,
                hidden_size,
                stride_xk,
                group_size=group_size,
                block_size=block_size,
                normalize=True,
                k_contiguous=k_contiguous,
                accelerator_backend=accelerator_backend,
            )
            _store_quant_chunk_warp32(
                q_row_ptr,
                chunk_idx,
                hidden_size,
                rot,
                scale,
                block_size=block_size,
                accelerator_backend=accelerator_backend,
            )
        tl.store(scale_ptr + row, scale)
        return

    q_scale = _quant_chunks_warp32_rec(
        x_row_ptr,
        q_row_ptr,
        hidden_size,
        stride_xk,
        tl.full((), 0.0, dtype=tl.float32),
        0,
        num_chunks,
        group_size,
        inv_sqrt_group,
        block_size,
        k_contiguous,
        accelerator_backend,
    )
    tl.store(scale_ptr + row, q_scale * inv_sqrt_group)


def supports_warp32_rotation(
    target: AcceleratorTarget,
    block_size: int,
    group_size: int,
) -> bool:
    """Return whether ``block_size`` maps 1:1 to 32-lane warp/wave ConvRot on ``target``."""
    return (
        (
            target.cuda_capability_at_least(8, 0)
            or target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        )
        and group_size in _WARP32_GROUP_SIZES
        and _WARP32_BLOCK_ELEMS <= block_size <= _MAX_WARP32_BLOCK_ELEMS
        and (block_size & (block_size - 1)) == 0
    )


def warp32_row_chunks(
    target: AcceleratorTarget,
    hidden_size: int,
    num_warps: int,
    group_size: int,
) -> int:
    """Return single-pass chunk count ``1..8`` for :func:`convrot_quantize_row_warp32`, or ``0``."""
    block_size = num_warps * _WARP32_BLOCK_ELEMS
    if (
        group_size <= 0
        or hidden_size <= 0
        or hidden_size > _MAX_WARP32_ROW_WIDTH
        or not supports_warp32_rotation(target, block_size, group_size)
    ):
        return 0
    chunks = (hidden_size + block_size - 1) // block_size
    return chunks if chunks <= _MAX_WARP32_ROW_CHUNKS else 0


def warp32_num_warps(block_size: int) -> int:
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


def warp32_launch_config(
    target: AcceleratorTarget,
    rows: int | torch.SymInt,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
) -> tuple[bool, int, int | torch.SymInt, dict[str, object]]:
    """Resolve ``(use_warp32, num_warps, grid_x, compiler_options)`` for 1-CTA/row launches."""
    if not supports_warp32_rotation(target, block_size, group_size):
        return False, default_num_warps, rows, {}
    num_warps = warp32_num_warps(block_size)
    if target.is_amd_hip:
        return (
            True,
            num_warps,
            rdna4_wave32_grid_x(rows, num_warps),
            lds_only_fence_options(True),
        )
    return True, num_warps, rows, {}


__all__ = [
    "convrot_quantize_row_warp32",
    "dot4_i8_s32",
    "pack4_i8_u32",
    "rdna4_wave32_grid_x",
    "rotate_hadamard_warp32",
    "rotate_hadamard_warp32_8reg",
    "rotate_hadamard_warp32_strided",
    "supports_warp32_rotation",
    "warp32_launch_config",
    "warp32_num_warps",
    "warp32_row_chunks",
    "warp_bfly4_f32",
]
