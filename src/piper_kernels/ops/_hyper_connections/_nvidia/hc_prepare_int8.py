"""NVIDIA SM80+ ``M=1`` fused ConvRot INT8 ``dp4a`` kernels for ``hc_prepare``.

Eliminates a separate input ConvRot launch by issuing cold ``down_weight`` loads
first and running in-register ``rotate_hadamard_warp32`` + packed INT8
``dp4a.s32.s32`` inside the GDDR7 latency shadow. On SM100+/SM12x, chains with
shared ``hc_reduce_rot_quant_kernel`` via native PDL so ``hc_up_mix_int8_m1_kernel``
prefetches cold ``up_weight`` streams in parallel with the bottleneck reduction.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_wait
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot._warp32_triton import rotate_hadamard_warp32
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

_MAX_M1_RANK = 1024
_MAX_M1_STREAMS = 8


@triton.jit
def _pack4_i8_u32(v0, v1, v2, v3, inv_scale):
    """Scale, saturate to ``[-128, 127]``, round-to-nearest-even, and pack 4 INT8s into u32."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .f32 f0, f1, f2, f3;
            .reg .s32 i0, i1, i2, i3;
            .reg .u32 lo, hi;
            mul.f32 f0, $1, $5; mul.f32 f1, $2, $5; mul.f32 f2, $3, $5; mul.f32 f3, $4, $5;
            max.f32 f0, f0, -128.0; min.f32 f0, f0, 127.0;
            max.f32 f1, f1, -128.0; min.f32 f1, f1, 127.0;
            max.f32 f2, f2, -128.0; min.f32 f2, f2, 127.0;
            max.f32 f3, f3, -128.0; min.f32 f3, f3, 127.0;
            cvt.rni.s32.f32 i0, f0; cvt.rni.s32.f32 i1, f1;
            cvt.rni.s32.f32 i2, f2; cvt.rni.s32.f32 i3, f3;
            prmt.b32 lo, i0, i1, 0x0040; prmt.b32 hi, i2, i3, 0x0040;
            prmt.b32 $0, lo, hi, 0x5410;
        }
        """,
        "=r,f,f,f,f,f",
        [v0, v1, v2, v3, inv_scale],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dp4a_s32(a_u32, b_u32, c_i32):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a_u32, b_u32, c_i32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _down_int8_chunk(
    x_ptr,
    w_row_ptrs,
    act_scale_ptr,
    n_mask,
    k0,
    k_end,
    z_u32,
    z_i32,
    has_static_scale: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_k: tl.constexpr,
):
    """Stream one cold ``block_k`` weight slice, rotate/quantize ``x`` in-register, and ``dp4a``."""
    block_k_u32: tl.constexpr = block_k // 4
    offs_k = k0 + tl.arange(0, block_k)
    offs_ku = (k0 // 4) + tl.arange(0, block_k_u32)
    # Issue cold weight fetch FIRST so GDDR7 latency overlaps with H4(x) rotation.
    wv = tl.load(
        w_row_ptrs[:, None] + offs_ku[None, :],
        mask=n_mask[:, None] & (offs_ku < (k_end // 4))[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    xv = tl.load(x_ptr + offs_k, mask=offs_k < k_end, other=0.0).to(tl.float32)
    rot = rotate_hadamard_warp32(xv, block_k, group_size, False, "cuda") * inv_sqrt_g
    if has_static_scale:
        xs = tl.load(act_scale_ptr).to(tl.float32)
        inv_s = 1.0 / xs
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        xs = tl.where(amax > 0.0, amax / 127.0, 1.0)
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    ev, od = tl.split(tl.reshape(rot, (block_k_u32, 2, 2)))
    v0, v2 = tl.split(ev)
    v1, v3 = tl.split(od)
    xq_u32 = _pack4_i8_u32(v0, v1, v2, v3, inv_s)
    return tl.sum(_dp4a_s32(wv, xq_u32[None, :] + z_u32, z_i32), axis=1).to(tl.float32) * xs


@triton.jit
def hc_down_int8_m1_kernel(
    x_ptr,
    wq_u32_ptr,
    ws_ptr,
    act_scale_ptr,
    winj_dense_ptr,
    winj_q_u32_ptr,
    winj_s_ptr,
    partials_ptr,
    flat_dim,
    rank,
    n_down,
    sw_inj_row,
    active_split_k,
    inject_mode: tl.constexpr,
    has_static_scale: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    one_shot: tl.constexpr,
):
    """Single-token Split-K ConvRot INT8 ``down_proj`` (+ optional dense/INT8 ``inject_proj``).

    ``inject_mode``: ``0`` = none, ``1`` = dense FP16/BF16/FP32, ``2`` = ConvRot INT8
    matching ``down_weight``'s ``group_size`` and ``act_per_tensor_scale``.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)

    k_per_split = (
        ((flat_dim + active_split_k - 1) // active_split_k + block_k - 1) // block_k * block_k
    )
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)
    flat_u32 = flat_dim // 4
    block_k_u32: tl.constexpr = block_k // 4

    # Dense BF16/FP16/FP32 inject rows (rank is always divisible by 16 >= block_n).
    if inject_mode == 1 and pid_n * block_n >= rank:
        inj_n = offs_n - rank
        inj_mask = (offs_n >= rank) & n_mask
        sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)
        acc_inj = tl.zeros((block_n, block_k), dtype=tl.float32)
        for k0 in range(k_start, k_end, block_k):
            offs_k = k0 + tl.arange(0, block_k)
            km = offs_k < k_end
            wv = tl.load(
                winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_inj_i64 + offs_k[None, :],
                mask=inj_mask[:, None] & km[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
            acc_inj += wv * xv[None, :]
        tl.store(
            partials_ptr + pid_k.to(tl.int64) * n_down + n_i64,
            tl.sum(acc_inj, axis=1),
            mask=n_mask,
        )
        return

    if inject_mode == 2:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            winj_q_u32_ptr + (n_i64 - rank) * flat_u32,
            wq_u32_ptr + n_i64 * flat_u32,
        )
        ws_ptrs = tl.where(is_inj, winj_s_ptr + (n_i64 - rank), ws_ptr + n_i64)
    else:
        w_row_ptrs = wq_u32_ptr + n_i64 * flat_u32
        ws_ptrs = ws_ptr + n_i64

    z_u32 = tl.zeros((block_n, 1), dtype=tl.uint32)
    z_i32 = tl.zeros((block_n, block_k_u32), dtype=tl.int32)
    if one_shot:
        acc_f = _down_int8_chunk(
            x_ptr,
            w_row_ptrs,
            act_scale_ptr,
            n_mask,
            k_start,
            k_end,
            z_u32,
            z_i32,
            has_static_scale,
            group_size,
            inv_sqrt_g,
            block_k,
        )
    else:
        acc_f = tl.zeros((block_n,), dtype=tl.float32)
        for k0 in range(k_start, k_end, block_k):
            acc_f += _down_int8_chunk(
                x_ptr,
                w_row_ptrs,
                act_scale_ptr,
                n_mask,
                k0,
                k_end,
                z_u32,
                z_i32,
                has_static_scale,
                group_size,
                inv_sqrt_g,
                block_k,
            )
    ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
    tl.store(partials_ptr + pid_k.to(tl.int64) * n_down + n_i64, acc_f * ws, mask=n_mask)


@triton.jit
def hc_up_mix_int8_m1_kernel(
    hq_u32_ptr,
    hs_ptr,
    wq_u32_ptr,
    ws_ptr,
    ub_ptr,
    x_ptr,
    out_ptr,
    rank_u32,
    hidden_dim,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_ub: tl.constexpr,
    use_pdl: tl.constexpr,
    r_fits: tl.constexpr,
    block_h: tl.constexpr,
    block_r_u32: tl.constexpr,
):
    """Packed ``[block_g * block_h, block_r_u32]`` single-token ``dp4a`` ``up_proj`` + gate mix.

    Prefetches the first cold ``up_weight`` slice + scales + bias + ``x`` before
    ``gdc_wait`` so GDDR7 latency overlaps with ``hc_reduce_rot_quant_kernel``.
    """
    pid_h = tl.program_id(0)
    gh: tl.constexpr = block_g * block_h
    offs_gh = tl.arange(0, gh)
    g_idx = offs_gh // block_h
    h_local = offs_gh % block_h
    h_abs = pid_h * block_h + h_local
    gh_mask = (g_idx < num_streams) & (h_abs < hidden_dim)
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    r_u32_i64 = tl.cast(rank_u32, tl.int64)
    row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)

    z_u32 = tl.zeros((gh, 1), dtype=tl.uint32)
    z_i32 = tl.zeros((gh, block_r_u32), dtype=tl.int32)
    offs_r0 = tl.arange(0, block_r_u32)
    rm0 = offs_r0 < rank_u32

    w0 = tl.load(
        wq_u32_ptr + row_ids[:, None] * r_u32_i64 + offs_r0[None, :],
        mask=gh_mask[:, None] & rm0[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0)
    ub = tl.load(ub_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32) if has_ub else ws
    xv = tl.load(x_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
    gdc_wait(use_pdl)

    hs = tl.load(hs_ptr)
    hq0 = tl.load(hq_u32_ptr + offs_r0, mask=rm0, other=0)[None, :] + z_u32
    acc = _dp4a_s32(w0, hq0, z_i32)
    if not r_fits:
        for r0 in range(block_r_u32, rank_u32, block_r_u32):
            offs_r = r0 + tl.arange(0, block_r_u32)
            rm = offs_r < rank_u32
            wg = tl.load(
                wq_u32_ptr + row_ids[:, None] * r_u32_i64 + offs_r[None, :],
                mask=gh_mask[:, None] & rm[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            hq = tl.load(hq_u32_ptr + offs_r, mask=rm, other=0)[None, :] + z_u32
            acc = _dp4a_s32(wg, hq, acc)

    gate = tl.sum(acc, axis=1).to(tl.float32) * (hs * ws)
    if has_ub:
        gate = gate + ub
    prod = tl.where(gh_mask, tl.sigmoid(gate) * xv, 0.0).reshape(block_g, block_h)
    mix = tl.sum(prod, axis=0) * (1.0 / num_streams)

    offs_h = pid_h * block_h + tl.arange(0, block_h)
    tl.store(
        out_ptr + offs_h.to(tl.int64),
        mix.to(out_ptr.dtype.element_ty),
        mask=offs_h < hidden_dim,
    )


def _weights_4b_aligned(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return all(
            not isinstance(offset := t.storage_offset(), torch.SymInt) and offset % 4 == 0
            for t in tensors
        )
    return all(t.data_ptr() % 4 == 0 for t in tensors)


def can_launch_hc_prepare_int8_m1_nvidia(
    target: AcceleratorTarget,
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    inject_weight: torch.Tensor | None,
) -> bool:
    """Return whether NVIDIA SM80+ ``M=1`` ConvRot INT8 fused ``hc_prepare`` can run."""
    if not (target.is_nvidia_cuda and target.cuda_capability_at_least(8)):
        return False
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    if (
        isinstance(num_streams, torch.SymInt)
        or isinstance(hidden_dim, torch.SymInt)
        or isinstance(rank, torch.SymInt)
    ):
        return False
    if not (
        1 <= num_streams <= _MAX_M1_STREAMS
        and 0 < rank <= _MAX_M1_RANK
        and hidden_dim > 0
        and _weights_4b_aligned(down_weight.qdata, up_weight.qdata)
    ):
        return False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        return _weights_4b_aligned(inject_weight.qdata)
    return inject_weight is None or inject_weight.stride(1) == 1


__all__ = [
    "can_launch_hc_prepare_int8_m1_nvidia",
    "hc_down_int8_m1_kernel",
    "hc_up_mix_int8_m1_kernel",
]
