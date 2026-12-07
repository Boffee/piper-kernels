"""NVIDIA SM80+ 3-kernel ``M=1`` fused ConvRot INT8 ``hc_prepare`` kernels and launcher.

Eliminates the separate input ConvRot ``prepare_input`` launch by issuing cold
``down_weight`` loads first and running in-register ``rotate_hadamard_warp32`` +
packed INT8 ``dp4a.s32.s32`` inside the GDDR7 latency shadow. On SM100+/SM12x,
chains ``down -> reduce_rot_quant -> up_mix`` via native PDL so ``up_mix`` prefetches
cold ``up_weight`` streams in parallel with the single-CTA bottleneck reduction/rotation.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportPossiblyUnboundVariable=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot._warp32_triton import rotate_hadamard_warp32
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from ..policy import select_hc_prepare_int8_m1_schedule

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
def _rot_quant_chunk_u32(
    xv,
    act_scale_ptr,
    has_static_scale: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_k: tl.constexpr,
):
    """Apply in-register warp32 ConvRot H4 and quantize ``block_k`` floats into packed u32."""
    rot = rotate_hadamard_warp32(xv, block_k, group_size, False, "cuda") * inv_sqrt_g
    if has_static_scale:
        xs = tl.load(act_scale_ptr).to(tl.float32)
        inv_s = 1.0 / xs
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        xs = tl.where(amax > 0.0, amax / 127.0, 1.0)
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    block_k_u32: tl.constexpr = block_k // 4
    ev, od = tl.split(tl.reshape(rot, (block_k_u32, 2, 2)))
    v0, v2 = tl.split(ev)
    v1, v3 = tl.split(od)
    return _pack4_i8_u32(v0, v1, v2, v3, inv_s), xs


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
        if one_shot:
            offs_k = k_start + tl.arange(0, block_k)
            km = offs_k < k_end
            xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
            wv = tl.load(
                winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_inj_i64 + offs_k[None, :],
                mask=inj_mask[:, None] & km[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            res_inj = tl.sum(wv * xv[None, :], axis=1)
        else:
            acc_inj = tl.zeros((block_n, block_k), dtype=tl.float32)
            for k0 in range(k_start, k_end, block_k):
                offs_k = k0 + tl.arange(0, block_k)
                km = offs_k < k_end
                xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
                wv = tl.load(
                    winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_inj_i64 + offs_k[None, :],
                    mask=inj_mask[:, None] & km[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc_inj += wv * xv[None, :]
            res_inj = tl.sum(acc_inj, axis=1)
        tl.store(partials_ptr + pid_k.to(tl.int64) * n_down + n_i64, res_inj, mask=n_mask)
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
        offs_k = k_start + tl.arange(0, block_k)
        km = offs_k < k_end
        offs_ku = (k_start // 4) + tl.arange(0, block_k_u32)
        kmu = offs_ku < (k_end // 4)
        # Issue cold weight fetch FIRST so GDDR7 latency overlaps with H4(x) rotation.
        wv = tl.load(
            w_row_ptrs[:, None] + offs_ku[None, :],
            mask=n_mask[:, None] & kmu[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
        xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
        xq_u32, xs = _rot_quant_chunk_u32(
            xv, act_scale_ptr, has_static_scale, group_size, inv_sqrt_g, block_k
        )
        dot = _dp4a_s32(wv, xq_u32[None, :] + z_u32, z_i32)
        res = tl.sum(dot, axis=1).to(tl.float32) * (xs * ws)
        tl.store(partials_ptr + pid_k.to(tl.int64) * n_down + n_i64, res, mask=n_mask)
        return

    acc_f = tl.zeros((block_n,), dtype=tl.float32)
    for k0 in range(k_start, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        km = offs_k < k_end
        offs_ku = (k0 // 4) + tl.arange(0, block_k_u32)
        kmu = offs_ku < (k_end // 4)
        wv = tl.load(
            w_row_ptrs[:, None] + offs_ku[None, :],
            mask=n_mask[:, None] & kmu[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
        xq_u32, xs = _rot_quant_chunk_u32(
            xv, act_scale_ptr, has_static_scale, group_size, inv_sqrt_g, block_k
        )
        dot = _dp4a_s32(wv, xq_u32[None, :] + z_u32, z_i32)
        acc_f += tl.sum(dot, axis=1).to(tl.float32) * xs
    ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
    tl.store(partials_ptr + pid_k.to(tl.int64) * n_down + n_i64, acc_f * ws, mask=n_mask)


@triton.jit
def hc_reduce_rot_quant_m1_kernel(
    partials_ptr,
    db_ptr,
    inj_b_ptr,
    up_act_scale_ptr,
    hq_ptr,
    hs_ptr,
    inj_out_ptr,
    rank,
    num_streams,
    n_down,
    active_split_k,
    use_silu: tl.constexpr,
    has_db: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_b: tl.constexpr,
    has_static_scale: tl.constexpr,
    reduce_split_k: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_r: tl.constexpr,
    block_g: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Single-CTA Split-K reduction + bias + SiLU + ConvRot INT8 quant (+ ``inject_logits``)."""
    offs_r = tl.arange(0, block_r)
    r_mask = offs_r < rank
    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl, 8)

    if reduce_split_k * block_r <= 8192:
        offs_sk = tl.arange(0, reduce_split_k)
        sk_mask = offs_sk < active_split_k
        p = tl.load(
            partials_ptr + offs_sk[:, None].to(tl.int64) * n_down + offs_r[None, :],
            mask=sk_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        h = tl.sum(p, axis=0)
    else:
        chunk_sk: tl.constexpr = 8192 // block_r
        h = tl.zeros((block_r,), dtype=tl.float32)
        for sk0 in tl.static_range(0, reduce_split_k, chunk_sk):
            offs_sk = sk0 + tl.arange(0, chunk_sk)
            sk_mask = offs_sk < active_split_k
            p = tl.load(
                partials_ptr + offs_sk[:, None].to(tl.int64) * n_down + offs_r[None, :],
                mask=sk_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            h += tl.sum(p, axis=0)

    if has_db:
        h += tl.load(db_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h = h * tl.sigmoid(h)
    h = tl.where(r_mask, h, 0.0)

    rot = rotate_hadamard_groups(h, block_r, group_size, False, False, "cuda") * inv_sqrt_g
    rot = tl.where(r_mask, rot, 0.0)
    if has_static_scale:
        scale = tl.load(up_act_scale_ptr).to(tl.float32)
        inv_s = 1.0 / scale
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        scale = tl.where(amax > 0.0, amax / 127.0, 1.0)
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    tl.store(hs_ptr, scale)
    hq = tl.extra.cuda.libdevice.float2int_rn(tl.clamp(rot * inv_s, -128.0, 127.0)).to(tl.int8)
    tl.store(hq_ptr + offs_r, hq, mask=r_mask)

    if has_inj:
        g_offs = tl.arange(0, block_g)
        g_mask = g_offs < num_streams
        offs_sk = tl.arange(0, reduce_split_k)
        sk_mask = offs_sk < active_split_k
        ip = tl.load(
            partials_ptr + offs_sk[:, None].to(tl.int64) * n_down + rank + g_offs[None, :],
            mask=sk_mask[:, None] & g_mask[None, :],
            other=0.0,
        )
        inj = tl.sum(ip, axis=0)
        if has_inj_b:
            inj += tl.load(inj_b_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)
        tl.store(inj_out_ptr + g_offs, inj.to(inj_out_ptr.dtype.element_ty), mask=g_mask)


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
    has_ub: tl.constexpr,
    use_pdl: tl.constexpr,
    r_fits: tl.constexpr,
    block_h: tl.constexpr,
    block_r_u32: tl.constexpr,
):
    """Single-token ConvRot INT8 ``up_proj`` + ``sigmoid`` gating + stream mean over ``G``.

    Prefetches up to 4 cold stream weight slices + scales + biases + ``x`` before
    ``gdc_wait`` so ``up_weight`` DRAM latency overlaps with ``hc_reduce_rot_quant_m1_kernel``.
    """
    pid_h = tl.program_id(0)
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    r_u32_i64 = tl.cast(rank_u32, tl.int64)
    z_u32 = tl.zeros((block_h, 1), dtype=tl.uint32)
    z_i32 = tl.zeros((block_h, block_r_u32), dtype=tl.int32)

    if r_fits:
        offs_r = tl.arange(0, block_r_u32)
        r_mask = offs_r < rank_u32

        r0 = h_i64
        w0 = tl.load(
            wq_u32_ptr + r0[:, None] * r_u32_i64 + offs_r[None, :],
            mask=h_mask[:, None] & r_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        ws0 = tl.load(ws_ptr + r0, mask=h_mask, other=0.0)
        x0 = tl.load(x_ptr + r0, mask=h_mask, other=0.0).to(tl.float32)
        ub0 = tl.load(ub_ptr + r0, mask=h_mask, other=0.0).to(tl.float32) if has_ub else x0

        if num_streams >= 2:
            r1 = h_dim_i64 + h_i64
            w1 = tl.load(
                wq_u32_ptr + r1[:, None] * r_u32_i64 + offs_r[None, :],
                mask=h_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            ws1 = tl.load(ws_ptr + r1, mask=h_mask, other=0.0)
            x1 = tl.load(x_ptr + r1, mask=h_mask, other=0.0).to(tl.float32)
            ub1 = tl.load(ub_ptr + r1, mask=h_mask, other=0.0).to(tl.float32) if has_ub else x1
        if num_streams >= 3:
            r2 = 2 * h_dim_i64 + h_i64
            w2 = tl.load(
                wq_u32_ptr + r2[:, None] * r_u32_i64 + offs_r[None, :],
                mask=h_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            ws2 = tl.load(ws_ptr + r2, mask=h_mask, other=0.0)
            x2 = tl.load(x_ptr + r2, mask=h_mask, other=0.0).to(tl.float32)
            ub2 = tl.load(ub_ptr + r2, mask=h_mask, other=0.0).to(tl.float32) if has_ub else x2
        if num_streams >= 4:
            r3 = 3 * h_dim_i64 + h_i64
            w3 = tl.load(
                wq_u32_ptr + r3[:, None] * r_u32_i64 + offs_r[None, :],
                mask=h_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            ws3 = tl.load(ws_ptr + r3, mask=h_mask, other=0.0)
            x3 = tl.load(x_ptr + r3, mask=h_mask, other=0.0).to(tl.float32)
            ub3 = tl.load(ub_ptr + r3, mask=h_mask, other=0.0).to(tl.float32) if has_ub else x3

        gdc_wait(use_pdl)

        hq = tl.load(hq_u32_ptr + offs_r, mask=r_mask, other=0)[None, :] + z_u32
        hs = tl.load(hs_ptr)

        g0 = tl.sum(_dp4a_s32(w0, hq, z_i32), axis=1).to(tl.float32) * (hs * ws0)
        if has_ub:
            g0 = g0 + ub0
        mix_acc = tl.sigmoid(g0) * x0

        if num_streams >= 2:
            g1 = tl.sum(_dp4a_s32(w1, hq, z_i32), axis=1).to(tl.float32) * (hs * ws1)
            if has_ub:
                g1 = g1 + ub1
            mix_acc += tl.sigmoid(g1) * x1
        if num_streams >= 3:
            g2 = tl.sum(_dp4a_s32(w2, hq, z_i32), axis=1).to(tl.float32) * (hs * ws2)
            if has_ub:
                g2 = g2 + ub2
            mix_acc += tl.sigmoid(g2) * x2
        if num_streams >= 4:
            g3 = tl.sum(_dp4a_s32(w3, hq, z_i32), axis=1).to(tl.float32) * (hs * ws3)
            if has_ub:
                g3 = g3 + ub3
            mix_acc += tl.sigmoid(g3) * x3

        for g in tl.static_range(4, num_streams):
            row_ids = g * h_dim_i64 + h_i64
            wg = tl.load(
                wq_u32_ptr + row_ids[:, None] * r_u32_i64 + offs_r[None, :],
                mask=h_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            wsg = tl.load(ws_ptr + row_ids, mask=h_mask, other=0.0)
            gg = tl.sum(_dp4a_s32(wg, hq, z_i32), axis=1).to(tl.float32) * (hs * wsg)
            if has_ub:
                gg = gg + tl.load(ub_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            xg = tl.load(x_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            mix_acc += tl.sigmoid(gg) * xg
    else:
        offs_r0 = tl.arange(0, block_r_u32)
        rm0 = offs_r0 < rank_u32
        w_init = tl.load(
            wq_u32_ptr + h_i64[:, None] * r_u32_i64 + offs_r0[None, :],
            mask=h_mask[:, None] & rm0[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        gdc_wait(use_pdl)
        hs = tl.load(hs_ptr)
        mix_acc = tl.zeros((block_h,), dtype=tl.float32)
        for g in tl.static_range(0, num_streams):
            row_ids = g * h_dim_i64 + h_i64
            acc = tl.zeros((block_h, block_r_u32), dtype=tl.int32)
            if g == 0:
                hq0 = tl.load(hq_u32_ptr + offs_r0, mask=rm0, other=0)[None, :] + z_u32
                acc = _dp4a_s32(w_init, hq0, acc)
                start_r = block_r_u32
            else:
                start_r = 0
            for r0 in range(start_r, rank_u32, block_r_u32):
                offs_r = r0 + tl.arange(0, block_r_u32)
                rm = offs_r < rank_u32
                wg = tl.load(
                    wq_u32_ptr + row_ids[:, None] * r_u32_i64 + offs_r[None, :],
                    mask=h_mask[:, None] & rm[None, :],
                    other=0,
                    eviction_policy="evict_first",
                )
                hq = tl.load(hq_u32_ptr + offs_r, mask=rm, other=0)[None, :] + z_u32
                acc = _dp4a_s32(wg, hq, acc)
            wsg = tl.load(ws_ptr + row_ids, mask=h_mask, other=0.0)
            gg = tl.sum(acc, axis=1).to(tl.float32) * (hs * wsg)
            if has_ub:
                gg = gg + tl.load(ub_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            xg = tl.load(x_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            mix_acc += tl.sigmoid(gg) * xg

    tl.store(
        out_ptr + h_i64,
        (mix_acc * (1.0 / num_streams)).to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


def _weights_4b_aligned(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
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
    static_ok = (
        not isinstance(num_streams, torch.SymInt)
        and not isinstance(hidden_dim, torch.SymInt)
        and not isinstance(rank, torch.SymInt)
        and 1 <= num_streams <= _MAX_M1_STREAMS
        and 0 < rank <= _MAX_M1_RANK
        and hidden_dim > 0
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and _weights_4b_aligned(down_weight.qdata, up_weight.qdata)
    )
    if not static_ok:
        return False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        return _weights_4b_aligned(inject_weight.qdata)
    return inject_weight is None or inject_weight.stride(1) == 1


def _same_static_scale(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return (a is None and b is None) or (a is not None and a is b)


def hc_prepare_int8_m1_nvidia(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    target: AcceleratorTarget,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch NVIDIA SM80+ 3-kernel ``M=1`` ConvRot INT8 ``hc_prepare`` (PDL on SM100+/SM12x)."""
    leading_shape = x.shape[:-2]
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    rank = int(down_weight.shape[0])
    flat_dim = num_streams * hidden_dim
    device = x.device

    # Fused inject when absent, dense, or ConvRotInt8 sharing down_weight's group_size & scale.
    external_inj = False
    if inject_weight is None:
        inject_mode = 0
    elif isinstance(inject_weight, ConvRotInt8Tensor):
        if inject_weight.group_size == down_weight.group_size and _same_static_scale(
            inject_weight.act_per_tensor_scale, down_weight.act_per_tensor_scale
        ):
            inject_mode = 2
        else:
            inject_mode = 0
            external_inj = True
    else:
        inject_mode = 1

    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    sched = select_hc_prepare_int8_m1_schedule(
        target,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
    )

    x_flat = x.reshape(flat_dim)
    partials = torch.empty((sched.active_split_k, n_down), dtype=torch.float32, device=device)
    hq = torch.empty((rank,), dtype=torch.int8, device=device)
    hs = torch.empty((1,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )

    down_q_u32 = down_weight.qdata.view(torch.uint32)
    down_s = down_weight.scale.view(-1)
    up_q_u32 = up_weight.qdata.view(torch.uint32)
    up_s = up_weight.scale.view(-1)

    winj_dense_arg = inject_weight if inject_mode == 1 else x_flat
    sw_inj_row = (
        int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0
    )
    winj_q_u32_arg = (
        inject_weight.qdata.view(torch.uint32)
        if inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor)
        else down_q_u32
    )
    winj_s_arg = (
        inject_weight.scale.view(-1)
        if inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor)
        else down_s
    )
    down_act_arg = (
        down_weight.act_per_tensor_scale if down_weight.act_per_tensor_scale is not None else down_s
    )
    up_act_arg = (
        up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s
    )
    down_b_arg = down_bias if down_bias is not None else x_flat
    up_b_arg = up_bias if up_bias is not None else x_flat
    inj_b_arg = inject_bias if inject_bias is not None else x_flat

    block_g = max(2, triton.next_power_of_2(num_streams))
    rank_u32 = rank // 4
    r_fits = rank_u32 <= sched.up_block_r_u32
    pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}

    with device_context(device):
        hc_down_int8_m1_kernel[(triton.cdiv(n_down, sched.down_block_n), sched.active_split_k)](
            x_flat,
            down_q_u32,
            down_s,
            down_act_arg,
            winj_dense_arg,
            winj_q_u32_arg,
            winj_s_arg,
            partials,
            flat_dim,
            rank,
            n_down,
            sw_inj_row,
            sched.active_split_k,
            inject_mode=inject_mode,
            has_static_scale=down_weight.act_per_tensor_scale is not None,
            group_size=down_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(down_weight.group_size),
            block_n=sched.down_block_n,
            block_k=sched.down_block_k,
            one_shot=sched.down_one_shot,
            num_warps=sched.down_num_warps,
            num_stages=2,
        )
        hc_reduce_rot_quant_m1_kernel[(1,)](
            partials,
            down_b_arg,
            inj_b_arg,
            up_act_arg,
            hq,
            hs,
            inj_out,
            rank,
            num_streams,
            n_down,
            sched.active_split_k,
            use_silu=use_silu,
            has_db=down_bias is not None,
            has_inj=has_fused_inj,
            has_inj_b=inject_bias is not None,
            has_static_scale=up_weight.act_per_tensor_scale is not None,
            reduce_split_k=sched.reduce_split_k,
            group_size=up_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
            block_r=sched.reduce_block_r,
            block_g=block_g,
            use_pdl=sched.use_pdl,
            num_warps=sched.reduce_num_warps,
            num_stages=2,
            **pdl_opts,
        )
        hc_up_mix_int8_m1_kernel[(triton.cdiv(hidden_dim, sched.up_block_h),)](
            hq.view(torch.uint32),
            hs,
            up_q_u32,
            up_s,
            up_b_arg,
            x_flat,
            branch_in,
            rank_u32,
            hidden_dim,
            num_streams=num_streams,
            has_ub=up_bias is not None,
            use_pdl=sched.use_pdl,
            r_fits=r_fits,
            block_h=sched.up_block_h,
            block_r_u32=sched.up_block_r_u32,
            num_warps=sched.up_num_warps,
            num_stages=2,
            **pdl_opts,
        )

    if inject_weight is None:
        return branch_in
    if external_inj:
        inj_ext = torch.nn.functional.linear(
            x.reshape(*leading_shape, flat_dim), inject_weight, inject_bias
        )
        return branch_in, inj_ext
    return branch_in, inj_out


__all__ = [
    "can_launch_hc_prepare_int8_m1_nvidia",
    "hc_down_int8_m1_kernel",
    "hc_prepare_int8_m1_nvidia",
    "hc_reduce_rot_quant_m1_kernel",
    "hc_up_mix_int8_m1_kernel",
]
