"""Shared ConvRot INT8 ``hc_prepare`` small-batch TC/WMMA kernels and host orchestration."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
import triton
import triton.language as tl

from piper_kernels._rms_norm.triton import _collapse_2d_row_stride
from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot._warp32_triton import warp32_launch_config
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8.triton import (
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from .._nvidia.hc_prepare_int8 import (
    can_launch_hc_prepare_int8_m1_nvidia,
    hc_prepare_int8_m1_nvidia,
)
from ..policy import select_hc_prepare_int8_tc_schedule
from ..reference import _autocast_disabled

_HC_PREPARE_INT8_MAX_STREAMS = 8
_HC_PREPARE_INT8_TC_MAX_RANK = 1024


@triton.jit(do_not_specialize=["total_rows"])
def hc_prep_int8_rows_kernel(
    x_ptr,
    act_scale_ptr,
    xq_ptr,
    xs_ptr,
    total_rows,
    flat_dim,
    block0: tl.constexpr,
    block1: tl.constexpr,
    block2: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_warp32: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Inductor-clean 1-to-3 chunk ConvRot INT8 row preparation with SM12x PDL launch."""
    gdc_launch_dependents(use_pdl, 64)
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    row_off = row * tl.cast(flat_dim, tl.int64)
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"

    offs0 = tl.arange(0, block0)
    m0 = offs0 < flat_dim
    x0 = tl.load(x_ptr + row_off + offs0, mask=m0, other=0.0).to(tl.float32)
    r0 = rotate_hadamard_groups(x0, block0, group_size, False, use_warp32, accelerator_backend)

    if has_static_scale:
        scale = tl.load(act_scale_ptr).to(tl.float32)
        tl.store(xs_ptr + row, scale)
        q_scale = scale / inv_sqrt_g
        tl.store(
            xq_ptr + row_off + offs0, round_to_int8(r0 / q_scale, accelerator_backend), mask=m0
        )
        if block1 > 0:
            offs1 = block0 + tl.arange(0, block1)
            m1 = offs1 < flat_dim
            x1 = tl.load(x_ptr + row_off + offs1, mask=m1, other=0.0).to(tl.float32)
            r1 = rotate_hadamard_groups(
                x1, block1, group_size, False, use_warp32, accelerator_backend
            )
            tl.store(
                xq_ptr + row_off + offs1, round_to_int8(r1 / q_scale, accelerator_backend), mask=m1
            )
        if block2 > 0:
            offs2 = (block0 + block1) + tl.arange(0, block2)
            m2 = offs2 < flat_dim
            x2 = tl.load(x_ptr + row_off + offs2, mask=m2, other=0.0).to(tl.float32)
            r2 = rotate_hadamard_groups(
                x2, block2, group_size, False, use_warp32, accelerator_backend
            )
            tl.store(
                xq_ptr + row_off + offs2, round_to_int8(r2 / q_scale, accelerator_backend), mask=m2
            )
        return

    amax = tl.max(tl.abs(r0), axis=0)
    if block1 > 0:
        offs1 = block0 + tl.arange(0, block1)
        m1 = offs1 < flat_dim
        x1 = tl.load(x_ptr + row_off + offs1, mask=m1, other=0.0).to(tl.float32)
        r1 = rotate_hadamard_groups(x1, block1, group_size, False, use_warp32, accelerator_backend)
        amax = tl.maximum(amax, tl.max(tl.abs(r1), axis=0))
    if block2 > 0:
        offs2 = (block0 + block1) + tl.arange(0, block2)
        m2 = offs2 < flat_dim
        x2 = tl.load(x_ptr + row_off + offs2, mask=m2, other=0.0).to(tl.float32)
        r2 = rotate_hadamard_groups(x2, block2, group_size, False, use_warp32, accelerator_backend)
        amax = tl.maximum(amax, tl.max(tl.abs(r2), axis=0))

    q_scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale), 1e-30 / inv_sqrt_g)
    tl.store(xs_ptr + row, q_scale * inv_sqrt_g)
    tl.store(xq_ptr + row_off + offs0, round_to_int8(r0 / q_scale, accelerator_backend), mask=m0)
    if block1 > 0:
        tl.store(
            xq_ptr + row_off + offs1,  # pyright: ignore[reportPossiblyUnboundVariable]
            round_to_int8(r1 / q_scale, accelerator_backend),  # pyright: ignore[reportPossiblyUnboundVariable]
            mask=m1,  # pyright: ignore[reportPossiblyUnboundVariable]
        )
    if block2 > 0:
        tl.store(
            xq_ptr + row_off + offs2,  # pyright: ignore[reportPossiblyUnboundVariable]
            round_to_int8(r2 / q_scale, accelerator_backend),  # pyright: ignore[reportPossiblyUnboundVariable]
            mask=m2,  # pyright: ignore[reportPossiblyUnboundVariable]
        )


@triton.jit(do_not_specialize=["total_rows"])
def hc_prep_int8_streaming_kernel(
    x_ptr,
    act_scale_ptr,
    xq_ptr,
    xs_ptr,
    total_rows,
    flat_dim,
    block_k: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_warp32: tl.constexpr,
):
    """Streaming ConvRot INT8 row preparation fallback for very wide ``flat_dim > 49152``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    row_off = row * tl.cast(flat_dim, tl.int64)
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    if has_static_scale:
        scale = tl.load(act_scale_ptr).to(tl.float32)
        q_scale = scale / inv_sqrt_g
        tl.store(xs_ptr + row, scale)
    else:
        amax = tl.zeros((), dtype=tl.float32)
        for k0 in range(0, flat_dim, block_k):
            offs = k0 + tl.arange(0, block_k)
            km = offs < flat_dim
            xv = tl.load(x_ptr + row_off + offs, mask=km, other=0.0).to(tl.float32)
            rv = rotate_hadamard_groups(
                xv, block_k, group_size, False, use_warp32, accelerator_backend
            )
            amax = tl.maximum(amax, tl.max(tl.abs(rv), axis=0))
        q_scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale), 1e-30 / inv_sqrt_g)
        tl.store(xs_ptr + row, q_scale * inv_sqrt_g)

    for k0 in range(0, flat_dim, block_k):
        offs = k0 + tl.arange(0, block_k)
        km = offs < flat_dim
        xv = tl.load(x_ptr + row_off + offs, mask=km, other=0.0).to(tl.float32)
        rv = rotate_hadamard_groups(xv, block_k, group_size, False, use_warp32, accelerator_backend)
        tl.store(xq_ptr + row_off + offs, round_to_int8(rv / q_scale, accelerator_backend), mask=km)


@triton.jit(do_not_specialize=["total_rows"])
def hc_down_int8_tc_kernel(
    xq_ptr,
    xs_ptr,
    wq_ptr,
    ws_ptr,
    x_hp_ptr,
    winj_dense_ptr,
    winj_q_ptr,
    winj_s_ptr,
    partials_ptr,
    total_rows,
    rank,
    flat_dim,
    n_down,
    sx_hp_row,
    sw_inj_row,
    inject_mode: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Small-batch INT8 Tensor-Core/WMMA Split-K ``down_proj`` (+ optional ``inject_proj``).

    ``inject_mode``: ``0`` = none, ``1`` = dense FP16/BF16 matching ``x.dtype``,
    ``2`` = ConvRot INT8 sharing ``down_weight``'s ``group_size`` and static scale.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)
    flat_i64 = tl.cast(flat_dim, tl.int64)
    total_rows_i64 = tl.cast(total_rows, tl.int64)

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)
    out_base = (pid_k.to(tl.int64) * total_rows_i64 + m_i64[:, None]) * n_down + n_i64[None, :]

    if k_start >= k_end:
        tl.store(
            partials_ptr + out_base,
            tl.zeros((block_m, block_n), dtype=tl.float32),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        return

    if inject_mode == 1 and pid_n * block_n >= rank:
        inj_n = offs_n - rank
        inj_mask = (offs_n >= rank) & n_mask
        sx_i64 = tl.cast(sx_hp_row, tl.int64)
        sw_i64 = tl.cast(sw_inj_row, tl.int64)
        acc_f = tl.zeros((block_m, block_n), dtype=tl.float32)
        for k0 in range(k_start, k_end, block_k):
            offs_k = k0 + tl.arange(0, block_k)
            k_mask = offs_k < k_end
            k_i64 = offs_k.to(tl.int64)
            w_tile = tl.load(
                winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_i64 + k_i64[None, :],
                mask=inj_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            x_tile = tl.load(
                x_hp_ptr + m_i64[:, None] * sx_i64 + k_i64[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc_f = tl.dot(x_tile, tl.trans(w_tile), acc_f, out_dtype=tl.float32)
        tl.store(partials_ptr + out_base, acc_f, mask=m_mask[:, None] & n_mask[None, :])
        return

    if inject_mode == 2:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            winj_q_ptr + (n_i64 - rank) * flat_i64,
            wq_ptr + n_i64 * flat_i64,
        )
        ws_ptrs = tl.where(is_inj, winj_s_ptr + (n_i64 - rank), ws_ptr + n_i64)
    else:
        w_row_ptrs = wq_ptr + n_i64 * flat_i64
        ws_ptrs = ws_ptr + n_i64

    # Prefetch first cold weight tile + scales BEFORE gdc_wait so DRAM overlaps input prep.
    offs_k0 = k_start + tl.arange(0, block_k)
    k_mask0 = offs_k0 < k_end
    k0_i64 = offs_k0.to(tl.int64)
    w0 = tl.load(
        w_row_ptrs[:, None] + k0_i64[None, :],
        mask=n_mask[:, None] & k_mask0[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
    gdc_wait(use_pdl)

    x0 = tl.load(
        xq_ptr + m_i64[:, None] * flat_i64 + k0_i64[None, :],
        mask=m_mask[:, None] & k_mask0[None, :],
        other=0,
    )
    acc_i32 = tl.dot(x0, tl.trans(w0), out_dtype=tl.int32)
    for k0 in range(k_start + block_k, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < k_end
        k_i64 = offs_k.to(tl.int64)
        w_tile = tl.load(
            w_row_ptrs[:, None] + k_i64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        x_tile = tl.load(
            xq_ptr + m_i64[:, None] * flat_i64 + k_i64[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0,
        )
        acc_i32 = tl.dot(x_tile, tl.trans(w_tile), acc_i32, out_dtype=tl.int32)

    xs = tl.load(xs_ptr + m_i64, mask=m_mask, other=0.0)
    res = acc_i32.to(tl.float32) * (xs[:, None] * ws[None, :])
    tl.store(partials_ptr + out_base, res, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["total_rows"])
def hc_reduce_rot_quant_tc_kernel(
    partials_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    up_act_scale_ptr,
    hq_ptr,
    hs_ptr,
    inj_out_ptr,
    total_rows,
    rank,
    num_streams,
    n_down,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    has_static_scale: tl.constexpr,
    split_k: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_r: tl.constexpr,
    block_g: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Reduce Split-K ``down_proj`` partials per row, apply bias + SiLU + ConvRot INT8 quant."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    total_rows_i64 = tl.cast(total_rows, tl.int64)
    rank_i64 = tl.cast(rank, tl.int64)
    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl, 128)

    offs_r = tl.arange(0, block_r)
    r_mask = offs_r < rank
    r_i64 = offs_r.to(tl.int64)
    if split_k * block_r <= 8192:
        offs_sk = tl.arange(0, split_k)
        p = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + r_i64[None, :],
            mask=r_mask[None, :],
            other=0.0,
        )
        h = tl.sum(p, axis=0)
    else:
        chunk_sk: tl.constexpr = 8192 // block_r
        h = tl.zeros((block_r,), dtype=tl.float32)
        for sk0 in tl.static_range(0, split_k, chunk_sk):
            offs_sk = sk0 + tl.arange(0, chunk_sk)
            p = tl.load(
                partials_ptr
                + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
                + r_i64[None, :],
                mask=r_mask[None, :],
                other=0.0,
            )
            h += tl.sum(p, axis=0)
    if has_down_bias:
        h = h + tl.load(down_bias_ptr + r_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h = h * tl.sigmoid(h)
    h = tl.where(r_mask, h, 0.0)

    rot = (
        rotate_hadamard_groups(h, block_r, group_size, False, False, accelerator_backend)
        * inv_sqrt_g
    )
    rot = tl.where(r_mask, rot, 0.0)
    if has_static_scale:
        scale = tl.load(up_act_scale_ptr).to(tl.float32)
        hq = round_to_int8(rot / scale, accelerator_backend)
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
        scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale=reciprocal_scale), 1e-30)
        hq = round_to_int8(rot / scale, accelerator_backend)
    tl.store(hs_ptr + row, scale)
    tl.store(hq_ptr + row * rank_i64 + r_i64, hq, mask=r_mask)

    if has_inj:
        g_offs = tl.arange(0, block_g)
        g_mask = g_offs < num_streams
        g_i64 = g_offs.to(tl.int64)
        offs_sk = tl.arange(0, split_k)
        ip = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + rank
            + g_i64[None, :],
            mask=g_mask[None, :],
            other=0.0,
        )
        inj = tl.sum(ip, axis=0)
        if has_inj_bias:
            inj = inj + tl.load(inj_bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)
        tl.store(
            inj_out_ptr + row * num_streams + g_i64,
            inj.to(inj_out_ptr.dtype.element_ty),
            mask=g_mask,
        )


@triton.jit(do_not_specialize=["total_rows"])
def hc_up_mix_int8_tc_kernel(
    hq_ptr,
    hs_ptr,
    wq_ptr,
    ws_ptr,
    x_ptr,
    up_bias_ptr,
    out_ptr,
    total_rows,
    rank,
    hidden_dim,
    sx_row,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_up_bias: tl.constexpr,
    r_fits: tl.constexpr,
    block_m: tl.constexpr,
    block_h: tl.constexpr,
    block_r: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Packed INT8 Tensor-Core/WMMA ``up_proj`` + ``sigmoid`` gating + stream mean over ``G``."""
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)

    gh: tl.constexpr = block_g * block_h
    offs_gh = tl.arange(0, gh)
    g_idx = offs_gh // block_h
    h_local = offs_gh % block_h
    h_abs = pid_h * block_h + h_local
    gh_mask = (g_idx < num_streams) & (h_abs < hidden_dim)

    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    rank_i64 = tl.cast(rank, tl.int64)
    sx_i64 = tl.cast(sx_row, tl.int64)
    row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)

    # Prefetch first cold up_weight tile + scales + bias BEFORE gdc_wait!
    offs_r0 = tl.arange(0, block_r)
    r_mask0 = offs_r0 < rank
    r0_i64 = offs_r0.to(tl.int64)
    w0 = tl.load(
        wq_ptr + row_ids[:, None] * rank_i64 + r0_i64[None, :],
        mask=gh_mask[:, None] & r_mask0[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0)
    b_vals = (
        tl.load(up_bias_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
        if has_up_bias
        else ws
    )
    gdc_wait(use_pdl)

    h0 = tl.load(
        hq_ptr + m_i64[:, None] * rank_i64 + r0_i64[None, :],
        mask=m_mask[:, None] & r_mask0[None, :],
        other=0,
    )
    hs = tl.load(hs_ptr + m_i64, mask=m_mask, other=0.0)
    acc_i32 = tl.dot(h0, tl.trans(w0), out_dtype=tl.int32)
    if not r_fits:
        for r0 in range(block_r, rank, block_r):
            offs_r = r0 + tl.arange(0, block_r)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            w_q = tl.load(
                wq_ptr + row_ids[:, None] * rank_i64 + r_i64[None, :],
                mask=gh_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            h_q = tl.load(
                hq_ptr + m_i64[:, None] * rank_i64 + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0,
            )
            acc_i32 = tl.dot(h_q, tl.trans(w_q), acc_i32, out_dtype=tl.int32)

    gate = acc_i32.to(tl.float32) * (hs[:, None] * ws[None, :])
    if has_up_bias:
        gate = gate + b_vals[None, :]

    xv = tl.load(
        x_ptr + m_i64[:, None] * sx_i64 + row_ids[None, :],
        mask=m_mask[:, None] & gh_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    prod = tl.where(gh_mask[None, :], tl.sigmoid(gate) * xv, 0.0).reshape(block_m, block_g, block_h)
    mix = tl.sum(prod, axis=1) * (1.0 / num_streams)

    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    tl.store(
        out_ptr + m_i64[:, None] * h_dim_i64 + offs_h.to(tl.int64)[None, :],
        mix.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & h_mask[None, :],
    )


def _prepare_int8_rows_2d(
    x_2d: torch.Tensor,
    group_size: int,
    act_scale: torch.Tensor | None,
    target: AcceleratorTarget,
    *,
    use_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Rotate and quantize contiguous 2-D ``[total_rows, flat_dim]`` rows cleanly for SymInt M.

    Returns ``(x_q, x_scale, prep_uses_pdl)``.
    """
    total_rows, flat_dim = x_2d.shape
    device = x_2d.device
    x_q = torch.empty((total_rows, flat_dim), dtype=torch.int8, device=device)
    x_scale = torch.empty((total_rows,), dtype=torch.float32, device=device)
    flat_int = int(flat_dim)
    act_scale_arg = act_scale if act_scale is not None else x_scale
    inv_sqrt_g = group_size**-0.5
    chunks = fused_preparation_chunks(flat_int)

    with device_context(device):
        if chunks is not None:
            chunk_count, chunk_size = chunks
            default_warps = 8 if target.is_nvidia_cuda else 4
            use_warp32, num_warps, grid_x, opts = warp32_launch_config(
                target,
                total_rows,
                chunk_size,
                group_size,
                default_num_warps=default_warps,
            )
            pdl_opts: dict[str, object] = {"launch_pdl": True} if use_pdl else {}
            hc_prep_int8_rows_kernel[(grid_x,)](
                x_2d,
                act_scale_arg,
                x_q,
                x_scale,
                total_rows,
                flat_int,
                block0=chunk_size,
                block1=chunk_size if chunk_count >= 2 else 0,
                block2=chunk_size if chunk_count >= 3 else 0,
                group_size=group_size,
                inv_sqrt_g=inv_sqrt_g,
                has_static_scale=act_scale is not None,
                accelerator_backend=target.backend,
                use_warp32=use_warp32,
                use_pdl=use_pdl,
                num_warps=num_warps,
                **opts,
                **pdl_opts,
            )
            return x_q, x_scale, use_pdl

        block_k = min(2048, max(group_size, triton.next_power_of_2(flat_int)))
        use_warp32, num_warps, grid_x, opts = warp32_launch_config(
            target,
            total_rows,
            block_k,
            group_size,
            default_num_warps=4,
        )
        hc_prep_int8_streaming_kernel[(grid_x,)](
            x_2d,
            act_scale_arg,
            x_q,
            x_scale,
            total_rows,
            flat_int,
            block_k=block_k,
            group_size=group_size,
            inv_sqrt_g=inv_sqrt_g,
            has_static_scale=act_scale is not None,
            accelerator_backend=target.backend,
            use_warp32=use_warp32,
            num_warps=num_warps,
            **opts,
        )
    return x_q, x_scale, False


def _same_static_scale(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return (a is None and b is None) or (a is not None and a is b)


def _resolve_tc_inject_mode(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    inject_weight: torch.Tensor | None,
) -> tuple[int, bool]:
    """Return ``(inject_mode, external_inj)`` for small-batch INT8 TC/WMMA ``down_proj``."""
    if inject_weight is None:
        return 0, False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        if inject_weight.group_size == down_weight.group_size and _same_static_scale(
            inject_weight.act_per_tensor_scale, down_weight.act_per_tensor_scale
        ):
            return 2, False
        return 0, True
    if (
        x.dtype in (torch.float16, torch.bfloat16)
        and inject_weight.dtype is x.dtype
        and inject_weight.stride(1) == 1
    ):
        return 1, False
    return 0, True


def _hc_prepare_int8_linear_fallback(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Prefill / general fallback using ``F.linear`` and ``hc_gate_mix``."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    flat_dim = num_streams * hidden_dim
    x_flat = x.reshape(*leading_shape, flat_dim)
    with _autocast_disabled(x.device):
        h_low = F.linear(x_flat, down_weight, down_bias)
        if use_silu:
            h_low = F.silu(h_low)
        if h_low.dtype is not x.dtype:
            h_low = h_low.to(x.dtype)
        gate = F.linear(h_low, up_weight, up_bias)
        branch_in = gate_mix_fn(gate, x)
        if inject_weight is None:
            return branch_in
        if isinstance(inject_weight, ConvRotInt8Tensor):
            inject_logits = F.linear(x_flat, inject_weight, inject_bias)
        elif inject_weight.dtype is torch.float32 and x.dtype is not torch.float32:
            inj_f32 = torch.matmul(x_flat.to(torch.float32), inject_weight.transpose(0, 1))
            if inject_bias is not None:
                inj_f32 = inj_f32 + inject_bias.to(torch.float32)
            inject_logits = inj_f32.to(x.dtype)
        elif inject_bias is not None and inject_bias.dtype is torch.float32:
            inj_2d = torch.mm(
                x_flat.reshape(-1, flat_dim),
                inject_weight.transpose(0, 1),
                out_dtype=torch.float32,
            )
            inject_logits = (inj_2d + inject_bias).to(x.dtype).reshape(*leading_shape, num_streams)
        else:
            inject_logits = F.linear(x_flat, inject_weight, inject_bias)
        if inject_logits.dtype is not x.dtype:
            inject_logits = inject_logits.to(x.dtype)
        return branch_in, inject_logits


def _layout_supports_fused_int8(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
) -> bool:
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    if (
        isinstance(num_streams, torch.SymInt)
        or isinstance(hidden_dim, torch.SymInt)
        or isinstance(rank, torch.SymInt)
    ):
        return False
    return (
        1 <= num_streams <= _HC_PREPARE_INT8_MAX_STREAMS
        and hidden_dim > 0
        and 0 < rank <= _HC_PREPARE_INT8_TC_MAX_RANK
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and all(b is None or b.stride(0) == 1 for b in (down_bias, up_bias, inject_bias))
    )


def hc_prepare_int8_triton(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ConvRot INT8 ``hc_prepare`` across ``M=1``, small-batch TC/WMMA, and prefill."""
    leading_shape = x.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    device = x.device
    target = AcceleratorTarget.from_device(device)
    is_dynamic = torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    layout_ok = _layout_supports_fused_int8(
        x,
        down_weight,
        down_bias=down_bias,
        up_bias=up_bias,
        inject_bias=inject_bias,
    )
    if not layout_ok:
        return _hc_prepare_int8_linear_fallback(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            gate_mix_fn=gate_mix_fn,
        )

    # 1. Single-token decode (M=1): NVIDIA SM80+ 3-kernel zero-prep_x dp4a + SM120 PDL.
    is_static_m1 = not isinstance(total_rows, torch.SymInt) and int(total_rows) == 1
    if is_static_m1 and can_launch_hc_prepare_int8_m1_nvidia(
        target, x, down_weight, up_weight, inject_weight=inject_weight
    ):
        return hc_prepare_int8_m1_nvidia(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            target=target,
        )

    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    rank = int(down_weight.shape[0])
    flat_dim = num_streams * hidden_dim

    inject_mode, external_inj = _resolve_tc_inject_mode(x, down_weight, inject_weight)

    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    num_sms = 0 if is_dynamic else device_sm_count(device)
    sched = select_hc_prepare_int8_tc_schedule(
        target,
        num_sms=num_sms,
        total_rows=concrete_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )

    # 2. Large-batch prefill (M > max_fused_rows): delegate to existing ConvRot INT8 GEMMs.
    if concrete_rows is not None and concrete_rows > sched.max_fused_rows:
        return _hc_prepare_int8_linear_fallback(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            gate_mix_fn=gate_mix_fn,
        )

    # 3. Small-batch / dynamic-compile INT8 Tensor-Core/WMMA fused path.
    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    assert sx_row is not None
    x_2d = (
        x.reshape(total_rows, flat_dim)
        if sx_row == flat_dim
        else x.reshape(*leading_shape, flat_dim).contiguous().reshape(total_rows, flat_dim)
    )
    x_q, x_scale, prep_uses_pdl = _prepare_int8_rows_2d(
        x_2d,
        down_weight.group_size,
        down_weight.act_per_tensor_scale,
        target,
        use_pdl=sched.use_pdl,
    )

    partials = torch.empty((sched.split_k, total_rows, n_down), dtype=torch.float32, device=device)
    hq = torch.empty((total_rows, rank), dtype=torch.int8, device=device)
    hs = torch.empty((total_rows,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )

    down_s = down_weight.scale.view(-1)
    up_s = up_weight.scale.view(-1)
    winj_dense_arg = inject_weight if inject_mode == 1 else x
    sw_inj_row = (
        int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0
    )
    winj_q_arg = (
        inject_weight.qdata
        if inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor)
        else down_weight.qdata
    )
    winj_s_arg = (
        inject_weight.scale.view(-1)
        if inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor)
        else down_s
    )
    up_act_arg = (
        up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s
    )
    down_b_arg = down_bias if down_bias is not None else x
    up_b_arg = up_bias if up_bias is not None else x
    inj_b_arg = inject_bias if inject_bias is not None else x

    block_g_up = triton.next_power_of_2(num_streams)
    block_g_inj = max(2, block_g_up)
    down_grid = (
        triton.cdiv(n_down, sched.down_block_n),
        triton.cdiv(total_rows, sched.block_m),
        sched.split_k,
    )
    up_grid = (
        triton.cdiv(hidden_dim, sched.up_block_h),
        triton.cdiv(total_rows, sched.block_m),
    )

    down_pdl_opts: dict[str, object] = {"launch_pdl": True} if prep_uses_pdl else {}
    pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}

    with device_context(device):
        hc_down_int8_tc_kernel[down_grid](
            x_q,
            x_scale,
            down_weight.qdata,
            down_s,
            x,
            winj_dense_arg,
            winj_q_arg,
            winj_s_arg,
            partials,
            total_rows,
            rank,
            flat_dim,
            n_down,
            sx_row,
            sw_inj_row,
            inject_mode=inject_mode,
            split_k=sched.split_k,
            block_m=sched.block_m,
            block_n=sched.down_block_n,
            block_k=sched.down_block_k,
            use_pdl=prep_uses_pdl,
            num_warps=sched.down_num_warps,
            num_stages=sched.down_num_stages,
            **down_pdl_opts,
        )
        hc_reduce_rot_quant_tc_kernel[(total_rows,)](
            partials,
            down_b_arg,
            inj_b_arg,
            up_act_arg,
            hq,
            hs,
            inj_out,
            total_rows,
            rank,
            num_streams,
            n_down,
            use_silu=use_silu,
            has_down_bias=down_bias is not None,
            has_inj=has_fused_inj,
            has_inj_bias=inject_bias is not None,
            has_static_scale=up_weight.act_per_tensor_scale is not None,
            split_k=sched.split_k,
            group_size=up_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
            block_r=sched.reduce_block_r,
            block_g=block_g_inj,
            accelerator_backend=target.backend,
            use_pdl=sched.use_pdl,
            num_warps=sched.reduce_num_warps,
            **pdl_opts,
        )
        hc_up_mix_int8_tc_kernel[up_grid](
            hq,
            hs,
            up_weight.qdata,
            up_s,
            x,
            up_b_arg,
            branch_in,
            total_rows,
            rank,
            hidden_dim,
            sx_row,
            num_streams=num_streams,
            block_g=block_g_up,
            has_up_bias=up_bias is not None,
            r_fits=rank <= sched.up_block_r,
            block_m=sched.block_m,
            block_h=sched.up_block_h,
            block_r=sched.up_block_r,
            use_pdl=sched.use_pdl,
            num_warps=sched.up_num_warps,
            num_stages=sched.up_num_stages,
            **pdl_opts,
        )

    if inject_weight is None:
        return branch_in
    if external_inj:
        x_flat = x.reshape(*leading_shape, flat_dim)
        with _autocast_disabled(device):
            if isinstance(inject_weight, ConvRotInt8Tensor):
                inj_ext = F.linear(x_flat, inject_weight, inject_bias)
            else:
                inj_f32 = torch.matmul(x_flat.to(torch.float32), inject_weight.to(torch.float32).T)
                if inject_bias is not None:
                    inj_f32 = inj_f32 + inject_bias.to(torch.float32)
                inj_ext = inj_f32.to(x.dtype)
        return branch_in, inj_ext
    return branch_in, inj_out


__all__ = [
    "hc_down_int8_tc_kernel",
    "hc_prep_int8_rows_kernel",
    "hc_prep_int8_streaming_kernel",
    "hc_prepare_int8_triton",
    "hc_reduce_rot_quant_tc_kernel",
    "hc_up_mix_int8_tc_kernel",
]
