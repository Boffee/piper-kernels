"""Pure-Triton fused low-rank Hyper-Connections (``hc_prepare``) kernels and launcher."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
import triton
import triton.language as tl

from piper_kernels._rms_norm.triton import _collapse_2d_row_stride
from piper_kernels._triton.primitives import gdc_wait
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import select_hc_prepare_m1_schedule, select_hc_prepare_tc_schedule
from ..reference import _autocast_disabled

_HC_PREPARE_MAX_STREAMS = 8


@triton.jit
def hc_down_m1_kernel(
    x_ptr,
    w_down_ptr,
    w_inj_ptr,
    partials_ptr,
    rank,
    flat_dim,
    n_down,
    sw_down_row,
    sw_inj_row,
    has_inj: tl.constexpr,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Single-token Split-K GEMV for ``down_proj`` (+ optional ``inject_proj``)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)
    sw_dn_i64 = tl.cast(sw_down_row, tl.int64)
    sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)

    if has_inj:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            w_inj_ptr + (n_i64 - rank) * sw_inj_i64,
            w_down_ptr + n_i64 * sw_dn_i64,
        )
    else:
        w_row_ptrs = w_down_ptr + n_i64 * sw_dn_i64

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)

    acc = tl.zeros((block_n, block_k), dtype=tl.float32)
    for k0 in range(k_start, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < flat_dim
        k_i64 = offs_k.to(tl.int64)
        xv = tl.load(x_ptr + k_i64, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            w_row_ptrs[:, None] + k_i64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += wv * xv[None, :]

    res = tl.sum(acc, axis=1)
    tl.store(partials_ptr + pid_k.to(tl.int64) * n_down + n_i64, res, mask=n_mask)


@triton.jit
def _reduce_m1_low_chunk(
    partials_ptr,
    down_bias_ptr,
    r_i64,
    r_mask,
    n_down,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    split_k: tl.constexpr,
    block_r: tl.constexpr,
):
    """Reduce Split-K partials for one ``block_r`` bottleneck slice and apply bias/SiLU."""
    h_low = tl.zeros((block_r,), dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        h_low += tl.load(partials_ptr + sk * n_down + r_i64, mask=r_mask, other=0.0)
    if has_down_bias:
        h_low += tl.load(down_bias_ptr + r_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h_low = h_low * tl.sigmoid(h_low)
    return tl.where(r_mask, h_low, 0.0)


@triton.jit
def _write_m1_inject(
    partials_ptr,
    inj_bias_ptr,
    inj_out_ptr,
    rank,
    n_down,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_inj_bias: tl.constexpr,
    split_k: tl.constexpr,
):
    """Reduce Split-K injection partials and write ``inject_out`` on CTA 0."""
    g_offs = tl.arange(0, block_g)
    g_mask = g_offs < num_streams
    g_i64 = g_offs.to(tl.int64)
    inj_acc = tl.zeros((block_g,), dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        inj_acc += tl.load(partials_ptr + sk * n_down + rank + g_i64, mask=g_mask, other=0.0)
    if has_inj_bias:
        inj_acc += tl.load(inj_bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)
    tl.store(inj_out_ptr + g_i64, inj_acc.to(inj_out_ptr.dtype.element_ty), mask=g_mask)


@triton.jit
def hc_up_mix_m1_kernel(
    partials_ptr,
    w_up_ptr,
    x_ptr,
    down_bias_ptr,
    up_bias_ptr,
    inj_bias_ptr,
    out_ptr,
    inj_out_ptr,
    rank,
    hidden_dim,
    n_down,
    sw_up_row,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_up_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    split_k: tl.constexpr,
    r_fits: tl.constexpr,
    block_h: tl.constexpr,
    block_r: tl.constexpr,
    pdl_wait: tl.constexpr = False,
):
    """Single-token fused partial reduction + activation + ``up_proj`` + ``hc_gate_mix``."""
    pid_h = tl.program_id(0)
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    sw_up_i64 = tl.cast(sw_up_row, tl.int64)

    offs_r = tl.arange(0, block_r)
    r_mask = offs_r < rank
    r_i64 = offs_r.to(tl.int64)
    if pdl_wait and r_fits:
        # Prefetch stream-0 read-only weights and input before waiting on hc_down partials.
        w_tile0 = tl.load(
            w_up_ptr + h_i64[:, None] * sw_up_i64 + r_i64[None, :],
            mask=h_mask[:, None] & r_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        xv0 = tl.load(x_ptr + h_i64, mask=h_mask, other=0.0).to(tl.float32)
    else:
        w_tile0 = tl.zeros((block_h, block_r), dtype=tl.float32)
        xv0 = tl.zeros((block_h,), dtype=tl.float32)
    gdc_wait(pdl_wait)

    if has_inj and pid_h == 0:
        _write_m1_inject(
            partials_ptr,
            inj_bias_ptr,
            inj_out_ptr,
            rank,
            n_down,
            num_streams=num_streams,
            block_g=block_g,
            has_inj_bias=has_inj_bias,
            split_k=split_k,
        )

    mix_acc = tl.zeros((block_h,), dtype=tl.float32)
    if r_fits:
        h_low = _reduce_m1_low_chunk(
            partials_ptr,
            down_bias_ptr,
            r_i64,
            r_mask,
            n_down,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            split_k=split_k,
            block_r=block_r,
        )
        for g in tl.static_range(0, num_streams):
            row_ids = g * h_dim_i64 + h_i64
            if pdl_wait and g == 0:
                w_tile = w_tile0
                xv = xv0
            else:
                w_tile = tl.load(
                    w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
                    mask=h_mask[:, None] & r_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                xv = tl.load(x_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            gate = tl.sum(w_tile * h_low[None, :], axis=1)
            if has_up_bias:
                gate += tl.load(up_bias_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            mix_acc += tl.sigmoid(gate) * xv
    else:
        for g in tl.static_range(0, num_streams):
            row_ids = g * h_dim_i64 + h_i64
            gate = tl.zeros((block_h,), dtype=tl.float32)
            for r0 in range(0, rank, block_r):
                offs_r = r0 + tl.arange(0, block_r)
                r_mask = offs_r < rank
                r_i64 = offs_r.to(tl.int64)
                h_low = _reduce_m1_low_chunk(
                    partials_ptr,
                    down_bias_ptr,
                    r_i64,
                    r_mask,
                    n_down,
                    use_silu=use_silu,
                    has_down_bias=has_down_bias,
                    split_k=split_k,
                    block_r=block_r,
                )
                w_tile = tl.load(
                    w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
                    mask=h_mask[:, None] & r_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                gate += tl.sum(w_tile * h_low[None, :], axis=1)
            if has_up_bias:
                gate += tl.load(up_bias_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            mix_acc += tl.sigmoid(gate) * xv

    mix_acc = mix_acc * (1.0 / num_streams)
    tl.store(out_ptr + h_i64, mix_acc.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["total_rows"])
def hc_down_tc_kernel(
    x_ptr,
    w_down_ptr,
    w_inj_ptr,
    partials_ptr,
    total_rows,
    rank,
    flat_dim,
    n_down,
    sx_row,
    sw_down_row,
    sw_inj_row,
    has_inj: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Small-batch Tensor-Core/WMMA Split-K ``down_proj`` (+ optional ``inject_proj``)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)

    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)
    sx_i64 = tl.cast(sx_row, tl.int64)
    sw_dn_i64 = tl.cast(sw_down_row, tl.int64)
    sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)

    if has_inj:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            w_inj_ptr + (n_i64 - rank) * sw_inj_i64,
            w_down_ptr + n_i64 * sw_dn_i64,
        )
    else:
        w_row_ptrs = w_down_ptr + n_i64 * sw_dn_i64

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k0 in range(k_start, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < flat_dim
        k_i64 = offs_k.to(tl.int64)
        x_tile = tl.load(
            x_ptr + m_i64[:, None] * sx_i64 + k_i64[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_row_ptrs[:, None] + k_i64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x_tile, tl.trans(w_tile), acc, out_dtype=tl.float32)

    total_rows_i64 = tl.cast(total_rows, tl.int64)
    out_base = (pid_k.to(tl.int64) * total_rows_i64 + m_i64[:, None]) * n_down + n_i64[None, :]
    tl.store(partials_ptr + out_base, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _reduce_tc_low_chunk(
    partials_ptr,
    down_bias_ptr,
    row,
    total_rows_i64,
    n_down,
    r_i64,
    r_mask,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
):
    """Reduce Split-K partials for one ``block_n`` rank slice, adding bias and optional SiLU."""
    acc = tl.zeros((block_n,), dtype=tl.float32)
    for sk in range(split_k):
        acc += tl.load(
            partials_ptr + (sk * total_rows_i64 + row) * n_down + r_i64,
            mask=r_mask,
            other=0.0,
        )
    if has_down_bias:
        acc = acc + tl.load(down_bias_ptr + r_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        acc = acc * tl.sigmoid(acc)
    return tl.where(r_mask, acc, 0.0)


@triton.jit
def _reduce_tc_scaled_row(
    partials_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    h_act_ptr,
    h_scale_ptr,
    inj_out_ptr,
    row,
    total_rows_i64,
    rank,
    num_streams,
    n_down,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    r_fits: tl.constexpr,
    block_g: tl.constexpr,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
):
    """Reduce one FP16 token row with dynamic per-row rescaling to prevent FP16 overflow."""
    if r_fits:
        offs_r = tl.arange(0, block_n)
        r_mask = offs_r < rank
        r_i64 = offs_r.to(tl.int64)
        h_val = _reduce_tc_low_chunk(
            partials_ptr,
            down_bias_ptr,
            row,
            total_rows_i64,
            n_down,
            r_i64,
            r_mask,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            split_k=split_k,
            block_n=block_n,
        )
        row_scale = tl.maximum(tl.max(tl.abs(h_val) * (1.0 / 32768.0), axis=0), 1.0)
        tl.store(h_scale_ptr + row, row_scale)
        tl.store(
            h_act_ptr + row * rank + r_i64,
            (h_val / row_scale).to(h_act_ptr.dtype.element_ty),
            mask=r_mask,
        )
    else:
        row_max = tl.full((), 0.0, dtype=tl.float32)
        for r0 in range(0, rank, block_n):
            offs_r = r0 + tl.arange(0, block_n)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            h_val = _reduce_tc_low_chunk(
                partials_ptr,
                down_bias_ptr,
                row,
                total_rows_i64,
                n_down,
                r_i64,
                r_mask,
                use_silu=use_silu,
                has_down_bias=has_down_bias,
                split_k=split_k,
                block_n=block_n,
            )
            row_max = tl.maximum(row_max, tl.max(tl.abs(h_val), axis=0))
        row_scale = tl.maximum(row_max * (1.0 / 32768.0), 1.0)
        tl.store(h_scale_ptr + row, row_scale)
        for r0 in range(0, rank, block_n):
            offs_r = r0 + tl.arange(0, block_n)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            h_val = _reduce_tc_low_chunk(
                partials_ptr,
                down_bias_ptr,
                row,
                total_rows_i64,
                n_down,
                r_i64,
                r_mask,
                use_silu=use_silu,
                has_down_bias=has_down_bias,
                split_k=split_k,
                block_n=block_n,
            )
            tl.store(
                h_act_ptr + row * rank + r_i64,
                (h_val / row_scale).to(h_act_ptr.dtype.element_ty),
                mask=r_mask,
            )
    if has_inj:
        g_offs = tl.arange(0, block_g)
        g_mask = g_offs < num_streams
        g_i64 = g_offs.to(tl.int64)
        inj_val = tl.zeros((block_g,), dtype=tl.float32)
        for sk in range(split_k):
            inj_val += tl.load(
                partials_ptr + (sk * total_rows_i64 + row) * n_down + rank + g_i64,
                mask=g_mask,
                other=0.0,
            )
        if has_inj_bias:
            inj_val = inj_val + tl.load(inj_bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)
        tl.store(
            inj_out_ptr + row * num_streams + g_i64,
            inj_val.to(inj_out_ptr.dtype.element_ty),
            mask=g_mask,
        )


@triton.jit(do_not_specialize=["total_rows"])
def hc_reduce_act_kernel(
    partials_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    h_act_ptr,
    h_scale_ptr,
    inj_out_ptr,
    total_rows,
    rank,
    num_streams,
    n_down,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    has_h_scale: tl.constexpr,
    r_fits: tl.constexpr,
    block_g: tl.constexpr,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
):
    """Reduce Split-K ``down_proj`` partials, apply bias + activation, and emit ``inject``.

    When ``has_h_scale`` is enabled (FP16 path), rescales each token's bottleneck row by
    ``max(max(|h|) / 32768, 1.0)`` into ``h_scale_ptr`` so finite FP32 values above 65,504
    never overflow FP16 before ``up_proj``.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    total_rows_i64 = tl.cast(total_rows, tl.int64)

    if has_h_scale:
        _reduce_tc_scaled_row(
            partials_ptr,
            down_bias_ptr,
            inj_bias_ptr,
            h_act_ptr,
            h_scale_ptr,
            inj_out_ptr,
            row,
            total_rows_i64,
            rank,
            num_streams,
            n_down,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            has_inj=has_inj,
            has_inj_bias=has_inj_bias,
            r_fits=r_fits,
            block_g=block_g,
            split_k=split_k,
            block_n=block_n,
        )
        return

    pid_n = tl.program_id(1)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)

    acc = tl.zeros((block_n,), dtype=tl.float32)
    for sk in range(split_k):
        acc += tl.load(
            partials_ptr + (sk * total_rows_i64 + row) * n_down + n_i64,
            mask=n_mask,
            other=0.0,
        )

    is_r = offs_n < rank
    h_val = acc
    if has_down_bias:
        h_val = h_val + tl.load(down_bias_ptr + n_i64, mask=is_r, other=0.0).to(tl.float32)
    if use_silu:
        h_val = h_val * tl.sigmoid(h_val)
    tl.store(h_act_ptr + row * rank + n_i64, h_val.to(h_act_ptr.dtype.element_ty), mask=is_r)

    if has_inj:
        is_inj = (offs_n >= rank) & n_mask
        inj_idx = n_i64 - rank
        inj_val = acc
        if has_inj_bias:
            inj_val = inj_val + tl.load(inj_bias_ptr + inj_idx, mask=is_inj, other=0.0).to(
                tl.float32
            )
        tl.store(
            inj_out_ptr + row * num_streams + inj_idx,
            inj_val.to(inj_out_ptr.dtype.element_ty),
            mask=is_inj,
        )


@triton.jit(do_not_specialize=["total_rows"])
def hc_up_mix_packed_tc_kernel(
    h_act_ptr,
    h_scale_ptr,
    w_up_ptr,
    x_ptr,
    up_bias_ptr,
    out_ptr,
    total_rows,
    rank,
    hidden_dim,
    sx_row,
    sw_up_row,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_h_scale: tl.constexpr,
    has_up_bias: tl.constexpr,
    r_fits: tl.constexpr,
    block_m: tl.constexpr,
    block_h: tl.constexpr,
    block_r: tl.constexpr,
):
    """Packed Tensor-Core/WMMA ``up_proj`` + ``sigmoid`` gating + stream mean over ``G``."""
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
    sw_up_i64 = tl.cast(sw_up_row, tl.int64)
    row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)

    if r_fits:
        offs_r = tl.arange(0, block_r)
        r_mask = offs_r < rank
        r_i64 = offs_r.to(tl.int64)
        h_act = tl.load(
            h_act_ptr + m_i64[:, None] * rank_i64 + r_i64[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
            mask=gh_mask[:, None] & r_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        gate = tl.dot(h_act, tl.trans(w_tile), out_dtype=tl.float32)
    else:
        gate = tl.zeros((block_m, gh), dtype=tl.float32)
        for r0 in range(0, rank, block_r):
            offs_r = r0 + tl.arange(0, block_r)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            h_act = tl.load(
                h_act_ptr + m_i64[:, None] * rank_i64 + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            w_tile = tl.load(
                w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
                mask=gh_mask[:, None] & r_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            gate = tl.dot(h_act, tl.trans(w_tile), gate, out_dtype=tl.float32)

    if has_h_scale:
        h_scale = tl.load(h_scale_ptr + m_i64, mask=m_mask, other=1.0)
        gate = gate * h_scale[:, None]

    if has_up_bias:
        b_vals = tl.load(up_bias_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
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


def can_launch_hc_prepare(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
) -> bool:
    """Return whether the fused Triton ``hc_prepare`` path can launch zero-copy."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    static_ok = (
        not isinstance(num_streams, torch.SymInt)
        and not isinstance(hidden_dim, torch.SymInt)
        and not isinstance(rank, torch.SymInt)
        and 1 <= num_streams <= _HC_PREPARE_MAX_STREAMS
        and hidden_dim > 0
        and rank > 0
    )
    layout_ok = (
        static_ok
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and down_weight.stride(1) == 1
        and up_weight.stride(1) == 1
        and (inject_weight is None or inject_weight.stride(1) == 1)
        and _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and all(b is None or b.stride(0) == 1 for b in (down_bias, up_bias, inject_bias))
    )
    if not layout_ok:
        return False

    leading_shape = x.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    is_m1 = (not torch.compiler.is_compiling()) and (
        not isinstance(total_rows, torch.SymInt) and total_rows == 1
    )
    if is_m1:
        # M=1 vector GEMV accumulates in FP32 and supports FP16/BF16/FP32 and mixed FP32 weights,
        # provided down_weight and inject_weight share one pointer dtype for tl.where selection.
        return inject_weight is None or inject_weight.dtype is down_weight.dtype
    # Small-batch Tensor-Core/WMMA path requires uniform FP16/BF16 weights matching x.dtype.
    return (
        x.dtype in (torch.float16, torch.bfloat16)
        and down_weight.dtype is x.dtype
        and up_weight.dtype is x.dtype
        and (inject_weight is None or inject_weight.dtype is x.dtype)
    )


def _linear_bf16_or_fp32_bias(
    x_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``x_flat @ weight^T + bias``, staying in FP32 when ``bias`` is FP32."""
    if bias is not None and bias.dtype is torch.float32:
        out_2d = torch.mm(
            x_flat.reshape(-1, x_flat.shape[-1]),
            weight.transpose(0, 1),
            out_dtype=torch.float32,
        )
        return (out_2d + bias).reshape(*x_flat.shape[:-1], weight.shape[0])
    return F.linear(x_flat, weight, bias)


def _hc_prepare_blas_prefill(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute-bound prefill path delegating GEMMs to BLAS and mixing via ``hc_gate_mix``."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    flat_dim = num_streams * hidden_dim
    with _autocast_disabled(x.device):
        if x.dtype is torch.float16:
            # Keep FP16 bottleneck & gate outputs in FP32 via out_dtype=float32 and per-row
            # dynamic rescaling so values > 65,504 never overflow before up_proj / sigmoid.
            x_2d = x.reshape(-1, flat_dim)
            h_low = torch.mm(x_2d, down_weight.transpose(0, 1), out_dtype=torch.float32)
            if down_bias is not None:
                h_low = h_low + down_bias.to(torch.float32)
            if use_silu:
                h_low = F.silu(h_low)
            h_scale = torch.clamp(h_low.abs().amax(dim=-1, keepdim=True) * (1.0 / 32768.0), min=1.0)
            h_scaled = (h_low / h_scale).to(torch.float16)
            gate = torch.mm(h_scaled, up_weight.transpose(0, 1), out_dtype=torch.float32) * h_scale
            if up_bias is not None:
                gate = gate + up_bias.to(torch.float32)
            branch_in = gate_mix_fn(gate.reshape(*leading_shape, flat_dim), x)
            if inject_weight is None:
                return branch_in
            inject_logits = torch.mm(x_2d, inject_weight.transpose(0, 1), out_dtype=torch.float32)
            if inject_bias is not None:
                inject_logits = inject_logits + inject_bias.to(torch.float32)
            return branch_in, inject_logits.to(x.dtype).reshape(*leading_shape, num_streams)

        x_flat = x.reshape(*leading_shape, flat_dim)
        h_low = _linear_bf16_or_fp32_bias(x_flat, down_weight, down_bias)
        if use_silu:
            h_low = F.silu(h_low)
        if h_low.dtype is not x.dtype:
            h_low = h_low.to(x.dtype)
        gate = _linear_bf16_or_fp32_bias(h_low, up_weight, up_bias)
        branch_in = gate_mix_fn(gate, x)
        if inject_weight is None:
            return branch_in
        inject_logits = _linear_bf16_or_fp32_bias(x_flat, inject_weight, inject_bias)
        if inject_logits.dtype is not x.dtype:
            inject_logits = inject_logits.to(x.dtype)
        return branch_in, inject_logits


def hc_prepare_triton(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    use_silu: bool,
    gate_mix_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton ``hc_prepare`` across decode, MTP, and prefill."""
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    rank = int(down_weight.shape[0])
    flat_dim = num_streams * hidden_dim
    has_inj = inject_weight is not None
    n_down = rank + (num_streams if has_inj else 0)
    leading_shape = x.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    assert sx_row is not None

    device = x.device
    target = AcceleratorTarget.from_device(device)
    is_dynamic = torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt)
    # Avoid mutating _SM_COUNT_CACHE during Dynamo tracing (which would add a cold-miss guard).
    num_sms = 0 if is_dynamic else device_sm_count(device)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    block_g = triton.next_power_of_2(num_streams)
    w_inj_arg = inject_weight if inject_weight is not None else down_weight
    sw_inj_row = inject_weight.stride(0) if inject_weight is not None else down_weight.stride(0)
    down_b_arg = down_bias if down_bias is not None else x
    up_b_arg = up_bias if up_bias is not None else x
    inj_b_arg = inject_bias if inject_bias is not None else x

    # 1. Single-token decode (M=1): 2-kernel zero-SMEM GEMV + fused up_proj/gate_mix.
    if concrete_rows == 1:
        sched_m1 = select_hc_prepare_m1_schedule(
            target,
            num_sms=num_sms,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=n_down,
        )
        partials = torch.empty((sched_m1.split_k, n_down), dtype=torch.float32, device=device)
        branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
        inject_out = (
            torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
            if has_inj
            else branch_in
        )
        grid_down = (triton.cdiv(n_down, sched_m1.down_block_n), sched_m1.split_k)
        grid_up = (triton.cdiv(hidden_dim, sched_m1.up_block_h),)
        with device_context(device):
            hc_down_m1_kernel[grid_down](
                x,
                down_weight,
                w_inj_arg,
                partials,
                rank,
                flat_dim,
                n_down,
                down_weight.stride(0),
                sw_inj_row,
                has_inj=has_inj,
                split_k=sched_m1.split_k,
                block_n=sched_m1.down_block_n,
                block_k=sched_m1.down_block_k,
                num_warps=sched_m1.down_num_warps,
                num_stages=sched_m1.down_num_stages,
            )
            r_fits = rank <= sched_m1.up_block_r
            use_pdl = target.supports_pdl and r_fits
            up_pdl_opts: dict[str, object] = {"launch_pdl": True} if use_pdl else {}
            hc_up_mix_m1_kernel[grid_up](
                partials,
                up_weight,
                x,
                down_b_arg,
                up_b_arg,
                inj_b_arg,
                branch_in,
                inject_out,
                rank,
                hidden_dim,
                n_down,
                up_weight.stride(0),
                num_streams=num_streams,
                block_g=block_g,
                use_silu=use_silu,
                has_down_bias=down_bias is not None,
                has_up_bias=up_bias is not None,
                has_inj=has_inj,
                has_inj_bias=inject_bias is not None,
                split_k=sched_m1.split_k,
                r_fits=r_fits,
                block_h=sched_m1.up_block_h,
                block_r=sched_m1.up_block_r,
                pdl_wait=use_pdl,
                num_warps=sched_m1.up_num_warps,
                num_stages=sched_m1.up_num_stages,
                **up_pdl_opts,
            )
        return (branch_in, inject_out) if has_inj else branch_in

    sched_tc = select_hc_prepare_tc_schedule(
        target,
        num_sms=num_sms,
        total_rows=concrete_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )

    # 2. Compute-bound prefill (M > max_fused_rows): BLAS GEMMs + fused hc_gate_mix.
    if concrete_rows is not None and concrete_rows > sched_tc.max_fused_rows:
        return _hc_prepare_blas_prefill(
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

    # 3. Small-batch / MTP / dynamic torch.compile: 3-kernel packed Tensor-Core/WMMA path.
    has_h_scale = x.dtype is torch.float16
    partials = torch.empty(
        (sched_tc.split_k, total_rows, n_down), dtype=torch.float32, device=device
    )
    h_act = torch.empty((total_rows, rank), dtype=x.dtype, device=device)
    h_scale = (
        torch.empty((total_rows,), dtype=torch.float32, device=device) if has_h_scale else partials
    )
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inject_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_inj
        else branch_in
    )

    grid_down = (
        triton.cdiv(n_down, sched_tc.down_block_n),
        triton.cdiv(total_rows, sched_tc.block_m),
        sched_tc.split_k,
    )
    grid_red = (
        (total_rows,) if has_h_scale else (total_rows, triton.cdiv(n_down, sched_tc.reduce_block_n))
    )
    grid_up = (
        triton.cdiv(hidden_dim, sched_tc.up_block_h),
        triton.cdiv(total_rows, sched_tc.block_m),
    )

    with device_context(device):
        hc_down_tc_kernel[grid_down](
            x,
            down_weight,
            w_inj_arg,
            partials,
            total_rows,
            rank,
            flat_dim,
            n_down,
            sx_row,
            down_weight.stride(0),
            sw_inj_row,
            has_inj=has_inj,
            split_k=sched_tc.split_k,
            block_m=sched_tc.block_m,
            block_n=sched_tc.down_block_n,
            block_k=sched_tc.down_block_k,
            num_warps=sched_tc.down_num_warps,
            num_stages=sched_tc.down_num_stages,
        )
        hc_reduce_act_kernel[grid_red](
            partials,
            down_b_arg,
            inj_b_arg,
            h_act,
            h_scale,
            inject_out,
            total_rows,
            rank,
            num_streams,
            n_down,
            use_silu=use_silu,
            has_down_bias=down_bias is not None,
            has_inj=has_inj,
            has_inj_bias=inject_bias is not None,
            has_h_scale=has_h_scale,
            r_fits=(rank <= sched_tc.reduce_block_n) if has_h_scale else True,
            block_g=max(2, block_g) if has_h_scale else 2,
            split_k=sched_tc.split_k,
            block_n=sched_tc.reduce_block_n,
            num_warps=sched_tc.reduce_num_warps,
        )
        hc_up_mix_packed_tc_kernel[grid_up](
            h_act,
            h_scale,
            up_weight,
            x,
            up_b_arg,
            branch_in,
            total_rows,
            rank,
            hidden_dim,
            sx_row,
            up_weight.stride(0),
            num_streams=num_streams,
            block_g=block_g,
            has_h_scale=has_h_scale,
            has_up_bias=up_bias is not None,
            r_fits=rank <= sched_tc.up_block_r,
            block_m=sched_tc.block_m,
            block_h=sched_tc.up_block_h,
            block_r=sched_tc.up_block_r,
            num_warps=sched_tc.up_num_warps,
            num_stages=sched_tc.up_num_stages,
        )
    return (branch_in, inject_out) if has_inj else branch_in


__all__ = [
    "can_launch_hc_prepare",
    "hc_down_m1_kernel",
    "hc_down_tc_kernel",
    "hc_prepare_triton",
    "hc_reduce_act_kernel",
    "hc_up_mix_m1_kernel",
    "hc_up_mix_packed_tc_kernel",
]
