"""Shared ConvRot INT8 ``hc_prepare`` kernels and unified host orchestration."""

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

from piper_kernels._rms_norm.reference import ResidualScaleMode
from piper_kernels._rms_norm.triton import (
    _apply_rms_scale_and_gate,
    _collapse_1d_elem_stride,
    _collapse_2d_row_stride,
    _load_with_optional_residual,
)
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels._triton.warp32 import rdna4_wave32_grid_x, warp32_launch_config
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from .._amd.hc_prepare_int8 import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from .._nvidia.hc_prepare_int8 import (
    hc_down_int8_m1_kernel,
    hc_up_mix_int8_m1_kernel,
)
from ..policy import select_hc_prepare_int8_m1_schedule, select_hc_prepare_int8_tc_schedule
from ..reference import _autocast_disabled

_HC_PREPARE_INT8_MAX_STREAMS = 8
_HC_PREPARE_INT8_MAX_RANK = 1024


@triton.jit
def _load_rot_chunk(
    x_ptr,
    row_off,
    flat_dim,
    start: tl.constexpr,
    block_size: tl.constexpr,
    group_size: tl.constexpr,
    use_warp32: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    offs = start + tl.arange(0, block_size)
    mask = offs < flat_dim
    xv = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
    rv = rotate_hadamard_groups(xv, block_size, group_size, False, use_warp32, accelerator_backend)
    return offs, mask, rv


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

    offs0, m0, r0 = _load_rot_chunk(
        x_ptr, row_off, flat_dim, 0, block0, group_size, use_warp32, accelerator_backend
    )
    if has_static_scale:
        scale = tl.load(act_scale_ptr).to(tl.float32)
        tl.store(xs_ptr + row, scale)
        q_scale = scale / inv_sqrt_g
        tl.store(
            xq_ptr + row_off + offs0, round_to_int8(r0 / q_scale, accelerator_backend), mask=m0
        )
        if block1 > 0:
            offs1, m1, r1 = _load_rot_chunk(
                x_ptr,
                row_off,
                flat_dim,
                block0,
                block1,
                group_size,
                use_warp32,
                accelerator_backend,
            )
            tl.store(
                xq_ptr + row_off + offs1, round_to_int8(r1 / q_scale, accelerator_backend), mask=m1
            )
        if block2 > 0:
            offs2, m2, r2 = _load_rot_chunk(
                x_ptr,
                row_off,
                flat_dim,
                block0 + block1,
                block2,
                group_size,
                use_warp32,
                accelerator_backend,
            )
            tl.store(
                xq_ptr + row_off + offs2, round_to_int8(r2 / q_scale, accelerator_backend), mask=m2
            )
        return

    amax = tl.max(tl.abs(r0), axis=0)
    if block1 > 0:
        offs1, m1, r1 = _load_rot_chunk(
            x_ptr, row_off, flat_dim, block0, block1, group_size, use_warp32, accelerator_backend
        )
        amax = tl.maximum(amax, tl.max(tl.abs(r1), axis=0))
    if block2 > 0:
        offs2, m2, r2 = _load_rot_chunk(
            x_ptr,
            row_off,
            flat_dim,
            block0 + block1,
            block2,
            group_size,
            use_warp32,
            accelerator_backend,
        )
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
def hc_prep_int8_streams_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    aux_ptr,
    aux_gate_ptr,
    nw_ptr,
    act_scale_ptr,
    y_norm_ptr,
    xq_ptr,
    xs_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sr_row,
    srs_row,
    saux_row,
    sag_row,
    snw_group,
    snw_d,
    eps,
    weight_offset,
    block_h: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    is_grouped_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    write_y_norm: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_warp32: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Per-stream fused residual combine + RMSNorm + ConvRot H4 + INT8 quant with SM12x PDL."""
    gdc_launch_dependents(use_pdl, 64)
    pid = tl.program_id(0).to(tl.int64)
    total_streams = tl.cast(total_rows, tl.int64) * num_streams
    if pid >= total_streams:
        return
    tok_idx = pid // num_streams
    g_idx = pid % num_streams
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)

    x_row_off = (tok_idx if has_residual_scale else pid) * tl.cast(sx_row, tl.int64)
    r_row_off = pid * tl.cast(sr_row, tl.int64)
    aux_row_off = (tok_idx if has_residual_scale else pid) * tl.cast(saux_row, tl.int64)
    w_group_off = (
        g_idx * tl.cast(snw_group, tl.int64)
        if (has_norm_weight and is_grouped_norm_weight)
        else tl.cast(0, tl.int64)
    )
    if has_residual_scale:
        rs_val = tl.load(res_scale_ptr + pid * tl.cast(srs_row, tl.int64)).to(tl.float32)
        if res_scale_hc_sigmoid:
            rs_val = 2.0 * tl.sigmoid(rs_val / tl.cast(num_streams, tl.float32))
    else:
        rs_val = 1.0
    if has_residual_aux and has_residual_aux_gate:
        ag_idx = tok_idx if has_residual_scale else pid
        ag_val = tl.load(aux_gate_ptr + ag_idx * tl.cast(sag_row, tl.int64)).to(tl.float32)
    else:
        ag_val = 0.0

    offs_h = tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < hidden_dim
    x_val = _load_with_optional_residual(
        x_ptr,
        res_ptr,
        aux_ptr,
        x_row_off,
        r_row_off,
        aux_row_off,
        rs_val,
        ag_val,
        offs_h,
        h_mask,
        has_residual,
        has_residual_scale,
        has_residual_aux,
        has_residual_aux_gate,
    )
    if has_norm:
        inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
        x_val = _apply_rms_scale_and_gate(
            x_val * inv_rms,
            nw_ptr,
            w_group_off,
            nw_ptr,
            0,
            offs_h,
            tl.cast(snw_d, tl.int64),
            h_mask,
            weight_offset,
            has_norm_weight,
            has_norm_weight_offset,
            False,
            False,
        )
        if write_y_norm:
            y_out = x_val.to(y_norm_ptr.dtype.element_ty)
            tl.store(y_norm_ptr + pid * h_dim_i64 + offs_h, y_out, mask=h_mask)
            x_val = y_out.to(tl.float32)

    rot = rotate_hadamard_groups(x_val, block_h, group_size, False, use_warp32, accelerator_backend)
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    if has_static_scale:
        scale = tl.load(act_scale_ptr).to(tl.float32)
        tl.store(xs_ptr + pid, scale)
        q_scale = scale / inv_sqrt_g
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        q_scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale), 1e-30 / inv_sqrt_g)
        tl.store(xs_ptr + pid, q_scale * inv_sqrt_g)
    tl.store(
        xq_ptr + pid * h_dim_i64 + offs_h,
        round_to_int8(rot / q_scale, accelerator_backend),
        mask=h_mask,
    )


@triton.jit
def _hc_down_dense_inj_accum(
    winj_dense_ptr,
    x_hp_ptr,
    inj_n,
    inj_mask,
    m_i64,
    m_mask,
    sx_i64,
    sw_i64,
    k_start,
    k_end,
    block_k: tl.constexpr,
    one_shot: tl.constexpr,
    use_pdl: tl.constexpr,
):
    # Prefetch first cold dense inject weight tile BEFORE gdc_wait so DRAM overlaps Stage 1
    # (which writes x_hp_ptr when residual or RMSNorm prologue is fused).
    offs_k0 = k_start + tl.arange(0, block_k)
    k_mask0 = offs_k0 < k_end
    k0_i64 = offs_k0.to(tl.int64)
    w0 = tl.load(
        winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_i64 + k0_i64[None, :],
        mask=inj_mask[:, None] & k_mask0[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gdc_wait(use_pdl)
    x0 = tl.load(
        x_hp_ptr + m_i64[:, None] * sx_i64 + k0_i64[None, :],
        mask=m_mask[:, None] & k_mask0[None, :],
        other=0.0,
    )
    acc_f = tl.dot(x0, tl.trans(w0), out_dtype=tl.float32)
    if not one_shot:
        for k0 in range(k_start + block_k, k_end, block_k):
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
    return acc_f


@triton.jit
def _hc_down_int8_tc_quant_accum(
    xq_ptr,
    xs_ptr,
    w_row_ptrs,
    ws,
    x0,
    w0,
    m_i64,
    m_mask,
    n_mask,
    flat_i64,
    k_start,
    k_end,
    block_k: tl.constexpr,
    num_streams: tl.constexpr,
    hidden_dim: tl.constexpr,
    per_stream_scale: tl.constexpr,
    single_stream_split: tl.constexpr,
    one_shot: tl.constexpr,
):
    if per_stream_scale and not single_stream_split:
        g0 = k_start // hidden_dim
        xs0 = tl.load(xs_ptr + m_i64 * num_streams + g0, mask=m_mask, other=0.0)
        acc_f = tl.dot(x0, tl.trans(w0), out_dtype=tl.int32).to(tl.float32) * xs0[:, None]
        if not one_shot:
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
                gk = k0 // hidden_dim
                xsk = tl.load(xs_ptr + m_i64 * num_streams + gk, mask=m_mask, other=0.0)
                acc_f = (
                    acc_f
                    + tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32).to(tl.float32)
                    * xsk[:, None]
                )
        return acc_f * ws[None, :]

    acc_i32 = tl.dot(x0, tl.trans(w0), out_dtype=tl.int32)
    if not one_shot:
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
    if per_stream_scale:
        g0 = k_start // hidden_dim
        xs = tl.load(xs_ptr + m_i64 * num_streams + g0, mask=m_mask, other=0.0)
    else:
        xs = tl.load(xs_ptr + m_i64, mask=m_mask, other=0.0)
    return acc_i32.to(tl.float32) * (xs[:, None] * ws[None, :])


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
    num_streams: tl.constexpr = 1,
    hidden_dim: tl.constexpr = 0,
    per_stream_scale: tl.constexpr = False,
    single_stream_split: tl.constexpr = True,
    one_shot: tl.constexpr = False,
):
    """Small-batch INT8 Tensor-Core/WMMA Split-K ``down_proj`` (+ optional ``inject_proj``)."""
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
        acc_f = _hc_down_dense_inj_accum(
            winj_dense_ptr,
            x_hp_ptr,
            offs_n - rank,
            (offs_n >= rank) & n_mask,
            m_i64,
            m_mask,
            tl.cast(sx_hp_row, tl.int64),
            tl.cast(sw_inj_row, tl.int64),
            k_start,
            k_end,
            block_k,
            one_shot,
            use_pdl,
        )
        tl.store(partials_ptr + out_base, acc_f, mask=m_mask[:, None] & n_mask[None, :])
        return

    if inject_mode == 2:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj, winj_q_ptr + (n_i64 - rank) * flat_i64, wq_ptr + n_i64 * flat_i64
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
    res = _hc_down_int8_tc_quant_accum(
        xq_ptr,
        xs_ptr,
        w_row_ptrs,
        ws,
        x0,
        w0,
        m_i64,
        m_mask,
        n_mask,
        flat_i64,
        k_start,
        k_end,
        block_k,
        num_streams,
        hidden_dim,
        per_stream_scale,
        single_stream_split,
        one_shot,
    )
    tl.store(partials_ptr + out_base, res, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["total_rows"])
def hc_reduce_rot_quant_kernel(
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
    active_split_k,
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
    """Unified Split-K reduction + bias + SiLU + ConvRot INT8 quant for ``M=1`` and ``M=2..128``."""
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
        sk_mask = offs_sk < active_split_k
        p = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + r_i64[None, :],
            mask=sk_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        h = tl.sum(p, axis=0)
    else:
        chunk_sk: tl.constexpr = 8192 // block_r
        h = tl.zeros((block_r,), dtype=tl.float32)
        for sk0 in tl.static_range(0, split_k, chunk_sk):
            offs_sk = sk0 + tl.arange(0, chunk_sk)
            sk_mask = offs_sk < active_split_k
            p = tl.load(
                partials_ptr
                + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
                + r_i64[None, :],
                mask=sk_mask[:, None] & r_mask[None, :],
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
        sk_mask = offs_sk < active_split_k
        ip = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + rank
            + g_i64[None, :],
            mask=sk_mask[:, None] & g_mask[None, :],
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


def _same_static_scale(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return (a is None and b is None) or (a is not None and a is b)


def _resolve_inject_mode(
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    inject_weight: torch.Tensor | None,
    *,
    allow_fp32_dense: bool,
) -> tuple[int, bool]:
    """Return ``(inject_mode, external_inj)``: 0=none, 1=dense fused, 2=ConvRot INT8 fused."""
    if inject_weight is None:
        return 0, False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        if inject_weight.group_size == down_weight.group_size and _same_static_scale(
            inject_weight.act_per_tensor_scale, down_weight.act_per_tensor_scale
        ):
            return 2, False
        return 0, True
    dense_dtype_ok = allow_fp32_dense or (
        x.dtype in (torch.float16, torch.bfloat16) and inject_weight.dtype is x.dtype
    )
    if dense_dtype_ok and inject_weight.stride(1) == 1:
        return 1, False
    return 0, True


def _compute_external_inject(
    x_flat: torch.Tensor,
    inject_weight: torch.Tensor,
    inject_bias: torch.Tensor | None,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    num_streams: int | torch.SymInt,
) -> torch.Tensor:
    """Single shared fallback for unfused ``inject_weight`` (quantized, FP32, or strided)."""
    with _autocast_disabled(x_flat.device):
        if isinstance(inject_weight, ConvRotInt8Tensor):
            out = F.linear(x_flat, inject_weight, inject_bias)
        elif inject_weight.dtype is torch.float32 and x_flat.dtype is not torch.float32:
            out = torch.matmul(x_flat.to(torch.float32), inject_weight.transpose(0, 1))
            if inject_bias is not None:
                out = out + inject_bias.to(torch.float32)
        elif inject_bias is not None and inject_bias.dtype is torch.float32:
            flat_dim = x_flat.shape[-1]
            out_2d = torch.mm(
                x_flat.reshape(-1, flat_dim),
                inject_weight.transpose(0, 1),
                out_dtype=torch.float32,
            )
            out = (out_2d + inject_bias).reshape(*leading_shape, num_streams)
        else:
            out = F.linear(x_flat, inject_weight, inject_bias)
        return out if out.dtype is x_flat.dtype else out.to(x_flat.dtype)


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
        if x.dtype is torch.float16:
            down_f32 = ConvRotInt8Tensor.from_quantized(
                down_weight.qdata,
                down_weight.scale,
                group_size=down_weight.group_size,
                logical_dtype=torch.float32,
                act_per_tensor_scale=down_weight.act_per_tensor_scale,
            )
            up_f32 = ConvRotInt8Tensor.from_quantized(
                up_weight.qdata,
                up_weight.scale,
                group_size=up_weight.group_size,
                logical_dtype=torch.float32,
                act_per_tensor_scale=up_weight.act_per_tensor_scale,
            )
            x_f32 = x.to(torch.float32)
            h_low = F.linear(
                x_f32.reshape(*leading_shape, flat_dim),
                down_f32,
                None if down_bias is None else down_bias.to(torch.float32),
            )
            if use_silu:
                h_low = F.silu(h_low)
            gate = F.linear(h_low, up_f32, None if up_bias is None else up_bias.to(torch.float32))
            branch_in = gate_mix_fn(gate, x_f32).to(torch.float16)
        else:
            h_low = F.linear(x_flat, down_weight, down_bias)
            if use_silu:
                h_low = F.silu(h_low)
            if h_low.dtype is not x.dtype:
                h_low = h_low.to(x.dtype)
            gate = F.linear(h_low, up_weight, up_bias)
            branch_in = gate_mix_fn(gate, x)
    if inject_weight is None:
        return branch_in
    inject_logits = _compute_external_inject(
        x_flat, inject_weight, inject_bias, leading_shape=leading_shape, num_streams=num_streams
    )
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
        and 0 < rank <= _HC_PREPARE_INT8_MAX_RANK
        and fused_preparation_chunks(num_streams * hidden_dim) is not None
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and all(b is None or b.stride(0) == 1 for b in (down_bias, up_bias, inject_bias))
    )


def _finalize_inject_output(
    x: torch.Tensor,
    branch_in: torch.Tensor,
    inj_out: torch.Tensor,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    *,
    external_inj: bool,
    leading_shape: tuple[int | torch.SymInt, ...],
    num_streams: int,
    flat_dim: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if inject_weight is None:
        return branch_in
    if external_inj:
        return branch_in, _compute_external_inject(
            x.reshape(*leading_shape, flat_dim),
            inject_weight,
            inject_bias,
            leading_shape=leading_shape,
            num_streams=num_streams,
        )
    return branch_in, inj_out


def _weights_aligned(align_bytes: int, *tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return all(
            not isinstance(offset := t.storage_offset(), torch.SymInt) and offset % align_bytes == 0
            for t in tensors
        )
    return all(
        t.data_ptr() % align_bytes == 0 and t.storage_offset() % align_bytes == 0 for t in tensors
    )


def _can_launch_m1(
    target: AcceleratorTarget,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    inject_weight: torch.Tensor | None,
) -> bool:
    """Return whether the vendor ``M=1`` ConvRot INT8 fast path can run (layout already checked)."""
    if target.is_nvidia_cuda and target.cuda_capability_at_least(8):
        align_bytes = 4
    elif target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        align_bytes = 8
    else:
        return False
    if not _weights_aligned(align_bytes, down_weight.qdata, up_weight.qdata):
        return False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        return _weights_aligned(align_bytes, inject_weight.qdata)
    return inject_weight is None or inject_weight.stride(1) == 1


def _launch_m1(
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
    """Launch NVIDIA SM80+ (3-kernel dp4a+PDL) or AMD RDNA4 (2-kernel v_dot4) ``M=1`` path."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
    rank, flat_dim = int(down_weight.shape[0]), num_streams * hidden_dim
    device = x.device
    inject_mode, external_inj = _resolve_inject_mode(
        x, down_weight, inject_weight, allow_fp32_dense=True
    )
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    sched = select_hc_prepare_int8_m1_schedule(
        target, num_streams=num_streams, hidden_dim=hidden_dim, rank=rank
    )

    x_flat = x.reshape(flat_dim)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )
    down_s, up_s = down_weight.scale.view(-1), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    sw_inj_row = (
        int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0
    )
    block_g = triton.next_power_of_2(num_streams)
    down_act_scale = (
        down_weight.act_per_tensor_scale if down_weight.act_per_tensor_scale is not None else down_s
    )
    up_act_scale = (
        up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s
    )

    if target.is_amd_hip:
        h_act = torch.empty((rank,), dtype=torch.float32, device=device)
        down_q_i64 = down_weight.qdata.view(torch.int64)
        up_q_i64 = up_weight.qdata.view(torch.int64)
        hip_opts = lds_only_fence_options(True)
        down_grid_x = rdna4_wave32_grid_x(
            triton.cdiv(n_down, sched.down_block_n), sched.down_num_warps
        )
        up_grid_x = rdna4_wave32_grid_x(
            triton.cdiv(hidden_dim, sched.up_block_h), sched.up_num_warps
        )
        with device_context(device):
            hc_down_int8_m1_amd_kernel[(down_grid_x,)](
                x_flat,
                down_q_i64,
                down_s,
                down_act_scale,
                inject_weight if inject_mode == 1 else x_flat,
                q_inj.qdata.view(torch.int64) if q_inj is not None else down_q_i64,
                q_inj.scale.view(-1) if q_inj is not None else down_s,
                h_act,
                down_bias if down_bias is not None else x_flat,
                inject_bias if inject_bias is not None else x_flat,
                inj_out,
                flat_dim,
                rank,
                n_down,
                sw_inj_row,
                inject_mode=inject_mode,
                has_static_scale=down_weight.act_per_tensor_scale is not None,
                use_silu=use_silu,
                has_down_bias=down_bias is not None,
                has_inj_bias=inject_bias is not None,
                group_size=down_weight.group_size,
                inv_sqrt_g=1.0 / math.sqrt(down_weight.group_size),
                block_n=sched.down_block_n,
                block_k=sched.down_block_k,
                num_warps=sched.down_num_warps,
                num_stages=1,
                **hip_opts,
            )
            hc_up_mix_int8_m1_amd_kernel[(up_grid_x,)](
                h_act,
                up_act_scale,
                up_q_i64,
                up_s,
                up_bias if up_bias is not None else x_flat,
                x_flat,
                branch_in,
                rank,
                hidden_dim,
                num_streams=num_streams,
                block_g=block_g,
                has_ub=up_bias is not None,
                has_static_scale=up_weight.act_per_tensor_scale is not None,
                group_size=up_weight.group_size,
                inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
                block_r=sched.up_block_r_u32 * 4,
                block_h=sched.up_block_h,
                num_warps=sched.up_num_warps,
                num_stages=1,
                **hip_opts,
            )
    else:
        partials = torch.empty((sched.active_split_k, n_down), dtype=torch.float32, device=device)
        hq = torch.empty((rank,), dtype=torch.int8, device=device)
        hs = torch.empty((1,), dtype=torch.float32, device=device)
        down_q_u32 = down_weight.qdata.view(torch.uint32)
        up_q_u32 = up_weight.qdata.view(torch.uint32)
        rank_u32 = rank // 4
        pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}
        with device_context(device):
            hc_down_int8_m1_kernel[(triton.cdiv(n_down, sched.down_block_n), sched.active_split_k)](
                x_flat,
                down_q_u32,
                down_s,
                down_act_scale,
                inject_weight if inject_mode == 1 else x_flat,
                q_inj.qdata.view(torch.uint32) if q_inj is not None else down_q_u32,
                q_inj.scale.view(-1) if q_inj is not None else down_s,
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
            hc_reduce_rot_quant_kernel[(1,)](
                partials,
                down_bias if down_bias is not None else x_flat,
                inject_bias if inject_bias is not None else x_flat,
                up_act_scale,
                hq,
                hs,
                inj_out,
                1,
                rank,
                num_streams,
                n_down,
                sched.active_split_k,
                use_silu=use_silu,
                has_down_bias=down_bias is not None,
                has_inj=has_fused_inj,
                has_inj_bias=inject_bias is not None,
                has_static_scale=up_weight.act_per_tensor_scale is not None,
                split_k=sched.reduce_split_k,
                group_size=up_weight.group_size,
                inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
                block_r=sched.reduce_block_r,
                block_g=max(2, block_g),
                accelerator_backend="cuda",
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
                up_bias if up_bias is not None else x_flat,
                x_flat,
                branch_in,
                rank_u32,
                hidden_dim,
                num_streams=num_streams,
                block_g=block_g,
                has_ub=up_bias is not None,
                use_pdl=sched.use_pdl,
                r_fits=rank_u32 <= sched.up_block_r_u32,
                block_h=sched.up_block_h,
                block_r_u32=sched.up_block_r_u32,
                num_warps=sched.up_num_warps,
                num_stages=2,
                **pdl_opts,
            )

    return _finalize_inject_output(
        x,
        branch_in,
        inj_out,
        inject_weight,
        inject_bias,
        external_inj=external_inj,
        leading_shape=leading_shape,
        num_streams=num_streams,
        flat_dim=flat_dim,
    )


def _optional_row_stride(
    tensor: torch.Tensor | None, *, trailing_dims: int = 1
) -> int | torch.SymInt | None:
    if tensor is None:
        return 0
    if tensor.stride(-1) != 1:
        return None
    return _collapse_2d_row_stride(tensor, trailing_dims=trailing_dims)


def _optional_elem_stride(tensor: torch.Tensor | None) -> int | torch.SymInt | None:
    if tensor is None:
        return 0
    return _collapse_1d_elem_stride(tensor)


def _resolve_stream_stage1_strides(
    x: torch.Tensor,
    *,
    num_streams: int,
    hidden_dim: int,
    group_size: int,
    down_block_k: int,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    has_norm: bool,
) -> (
    tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ]
    | None
):
    """Return Stage-1 stream strides if per-stream fused prep can launch, else ``None``."""
    if hidden_dim > 4096 or hidden_dim % group_size != 0 or hidden_dim % down_block_k != 0:
        return None
    sx_row = _optional_row_stride(x, trailing_dims=1)
    sr_row = _optional_row_stride(residual, trailing_dims=1)
    srs_row = _optional_elem_stride(residual_scale)
    saux_row = _optional_row_stride(residual_aux, trailing_dims=1)
    sag_row = _optional_elem_stride(residual_aux_gate)
    if sx_row is None or sr_row is None or srs_row is None or saux_row is None or sag_row is None:
        return None
    if has_norm:
        sx_up: int | torch.SymInt | None = num_streams * hidden_dim
    else:
        up_src = residual if residual is not None else x
        if num_streams > 1 and up_src.stride(-2) != hidden_dim:
            return None
        sx_up = _collapse_2d_row_stride(up_src, trailing_dims=2)
    if sx_up is None:
        return None
    if norm_weight is not None and norm_weight.ndim == 2:
        snw_group: int | torch.SymInt = norm_weight.stride(0)
        snw_d: int | torch.SymInt = norm_weight.stride(1)
    else:
        snw_group = 0
        snw_d = norm_weight.stride(0) if norm_weight is not None else 0
    return sx_row, sr_row, srs_row, saux_row, sag_row, snw_group, snw_d, sx_up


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
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    has_norm: bool = False,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    standalone_prologue_fn: Callable[[], torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ConvRot INT8 ``hc_prepare`` across ``M=1``, small-batch TC/WMMA, and prefill."""
    has_prologue = has_norm or (residual is not None)
    stream_source = residual if (residual is not None and residual_scale is not None) else x
    leading_shape = stream_source.shape[:-2]
    total_rows: int | torch.SymInt = math.prod(leading_shape) if leading_shape else 1
    device = x.device
    target = AcceleratorTarget.from_device(device)
    is_dynamic = torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt)
    concrete_rows: int | None = None if is_dynamic else int(total_rows)

    def _materialize_streams() -> torch.Tensor:
        if has_prologue:
            assert standalone_prologue_fn is not None
            return standalone_prologue_fn()
        return x

    # Check static stream dimensions and basic fused eligibility on stream_source.
    if not _layout_supports_fused_int8(
        stream_source, down_weight, down_bias=down_bias, up_bias=up_bias, inject_bias=inject_bias
    ):
        x_mat = _materialize_streams()
        return _hc_prepare_int8_linear_fallback(
            x_mat,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            gate_mix_fn=gate_mix_fn,
        )

    num_streams, hidden_dim = int(stream_source.shape[-2]), int(stream_source.shape[-1])
    rank, flat_dim = int(down_weight.shape[0]), num_streams * hidden_dim
    inject_mode, external_inj = _resolve_inject_mode(
        stream_source, down_weight, inject_weight, allow_fp32_dense=False
    )
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    sched = select_hc_prepare_int8_tc_schedule(
        target,
        num_sms=0 if is_dynamic else device_sm_count(device),
        total_rows=concrete_rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=n_down,
    )

    stream_strides = _resolve_stream_stage1_strides(
        x,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        group_size=down_weight.group_size,
        down_block_k=sched.down_block_k,
        residual=residual,
        residual_scale=residual_scale,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
        norm_weight=norm_weight,
        has_norm=has_norm,
    )

    # 1. Single-token decode (M=1):
    #    - When has_prologue=True on SM12x (PDL) and fused Stage 1 is eligible, run the unified
    #      4-kernel fused Stage-1 + TC+PDL path (hides R+N+H4+Q under cold down_weight prefetch).
    #    - Otherwise use the dedicated M=1 vendor path (NVIDIA dp4a / RDNA4 2-kernel v_dot4).
    is_static_m1 = not isinstance(total_rows, torch.SymInt) and int(total_rows) == 1
    prefer_fused_prologue_m1 = has_prologue and sched.use_pdl and (stream_strides is not None)
    if (
        is_static_m1
        and not prefer_fused_prologue_m1
        and _can_launch_m1(target, down_weight, up_weight, inject_weight=inject_weight)
    ):
        x_mat = _materialize_streams()
        if not x_mat.is_contiguous():
            x_mat = x_mat.contiguous()
        return _launch_m1(
            x_mat,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            use_silu=use_silu,
            target=target,
        )

    # 2. Large-batch prefill (M > max_fused_rows): delegate to existing ConvRot INT8 GEMMs.
    if concrete_rows is not None and concrete_rows > sched.max_fused_rows:
        x_mat = _materialize_streams()
        return _hc_prepare_int8_linear_fallback(
            x_mat,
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
    use_stream_stage1 = stream_strides is not None
    x_q = torch.empty((total_rows, flat_dim), dtype=torch.int8, device=device)
    partials = torch.empty((sched.split_k, total_rows, n_down), dtype=torch.float32, device=device)
    hq = torch.empty((total_rows, rank), dtype=torch.int8, device=device)
    hs = torch.empty((total_rows,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )

    down_s, up_s = down_weight.scale.view(-1), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    block_g_up = triton.next_power_of_2(num_streams)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}
    hip_opts = lds_only_fence_options(target.is_amd_hip)

    if use_stream_stage1:
        assert stream_strides is not None
        sx_row_s1, sr_row, srs_row, saux_row, sag_row, snw_group, snw_d, sx_up = stream_strides
        x_scale = torch.empty((total_rows, num_streams), dtype=torch.float32, device=device)
        if has_norm:
            x_for_up = torch.empty(
                (total_rows, num_streams, hidden_dim), dtype=x.dtype, device=device
            )
            write_y_norm = True
        else:
            x_for_up = residual if residual is not None else x
            write_y_norm = False
        block_h_prep = max(256, triton.next_power_of_2(hidden_dim))
        use_warp32, prep_warps, prep_grid_x, prep_opts = warp32_launch_config(
            target,
            total_rows * num_streams,
            block_h_prep,
            down_weight.group_size,
            default_num_warps=8 if target.is_nvidia_cuda else 4,
        )
        # Pass branch_in (already mutated) for unused writeable pointers so Dynamo's direct
        # Triton wrapper never falsely marks read-only inputs as mutated.
        has_norm_weight_offset = norm_weight is not None and (
            torch.compiler.is_compiling()
            or isinstance(norm_weight_offset, torch.SymFloat)
            or norm_weight_offset != 0.0
        )
        with device_context(device):
            hc_prep_int8_streams_kernel[(prep_grid_x,)](
                x,
                residual if residual is not None else branch_in,
                residual_scale if residual_scale is not None else x,
                residual_aux if residual_aux is not None else x,
                residual_aux_gate if residual_aux_gate is not None else x,
                norm_weight if norm_weight is not None else x,
                down_weight.act_per_tensor_scale
                if down_weight.act_per_tensor_scale is not None
                else x_scale,
                x_for_up if write_y_norm else branch_in,
                x_q,
                x_scale,
                total_rows,
                num_streams,
                hidden_dim,
                sx_row_s1,
                sr_row,
                srs_row,
                saux_row,
                sag_row,
                snw_group,
                snw_d,
                norm_eps,
                norm_weight_offset,
                block_h=block_h_prep,
                group_size=down_weight.group_size,
                inv_sqrt_g=down_weight.group_size**-0.5,
                has_residual=residual is not None,
                has_residual_scale=residual_scale is not None,
                res_scale_hc_sigmoid=residual_scale_mode == "hc_sigmoid",
                has_residual_aux=residual_aux is not None,
                has_residual_aux_gate=residual_aux_gate is not None,
                has_norm=has_norm,
                has_norm_weight=norm_weight is not None,
                is_grouped_norm_weight=norm_weight is not None and norm_weight.ndim == 2,
                has_norm_weight_offset=has_norm_weight_offset,
                write_y_norm=write_y_norm,
                has_static_scale=down_weight.act_per_tensor_scale is not None,
                accelerator_backend=target.backend,
                use_warp32=use_warp32,
                use_pdl=sched.use_pdl,
                num_warps=prep_warps,
                **{**hip_opts, **prep_opts},
                **pdl_opts,
            )
    else:
        x_for_up = _materialize_streams()
        sx_up_opt = (
            _collapse_2d_row_stride(x_for_up, trailing_dims=2)
            if (
                x_for_up.stride(-1) == 1 and (num_streams == 1 or x_for_up.stride(-2) == hidden_dim)
            )
            else None
        )
        if sx_up_opt is None:
            x_for_up = x_for_up.contiguous()
            sx_up: int | torch.SymInt = flat_dim
        else:
            sx_up = sx_up_opt
        x_2d = (
            x_for_up.reshape(total_rows, flat_dim)
            if sx_up == flat_dim
            else x_for_up.reshape(*leading_shape, flat_dim)
            .contiguous()
            .reshape(total_rows, flat_dim)
        )
        chunks = fused_preparation_chunks(flat_dim)
        assert chunks is not None
        chunk_count, chunk_size = chunks
        # Keep RDNA4 row prep within 4096-element chunks so warp32 in-register H4 runs (0 B LDS).
        if target.is_amd_hip and 4096 < flat_dim <= 8192:
            chunk_count, chunk_size = 2, 4096
        use_warp32, prep_warps, prep_grid_x, prep_opts = warp32_launch_config(
            target,
            total_rows,
            chunk_size,
            down_weight.group_size,
            default_num_warps=8 if target.is_nvidia_cuda else 4,
        )
        x_scale = torch.empty((total_rows,), dtype=torch.float32, device=device)
        with device_context(device):
            hc_prep_int8_rows_kernel[(prep_grid_x,)](
                x_2d,
                down_weight.act_per_tensor_scale
                if down_weight.act_per_tensor_scale is not None
                else x_scale,
                x_q,
                x_scale,
                total_rows,
                flat_dim,
                block0=chunk_size,
                block1=chunk_size if chunk_count >= 2 else 0,
                block2=chunk_size if chunk_count >= 3 else 0,
                group_size=down_weight.group_size,
                inv_sqrt_g=down_weight.group_size**-0.5,
                has_static_scale=down_weight.act_per_tensor_scale is not None,
                accelerator_backend=target.backend,
                use_warp32=use_warp32,
                use_pdl=sched.use_pdl,
                num_warps=prep_warps,
                **{**hip_opts, **prep_opts},
                **pdl_opts,
            )

    k_per_split = (
        ((flat_dim + sched.split_k - 1) // sched.split_k + sched.down_block_k - 1)
        // sched.down_block_k
        * sched.down_block_k
    )
    single_stream_split = (k_per_split <= hidden_dim) and (hidden_dim % k_per_split == 0)
    down_one_shot = k_per_split == sched.down_block_k
    reduce_split_k = triton.next_power_of_2(sched.split_k)

    with device_context(device):
        hc_down_int8_tc_kernel[
            (
                triton.cdiv(n_down, sched.down_block_n),
                triton.cdiv(total_rows, sched.block_m),
                sched.split_k,
            )
        ](
            x_q,
            x_scale,
            down_weight.qdata,
            down_s,
            x_for_up,
            inject_weight if inject_mode == 1 else x_for_up,
            q_inj.qdata if q_inj is not None else down_weight.qdata,
            q_inj.scale.view(-1) if q_inj is not None else down_s,
            partials,
            total_rows,
            rank,
            flat_dim,
            n_down,
            sx_up,
            int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0,
            inject_mode=inject_mode,
            split_k=sched.split_k,
            block_m=sched.block_m,
            block_n=sched.down_block_n,
            block_k=sched.down_block_k,
            use_pdl=sched.use_pdl,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            per_stream_scale=use_stream_stage1,
            single_stream_split=single_stream_split,
            one_shot=down_one_shot,
            num_warps=sched.down_num_warps,
            num_stages=sched.down_num_stages,
            **hip_opts,
            **pdl_opts,
        )
        hc_reduce_rot_quant_kernel[(total_rows,)](
            partials,
            down_bias if down_bias is not None else x_for_up,
            inject_bias if inject_bias is not None else x_for_up,
            up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s,
            hq,
            hs,
            inj_out,
            total_rows,
            rank,
            num_streams,
            n_down,
            sched.split_k,
            use_silu=use_silu,
            has_down_bias=down_bias is not None,
            has_inj=has_fused_inj,
            has_inj_bias=inject_bias is not None,
            has_static_scale=up_weight.act_per_tensor_scale is not None,
            split_k=reduce_split_k,
            group_size=up_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(up_weight.group_size),
            block_r=sched.reduce_block_n,
            block_g=max(2, block_g_up),
            accelerator_backend=target.backend,
            use_pdl=sched.use_pdl,
            num_warps=sched.reduce_num_warps,
            num_stages=1 if target.is_amd_hip else 2,
            **hip_opts,
            **pdl_opts,
        )
        hc_up_mix_int8_tc_kernel[
            (triton.cdiv(hidden_dim, sched.up_block_h), triton.cdiv(total_rows, sched.block_m))
        ](
            hq,
            hs,
            up_weight.qdata,
            up_s,
            x_for_up,
            up_bias if up_bias is not None else x_for_up,
            branch_in,
            total_rows,
            rank,
            hidden_dim,
            sx_up,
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
            **hip_opts,
            **pdl_opts,
        )

    return _finalize_inject_output(
        x_for_up,
        branch_in,
        inj_out,
        inject_weight,
        inject_bias,
        external_inj=external_inj,
        leading_shape=leading_shape,
        num_streams=num_streams,
        flat_dim=flat_dim,
    )


__all__ = [
    "hc_down_int8_tc_kernel",
    "hc_prep_int8_rows_kernel",
    "hc_prep_int8_streams_kernel",
    "hc_prepare_int8_triton",
    "hc_reduce_rot_quant_kernel",
    "hc_up_mix_int8_tc_kernel",
]
