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

from piper_kernels._rms_norm.triton import _collapse_2d_row_stride
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._triton.warp32 import warp32_launch_config
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from .._amd.hc_prepare_int8 import (
    can_launch_hc_prepare_int8_m1_amd,
    dodge_rdna4_wave_cliff,
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from .._nvidia.hc_prepare_int8 import (
    can_launch_hc_prepare_int8_m1_nvidia,
    hc_down_int8_m1_kernel,
    hc_up_mix_int8_m1_kernel,
)
from ..policy import (
    select_hc_prepare_int8_m1_amd_schedule,
    select_hc_prepare_int8_m1_schedule,
    select_hc_prepare_int8_tc_schedule,
)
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


def _launch_m1_nvidia(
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
    partials = torch.empty((sched.active_split_k, n_down), dtype=torch.float32, device=device)
    hq = torch.empty((rank,), dtype=torch.int8, device=device)
    hs = torch.empty((1,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )

    down_q_u32, down_s = down_weight.qdata.view(torch.uint32), down_weight.scale.view(-1)
    up_q_u32, up_s = up_weight.qdata.view(torch.uint32), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    block_g = triton.next_power_of_2(num_streams)
    rank_u32 = rank // 4
    pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}

    with device_context(device):
        hc_down_int8_m1_kernel[(triton.cdiv(n_down, sched.down_block_n), sched.active_split_k)](
            x_flat,
            down_q_u32,
            down_s,
            down_weight.act_per_tensor_scale
            if down_weight.act_per_tensor_scale is not None
            else down_s,
            inject_weight if inject_mode == 1 else x_flat,
            q_inj.qdata.view(torch.uint32) if q_inj is not None else down_q_u32,
            q_inj.scale.view(-1) if q_inj is not None else down_s,
            partials,
            flat_dim,
            rank,
            n_down,
            int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0,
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
            up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s,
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


def _launch_m1_amd(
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
    """Launch AMD RDNA4 2-kernel zero-LDS ``M=1`` ConvRot INT8 ``hc_prepare``."""
    leading_shape = x.shape[:-2]
    num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
    rank, flat_dim = int(down_weight.shape[0]), num_streams * hidden_dim
    device = x.device
    inject_mode, external_inj = _resolve_inject_mode(
        x, down_weight, inject_weight, allow_fp32_dense=True
    )
    has_fused_inj = inject_mode != 0
    n_down = rank + (num_streams if has_fused_inj else 0)
    sched = select_hc_prepare_int8_m1_amd_schedule(
        target, num_streams=num_streams, hidden_dim=hidden_dim, rank=rank
    )

    x_flat = x.reshape(flat_dim)
    h_act = torch.empty((rank,), dtype=torch.float32, device=device)
    branch_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)
    inj_out = (
        torch.empty((*leading_shape, num_streams), dtype=x.dtype, device=device)
        if has_fused_inj
        else branch_in
    )

    down_q_i64, down_s = down_weight.qdata.view(torch.int64), down_weight.scale.view(-1)
    up_q_i64, up_s = up_weight.qdata.view(torch.int64), up_weight.scale.view(-1)
    q_inj = (
        inject_weight
        if (inject_mode == 2 and isinstance(inject_weight, ConvRotInt8Tensor))
        else None
    )
    block_g = triton.next_power_of_2(num_streams)
    hip_opts = lds_only_fence_options(True)
    down_grid_x = dodge_rdna4_wave_cliff(
        triton.cdiv(n_down, sched.down_block_n), sched.down_num_warps
    )
    up_grid_x = dodge_rdna4_wave_cliff(
        triton.cdiv(hidden_dim, sched.up_block_h), sched.up_num_warps
    )

    with device_context(device):
        hc_down_int8_m1_amd_kernel[(down_grid_x,)](
            x_flat,
            down_q_i64,
            down_s,
            down_weight.act_per_tensor_scale
            if down_weight.act_per_tensor_scale is not None
            else down_s,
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
            int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0,
            inject_mode=inject_mode,
            has_static_scale=down_weight.act_per_tensor_scale is not None,
            use_silu=use_silu,
            has_down_bias=down_bias is not None,
            has_inj_bias=inject_bias is not None,
            group_size=down_weight.group_size,
            inv_sqrt_g=1.0 / math.sqrt(down_weight.group_size),
            block_n=sched.down_block_n,
            block_k=sched.down_block_k,
            k_aligned=flat_dim % sched.down_block_k == 0,
            num_warps=sched.down_num_warps,
            num_stages=1,
            **hip_opts,
        )
        hc_up_mix_int8_m1_amd_kernel[(up_grid_x,)](
            h_act,
            up_weight.act_per_tensor_scale if up_weight.act_per_tensor_scale is not None else up_s,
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
            block_r=sched.up_block_r,
            block_h=sched.up_block_h,
            stream_loop=sched.up_stream_loop,
            num_warps=sched.up_num_warps,
            num_stages=1,
            **hip_opts,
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

    if not _layout_supports_fused_int8(
        x, down_weight, down_bias=down_bias, up_bias=up_bias, inject_bias=inject_bias
    ):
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

    # 1. Single-token decode (M=1): NVIDIA SM80+ dp4a+PDL or AMD RDNA4 2-kernel v_dot4_i32_i8.
    is_static_m1 = not isinstance(total_rows, torch.SymInt) and int(total_rows) == 1
    if is_static_m1 and can_launch_hc_prepare_int8_m1_nvidia(
        target, x, down_weight, up_weight, inject_weight=inject_weight
    ):
        return _launch_m1_nvidia(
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
    if is_static_m1 and can_launch_hc_prepare_int8_m1_amd(
        target, x, down_weight, up_weight, inject_weight=inject_weight
    ):
        return _launch_m1_amd(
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

    num_streams, hidden_dim = int(x.shape[-2]), int(x.shape[-1])
    rank, flat_dim = int(down_weight.shape[0]), num_streams * hidden_dim
    inject_mode, external_inj = _resolve_inject_mode(
        x, down_weight, inject_weight, allow_fp32_dense=False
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

    x_q = torch.empty((total_rows, flat_dim), dtype=torch.int8, device=device)
    x_scale = torch.empty((total_rows,), dtype=torch.float32, device=device)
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
            x,
            inject_weight if inject_mode == 1 else x,
            q_inj.qdata if q_inj is not None else down_weight.qdata,
            q_inj.scale.view(-1) if q_inj is not None else down_s,
            partials,
            total_rows,
            rank,
            flat_dim,
            n_down,
            sx_row,
            int(inject_weight.stride(0)) if inject_mode == 1 and inject_weight is not None else 0,
            inject_mode=inject_mode,
            split_k=sched.split_k,
            block_m=sched.block_m,
            block_n=sched.down_block_n,
            block_k=sched.down_block_k,
            use_pdl=sched.use_pdl,
            num_warps=sched.down_num_warps,
            num_stages=sched.down_num_stages,
            **hip_opts,
            **pdl_opts,
        )
        hc_reduce_rot_quant_kernel[(total_rows,)](
            partials,
            down_bias if down_bias is not None else x,
            inject_bias if inject_bias is not None else x,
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
            split_k=sched.split_k,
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
            x,
            up_bias if up_bias is not None else x,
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
            **hip_opts,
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


__all__ = [
    "hc_down_int8_tc_kernel",
    "hc_prep_int8_rows_kernel",
    "hc_prepare_int8_triton",
    "hc_reduce_rot_quant_kernel",
    "hc_up_mix_int8_tc_kernel",
]
