"""Pure-Triton Hyper-Connections stream-mixing and mHC kernels."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._rms_norm.triton import _collapse_2d_row_stride
from piper_kernels._triton.runtime import device_context

from ._amd.hc_prepare_int8 import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from ._nvidia.hc_prepare_int8 import (
    hc_down_int8_m1_kernel,
    hc_up_mix_int8_m1_kernel,
)
from .kernels.hc_prepare import (
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_reduce_act_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)
from .kernels.hc_prepare_int8 import (
    hc_down_int8_tc_kernel,
    hc_prep_int8_rows_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
)
from .policy import (
    select_hc_prepare_int8_m1_amd_schedule,
    select_hc_prepare_int8_m1_schedule,
    select_hc_prepare_int8_tc_schedule,
    select_hc_prepare_m1_schedule,
    select_hc_prepare_tc_schedule,
)

_HC_MIX_SMALL_ROWS_MAX = 16
_MHC_RMS_PROJ_MAX_STREAMS = 6
_MHC_COMBINE_MAX_STREAMS = 8


def _select_row_block_h(
    total_rows: int | torch.SymInt, *, large_block_h: int = 512
) -> tuple[int, int]:
    """Select ``(block_h, num_warps)`` without introducing symbolic shape guards."""
    if torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt):
        return 256, 4
    if total_rows <= _HC_MIX_SMALL_ROWS_MAX:
        return 128, 2
    return large_block_h, 4


@triton.jit(do_not_specialize=["total_rows"])
def hc_gate_mix_kernel(
    gate_ptr,
    x_ptr,
    out_ptr,
    total_rows,
    num_groups,
    hidden_dim,
    sg_row,
    sg_group,
    sx_row,
    sx_group,
    so_row,
    static_groups: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute ``(sigmoid(gate) * x).mean(dim=-2)`` in FP32 without intermediate buffers."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    mask = offs_h < hidden_dim
    offs_i64 = offs_h.to(tl.int64)
    g_base = row * sg_row + offs_i64
    x_base = row * sx_row + offs_i64
    sg_group_i64 = tl.cast(sg_group, tl.int64)
    sx_group_i64 = tl.cast(sx_group, tl.int64)
    acc = tl.zeros([block_h], dtype=tl.float32)
    if static_groups > 0:
        for g in tl.static_range(0, static_groups):
            gv = tl.load(gate_ptr + g_base + g * sg_group_i64, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + x_base + g * sx_group_i64, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(gv) * xv
        acc = acc * (1.0 / static_groups)
    else:
        for g in range(num_groups):
            g_i64 = tl.cast(g, tl.int64)
            gv = tl.load(gate_ptr + g_base + g_i64 * sg_group_i64, mask=mask, other=0.0).to(
                tl.float32
            )
            xv = tl.load(x_ptr + x_base + g_i64 * sx_group_i64, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(gv) * xv
        acc = acc / tl.cast(num_groups, tl.float32)
    tl.store(out_ptr + row * so_row + offs_i64, acc.to(out_ptr.dtype.element_ty), mask=mask)


def can_launch_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> bool:
    """Return whether ``hc_gate_mix_kernel`` can launch zero-copy for ``gate`` and ``x``."""
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    if not isinstance(num_groups, torch.SymInt) and num_groups <= 0:
        return False
    if x.stride(-1) != 1 or gate.stride(-1) != 1:
        return False
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    return (
        _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and _collapse_2d_row_stride(gate_view, trailing_dims=2) is not None
    )


def hc_gate_mix_triton(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Launch fused pure-Triton ``(sigmoid(gate) * x).mean(dim=-2)`` on ``x.device``."""
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    gate_view = gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    sg_row = _collapse_2d_row_stride(gate_view, trailing_dims=2)
    assert sx_row is not None
    assert sg_row is not None

    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    out = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=x.device)
    block_h, num_warps = _select_row_block_h(total_rows)

    static_groups = (
        int(num_groups) if (not isinstance(num_groups, torch.SymInt) and num_groups <= 8) else 0
    )
    hidden_int = int(hidden_dim)
    grid = (total_rows, triton.cdiv(hidden_int, block_h))
    with device_context(x.device):
        hc_gate_mix_kernel[grid](
            gate_view,
            x,
            out,
            total_rows,
            num_groups,
            hidden_int,
            sg_row,
            gate_view.stride(-2),
            sx_row,
            x.stride(-2),
            hidden_int,
            static_groups=static_groups,
            block_h=block_h,
            num_warps=num_warps,
        )
    return out


@triton.jit(do_not_specialize=["total_rows", "norm_eps"])
def mhc_rms_proj_kernel(
    x_ptr,
    w_ptr,
    phi_ptr,
    total_rows,
    out_dim,
    flat_dim,
    sx_row,
    sw_out,
    norm_eps,
    use_ieee_dot: tl.constexpr,
    split_fp32_w: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Single-pass flat RMSNorm + mHC routing projection ``(x / rms) @ W^T``.

    Commutes scalar ``1 / rms`` past the linear projection so ``x`` is read once
    with zero multi-GB normalized intermediate. For 16-bit ``x`` with FP32
    ``weight``, splits ``w`` into ``w_hi + w_lo`` in ``x.dtype`` so tensor-core
    WMMA/MMA sustains memory bandwidth while preserving near-FP32 accuracy.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)
    offs_n = tl.arange(0, block_n)
    n_mask = offs_n < out_dim
    n_i64 = offs_n.to(tl.int64)

    acc_sq = tl.zeros((block_m,), dtype=tl.float32)
    acc_phi = tl.zeros((block_m, block_n), dtype=tl.float32)

    for k0 in range(0, flat_dim, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < flat_dim
        k_i64 = offs_k.to(tl.int64)
        x_tile = tl.load(
            x_ptr + m_i64[:, None] * sx_row + k_i64[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        xf = x_tile.to(tl.float32)
        acc_sq += tl.sum(xf * xf, axis=1)
        w_tile = tl.load(
            w_ptr + n_i64[:, None] * sw_out + k_i64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        if use_ieee_dot:
            acc_phi = tl.dot(
                xf,
                tl.trans(w_tile),
                acc_phi,
                out_dtype=tl.float32,
                input_precision="ieee",
            )
        elif split_fp32_w:
            if x_ptr.dtype.element_ty == tl.float16:
                # Rescale FP32 weights that exceed FP16 finite range before 2-term FP16 split.
                w_scale = tl.maximum(tl.max(tl.abs(w_tile) * (1.0 / 32768.0)), 1.0)
                w_scaled = w_tile / w_scale
                w_hi = w_scaled.to(tl.float16)
                w_lo = (w_scaled - w_hi.to(tl.float32)).to(tl.float16)
                tile_dot = tl.dot(x_tile, tl.trans(w_hi), out_dtype=tl.float32)
                tile_dot = tl.dot(x_tile, tl.trans(w_lo), tile_dot, out_dtype=tl.float32)
                acc_phi += tile_dot * w_scale
            else:
                w_hi = w_tile.to(x_ptr.dtype.element_ty)
                w_lo = (w_tile - w_hi.to(tl.float32)).to(x_ptr.dtype.element_ty)
                acc_phi = tl.dot(x_tile, tl.trans(w_hi), acc_phi, out_dtype=tl.float32)
                acc_phi = tl.dot(x_tile, tl.trans(w_lo), acc_phi, out_dtype=tl.float32)
        else:
            acc_phi = tl.dot(x_tile, tl.trans(w_tile), acc_phi, out_dtype=tl.float32)

    rms = tl.rsqrt(acc_sq / flat_dim.to(tl.float32) + norm_eps)
    tl.store(
        phi_ptr + m_i64[:, None] * out_dim + n_i64[None, :],
        acc_phi * rms[:, None],
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["total_rows", "sinkhorn_eps", "post_scale", "sinkhorn_iters"])
def mhc_sinkhorn_kernel(
    phi_ptr,
    bias_ptr,
    h_pre_ptr,
    h_post_ptr,
    h_res_ptr,
    total_rows,
    num_streams,
    sinkhorn_eps,
    post_scale,
    sinkhorn_iters,
    has_bias: tl.constexpr,
    block_s: tl.constexpr,
    block_g: tl.constexpr,
):
    """Compute register-resident ``h_pre``, ``h_post``, and Sinkhorn-Knopp ``h_res``."""
    pid = tl.program_id(0).to(tl.int64)
    s_offs = pid * block_s + tl.arange(0, block_s)
    s_mask = s_offs < total_rows
    s_i64 = s_offs.to(tl.int64)

    g_offs = tl.arange(0, block_g)
    g_mask = g_offs < num_streams
    g_i64 = g_offs.to(tl.int64)
    out_dim = num_streams * (num_streams + 2)
    phi_base = s_i64[:, None] * out_dim

    pre_val = tl.load(
        phi_ptr + phi_base + g_i64[None, :],
        mask=s_mask[:, None] & g_mask[None, :],
        other=0.0,
    )
    if has_bias:
        pre_val = (
            pre_val + tl.load(bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)[None, :]
        )
    h_pre = tl.sigmoid(pre_val)

    post_idx = num_streams + g_i64
    post_val = tl.load(
        phi_ptr + phi_base + post_idx[None, :],
        mask=s_mask[:, None] & g_mask[None, :],
        other=0.0,
    )
    if has_bias:
        post_val = (
            post_val + tl.load(bias_ptr + post_idx, mask=g_mask, other=0.0).to(tl.float32)[None, :]
        )
    h_post = post_scale * tl.sigmoid(post_val)

    out_g_off = s_i64[:, None] * num_streams + g_i64[None, :]
    tl.store(h_pre_ptr + out_g_off, h_pre, mask=s_mask[:, None] & g_mask[None, :])
    tl.store(h_post_ptr + out_g_off, h_post, mask=s_mask[:, None] & g_mask[None, :])

    ri = g_offs[None, :, None]
    cj = g_offs[None, None, :]
    g2_mask = (ri < num_streams) & (cj < num_streams)
    mat_mask = s_mask[:, None, None] & g2_mask
    res_idx = 2 * num_streams + ri.to(tl.int64) * num_streams + cj.to(tl.int64)
    logits = tl.load(
        phi_ptr + s_i64[:, None, None] * out_dim + res_idx,
        mask=mat_mask,
        other=0.0,
    )
    if has_bias:
        logits = logits + tl.load(bias_ptr + res_idx, mask=g2_mask, other=0.0).to(tl.float32)
    logits = tl.where(mat_mask, logits, -float("inf"))

    row_max = tl.max(logits, axis=2)
    mat_max = tl.max(row_max, axis=1)
    safe_max = tl.where(s_mask, mat_max, 0.0)[:, None, None]
    m = tl.where(mat_mask, tl.exp(logits - safe_max), 0.0)

    for _ in range(sinkhorn_iters):
        rsum = tl.sum(m, axis=2)[:, :, None] + sinkhorn_eps
        m = tl.where(mat_mask, m / rsum, 0.0)
        csum = tl.sum(m, axis=1)[:, None, :] + sinkhorn_eps
        m = tl.where(mat_mask, m / csum, 0.0)

    out_mat_off = (
        s_i64[:, None, None] * (num_streams * num_streams)
        + ri.to(tl.int64) * num_streams
        + cj.to(tl.int64)
    )
    tl.store(h_res_ptr + out_mat_off, m, mask=mat_mask)


@triton.jit(do_not_specialize=["total_rows"])
def mhc_gather_kernel(
    x_ptr,
    h_pre_ptr,
    out_ptr,
    total_rows,
    hidden_dim,
    sx_row,
    sx_stream,
    num_streams: tl.constexpr,
    block_h: tl.constexpr,
):
    """Collapse ``[..., G, H]`` streams into ``[..., H]`` via ``sum_g(h_pre[g] * x[g])``."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    mask = offs_h < hidden_dim
    offs_i64 = offs_h.to(tl.int64)
    x_base = row * sx_row + offs_i64
    h_base = row * num_streams
    sx_stream_i64 = tl.cast(sx_stream, tl.int64)
    acc = tl.zeros([block_h], dtype=tl.float32)
    for g in tl.static_range(0, num_streams):
        w = tl.load(h_pre_ptr + h_base + g).to(tl.float32)
        xv = tl.load(x_ptr + x_base + g * sx_stream_i64, mask=mask, other=0.0).to(tl.float32)
        acc += w * xv
    tl.store(out_ptr + row * hidden_dim + offs_i64, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["total_rows"])
def mhc_combine_kernel(
    x_ptr,
    branch_ptr,
    h_res_ptr,
    h_post_ptr,
    out_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sx_stream,
    sb_row,
    shr_row,
    shr_i,
    shp_row,
    so_row,
    so_stream,
    block_g: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute ``h_res @ x + h_post * branch_out`` in FP32 (safe when ``out_ptr == x_ptr``)."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)
    g_offs = tl.arange(0, block_g)
    g_mask = g_offs < num_streams
    g_i64 = g_offs.to(tl.int64)

    x_base = row * sx_row + h_i64
    sx_stream_i64 = tl.cast(sx_stream, tl.int64)
    hr_base = row * shr_row
    hp_vec = tl.load(h_post_ptr + row * shp_row + g_i64, mask=g_mask, other=0.0).to(tl.float32)
    br_vec = tl.load(branch_ptr + row * sb_row + h_i64, mask=h_mask, other=0.0).to(tl.float32)

    acc = hp_vec[:, None] * br_vec[None, :]
    # Accumulate all input lanes into registers before storing any output lane so in-place
    # out == x is strictly race-free within each (row, h_block) CTA.
    for j in tl.static_range(0, block_g):
        if j < num_streams:
            xj = tl.load(x_ptr + x_base + j * sx_stream_i64, mask=h_mask, other=0.0).to(tl.float32)
            hr_col = tl.load(
                h_res_ptr + hr_base + g_i64 * shr_i + j,
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            acc += hr_col[:, None] * xj[None, :]

    out_base = row * so_row + g_i64[:, None] * so_stream + h_i64[None, :]
    tl.store(
        out_ptr + out_base,
        acc.to(out_ptr.dtype.element_ty),
        mask=g_mask[:, None] & h_mask[None, :],
    )


def _select_rms_proj_schedule(
    *,
    use_ieee_dot: bool,
    split_fp32_w: bool,
    block_n: int,
    is_hip: bool,
) -> tuple[int, int, int, int]:
    """Return ``(block_m, block_k, num_warps, num_stages)`` verified zero-spill per target."""
    if use_ieee_dot:
        return 32, 32, 4, 1
    if is_hip:
        # On RDNA4, num_stages=1 avoids VGPR software-pipelining bloat (~573-585 GB/s vs ~295 GB/s
        # at st=2); 2 warps on block_m=32, block_n<=32 aligns 16 rows/wave to 16x16 WMMA tiles.
        if split_fp32_w:
            if block_n >= 64:
                return 32, 32, 4, 1
            return 32, 64, 2, 1
        return 32, 64, 4, 1
    # On NVIDIA SM8x/SM12x, num_stages=2 stages loads through smem to keep register pressure
    # zero-spill (block_k=32 at block_n>=64 keeps the 2-term FP32 split within register limits).
    block_k = 32 if (split_fp32_w and block_n >= 64) else 64
    return 32, block_k, 4, 2


def can_launch_mhc_prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None,
) -> bool:
    """Return whether the fused Triton ``mhc_prepare`` pipeline can launch zero-copy."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_streams, torch.SymInt) or isinstance(hidden_dim, torch.SymInt):
        return False
    return (
        1 <= num_streams <= _MHC_RMS_PROJ_MAX_STREAMS
        and hidden_dim > 0
        and x.stride(-1) == 1
        and (num_streams == 1 or x.stride(-2) == hidden_dim)
        and weight.stride(1) == 1
        and _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and (bias is None or bias.is_contiguous())
    )


def mhc_prepare_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    post_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused pure-Triton ``mhc_prepare`` (``rms_proj`` -> ``sinkhorn`` -> ``gather``)."""
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    assert sx_row is not None

    device = x.device
    phi = torch.empty((*leading_shape, out_dim), dtype=torch.float32, device=device)
    h_pre = torch.empty((*leading_shape, num_streams), dtype=torch.float32, device=device)
    h_post = torch.empty((*leading_shape, num_streams), dtype=torch.float32, device=device)
    h_res = torch.empty(
        (*leading_shape, num_streams, num_streams), dtype=torch.float32, device=device
    )
    layer_in = torch.empty((*leading_shape, hidden_dim), dtype=x.dtype, device=device)

    use_ieee_dot = x.dtype is torch.float32
    split_fp32_w = (not use_ieee_dot) and (weight.dtype is torch.float32)
    block_n = max(16, triton.next_power_of_2(out_dim))
    block_m, block_k, proj_warps, proj_stages = _select_rms_proj_schedule(
        use_ieee_dot=use_ieee_dot,
        split_fp32_w=split_fp32_w,
        block_n=block_n,
        is_hip=torch.version.hip is not None,
    )

    block_g = max(2, triton.next_power_of_2(num_streams))
    block_s = 64 if block_g <= 4 else 16
    gather_block_h, gather_warps = _select_row_block_h(total_rows)

    with device_context(device):
        mhc_rms_proj_kernel[(triton.cdiv(total_rows, block_m),)](
            x,
            weight,
            phi,
            total_rows,
            out_dim,
            flat_dim,
            sx_row,
            weight.stride(0),
            norm_eps,
            use_ieee_dot=use_ieee_dot,
            split_fp32_w=split_fp32_w,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=proj_warps,
            num_stages=proj_stages,
        )
        mhc_sinkhorn_kernel[(triton.cdiv(total_rows, block_s),)](
            phi,
            bias,
            h_pre,
            h_post,
            h_res,
            total_rows,
            num_streams,
            sinkhorn_eps,
            post_scale,
            sinkhorn_iters,
            has_bias=bias is not None,
            block_s=block_s,
            block_g=block_g,
            num_warps=4,
        )
        mhc_gather_kernel[(total_rows, triton.cdiv(hidden_dim, gather_block_h))](
            x,
            h_pre,
            layer_in,
            total_rows,
            hidden_dim,
            sx_row,
            x.stride(-2),
            num_streams=num_streams,
            block_h=gather_block_h,
            num_warps=gather_warps,
        )
    return layer_in, h_res, h_post


def can_launch_mhc_combine(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> bool:
    """Return whether ``mhc_combine_kernel`` can launch zero-copy for the given layouts."""
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_streams, torch.SymInt) or isinstance(hidden_dim, torch.SymInt):
        return False
    if not (1 <= num_streams <= _MHC_COMBINE_MAX_STREAMS) or hidden_dim <= 0:
        return False
    if x.stride(-1) != 1 or branch_out.stride(-1) != 1:
        return False
    if out is not None and out.stride(-1) != 1:
        return False
    return (
        _collapse_2d_row_stride(x, trailing_dims=2) is not None
        and _collapse_2d_row_stride(branch_out, trailing_dims=1) is not None
        and _collapse_2d_row_stride(h_res, trailing_dims=2) is not None
        and _collapse_2d_row_stride(h_post, trailing_dims=1) is not None
        and (out is None or _collapse_2d_row_stride(out, trailing_dims=2) is not None)
    )


def mhc_combine_triton(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton ``h_res @ x + h_post * branch_out`` (in-place safe)."""
    num_streams = int(x.shape[-2])
    hidden_dim = int(x.shape[-1])
    leading_shape = x.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device) if out is None else out

    sx_row = _collapse_2d_row_stride(x, trailing_dims=2)
    sb_row = _collapse_2d_row_stride(branch_out, trailing_dims=1)
    shr_row = _collapse_2d_row_stride(h_res, trailing_dims=2)
    shp_row = _collapse_2d_row_stride(h_post, trailing_dims=1)
    so_row = _collapse_2d_row_stride(result, trailing_dims=2)
    assert sx_row is not None
    assert sb_row is not None
    assert shr_row is not None
    assert shp_row is not None
    assert so_row is not None

    block_g = max(2, triton.next_power_of_2(num_streams))
    block_h, num_warps = _select_row_block_h(total_rows, large_block_h=256 if block_g >= 8 else 512)

    grid = (total_rows, triton.cdiv(hidden_dim, block_h))
    with device_context(x.device):
        mhc_combine_kernel[grid](
            x,
            branch_out,
            h_res,
            h_post,
            result,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row,
            x.stride(-2),
            sb_row,
            shr_row,
            h_res.stride(-2),
            shp_row,
            so_row,
            result.stride(-2),
            block_g=block_g,
            block_h=block_h,
            num_warps=num_warps,
        )
    return result


__all__ = [
    "can_launch_hc_gate_mix",
    "can_launch_mhc_combine",
    "can_launch_mhc_prepare",
    "hc_down_int8_m1_amd_kernel",
    "hc_down_int8_m1_kernel",
    "hc_down_int8_tc_kernel",
    "hc_down_m1_kernel",
    "hc_down_tc_kernel",
    "hc_gate_mix_kernel",
    "hc_gate_mix_triton",
    "hc_prep_int8_rows_kernel",
    "hc_reduce_act_kernel",
    "hc_reduce_rot_quant_kernel",
    "hc_up_mix_int8_m1_amd_kernel",
    "hc_up_mix_int8_m1_kernel",
    "hc_up_mix_int8_tc_kernel",
    "hc_up_mix_m1_kernel",
    "hc_up_mix_packed_tc_kernel",
    "mhc_combine_kernel",
    "mhc_combine_triton",
    "mhc_gather_kernel",
    "mhc_prepare_triton",
    "mhc_rms_proj_kernel",
    "mhc_sinkhorn_kernel",
    "select_hc_prepare_int8_m1_amd_schedule",
    "select_hc_prepare_int8_m1_schedule",
    "select_hc_prepare_int8_tc_schedule",
    "select_hc_prepare_m1_schedule",
    "select_hc_prepare_tc_schedule",
]
