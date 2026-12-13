"""Pure-Triton Hyper-Connections stream-mixing and mHC kernels."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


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
