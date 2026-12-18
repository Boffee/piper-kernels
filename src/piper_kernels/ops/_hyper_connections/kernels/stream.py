"""Pure-Triton generalized multi-stream residual combine and fused step kernels."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import apply_rms_scale_and_gate


@triton.jit
def _accumulate_stream_read(
    src_ptr,
    h_pre_ptr,
    src_base,
    h_base,
    sx_stream_i64,
    sh_g_i64,
    num_streams,
    h_mask,
    static_streams: tl.constexpr,
    block_h: tl.constexpr,
):
    """Compute ``sum_g(h_pre[g] * src[g])`` in FP32 for one token's ``block_h`` slice."""
    acc = tl.zeros([block_h], dtype=tl.float32)
    if static_streams > 0:
        for g in tl.static_range(0, static_streams):
            w = tl.load(h_pre_ptr + h_base + g * sh_g_i64).to(tl.float32)
            xv = tl.load(src_ptr + src_base + g * sx_stream_i64, mask=h_mask, other=0.0).to(
                tl.float32
            )
            acc += w * xv
    else:
        for g in range(num_streams):
            g_i64 = tl.cast(g, tl.int64)
            w = tl.load(h_pre_ptr + h_base + g_i64 * sh_g_i64).to(tl.float32)
            xv = tl.load(src_ptr + src_base + g_i64 * sx_stream_i64, mask=h_mask, other=0.0).to(
                tl.float32
            )
            acc += w * xv
    return tl.where(h_mask, acc, 0.0)


@triton.jit
def _step_diag_or_id_lane(
    x_ptr,
    h_res_ptr,
    h_post_ptr,
    h_pre_ptr,
    h_pre_aux_ptr,
    out_ptr,
    x_base,
    out_base,
    hr_base,
    hp_base,
    hpre_base,
    haux_base,
    sx_stream_i64,
    so_stream_i64,
    shr_i_i64,
    shp_g_i64,
    shpre_g_i64,
    shaux_g_i64,
    g_i64,
    br_vec,
    y_acc,
    y_aux_acc,
    h_mask,
    res_mode: tl.constexpr,
    has_read: tl.constexpr,
    has_aux_read: tl.constexpr,
):
    """Update one stream lane for identity/diagonal ``h_res`` and accumulate optional read(s)."""
    xg = tl.load(x_ptr + x_base + g_i64 * sx_stream_i64, mask=h_mask, other=0.0).to(tl.float32)
    hp = tl.load(h_post_ptr + hp_base + g_i64 * shp_g_i64).to(tl.float32)
    if res_mode == 1:
        hr = tl.load(h_res_ptr + hr_base + g_i64 * shr_i_i64).to(tl.float32)
        s_val = hr * xg + hp * br_vec
    else:
        s_val = xg + hp * br_vec
    s_out = s_val.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + out_base + g_i64 * so_stream_i64, s_out, mask=h_mask)
    if has_read or has_aux_read:
        s_f32 = tl.where(h_mask, s_out.to(tl.float32), 0.0)
        if has_read:
            wp = tl.load(h_pre_ptr + hpre_base + g_i64 * shpre_g_i64).to(tl.float32)
            y_acc += wp * s_f32
        if has_aux_read:
            wa = tl.load(h_pre_aux_ptr + haux_base + g_i64 * shaux_g_i64).to(tl.float32)
            y_aux_acc += wa * s_f32
    return y_acc, y_aux_acc


@triton.jit
def _step_diag_or_id_tile(
    x_ptr,
    branch_ptr,
    h_res_ptr,
    h_post_ptr,
    h_pre_ptr,
    h_pre_aux_ptr,
    out_ptr,
    x_base,
    br_base,
    out_base,
    hr_base,
    hp_base,
    hpre_base,
    haux_base,
    sx_stream_i64,
    so_stream_i64,
    shr_i_i64,
    shp_g_i64,
    shpre_g_i64,
    shaux_g_i64,
    num_streams,
    h_mask,
    res_mode: tl.constexpr,
    static_streams: tl.constexpr,
    has_read: tl.constexpr,
    has_aux_read: tl.constexpr,
    block_h: tl.constexpr,
):
    """Update streams in-place-safe fashion for identity (0) or diagonal (1) ``h_res``."""
    br_vec = tl.load(branch_ptr + br_base, mask=h_mask, other=0.0).to(tl.float32)
    y_acc = tl.zeros([block_h], dtype=tl.float32)
    y_aux_acc = tl.zeros([block_h], dtype=tl.float32)
    if static_streams > 0:
        for g in tl.static_range(0, static_streams):
            y_acc, y_aux_acc = _step_diag_or_id_lane(
                x_ptr,
                h_res_ptr,
                h_post_ptr,
                h_pre_ptr,
                h_pre_aux_ptr,
                out_ptr,
                x_base,
                out_base,
                hr_base,
                hp_base,
                hpre_base,
                haux_base,
                sx_stream_i64,
                so_stream_i64,
                shr_i_i64,
                shp_g_i64,
                shpre_g_i64,
                shaux_g_i64,
                g,
                br_vec,
                y_acc,
                y_aux_acc,
                h_mask,
                res_mode=res_mode,
                has_read=has_read,
                has_aux_read=has_aux_read,
            )
    else:
        for g in range(num_streams):
            y_acc, y_aux_acc = _step_diag_or_id_lane(
                x_ptr,
                h_res_ptr,
                h_post_ptr,
                h_pre_ptr,
                h_pre_aux_ptr,
                out_ptr,
                x_base,
                out_base,
                hr_base,
                hp_base,
                hpre_base,
                haux_base,
                sx_stream_i64,
                so_stream_i64,
                shr_i_i64,
                shp_g_i64,
                shpre_g_i64,
                shaux_g_i64,
                tl.cast(g, tl.int64),
                br_vec,
                y_acc,
                y_aux_acc,
                h_mask,
                res_mode=res_mode,
                has_read=has_read,
                has_aux_read=has_aux_read,
            )
    return tl.where(h_mask, y_acc, 0.0), tl.where(h_mask, y_aux_acc, 0.0)


@triton.jit
def _step_full_matrix_tile(
    x_ptr,
    branch_ptr,
    h_res_ptr,
    h_post_ptr,
    h_pre_ptr,
    h_pre_aux_ptr,
    out_ptr,
    x_base,
    br_base,
    out_row_base,
    h_i64,
    hr_base,
    hp_base,
    hpre_base,
    haux_base,
    sx_stream_i64,
    so_stream_i64,
    shr_i_i64,
    shr_j_i64,
    shp_g_i64,
    shpre_g_i64,
    shaux_g_i64,
    num_streams,
    h_mask,
    block_g: tl.constexpr,
    has_read: tl.constexpr,
    has_aux_read: tl.constexpr,
    block_h: tl.constexpr,
):
    """Update streams via full ``h_res @ x + h_post * branch_out`` (safe when ``out == x``)."""
    g_offs = tl.arange(0, block_g)
    g_mask = g_offs < num_streams
    g_i64 = g_offs.to(tl.int64)

    hp_vec = tl.load(h_post_ptr + hp_base + g_i64 * shp_g_i64, mask=g_mask, other=0.0).to(
        tl.float32
    )
    br_vec = tl.load(branch_ptr + br_base, mask=h_mask, other=0.0).to(tl.float32)
    acc = hp_vec[:, None] * br_vec[None, :]
    # Accumulate all input lanes into registers before storing any output lane so in-place
    # out == x is strictly race-free within each (row, h_block) CTA.
    for j in tl.static_range(0, block_g):
        if j < num_streams:
            xj = tl.load(x_ptr + x_base + j * sx_stream_i64, mask=h_mask, other=0.0).to(tl.float32)
            hr_col = tl.load(
                h_res_ptr + hr_base + g_i64 * shr_i_i64 + j * shr_j_i64,
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            acc += hr_col[:, None] * xj[None, :]

    acc_out = acc.to(out_ptr.dtype.element_ty)
    out_ptrs = out_ptr + out_row_base + g_i64[:, None] * so_stream_i64 + h_i64[None, :]
    tl.store(out_ptrs, acc_out, mask=g_mask[:, None] & h_mask[None, :])

    y_acc = tl.zeros([block_h], dtype=tl.float32)
    y_aux_acc = tl.zeros([block_h], dtype=tl.float32)
    if has_read or has_aux_read:
        s_f32 = tl.where(g_mask[:, None] & h_mask[None, :], acc_out.to(tl.float32), 0.0)
        if has_read:
            w_pre = tl.load(h_pre_ptr + hpre_base + g_i64 * shpre_g_i64, mask=g_mask, other=0.0).to(
                tl.float32
            )
            y_acc = tl.sum(w_pre[:, None] * s_f32, axis=0)
        if has_aux_read:
            w_aux = tl.load(
                h_pre_aux_ptr + haux_base + g_i64 * shaux_g_i64, mask=g_mask, other=0.0
            ).to(tl.float32)
            y_aux_acc = tl.sum(w_aux[:, None] * s_f32, axis=0)
    return tl.where(h_mask, y_acc, 0.0), tl.where(h_mask, y_aux_acc, 0.0)


@triton.jit
def _rms_norm_and_store(
    y_acc,
    w_ptr,
    out_ptr,
    out_row_base,
    offs_h,
    sw_i64,
    h_mask,
    hidden_dim,
    eps,
    weight_offset,
    has_norm: tl.constexpr,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
):
    """Optionally apply single-pass FP32 RMSNorm to ``y_acc`` and store to ``out_ptr``."""
    if has_norm:
        inv_rms = tl.rsqrt(tl.sum(y_acc * y_acc, axis=0) / hidden_dim + eps)
        y_out = apply_rms_scale_and_gate(
            y_acc * inv_rms,
            w_ptr,
            0,
            w_ptr,
            0,
            offs_h,
            sw_i64,
            h_mask,
            weight_offset,
            has_weight,
            has_weight_offset,
            False,
            False,
        )
    else:
        y_out = y_acc
    tl.store(out_ptr + out_row_base + offs_h, y_out.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["total_rows"])
def stream_combine_kernel(
    x_ptr,
    h_pre_ptr,
    out_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sx_stream,
    sh_row,
    sh_g,
    so_row,
    static_streams: tl.constexpr,
    block_h: tl.constexpr,
):
    """Collapse ``[..., G, H]`` streams into ``[..., H]`` via ``sum_g(h_pre[g] * x[g])``."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)
    acc = _accumulate_stream_read(
        x_ptr,
        h_pre_ptr,
        row * tl.cast(sx_row, tl.int64) + h_i64,
        row * tl.cast(sh_row, tl.int64),
        tl.cast(sx_stream, tl.int64),
        tl.cast(sh_g, tl.int64),
        num_streams,
        h_mask,
        static_streams=static_streams,
        block_h=block_h,
    )
    tl.store(
        out_ptr + row * tl.cast(so_row, tl.int64) + h_i64,
        acc.to(out_ptr.dtype.element_ty),
        mask=h_mask,
    )


@triton.jit(do_not_specialize=["total_rows", "eps", "weight_offset"])
def stream_combine_norm_kernel(
    x_ptr,
    h_pre_ptr,
    w_ptr,
    out_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sx_stream,
    sh_row,
    sh_g,
    sw,
    so_row,
    eps,
    weight_offset,
    static_streams: tl.constexpr,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    block_h: tl.constexpr,
):
    """Single-pass fused ``RMSNorm(sum_g(h_pre[g] * x[g]))`` in FP32."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < hidden_dim
    y_val = _accumulate_stream_read(
        x_ptr,
        h_pre_ptr,
        row * tl.cast(sx_row, tl.int64) + offs_h,
        row * tl.cast(sh_row, tl.int64),
        tl.cast(sx_stream, tl.int64),
        tl.cast(sh_g, tl.int64),
        num_streams,
        h_mask,
        static_streams=static_streams,
        block_h=block_h,
    )
    _rms_norm_and_store(
        y_val,
        w_ptr,
        out_ptr,
        row * tl.cast(so_row, tl.int64),
        offs_h,
        tl.cast(sw, tl.int64),
        h_mask,
        hidden_dim,
        eps,
        weight_offset,
        has_norm=True,
        has_weight=has_weight,
        has_weight_offset=has_weight_offset,
    )


@triton.jit(do_not_specialize=["total_rows"])
def stream_step_kernel(
    x_ptr,
    branch_ptr,
    h_res_ptr,
    h_post_ptr,
    h_pre_ptr,
    h_pre_aux_ptr,
    out_ptr,
    read_out_ptr,
    aux_out_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sx_stream,
    sb_row,
    shr_row,
    shr_i,
    shr_j,
    shp_row,
    shp_g,
    shpre_row,
    shpre_g,
    shaux_row,
    shaux_g,
    so_row,
    so_stream,
    sro_row,
    sao_row,
    res_mode: tl.constexpr,
    static_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_read: tl.constexpr,
    has_aux_read: tl.constexpr,
    block_h: tl.constexpr,
):
    """Fused multi-stream update + optional 1-or-2 linear reads (safe when ``out == x``)."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)

    x_base = row * tl.cast(sx_row, tl.int64) + h_i64
    br_base = row * tl.cast(sb_row, tl.int64) + h_i64
    out_row_base = row * tl.cast(so_row, tl.int64)
    hr_base = row * tl.cast(shr_row, tl.int64)
    hp_base = row * tl.cast(shp_row, tl.int64)
    hpre_base = row * tl.cast(shpre_row, tl.int64)
    haux_base = row * tl.cast(shaux_row, tl.int64)

    if res_mode == 2:
        y_acc, y_aux_acc = _step_full_matrix_tile(
            x_ptr,
            branch_ptr,
            h_res_ptr,
            h_post_ptr,
            h_pre_ptr,
            h_pre_aux_ptr,
            out_ptr,
            x_base,
            br_base,
            out_row_base,
            h_i64,
            hr_base,
            hp_base,
            hpre_base,
            haux_base,
            tl.cast(sx_stream, tl.int64),
            tl.cast(so_stream, tl.int64),
            tl.cast(shr_i, tl.int64),
            tl.cast(shr_j, tl.int64),
            tl.cast(shp_g, tl.int64),
            tl.cast(shpre_g, tl.int64),
            tl.cast(shaux_g, tl.int64),
            num_streams,
            h_mask,
            block_g=block_g,
            has_read=has_read,
            has_aux_read=has_aux_read,
            block_h=block_h,
        )
    else:
        y_acc, y_aux_acc = _step_diag_or_id_tile(
            x_ptr,
            branch_ptr,
            h_res_ptr,
            h_post_ptr,
            h_pre_ptr,
            h_pre_aux_ptr,
            out_ptr,
            x_base,
            br_base,
            out_row_base + h_i64,
            hr_base,
            hp_base,
            hpre_base,
            haux_base,
            tl.cast(sx_stream, tl.int64),
            tl.cast(so_stream, tl.int64),
            tl.cast(shr_i, tl.int64),
            tl.cast(shp_g, tl.int64),
            tl.cast(shpre_g, tl.int64),
            tl.cast(shaux_g, tl.int64),
            num_streams,
            h_mask,
            res_mode=res_mode,
            static_streams=static_streams,
            has_read=has_read,
            has_aux_read=has_aux_read,
            block_h=block_h,
        )

    if has_read:
        tl.store(
            read_out_ptr + row * tl.cast(sro_row, tl.int64) + h_i64,
            y_acc.to(read_out_ptr.dtype.element_ty),
            mask=h_mask,
        )
    if has_aux_read:
        tl.store(
            aux_out_ptr + row * tl.cast(sao_row, tl.int64) + h_i64,
            y_aux_acc.to(aux_out_ptr.dtype.element_ty),
            mask=h_mask,
        )


@triton.jit(
    do_not_specialize=["total_rows", "eps", "weight_offset", "aux_eps", "aux_weight_offset"]
)
def stream_step_norm_kernel(
    x_ptr,
    branch_ptr,
    h_res_ptr,
    h_post_ptr,
    h_pre_ptr,
    h_pre_aux_ptr,
    nw_ptr,
    aux_nw_ptr,
    out_ptr,
    read_out_ptr,
    aux_out_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sx_stream,
    sb_row,
    shr_row,
    shr_i,
    shp_row,
    shp_g,
    shpre_row,
    shpre_g,
    shaux_row,
    shaux_g,
    snw,
    saux_nw,
    so_row,
    so_stream,
    sro_row,
    sao_row,
    eps,
    weight_offset,
    aux_eps,
    aux_weight_offset,
    res_mode: tl.constexpr,
    static_streams: tl.constexpr,
    has_aux_read: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_offset: tl.constexpr,
    has_aux_norm: tl.constexpr,
    has_aux_norm_weight: tl.constexpr,
    has_aux_norm_offset: tl.constexpr,
    block_h: tl.constexpr,
):
    """Single-pass fused identity/diagonal stream update + 1-or-2 reads + independent RMSNorm(s)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    offs_h = tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < hidden_dim

    y_acc, y_aux_acc = _step_diag_or_id_tile(
        x_ptr,
        branch_ptr,
        h_res_ptr,
        h_post_ptr,
        h_pre_ptr,
        h_pre_aux_ptr,
        out_ptr,
        row * tl.cast(sx_row, tl.int64) + offs_h,
        row * tl.cast(sb_row, tl.int64) + offs_h,
        row * tl.cast(so_row, tl.int64) + offs_h,
        row * tl.cast(shr_row, tl.int64),
        row * tl.cast(shp_row, tl.int64),
        row * tl.cast(shpre_row, tl.int64),
        row * tl.cast(shaux_row, tl.int64),
        tl.cast(sx_stream, tl.int64),
        tl.cast(so_stream, tl.int64),
        tl.cast(shr_i, tl.int64),
        tl.cast(shp_g, tl.int64),
        tl.cast(shpre_g, tl.int64),
        tl.cast(shaux_g, tl.int64),
        num_streams,
        h_mask,
        res_mode=res_mode,
        static_streams=static_streams,
        has_read=True,
        has_aux_read=has_aux_read,
        block_h=block_h,
    )
    _rms_norm_and_store(
        y_acc,
        nw_ptr,
        read_out_ptr,
        row * tl.cast(sro_row, tl.int64),
        offs_h,
        tl.cast(snw, tl.int64),
        h_mask,
        hidden_dim,
        eps,
        weight_offset,
        has_norm=has_norm,
        has_weight=has_norm_weight,
        has_weight_offset=has_norm_offset,
    )
    if has_aux_read:
        _rms_norm_and_store(
            y_aux_acc,
            aux_nw_ptr,
            aux_out_ptr,
            row * tl.cast(sao_row, tl.int64),
            offs_h,
            tl.cast(saux_nw, tl.int64),
            h_mask,
            hidden_dim,
            aux_eps,
            aux_weight_offset,
            has_norm=has_aux_norm,
            has_weight=has_aux_norm_weight,
            has_weight_offset=has_aux_norm_offset,
        )


__all__ = [
    "stream_combine_kernel",
    "stream_combine_norm_kernel",
    "stream_step_kernel",
    "stream_step_norm_kernel",
]
