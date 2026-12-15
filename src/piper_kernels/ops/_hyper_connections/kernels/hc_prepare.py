"""Pure-Triton fused low-rank Hyper-Connections (``hc_prepare``) dense kernels."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import arrive_last_cta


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
    down_scale,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    split_k: tl.constexpr,
    block_r: tl.constexpr,
):
    """Reduce Split-K partials for one ``block_r`` bottleneck slice and apply scale/bias/SiLU."""
    h_low = tl.zeros((block_r,), dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        h_low += tl.load(partials_ptr + sk * n_down + r_i64, mask=r_mask, other=0.0)
    h_low = h_low * down_scale
    if has_down_bias:
        h_low += tl.load(down_bias_ptr + r_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h_low = h_low * tl.sigmoid(h_low)
    return tl.where(r_mask, h_low, 0.0)


@triton.jit(do_not_specialize=["down_scale"])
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
    down_scale,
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
):
    """Single-token fused partial reduction + activation + ``up_proj`` + ``hc_gate_mix``."""
    pid_h = tl.program_id(0)
    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    h_i64 = offs_h.to(tl.int64)
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    sw_up_i64 = tl.cast(sw_up_row, tl.int64)

    if has_inj and pid_h == 0:
        g_offs = tl.arange(0, block_g)
        g_mask = g_offs < num_streams
        g_i64 = g_offs.to(tl.int64)
        inj_acc = tl.zeros((block_g,), dtype=tl.float32)
        for sk in tl.static_range(0, split_k):
            inj_acc += tl.load(
                partials_ptr + sk * n_down + rank + g_i64,
                mask=g_mask,
                other=0.0,
            )
        if has_inj_bias:
            inj_acc += tl.load(inj_bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)
        tl.store(inj_out_ptr + g_i64, inj_acc.to(inj_out_ptr.dtype.element_ty), mask=g_mask)

    mix_acc = tl.zeros((block_h,), dtype=tl.float32)
    if r_fits:
        offs_r = tl.arange(0, block_r)
        r_mask = offs_r < rank
        r_i64 = offs_r.to(tl.int64)
        h_low = _reduce_m1_low_chunk(
            partials_ptr,
            down_bias_ptr,
            r_i64,
            r_mask,
            n_down,
            down_scale,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            split_k=split_k,
            block_r=block_r,
        )
        for g in tl.static_range(0, num_streams):
            row_ids = g * h_dim_i64 + h_i64
            w_tile = tl.load(
                w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
                mask=h_mask[:, None] & r_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            gate = tl.sum(w_tile * h_low[None, :], axis=1)
            if has_up_bias:
                gate += tl.load(up_bias_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + row_ids, mask=h_mask, other=0.0).to(tl.float32)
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
                    down_scale,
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


@triton.jit
def _store_hc_down_tile(
    acc,
    down_bias_ptr,
    inj_bias_ptr,
    h_act_ptr,
    inj_out_ptr,
    m_i64,
    m_mask,
    col_start,
    offs_n,
    n_i64,
    n_mask,
    rank,
    num_streams,
    down_scale,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    block_n: tl.constexpr,
):
    """Apply ``down_scale``, bias, and optional SiLU to ``acc`` and store ``h_act`` / ``inj``."""
    rank_i64 = tl.cast(rank, tl.int64)
    if has_inj and (col_start + block_n > rank):
        num_streams_i64 = tl.cast(num_streams, tl.int64)
        is_inj = (offs_n >= rank) & n_mask
        inj_idx = n_i64 - rank_i64
        inj_val = acc
        if has_inj_bias:
            inj_val = (
                inj_val
                + tl.load(inj_bias_ptr + inj_idx, mask=is_inj, other=0.0).to(tl.float32)[None, :]
            )
        tl.store(
            inj_out_ptr + m_i64[:, None] * num_streams_i64 + inj_idx[None, :],
            inj_val.to(inj_out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & is_inj[None, :],
        )
    if (not has_inj) or (col_start < rank):
        is_r = offs_n < rank
        h_val = acc * down_scale
        if has_down_bias:
            h_val = (
                h_val + tl.load(down_bias_ptr + n_i64, mask=is_r, other=0.0).to(tl.float32)[None, :]
            )
        if use_silu:
            h_val = h_val * tl.sigmoid(h_val)
        tl.store(
            h_act_ptr + m_i64[:, None] * rank_i64 + n_i64[None, :],
            h_val.to(h_act_ptr.dtype.element_ty),
            mask=m_mask[:, None] & is_r[None, :],
        )


@triton.jit(do_not_specialize=["total_rows", "down_scale"])
def hc_down_tc_kernel(
    x_ptr,
    w_down_ptr,
    w_inj_ptr,
    partials_ptr,
    done_cnt_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    h_act_ptr,
    inj_out_ptr,
    total_rows,
    rank,
    num_streams,
    flat_dim,
    n_down,
    sx_row,
    sw_down_row,
    sw_inj_row,
    down_scale,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Small-batch Tensor-Core/WMMA Split-K ``down_proj`` (+ optional ``inject_proj``).

    Fuses Split-K reduction, ``down_scale``, bias, optional SiLU, and ``inject_out`` into
    this single launch via :func:`arrive_last_cta` over 16-byte-aligned tile-major partials
    (or stores directly from FP32 registers when ``split_k == 1``). For FP16 inputs, callers
    pass an FP32 ``h_act_ptr`` so bottleneck values above 65,504 never overflow before
    :func:`hc_up_mix_packed_tc_kernel`.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    sx_i64 = tl.cast(sx_row, tl.int64)
    x_row_ptrs = x_ptr + offs_m.to(tl.int64) * sx_i64

    col_start = pid_n * block_n
    offs_n = col_start + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    sw_dn_i64 = tl.cast(sw_down_row, tl.int64)
    sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)

    if has_inj:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            w_inj_ptr + (offs_n.to(tl.int64) - rank) * sw_inj_i64,
            w_down_ptr + offs_n.to(tl.int64) * sw_dn_i64,
        )
    else:
        w_row_ptrs = w_down_ptr + offs_n.to(tl.int64) * sw_dn_i64

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k0 in range(k_start, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < flat_dim
        k_i64 = offs_k.to(tl.int64)
        x_tile = tl.load(
            x_row_ptrs[:, None] + k_i64[None, :],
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

    m_i64 = offs_m.to(tl.int64)
    n_i64 = offs_n.to(tl.int64)

    if split_k == 1:
        _store_hc_down_tile(
            acc,
            down_bias_ptr,
            inj_bias_ptr,
            h_act_ptr,
            inj_out_ptr,
            m_i64,
            m_mask,
            col_start,
            offs_n,
            n_i64,
            n_mask,
            rank,
            num_streams,
            down_scale,
            use_silu=use_silu,
            has_down_bias=has_down_bias,
            has_inj=has_inj,
            has_inj_bias=has_inj_bias,
            block_n=block_n,
        )
    else:
        tile_id = pid_m.to(tl.int64) * tl.num_programs(0) + pid_n
        tile_elems: tl.constexpr = block_m * block_n
        local_off = (tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]).to(
            tl.int64
        )
        tile_base = tile_id * (split_k * tile_elems)
        tl.store(
            partials_ptr + tile_base + pid_k.to(tl.int64) * tile_elems + local_off,
            acc,
            cache_modifier=".cg",
        )
        if arrive_last_cta(
            done_cnt_ptr + tile_id,
            split_k,
            accelerator_backend,
            reset_on_last=True,
        ):
            acc_sum = tl.zeros((block_m, block_n), dtype=tl.float32)
            for sk in range(split_k):
                acc_sum += tl.load(
                    partials_ptr + tile_base + sk * tile_elems + local_off,
                    cache_modifier=".cg",
                )
            _store_hc_down_tile(
                acc_sum,
                down_bias_ptr,
                inj_bias_ptr,
                h_act_ptr,
                inj_out_ptr,
                m_i64,
                m_mask,
                col_start,
                offs_n,
                n_i64,
                n_mask,
                rank,
                num_streams,
                down_scale,
                use_silu=use_silu,
                has_down_bias=has_down_bias,
                has_inj=has_inj,
                has_inj_bias=has_inj_bias,
                block_n=block_n,
            )


@triton.jit
def _rescale_h_fp32(h_act, out_dtype: tl.constexpr):
    """Dynamically rescale an FP32 bottleneck tile per row before casting to ``out_dtype``."""
    row_scale = tl.maximum(tl.max(tl.abs(h_act), axis=1), 32768.0) * (1.0 / 32768.0)
    inv_scale = 1.0 / row_scale
    return (h_act * inv_scale[:, None]).to(out_dtype), row_scale


@triton.jit(do_not_specialize=["total_rows"])
def hc_up_mix_packed_tc_kernel(
    h_act_ptr,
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
    scale_h_fp32: tl.constexpr,
    has_up_bias: tl.constexpr,
    r_fits: tl.constexpr,
    block_m: tl.constexpr,
    block_h: tl.constexpr,
    block_r: tl.constexpr,
):
    """Packed Tensor-Core/WMMA ``up_proj`` + ``sigmoid`` gating + stream mean over ``G``.

    When ``scale_h_fp32`` is True (FP16 path), ``h_act_ptr`` holds FP32 bottleneck activations
    that are dynamically rescaled per row/chunk by ``max(max(|h|) / 32768, 1.0)`` before
    casting to FP16 for ``tl.dot`` so finite values above 65,504 never overflow.
    """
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
        # Rescale/cast FP32 h_act before loading w_tile so both tiles are not live together.
        if scale_h_fp32:
            h_in, row_scale = _rescale_h_fp32(h_act, w_up_ptr.dtype.element_ty)
        else:
            h_in, row_scale = h_act, None
        w_tile = tl.load(
            w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
            mask=gh_mask[:, None] & r_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        if row_scale is not None:
            gate = tl.dot(h_in, tl.trans(w_tile), out_dtype=tl.float32) * row_scale[:, None]
        else:
            gate = tl.dot(h_in, tl.trans(w_tile), out_dtype=tl.float32)
    else:
        gate = tl.zeros((block_m, gh), dtype=tl.float32)
        # Keep num_stages=1 when rescaling FP32 h_act so Triton does not multi-buffer
        # 32-bit h_act tiles in shared memory before the per-row max reduction.
        for r0 in tl.range(0, rank, block_r, num_stages=1 if scale_h_fp32 else None):
            offs_r = r0 + tl.arange(0, block_r)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            h_act = tl.load(
                h_act_ptr + m_i64[:, None] * rank_i64 + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            if scale_h_fp32:
                h_in, chunk_scale = _rescale_h_fp32(h_act, w_up_ptr.dtype.element_ty)
            else:
                h_in, chunk_scale = h_act, None
            w_tile = tl.load(
                w_up_ptr + row_ids[:, None] * sw_up_i64 + r_i64[None, :],
                mask=gh_mask[:, None] & r_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            if chunk_scale is not None:
                gate += tl.dot(h_in, tl.trans(w_tile), out_dtype=tl.float32) * chunk_scale[:, None]
            else:
                gate = tl.dot(h_in, tl.trans(w_tile), gate, out_dtype=tl.float32)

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
