"""Pure Triton JIT kernels for fused MoE routing.

Provides the three shared GPU kernels orchestrated by ``dispatch.py``:
- ``moe_router_splitk_tc_kernel``: Stage-1 routed-only Split-K Tensor Core / WMMA projection
  for same-dtype ``fp16``/``bf16`` multi-token routing with optional piggybacked ConvRot prep.
- ``moe_router_splitk_simt_kernel``: Exact-FP32 Split-K SIMT projection (including optional
  ``shared_gate_weight``, piggybacked ConvRot prep, and single-launch fused last-CTA top-k).
- ``moe_router_reduce_topk_kernel``: Stage-2 register-resident Split-K reduction, FP32 scoring,
  uint64 ``tl.topk``, renormalization/scaling, optional shared experts, and optional ConvRot prep.
"""

# Triton JIT kernels use tl.constexpr / tl.static_range / tl.topk forms beyond static stubs.
# pyright: reportArgumentType=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    arrive_last_cta,
    f32_to_sortable_u32,
    gdc_launch_dependents,
    gdc_wait,
    sortable_u32_to_f32,
    splitk_tile_bounds,
)
from piper_kernels._triton.warp32 import convrot_quantize_row_warp32

# Stage-2 shared-gate modes: 0=ungated/none, 1=reduce SIMT partials, 2=fused exact-FP32 dot.
SG_MODE_NONE = 0
SG_MODE_PARTIALS = 1
SG_MODE_FUSED = 2


@triton.jit
def _normalize_topk_weights(
    out_vals,
    mask_k,
    scaling_factor,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_corr: tl.constexpr,
):
    """Apply post-selection renormalization and scaling to selected ``top_k`` weights."""
    if not is_sigmoid and renormalize and not has_corr:
        top_max = tl.max(tl.where(mask_k, out_vals, -float("inf")), axis=0)
        exp_top = tl.where(mask_k, tl.exp(out_vals - top_max), 0.0)
        out_vals = exp_top / tl.sum(exp_top, axis=0)
    elif renormalize:
        denom = tl.sum(tl.where(mask_k, out_vals, 0.0), axis=0)
        out_vals = out_vals / tl.maximum(denom, 1e-20)
    return out_vals * scaling_factor


@triton.jit
def _sum_splitk_partials(
    row_partials_ptr,
    col_idx,
    mask,
    stride_psk,
    split_k: tl.constexpr,
    use_cg: tl.constexpr = False,
):
    """Sum ``split_k`` contiguous-column partial logits along ``col_idx`` for one token."""
    acc = tl.zeros(col_idx.shape, dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        acc += tl.load(
            row_partials_ptr + sk * stride_psk + col_idx,
            mask=mask,
            other=0.0,
            cache_modifier=".cg" if use_cg else "",
        ).to(tl.float32)
    return acc


@triton.jit
def _select_topk_u64(sel, mask_e, offs_e, block_k_out: tl.constexpr):
    """Select exact FP32 top-k values and lowest-index tie-broken IDs via ``tl.topk``."""
    u_sel = f32_to_sortable_u32(sel)
    inv_idx = tl.cast(0xFFFFFFFF, tl.uint32) - offs_e.to(tl.uint32)
    keys = tl.where(
        mask_e, (u_sel.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), tl.cast(0, tl.uint64)
    )
    top_keys = tl.topk(keys, block_k_out, descending=True)
    out_ids = (tl.cast(0xFFFFFFFF, tl.uint32) - (top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_vals = sortable_u32_to_f32((top_keys >> 32).to(tl.uint32))
    return out_ids, out_vals


@triton.jit
def _dot_shared_gate_row(
    x_row_ptr,
    sw_row_ptr,
    hidden_size,
    stride_xk,
    stride_swk,
    block_sg_k: tl.constexpr,
    sg_k_contiguous: tl.constexpr,
):
    """Compute exact-FP32 ``sigmoid(dot(x[row], sw[s]))`` for one shared gate row."""
    acc = tl.zeros((block_sg_k,), dtype=tl.float32)
    for k0 in range(0, hidden_size, block_sg_k):
        offs_k = k0 + tl.arange(0, block_sg_k)
        mk = offs_k < hidden_size
        ki = offs_k.to(tl.int64)
        x_off = ki if sg_k_contiguous else ki * stride_xk
        sw_off = ki if sg_k_contiguous else ki * stride_swk
        xv = tl.load(x_row_ptr + x_off, mask=mk, other=0.0).to(tl.float32)
        wv = tl.load(sw_row_ptr + sw_off, mask=mk, other=0.0).to(tl.float32)
        acc += xv * wv
    return tl.sigmoid(tl.sum(acc, axis=0))


@triton.jit
def _store_shared_experts_from_partials(
    row_partials_ptr,
    row_ids_ptr,
    row_weights_ptr,
    num_experts,
    top_k,
    num_shared_experts,
    num_shared_gates,
    stride_psk,
    split_k: tl.constexpr,
    block_s: tl.constexpr,
    from_partials: tl.constexpr,
    use_cg: tl.constexpr = False,
):
    """Append always-on shared-expert IDs with ungated (1.0) or partial-reduced sigmoid weights."""
    offs_s = tl.arange(0, block_s)
    mask_s = offs_s < num_shared_experts
    offs_s_out = (top_k + offs_s).to(tl.int64)
    if from_partials:
        col_idx = tl.cast(num_experts, tl.int64) + tl.where(
            num_shared_gates > 1, tl.where(mask_s, offs_s, 0), 0
        ).to(tl.int64)
        shared_w = tl.sigmoid(
            _sum_splitk_partials(
                row_partials_ptr, col_idx, mask_s, stride_psk, split_k, use_cg=use_cg
            )
        )
    else:
        shared_w = tl.full([block_s], 1.0, dtype=tl.float32)
    tl.store(row_ids_ptr + offs_s_out, num_experts + offs_s.to(tl.int32), mask=mask_s)
    tl.store(row_weights_ptr + offs_s_out, shared_w, mask=mask_s)


@triton.jit
def _store_shared_experts_fused(
    x_ptr,
    sw_ptr,
    row_ids_ptr,
    row_weights_ptr,
    row,
    num_experts,
    hidden_size,
    top_k,
    num_shared_experts,
    num_shared_gates,
    stride_xm,
    stride_xk,
    stride_swe,
    stride_swk,
    block_s: tl.constexpr,
    block_sg_k: tl.constexpr,
    sg_k_contiguous: tl.constexpr,
):
    """Append always-on shared-expert IDs with fused exact-FP32 ``sigmoid(x @ sw.T)`` weights."""
    x_row_ptr = x_ptr + row * stride_xm
    if num_shared_gates == 1:
        offs_s = tl.arange(0, block_s)
        mask_s = offs_s < num_shared_experts
        offs_s_out = (top_k + offs_s).to(tl.int64)
        sw_val = _dot_shared_gate_row(
            x_row_ptr,
            sw_ptr,
            hidden_size,
            stride_xk,
            stride_swk,
            block_sg_k=block_sg_k,
            sg_k_contiguous=sg_k_contiguous,
        )
        tl.store(row_ids_ptr + offs_s_out, num_experts + offs_s.to(tl.int32), mask=mask_s)
        tl.store(
            row_weights_ptr + offs_s_out,
            tl.full([block_s], 0.0, dtype=tl.float32) + sw_val,
            mask=mask_s,
        )
    else:
        for s_idx in range(num_shared_experts):
            sw_val = _dot_shared_gate_row(
                x_row_ptr,
                sw_ptr + tl.cast(s_idx, tl.int64) * stride_swe,
                hidden_size,
                stride_xk,
                stride_swk,
                block_sg_k=block_sg_k,
                sg_k_contiguous=sg_k_contiguous,
            )
            out_pos = tl.cast(top_k + s_idx, tl.int64)
            tl.store(row_ids_ptr + out_pos, tl.cast(num_experts + s_idx, tl.int32))
            tl.store(row_weights_ptr + out_pos, sw_val)


@triton.jit
def _tc_k_step(
    x_ptr,
    w_ptr,
    acc,
    kt,
    safe_m,
    safe_n,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    k_aligned: tl.constexpr,
    wait_pdl: tl.constexpr,
):
    """Accumulate one ``[block_m, block_n]`` TC/WMMA K-tile, prefetching weights before PDL wait."""
    offs_k = kt * block_k + tl.arange(0, block_k)
    k_i64 = offs_k.to(tl.int64)
    k_w = k_i64 if k_contiguous else k_i64 * stride_wk
    w_ptrs = w_ptr + safe_n[None, :] * stride_we + k_w[:, None]
    if k_aligned:
        w_tile = tl.load(w_ptrs, eviction_policy="evict_first")
    else:
        w_tile = tl.load(
            w_ptrs,
            mask=(offs_k < hidden_size)[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
    gdc_wait(wait_pdl)
    k_x = k_i64 if k_contiguous else k_i64 * stride_xk
    x_ptrs = x_ptr + safe_m[:, None] * stride_xm + k_x[None, :]
    if k_aligned:
        x_tile = tl.load(x_ptrs)
    else:
        x_tile = tl.load(x_ptrs, mask=(offs_k < hidden_size)[None, :], other=0.0)
    return tl.dot(x_tile, w_tile, acc=acc, out_dtype=tl.float32)


@triton.jit
def _stage1_prep_row(
    x_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    hidden_size,
    stride_xm,
    stride_xk,
    group_size: tl.constexpr,
    prep_block_size: tl.constexpr,
    prep_chunks: tl.constexpr,
    has_static_scale: tl.constexpr,
    k_contiguous: tl.constexpr,
    use_pdl: tl.constexpr,
    launch_dependents: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Run one Stage-1 piggybacked ConvRot INT8 prep CTA with PDL wait/signal framing."""
    gdc_wait(use_pdl)
    convrot_quantize_row_warp32(
        x_ptr,
        q_ptr,
        scale_ptr,
        static_scale_ptr,
        row,
        hidden_size,
        stride_xm,
        stride_xk,
        group_size=group_size,
        block_size=prep_block_size,
        num_chunks=prep_chunks,
        has_static_scale=has_static_scale,
        k_contiguous=k_contiguous,
        accelerator_backend=accelerator_backend,
    )
    gdc_launch_dependents(launch_dependents)


@triton.jit
def _router_reduce_topk_routed(
    row_partials_ptr,
    bias_ptr,
    corr_ptr,
    row_ids_ptr,
    row_weights_ptr,
    num_experts,
    top_k,
    stride_psk,
    stride_b,
    stride_c,
    scaling_factor,
    split_k: tl.constexpr,
    block_e: tl.constexpr,
    block_k_out: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    preload_bias_pdl: tl.constexpr,
    use_cg: tl.constexpr,
):
    """Reduce routed Split-K partials, score, run uint64 ``tl.topk``, and store one token row."""
    offs_e = tl.arange(0, block_e)
    offs_e_i64, mask_e = offs_e.to(tl.int64), offs_e < num_experts
    offs_k_out = tl.arange(0, block_k_out)
    mask_k_out = offs_k_out < top_k

    # Under standalone Stage-2 PDL, preload read-only bias while Stage 1 finishes without ever
    # holding bias, corr, and z live simultaneously (preserves 0-spill through E=2048, top_k=64).
    bias_pre = (
        tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
        if (preload_bias_pdl and has_bias)
        else tl.zeros([block_e], dtype=tl.float32)
    )
    gdc_wait(preload_bias_pdl)

    z = _sum_splitk_partials(
        row_partials_ptr, offs_e_i64, mask_e, stride_psk, split_k, use_cg=use_cg
    )
    if has_bias:
        z += (
            bias_pre
            if preload_bias_pdl
            else tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
        )
    z = tl.where(mask_e, z, -float("inf"))

    z_max, sum_exp = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    if has_corr:
        corr_vec = tl.load(corr_ptr + offs_e_i64 * stride_c, mask=mask_e, other=0.0).to(tl.float32)
        if is_sigmoid:
            scores = tl.where(mask_e, tl.sigmoid(z), 0.0)
        else:
            z_max = tl.max(z, axis=0)
            exp_z = tl.where(mask_e, tl.exp(z - z_max), 0.0)
            sum_exp = tl.sum(exp_z, axis=0)
            scores = exp_z / sum_exp
        sel = tl.where(mask_e, scores + corr_vec, -float("inf"))
    elif is_sigmoid or renormalize:
        # Monotonic sigmoid and renorm(topk(softmax(z))) == softmax(topk(z)) both
        # select directly on raw logits, skipping full-E exp/sigmoid.
        sel = z
    else:
        exp_z = tl.where(mask_e, tl.exp(z - tl.max(z, axis=0)), 0.0)
        sel = exp_z / tl.sum(exp_z, axis=0)

    out_ids, out_vals = _select_topk_u64(sel, mask_e, offs_e, block_k_out)
    if has_corr:
        safe_ids = tl.where(mask_k_out, out_ids, 0).to(tl.int64)
        z_top = _sum_splitk_partials(
            row_partials_ptr, safe_ids, mask_k_out, stride_psk, split_k, use_cg=use_cg
        )
        if has_bias:
            z_top += tl.load(bias_ptr + safe_ids * stride_b, mask=mask_k_out, other=0.0).to(
                tl.float32
            )
        out_vals = tl.sigmoid(z_top) if is_sigmoid else tl.exp(z_top - z_max) / sum_exp
    elif is_sigmoid:
        out_vals = tl.sigmoid(out_vals)

    out_vals = _normalize_topk_weights(
        out_vals,
        mask_k_out,
        scaling_factor,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_corr=has_corr,
    )
    tl.store(row_ids_ptr + offs_k_out.to(tl.int64), out_ids, mask=mask_k_out)
    tl.store(row_weights_ptr + offs_k_out.to(tl.int64), out_vals, mask=mask_k_out)


@triton.jit
def moe_router_splitk_tc_kernel(
    x_ptr,
    w_ptr,
    partials_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    num_experts,
    hidden_size,
    num_e_tiles,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    k_aligned: tl.constexpr,
    use_pdl: tl.constexpr,
    group_size: tl.constexpr,
    prep_block_size: tl.constexpr,
    prep_chunks: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Stage-1 routed-only Split-K TC/WMMA projection with optional piggybacked ConvRot prep."""
    if prep_chunks > 0:
        pid = tl.program_id(0)
        if pid < rows:
            _stage1_prep_row(
                x_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                pid.to(tl.int64),
                hidden_size,
                stride_xm,
                stride_xk,
                group_size=group_size,
                prep_block_size=prep_block_size,
                prep_chunks=prep_chunks,
                has_static_scale=has_static_scale,
                k_contiguous=k_contiguous,
                use_pdl=use_pdl,
                launch_dependents=use_pdl,
                accelerator_backend=accelerator_backend,
            )
            return
        gpid = pid - rows
        pid_n = gpid % num_e_tiles
        rem = gpid // num_e_tiles
        pid_k = rem % split_k
        pid_m = rem // split_k
    else:
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    mask_m = offs_m < rows
    safe_m = tl.where(mask_m, offs_m, 0).to(tl.int64)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mask_n = offs_n < num_experts
    safe_n = tl.where(mask_n, offs_n, 0).to(tl.int64)

    total_k_tiles = (hidden_size + block_k - 1) // block_k
    k_tile_start, k_tile_end = splitk_tile_bounds(total_k_tiles, pid_k, split_k)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    loop_start = k_tile_start
    if use_pdl and k_tile_start < k_tile_end:
        # Peel only the first K-tile so PDL waits outside the pipelined cp.async loop body.
        acc = _tc_k_step(
            x_ptr,
            w_ptr,
            acc,
            k_tile_start,
            safe_m,
            safe_n,
            hidden_size,
            stride_xm,
            stride_xk,
            stride_we,
            stride_wk,
            block_k=block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            wait_pdl=True,
        )
        loop_start = k_tile_start + 1
    for kt in range(loop_start, k_tile_end):
        acc = _tc_k_step(
            x_ptr,
            w_ptr,
            acc,
            kt,
            safe_m,
            safe_n,
            hidden_size,
            stride_xm,
            stride_xk,
            stride_we,
            stride_wk,
            block_k=block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            wait_pdl=False,
        )

    out_ptrs = (
        partials_ptr
        + (offs_m[:, None].to(tl.int64) * split_k + pid_k.to(tl.int64))
        * tl.cast(num_experts, tl.int64)
        + offs_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])
    gdc_launch_dependents(use_pdl)


@triton.jit
def _simt_k_step(
    x_row_ptrs,
    w_row_ptr,
    acc,
    kt,
    mask_m,
    hidden_size,
    stride_xk,
    stride_wk,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    k_aligned: tl.constexpr,
    wait_pdl: tl.constexpr,
):
    """Accumulate one exact-FP32 SIMT K-tile, prefetching weights before optional PDL wait."""
    offs_k = kt * block_k + tl.arange(0, block_k)
    k_i64 = offs_k.to(tl.int64)
    k_w = k_i64 if k_contiguous else k_i64 * stride_wk
    if k_aligned:
        w_vec = tl.load(w_row_ptr + k_w, eviction_policy="evict_first").to(tl.float32)
    else:
        w_vec = tl.load(
            w_row_ptr + k_w,
            mask=offs_k < hidden_size,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    gdc_wait(wait_pdl)
    k_x = k_i64 if k_contiguous else k_i64 * stride_xk
    x_mask = mask_m[:, None] if k_aligned else (mask_m[:, None] & (offs_k < hidden_size)[None, :])
    x_tile = tl.load(x_row_ptrs + k_x[None, :], mask=x_mask, other=0.0).to(tl.float32)
    return acc + tl.sum(x_tile * w_vec[None, :], axis=1)


@triton.jit
def _simt_k_slice(
    x_ptr,
    w_row_ptr,
    offs_m,
    mask_m,
    k_tile_start,
    k_tile_end,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_wk,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    k_aligned: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Accumulate exact FP32 dot product for one weight row across ``block_m`` tokens."""
    acc = tl.zeros((block_m,), dtype=tl.float32)
    x_row_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    loop_start = k_tile_start
    if use_pdl:
        if k_tile_start < k_tile_end:
            acc = _simt_k_step(
                x_row_ptrs,
                w_row_ptr,
                acc,
                k_tile_start,
                mask_m,
                hidden_size,
                stride_xk,
                stride_wk,
                block_k=block_k,
                k_contiguous=k_contiguous,
                k_aligned=k_aligned,
                wait_pdl=True,
            )
            loop_start = k_tile_start + 1
        else:
            gdc_wait(True)
    for kt in range(loop_start, k_tile_end):
        acc = _simt_k_step(
            x_row_ptrs,
            w_row_ptr,
            acc,
            kt,
            mask_m,
            hidden_size,
            stride_xk,
            stride_wk,
            block_k=block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            wait_pdl=False,
        )
    return acc


@triton.jit(do_not_specialize=["scaling_factor"])
def moe_router_splitk_simt_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    partials_ptr,
    done_cnt_ptr,
    bias_ptr,
    corr_ptr,
    ids_ptr,
    weights_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    num_experts,
    total_cols,
    hidden_size,
    top_k,
    num_shared_experts,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
    stride_b,
    stride_c,
    scaling_factor,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    has_shared_gate: tl.constexpr,
    k_contiguous: tl.constexpr,
    k_aligned: tl.constexpr,
    use_pdl: tl.constexpr,
    group_size: tl.constexpr,
    prep_block_size: tl.constexpr,
    prep_chunks: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    fuse_topk: tl.constexpr = False,
    block_e: tl.constexpr = 16,
    block_k_out: tl.constexpr = 2,
    block_s: tl.constexpr = 2,
    is_sigmoid: tl.constexpr = False,
    renormalize: tl.constexpr = True,
    has_bias: tl.constexpr = False,
    has_corr: tl.constexpr = False,
    has_shared: tl.constexpr = False,
):
    """Exact-FP32 Split-K SIMT projection with optional fused top-k epilogue and ConvRot prep."""
    tl.static_assert((not fuse_topk) or (block_m == 1))
    if prep_chunks > 0:
        pid = tl.program_id(0)
        if pid < rows:
            _stage1_prep_row(
                x_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                pid.to(tl.int64),
                hidden_size,
                stride_xm,
                stride_xk,
                group_size=group_size,
                prep_block_size=prep_block_size,
                prep_chunks=prep_chunks,
                has_static_scale=has_static_scale,
                k_contiguous=k_contiguous,
                use_pdl=use_pdl,
                launch_dependents=use_pdl and (not fuse_topk),
                accelerator_backend=accelerator_backend,
            )
            return
        gpid = pid - rows
        e_idx = tl.cast(gpid % total_cols, tl.int64)
        rem = gpid // total_cols
        pid_k = rem % split_k
        pid_m = rem // split_k
    else:
        e_idx = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    mask_m = offs_m < rows
    total_k_tiles = (hidden_size + block_k - 1) // block_k
    k_tile_start, k_tile_end = splitk_tile_bounds(total_k_tiles, pid_k, split_k)

    # Keep w_ptr and sw_ptr branches distinct because SIMT supports mixed weight dtypes.
    if has_shared_gate and e_idx >= num_experts:
        acc = _simt_k_slice(
            x_ptr,
            sw_ptr + (e_idx - num_experts) * stride_swe,
            offs_m,
            mask_m,
            k_tile_start,
            k_tile_end,
            hidden_size,
            stride_xm,
            stride_xk,
            stride_swk,
            block_m=block_m,
            block_k=block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            use_pdl=use_pdl,
        )
    else:
        acc = _simt_k_slice(
            x_ptr,
            w_ptr + e_idx * stride_we,
            offs_m,
            mask_m,
            k_tile_start,
            k_tile_end,
            hidden_size,
            stride_xm,
            stride_xk,
            stride_wk,
            block_m=block_m,
            block_k=block_k,
            k_contiguous=k_contiguous,
            k_aligned=k_aligned,
            use_pdl=use_pdl,
        )

    out_ptrs = (
        partials_ptr
        + (offs_m.to(tl.int64) * split_k + pid_k.to(tl.int64)) * tl.cast(total_cols, tl.int64)
        + e_idx
    )
    tl.store(out_ptrs, acc, mask=mask_m, cache_modifier=".cg" if fuse_topk else "")
    if fuse_topk:
        row = pid_m.to(tl.int64)
        if arrive_last_cta(
            done_cnt_ptr + row, total_cols * split_k, accelerator_backend, reset_on_last=True
        ):
            gdc_launch_dependents(use_pdl)
            stride_psk = tl.cast(total_cols, tl.int64)
            row_partials_ptr = partials_ptr + row * (split_k * stride_psk)
            row_out_off = row * tl.cast(top_k + num_shared_experts, tl.int64)
            row_ids_ptr, row_weights_ptr = ids_ptr + row_out_off, weights_ptr + row_out_off
            _router_reduce_topk_routed(
                row_partials_ptr,
                bias_ptr,
                corr_ptr,
                row_ids_ptr,
                row_weights_ptr,
                num_experts,
                top_k,
                stride_psk,
                stride_b,
                stride_c,
                scaling_factor,
                split_k=split_k,
                block_e=block_e,
                block_k_out=block_k_out,
                is_sigmoid=is_sigmoid,
                renormalize=renormalize,
                has_bias=has_bias,
                has_corr=has_corr,
                preload_bias_pdl=False,
                use_cg=True,
            )
            # All block_e registers are now dead; run shared-expert append with 0 register spills.
            if has_shared:
                _store_shared_experts_from_partials(
                    row_partials_ptr,
                    row_ids_ptr,
                    row_weights_ptr,
                    num_experts,
                    top_k,
                    num_shared_experts,
                    total_cols - num_experts,
                    stride_psk,
                    split_k=split_k,
                    block_s=block_s,
                    from_partials=has_shared_gate,
                    use_cg=True,
                )
    else:
        gdc_launch_dependents(use_pdl)


@triton.jit(do_not_specialize=["scaling_factor"])
def moe_router_reduce_topk_kernel(
    partials_ptr,
    x_ptr,
    sw_ptr,
    bias_ptr,
    corr_ptr,
    ids_ptr,
    weights_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    num_experts,
    hidden_size,
    top_k,
    num_shared_experts,
    num_shared_gates,
    stride_xm,
    stride_xk,
    stride_swe,
    stride_swk,
    stride_b,
    stride_c,
    scaling_factor,
    split_k: tl.constexpr,
    block_e: tl.constexpr,
    block_k_out: tl.constexpr,
    block_s: tl.constexpr,
    block_sg_k: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    has_shared: tl.constexpr,
    sg_mode: tl.constexpr,
    sg_k_contiguous: tl.constexpr,
    use_pdl: tl.constexpr,
    group_size: tl.constexpr,
    prep_block_size: tl.constexpr,
    prep_chunks: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Stage-2 fused Split-K reduction, FP32 scoring, ``tl.topk``, shared experts, and prep."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return

    stride_psk = tl.cast(num_experts + num_shared_gates if sg_mode == 1 else num_experts, tl.int64)
    row_partials_ptr = partials_ptr + row * (split_k * stride_psk)
    row_out_off = row * tl.cast(top_k + num_shared_experts, tl.int64)
    row_ids_ptr, row_weights_ptr = ids_ptr + row_out_off, weights_ptr + row_out_off

    _router_reduce_topk_routed(
        row_partials_ptr,
        bias_ptr,
        corr_ptr,
        row_ids_ptr,
        row_weights_ptr,
        num_experts,
        top_k,
        stride_psk,
        stride_b,
        stride_c,
        scaling_factor,
        split_k=split_k,
        block_e=block_e,
        block_k_out=block_k_out,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_bias=has_bias,
        has_corr=has_corr,
        preload_bias_pdl=use_pdl,
        use_cg=False,
    )
    # All block_e registers are now dead; run shared-expert & ConvRot prep with 0 register spills.
    if has_shared:
        if sg_mode == 2:
            _store_shared_experts_fused(
                x_ptr,
                sw_ptr,
                row_ids_ptr,
                row_weights_ptr,
                row,
                num_experts,
                hidden_size,
                top_k,
                num_shared_experts,
                num_shared_gates,
                stride_xm,
                stride_xk,
                stride_swe,
                stride_swk,
                block_s=block_s,
                block_sg_k=block_sg_k,
                sg_k_contiguous=sg_k_contiguous,
            )
        else:
            _store_shared_experts_from_partials(
                row_partials_ptr,
                row_ids_ptr,
                row_weights_ptr,
                num_experts,
                top_k,
                num_shared_experts,
                num_shared_gates,
                stride_psk,
                split_k=split_k,
                block_s=block_s,
                from_partials=sg_mode == 1,
                use_cg=False,
            )
    if prep_chunks > 0:
        convrot_quantize_row_warp32(
            x_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row,
            hidden_size,
            stride_xm,
            stride_xk,
            group_size=group_size,
            block_size=prep_block_size,
            num_chunks=prep_chunks,
            has_static_scale=has_static_scale,
            k_contiguous=sg_k_contiguous,
            accelerator_backend=accelerator_backend,
        )


__all__ = [
    "SG_MODE_FUSED",
    "SG_MODE_NONE",
    "SG_MODE_PARTIALS",
    "moe_router_reduce_topk_kernel",
    "moe_router_splitk_simt_kernel",
    "moe_router_splitk_tc_kernel",
]
