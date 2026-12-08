"""Triton kernels and GPU launch orchestration for fused MoE routing.

Selects between two paths so single-token decode, speculative verify / small-batch
decode, and large-batch prefill all stay close to hardware limits:

1. **Decode & small-batch (``M == 1`` SIMT, ``2 <= M <= 64`` low-precision TC/WMMA on
   SM12x/RDNA4, ``2 <= M <= 4`` routed-only or ``2 <= M <= 8`` shared-gate 16-bit SIMT on
   SM8x with TC above, ``2 <= M <= 32`` FP32 / mixed-dtype SIMT):**
   - **Stage 1:** Routed-only Split-K Tensor Core / RDNA4 WMMA GEMM
     (``_moe_router_splitk_tc_kernel``) for same-dtype ``fp16``/``bf16`` multi-token weights,
     or exact-FP32 Split-K SIMT (``_moe_router_splitk_simt_kernel``, including optional
     ``shared_gate_weight`` so cold ``M == 1`` reads stay overlapped) for ``M == 1`` and
     ``fp32`` / mixed-dtype weights. On SM12x, both prefetch the first cold weight tile before
     ``gdc_wait`` and signal Stage 2 via PDL ``gdc_launch_dependents``.
   - **Stage 2:** ``_moe_router_reduce_topk_kernel`` reduces Split-K partials in registers,
     applies FP32 scoring, selects top-k via exact uint64 ``tl.topk``, renormalizes/scales,
     and appends optional shared experts (computing L2-hot ``shared_gate_weight`` dot products
     directly for TC and BLAS paths so Stage 1 stays routed-only).
2. **Large-batch prefill / overflow bounds:**
   - Exact FP32 BLAS ``torch.mm`` for routed logits followed by
     ``_moe_router_reduce_topk_kernel(split_k=1)`` (with fused shared-gate dot product) or
     ``moe_router_topk_reference``.
"""

# Triton JIT kernels use tl.constexpr / tl.static_range / tl.topk forms beyond static stubs.
# pyright: reportArgumentType=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    splitk_tile_bounds,
)
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels._triton.warp32 import (
    convrot_quantize_row_warp32,
    rdna4_wave32_grid_x,
    warp32_row_chunks,
)
from piper_kernels.weights._convrot.int8.triton import split_rotate_quantize_input

from .policy import (
    select_moe_router_splitk_schedule,
    select_moe_router_topk_schedule,
)
from .reference import moe_router_topk_reference
from .validation import MoERouterScoring

# Small-batch crossovers where 2-stage Split-K TC/WMMA or SIMT beats BLAS + Stage 2.
_TC_SPLITK_MAX_ROWS = 64
_SIMT_SPLITK_MAX_ROWS = 32
_SM8X_TC_MIN_ROWS_ROUTED = 5
_SM8X_TC_MIN_ROWS_SHARED_GATE = 9
# Register-resident top-k bounds verified zero-spill across SM80-SM121 and gfx1200/gfx1201.
_TRITON_MAX_EXPERTS = 2048
_TRITON_MAX_TOP_K = 64
_TRITON_MAX_SHARED = 64
# Stage-2 shared-gate modes: 0=ungated/none, 1=reduce SIMT partials, 2=fused exact-FP32 dot.
_SG_MODE_NONE = 0
_SG_MODE_PARTIALS = 1
_SG_MODE_FUSED = 2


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
def _f32_to_sortable_u32(values):
    """Map IEEE-754 float32 (normalizing ``-0.0`` to ``+0.0``) to order-preserving uint32."""
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, tl.cast(0, tl.uint32), bits)
    neg = (bits & 0x80000000) != 0
    return bits ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))


@triton.jit
def _sortable_u32_to_f32(ordered):
    """Invert :func:`_f32_to_sortable_u32` back to exact IEEE-754 float32."""
    neg = (ordered & 0x80000000) == 0
    bits = ordered ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _sum_splitk_partials(
    row_partials_ptr,
    col_idx,
    mask,
    stride_psk,
    split_k: tl.constexpr,
):
    """Sum ``split_k`` contiguous-column partial logits along ``col_idx`` for one token."""
    acc = tl.zeros(col_idx.shape, dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        acc += tl.load(
            row_partials_ptr + sk * stride_psk + col_idx,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    return acc


@triton.jit
def _select_topk_u64(sel, mask_e, offs_e, block_k_out: tl.constexpr):
    """Select exact FP32 top-k values and lowest-index tie-broken IDs via ``tl.topk``."""
    u_sel = _f32_to_sortable_u32(sel)
    inv_idx = tl.cast(0xFFFFFFFF, tl.uint32) - offs_e.to(tl.uint32)
    keys = tl.where(
        mask_e, (u_sel.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), tl.cast(0, tl.uint64)
    )
    top_keys = tl.topk(keys, block_k_out, descending=True)
    out_ids = (tl.cast(0xFFFFFFFF, tl.uint32) - (top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_vals = _sortable_u32_to_f32((top_keys >> 32).to(tl.uint32))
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
def _store_shared_experts(
    row_partials_ptr,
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
    stride_psk,
    stride_xm,
    stride_xk,
    stride_swe,
    stride_swk,
    split_k: tl.constexpr,
    block_s: tl.constexpr,
    block_sg_k: tl.constexpr,
    sg_mode: tl.constexpr,
    sg_k_contiguous: tl.constexpr,
):
    """Append always-on shared-expert IDs and ungated, partial-reduced, or fused-dot weights."""
    offs_s = tl.arange(0, block_s)
    mask_s = offs_s < num_shared_experts
    offs_s_out = (top_k + offs_s).to(tl.int64)
    if sg_mode == 2:
        x_row_ptr = x_ptr + row * stride_xm
        if num_shared_gates == 1:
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
    else:
        if sg_mode == 1:
            col_idx = tl.cast(num_experts, tl.int64) + tl.where(
                num_shared_gates > 1, tl.where(mask_s, offs_s, 0), 0
            ).to(tl.int64)
            shared_w = tl.sigmoid(
                _sum_splitk_partials(row_partials_ptr, col_idx, mask_s, stride_psk, split_k)
            )
        else:
            shared_w = tl.full([block_s], 1.0, dtype=tl.float32)
        tl.store(row_ids_ptr + offs_s_out, num_experts + offs_s.to(tl.int32), mask=mask_s)
        tl.store(row_weights_ptr + offs_s_out, shared_w, mask=mask_s)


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
    gdc_launch_dependents(use_pdl)


@triton.jit
def _moe_router_splitk_tc_kernel(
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
    if use_pdl and k_tile_start < k_tile_end:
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


@triton.jit
def _moe_router_splitk_simt_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    partials_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    num_experts,
    total_cols,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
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
):
    """Stage-1 exact FP32 Split-K SIMT projection with optional piggybacked ConvRot prep."""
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
    tl.store(out_ptrs, acc, mask=mask_m)
    gdc_launch_dependents(use_pdl)


@triton.jit(do_not_specialize=["scaling_factor"])
def _moe_router_reduce_topk_kernel(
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
    row_out_off = row * tl.cast(top_k + num_shared_experts, tl.int64)
    row_partials_ptr = partials_ptr + row * (split_k * stride_psk)
    row_ids_ptr, row_weights_ptr = ids_ptr + row_out_off, weights_ptr + row_out_off

    offs_e = tl.arange(0, block_e)
    offs_e_i64, mask_e = offs_e.to(tl.int64), offs_e < num_experts
    offs_k_out = tl.arange(0, block_k_out)
    mask_k_out = offs_k_out < top_k

    # Under SM12x PDL, preload read-only bias while Stage 1 finishes without ever holding
    # bias, corr, and z live simultaneously (preserves 0-spill through E=2048, top_k=64).
    bias_pre = (
        tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
        if (use_pdl and has_bias)
        else tl.zeros([block_e], dtype=tl.float32)
    )
    gdc_wait(use_pdl)

    z = _sum_splitk_partials(row_partials_ptr, offs_e_i64, mask_e, stride_psk, split_k)
    if has_bias:
        z += (
            bias_pre
            if use_pdl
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
        z_top = _sum_splitk_partials(row_partials_ptr, safe_ids, mask_k_out, stride_psk, split_k)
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

    # All block_e registers are now dead; run shared-expert & ConvRot prep with 0 register spills.
    if has_shared:
        _store_shared_experts(
            row_partials_ptr,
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
            stride_psk,
            stride_xm,
            stride_xk,
            stride_swe,
            stride_swk,
            split_k=split_k,
            block_s=block_s,
            block_sg_k=block_sg_k,
            sg_mode=sg_mode,
            sg_k_contiguous=sg_k_contiguous,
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


def _flatten_input_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _prep_launch_args(
    partials: torch.Tensor,
    *,
    prep_qdata: torch.Tensor | None,
    prep_scale: torch.Tensor | None,
    convrot_group_size: int,
    convrot_input_scale: torch.Tensor | None,
    hidden_size: int,
    num_warps: int,
    target: AcceleratorTarget,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Resolve ``(prep_chunks, q_arg, sc_arg, st_arg, kwargs)`` for L0 warp32 row prep."""
    prep_chunks = (
        warp32_row_chunks(target, hidden_size, num_warps, convrot_group_size)
        if (prep_qdata is not None and prep_scale is not None)
        else 0
    )
    if prep_chunks == 0 or prep_qdata is None or prep_scale is None:
        return (
            0,
            partials,
            partials,
            partials,
            {
                "group_size": 256,
                "prep_block_size": 1024,
                "prep_chunks": 0,
                "has_static_scale": False,
                "accelerator_backend": "cuda",
            },
        )
    return (
        prep_chunks,
        prep_qdata,
        prep_scale,
        prep_scale if convrot_input_scale is None else convrot_input_scale,
        {
            "group_size": convrot_group_size,
            "prep_block_size": num_warps * 256,
            "prep_chunks": prep_chunks,
            "has_static_scale": convrot_input_scale is not None,
            "accelerator_backend": target.backend,
        },
    )


def _project_logits_blas(
    x_2d: torch.Tensor,
    x_f32: torch.Tensor | None,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if x_2d.dtype is w.dtype:
        if x_2d.dtype is torch.float32:
            return torch.mm(x_2d, w.T), x_f32
        return torch.mm(x_2d, w.T, out_dtype=torch.float32), x_f32
    if x_f32 is None:
        x_f32 = x_2d.to(torch.float32)
    return torch.mm(x_f32, w.T), x_f32


def _launch_router_stage2_topk(
    partials: torch.Tensor,
    *,
    x_2d: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    sg_from_partials: bool,
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    use_pdl: bool,
    fence_opts: dict[str, object],
    target: AcceleratorTarget,
    prep_qdata: torch.Tensor | None = None,
    prep_scale: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Launch Stage-2 reduction + ``tl.topk`` over contiguous ``(rows, split_k, cols)`` partials."""
    rows, split_k, _ = partials.shape
    hidden_size = x_2d.shape[1]
    device = partials.device
    total_k = top_k + num_shared_experts
    topk_ids = torch.empty((rows, total_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, total_k), dtype=torch.float32, device=device)
    sched = select_moe_router_topk_schedule(num_experts, top_k, num_shared_experts)

    has_shared = num_shared_experts > 0
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    if shared_gate_weight is None:
        sg_mode = _SG_MODE_NONE
    elif sg_from_partials:
        sg_mode = _SG_MODE_PARTIALS
    else:
        sg_mode = _SG_MODE_FUSED

    prep_chunks, q_arg, sc_arg, st_arg, prep_kwargs = _prep_launch_args(
        partials,
        prep_qdata=prep_qdata,
        prep_scale=prep_scale,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        hidden_size=hidden_size,
        num_warps=sched.num_warps,
        target=target,
    )
    need_x = sg_mode == _SG_MODE_FUSED or prep_chunks > 0
    x_arg = x_2d if need_x else partials
    stride_xm, stride_xk = (x_2d.stride(0), x_2d.stride(1)) if need_x else (0, 0)
    if sg_mode == _SG_MODE_FUSED and shared_gate_weight is not None:
        sw_arg = shared_gate_weight
        stride_swe, stride_swk = shared_gate_weight.stride(0), shared_gate_weight.stride(1)
        block_sg_k = min(1024, max(64, triton.next_power_of_2(hidden_size)))
    else:
        sw_arg = partials
        stride_swe = stride_swk = 0
        block_sg_k = 64
    sg_k_contiguous = (
        (stride_xk == 1 and (sg_mode != _SG_MODE_FUSED or stride_swk == 1)) if need_x else True
    )

    bias_arg = partials if bias is None else bias
    corr_arg = partials if correction_bias is None else correction_bias
    stride_b = 0 if bias is None else bias.stride(0)
    stride_c = 0 if correction_bias is None else correction_bias.stride(0)
    pdl_opts = {"launch_pdl": True} if use_pdl else {}
    grid_x = (
        rdna4_wave32_grid_x(rows, sched.num_warps)
        if (prep_chunks > 0 and target.is_hip_architecture(*GFX120X_ARCHITECTURES))
        else rows
    )

    with device_context(device):
        _moe_router_reduce_topk_kernel[(grid_x,)](
            partials,
            x_arg,
            sw_arg,
            bias_arg,
            corr_arg,
            topk_ids,
            topk_weights,
            q_arg,
            sc_arg,
            st_arg,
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
            float(scaling_factor),
            split_k=split_k,
            block_e=sched.block_e,
            block_k_out=sched.block_k,
            block_s=sched.block_s,
            block_sg_k=block_sg_k,
            is_sigmoid=scoring == "sigmoid",
            renormalize=renormalize,
            has_bias=bias is not None,
            has_corr=correction_bias is not None,
            has_shared=has_shared,
            sg_mode=sg_mode,
            sg_k_contiguous=sg_k_contiguous,
            use_pdl=use_pdl,
            **prep_kwargs,
            num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
            **pdl_opts,
            **fence_opts,
        )
    return topk_ids, topk_weights, prep_chunks > 0


def _launch_router_splitk(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    target: AcceleratorTarget,
    use_tc: bool,
    top_k: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    num_shared_experts: int,
    shared_gate_weight: torch.Tensor | None,
    fence_opts: dict[str, object],
    prep_qdata: torch.Tensor | None = None,
    prep_scale: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Launch 2-stage Split-K TC/WMMA or SIMT projection + fused Stage-2 reduction & top-k."""
    device = x_2d.device
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    has_shared_gate = shared_gate_weight is not None
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    is_fp32_weight = (weight.dtype is torch.float32) or (
        (not use_tc)
        and shared_gate_weight is not None
        and shared_gate_weight.dtype is torch.float32
    )

    sched = select_moe_router_splitk_schedule(
        target,
        num_sms=device_sm_count(device),
        rows=rows,
        num_experts=num_experts,
        hidden_size=hidden_size,
        use_tc=use_tc,
        is_fp32_weight=is_fp32_weight,
        num_shared_gates=num_shared_gates,
    )
    use_pdl = target.supports_pdl
    pdl_opts = {"launch_pdl": True} if use_pdl else {}
    total_cols = num_experts if sched.mode == "tc" else num_experts + num_shared_gates
    partials = torch.empty((rows, sched.split_k, total_cols), dtype=torch.float32, device=device)
    prep_chunks, q_arg, sc_arg, st_arg, prep_kwargs = _prep_launch_args(
        partials,
        prep_qdata=prep_qdata,
        prep_scale=prep_scale,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
        hidden_size=hidden_size,
        num_warps=sched.num_warps,
        target=target,
    )
    num_m_tiles = triton.cdiv(rows, sched.block_m)
    k_aligned = hidden_size % sched.block_k == 0

    if sched.mode == "tc":
        k_contiguous = x_2d.stride(1) == 1 and weight.stride(1) == 1
        num_e_tiles = triton.cdiv(num_experts, sched.block_n)
        grid = (
            (num_e_tiles * sched.split_k * num_m_tiles + rows,)
            if prep_chunks > 0
            else (num_e_tiles, sched.split_k, num_m_tiles)
        )
        with device_context(device):
            _moe_router_splitk_tc_kernel[grid](
                x_2d,
                weight,
                partials,
                q_arg,
                sc_arg,
                st_arg,
                rows,
                num_experts,
                hidden_size,
                num_e_tiles,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                split_k=sched.split_k,
                block_m=sched.block_m,
                block_n=sched.block_n,
                block_k=sched.block_k,
                k_contiguous=k_contiguous,
                k_aligned=k_aligned,
                use_pdl=use_pdl,
                **prep_kwargs,
                num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
                num_stages=sched.num_stages,  # pyright: ignore[reportCallIssue]
                **pdl_opts,
                **fence_opts,
            )
    else:
        sw_arg = weight if shared_gate_weight is None else shared_gate_weight
        stride_swe = 0 if shared_gate_weight is None else shared_gate_weight.stride(0)
        stride_swk = 0 if shared_gate_weight is None else shared_gate_weight.stride(1)
        k_contiguous = (
            x_2d.stride(1) == 1
            and weight.stride(1) == 1
            and (not has_shared_gate or stride_swk == 1)
        )
        grid = (
            (total_cols * sched.split_k * num_m_tiles + rows,)
            if prep_chunks > 0
            else (total_cols, sched.split_k, num_m_tiles)
        )
        with device_context(device):
            _moe_router_splitk_simt_kernel[grid](
                x_2d,
                weight,
                sw_arg,
                partials,
                q_arg,
                sc_arg,
                st_arg,
                rows,
                num_experts,
                total_cols,
                hidden_size,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                stride_swe,
                stride_swk,
                split_k=sched.split_k,
                block_m=sched.block_m,
                block_k=sched.block_k,
                has_shared_gate=has_shared_gate,
                k_contiguous=k_contiguous,
                k_aligned=k_aligned,
                use_pdl=use_pdl,
                **prep_kwargs,
                num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
                num_stages=sched.num_stages,  # pyright: ignore[reportCallIssue]
                **pdl_opts,
                **fence_opts,
            )

    ids_2d, weights_2d, _ = _launch_router_stage2_topk(
        partials,
        x_2d=x_2d,
        shared_gate_weight=shared_gate_weight,
        sg_from_partials=(sched.mode == "simt"),
        num_experts=num_experts,
        top_k=top_k,
        num_shared_experts=num_shared_experts,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
        use_pdl=use_pdl,
        fence_opts=fence_opts,
        target=target,
    )
    return ids_2d, weights_2d, prep_chunks > 0


def moe_router_gpu(
    input: torch.Tensor,  # noqa: A002 - match linear/moe_ffn terminology
    weight: torch.Tensor,
    *,
    top_k: int,
    bias: torch.Tensor | None = None,
    scoring: MoERouterScoring = "softmax",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    num_shared_experts: int = 0,
    shared_gate_weight: torch.Tensor | None = None,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused MoE routing (and optional ConvRot INT8 activation prep) on GPU."""
    leading = input.shape[:-1]
    hidden_size = input.shape[-1]
    device = input.device
    rows = math.prod(leading)
    total_k = top_k + num_shared_experts
    if convrot_group_size > 0:
        prep_qdata = torch.empty((rows, hidden_size), dtype=torch.int8, device=device)
        prep_scale = torch.empty((rows,), dtype=torch.float32, device=device)
    else:
        prep_qdata = torch.empty((0,), dtype=torch.int8, device=device)
        prep_scale = torch.empty((0,), dtype=torch.float32, device=device)

    def _finish(
        ids_2d: torch.Tensor, weights_2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_out = ids_2d.view(*leading, total_k)
        wts_out = weights_2d.view(*leading, total_k)
        if convrot_group_size > 0:
            return (
                ids_out,
                wts_out,
                prep_qdata.view(*leading, hidden_size),
                prep_scale.view(leading),
            )
        return ids_out, wts_out, prep_qdata, prep_scale

    if rows == 0:
        return _finish(
            torch.empty((0, total_k), dtype=torch.int32, device=device),
            torch.empty((0, total_k), dtype=torch.float32, device=device),
        )

    num_experts = weight.shape[0]
    x_2d = _flatten_input_2d(input)
    target = AcceleratorTarget.from_device(device)
    fits_triton_topk = (
        num_experts <= _TRITON_MAX_EXPERTS
        and top_k <= _TRITON_MAX_TOP_K
        and num_shared_experts <= _TRITON_MAX_SHARED
    )
    fence_opts = lds_only_fence_options(target.is_hip_architecture(*GFX120X_ARCHITECTURES))
    q_arg = prep_qdata if convrot_group_size > 0 else None
    sc_arg = prep_scale if convrot_group_size > 0 else None

    # 1. Decode & small-batch fast path: 2-stage Split-K SIMT or TC/WMMA.
    # On SM8x, SIMT avoids M=16 TC padding through M<=4 (routed-only) and through M<=8 when a
    # shared gate is present (overlapping its load in Stage 1 instead of Stage 2).
    if target.is_nvidia_cuda and not target.is_sm12x:
        tc_min_rows = (
            _SM8X_TC_MIN_ROWS_SHARED_GATE
            if shared_gate_weight is not None
            else _SM8X_TC_MIN_ROWS_ROUTED
        )
    else:
        tc_min_rows = 2
    use_tc = (
        rows >= tc_min_rows
        and x_2d.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype is x_2d.dtype
    )
    splitk_limit = _TC_SPLITK_MAX_ROWS if use_tc else _SIMT_SPLITK_MAX_ROWS
    if fits_triton_topk and rows <= splitk_limit:
        ids_2d, weights_2d, prep_done = _launch_router_splitk(
            x_2d,
            weight,
            target=target,
            use_tc=use_tc,
            top_k=top_k,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scaling_factor,
            num_shared_experts=num_shared_experts,
            shared_gate_weight=shared_gate_weight,
            fence_opts=fence_opts,
            prep_qdata=q_arg,
            prep_scale=sc_arg,
            convrot_group_size=convrot_group_size,
            convrot_input_scale=convrot_input_scale,
        )
    else:
        # 2. Large-batch prefill / overflow bounds: exact FP32 BLAS + Stage-2 top-k (or reference).
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits, x_f32 = _project_logits_blas(x_2d, None, weight)
            if not fits_triton_topk:
                shared_logits = (
                    None
                    if shared_gate_weight is None
                    else _project_logits_blas(x_2d, x_f32, shared_gate_weight)[0]
                )
                ids_2d, weights_2d = moe_router_topk_reference(
                    logits,
                    top_k=top_k,
                    bias=bias,
                    scoring=scoring,
                    renormalize=renormalize,
                    correction_bias=correction_bias,
                    scaling_factor=scaling_factor,
                    num_shared_experts=num_shared_experts,
                    shared_logits=shared_logits,
                )
                prep_done = False
            else:
                ids_2d, weights_2d, prep_done = _launch_router_stage2_topk(
                    logits.contiguous().unsqueeze(1),
                    x_2d=x_2d,
                    shared_gate_weight=shared_gate_weight,
                    sg_from_partials=False,
                    num_experts=num_experts,
                    top_k=top_k,
                    num_shared_experts=num_shared_experts,
                    bias=bias,
                    scoring=scoring,
                    renormalize=renormalize,
                    correction_bias=correction_bias,
                    scaling_factor=scaling_factor,
                    use_pdl=False,
                    fence_opts=fence_opts,
                    target=target,
                    prep_qdata=q_arg,
                    prep_scale=sc_arg,
                    convrot_group_size=convrot_group_size,
                    convrot_input_scale=convrot_input_scale,
                )

    if convrot_group_size > 0 and not prep_done:
        split_rotate_quantize_input(
            x_2d.contiguous(),
            prep_qdata,
            prep_scale,
            convrot_group_size,
            input_scale=convrot_input_scale,
            target=target,
        )
    return _finish(ids_2d, weights_2d)


__all__ = [
    "moe_router_gpu",
]
