"""Triton kernels and GPU launch orchestration for fused MoE routing.

Selects between three paths so single-token decode, speculative verify / small-batch
decode, and large-batch prefill all stay close to hardware limits:

1. **Single-token decode (``M == 1`` within register-resident bounds):**
   - A single Split-K Triton kernel (``_moe_router_m1_splitk_kernel``) computes
     expert (and optional shared-gate) partial logits across a 2-D ``(N, K)``
     grid, synchronizes via a device-scope atomic counter, and folds scoring,
     exact FP32 ``tl.topk`` selection, renormalization, scaling, and optional
     shared-expert appending directly into the finishing CTA.
2. **Small-batch / speculative verify (``2 <= M <= 64`` low-precision or ``2 <= M <= 32`` FP32):**
   - **Stage 1:** Split-K Tensor Core / RDNA4 WMMA GEMM (``_moe_router_splitk_tc_kernel``)
     for same-dtype ``fp16``/``bf16`` weights or exact-FP32 Split-K SIMT GEMM
     (``_moe_router_splitk_simt_kernel``) for ``fp32`` / mixed-dtype weights. On SM12x,
     prefetches the first cold weight tile before ``gdc_wait`` and triggers Stage 2 via
     PDL ``gdc_launch_dependents``.
   - **Stage 2:** ``_moe_router_reduce_topk_kernel`` reduces Split-K partials in registers
     and shares the exact same ``tl.topk`` / scoring / shared-expert helper as ``M == 1``.
3. **Large-batch prefill (larger ``M`` or overflow bounds):**
   - Exact FP32 BLAS ``torch.mm`` (with single-split SIMT for small shared gates) followed
     by ``_moe_router_reduce_topk_kernel(split_k=1)`` or ``moe_router_topk_reference``.
"""

# Triton JIT kernels use tl.constexpr / tl.static_range / tl.topk forms beyond static stubs.
# pyright: reportArgumentType=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait, splitk_tile_bounds
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from .policy import (
    select_moe_router_m1_schedule,
    select_moe_router_small_batch_schedule,
    select_moe_router_topk_schedule,
)
from .reference import moe_router_topk_reference
from .validation import MoERouterScoring

# Small-batch crossovers where 2-stage Split-K TC/WMMA or SIMT beats BLAS + top-k.
_TC_SPLITK_MAX_ROWS = 64
_SIMT_SPLITK_MAX_ROWS = 32
_SHARED_GATE_TRITON_MAX_ROWS = 2048
_SHARED_GATE_TRITON_MAX_GATES = 8
# Register-resident top-k bounds verified zero-spill across SM80-SM121 and gfx1200/gfx1201.
_TRITON_MAX_EXPERTS = 2048
_TRITON_MAX_TOP_K = 64
_TRITON_MAX_SHARED = 64

# Eager streams each own a stream-initialized 1-element counter (FIFO-ordered, never shared).
# Captured graphs draw permanently exclusive (non-wrapping) slots from a pre-zeroed slab once
# its initialization event completes (polled strictly outside capture so capture performs zero
# CUDA/HIP event queries and inference performs zero host readbacks or syncs).
_GRAPH_COUNTER_SLAB_SIZE = 4096
_MAX_EAGER_COUNTER_STREAMS = 256


@dataclass
class _GraphCounterSlab:
    data: torch.Tensor
    init_event: torch.cuda.Event | None
    ready: bool = False
    next_slot: int = 0


_COUNTER_LOCK = threading.Lock()
_EAGER_COUNTERS: dict[int, OrderedDict[tuple[int, int], torch.Tensor]] = {}
_ACTIVE_GRAPH_SLABS: dict[int, _GraphCounterSlab] = {}
_RETIRED_GRAPH_SLABS: dict[int, list[torch.Tensor]] = {}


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
    stride_pe,
    split_k: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """Sum ``split_k`` partial logits along ``col_idx`` for one token."""
    acc = tl.zeros(col_idx.shape, dtype=tl.float32)
    col_off = col_idx * stride_pe
    for sk in tl.static_range(0, split_k):
        acc += tl.load(
            row_partials_ptr + sk * stride_psk + col_off,
            mask=mask,
            other=0.0,
            cache_modifier=cache_modifier,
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
def _store_shared_experts(
    row_shared_partials_ptr,
    row_ids_ptr,
    row_weights_ptr,
    num_experts,
    top_k,
    num_shared_experts,
    stride_spsk,
    stride_spe,
    split_k: tl.constexpr,
    block_s: tl.constexpr,
    has_shared_gate: tl.constexpr,
    partials_cache_modifier: tl.constexpr,
):
    """Append always-on shared-expert IDs and ungated or sigmoid-gated FP32 weights."""
    offs_s = tl.arange(0, block_s)
    mask_s = offs_s < num_shared_experts
    if has_shared_gate:
        sz = _sum_splitk_partials(
            row_shared_partials_ptr,
            tl.where(mask_s, offs_s, 0).to(tl.int64),
            mask_s,
            stride_spsk,
            stride_spe,
            split_k,
            partials_cache_modifier,
        )
        shared_w = tl.sigmoid(sz)
    else:
        shared_w = tl.full([block_s], 1.0, dtype=tl.float32)
    offs_s_out = (top_k + offs_s).to(tl.int64)
    tl.store(row_ids_ptr + offs_s_out, num_experts + offs_s.to(tl.int32), mask=mask_s)
    tl.store(row_weights_ptr + offs_s_out, shared_w, mask=mask_s)


@triton.jit
def _finalize_router_topk(
    row_partials_ptr,
    row_shared_partials_ptr,
    bias_ptr,
    corr_ptr,
    row_ids_ptr,
    row_weights_ptr,
    num_experts,
    top_k,
    num_shared_experts,
    stride_psk,
    stride_pe,
    stride_spsk,
    stride_spe,
    stride_b,
    stride_c,
    scaling_factor,
    split_k: tl.constexpr,
    block_e: tl.constexpr,
    block_k_out: tl.constexpr,
    block_s: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    has_shared: tl.constexpr,
    has_shared_gate: tl.constexpr,
    partials_cache_modifier: tl.constexpr,
    use_pdl_wait: tl.constexpr,
):
    """Reduce Split-K partials for one token and emit ``topk_ids`` / ``topk_weights``."""
    offs_e = tl.arange(0, block_e)
    offs_e_i64 = offs_e.to(tl.int64)
    mask_e = offs_e < num_experts
    offs_k_out = tl.arange(0, block_k_out)
    mask_k_out = offs_k_out < top_k

    # When PDL is active on SM12x, preload read-only bias while Stage 1 finishes,
    # without ever holding bias, corr, and z live simultaneously (preserves 0-spill at E=2048).
    bias_pre = (
        tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
        if (use_pdl_wait and has_bias)
        else tl.zeros([block_e], dtype=tl.float32)
    )
    gdc_wait(use_pdl_wait)

    z = _sum_splitk_partials(
        row_partials_ptr,
        offs_e_i64,
        mask_e,
        stride_psk,
        stride_pe,
        split_k,
        partials_cache_modifier,
    )
    if has_bias:
        z += (
            bias_pre
            if use_pdl_wait
            else tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
        )
    z = tl.where(mask_e, z, -float("inf"))

    z_max = tl.full((), 0.0, dtype=tl.float32)
    sum_exp = tl.full((), 1.0, dtype=tl.float32)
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
        z_max = tl.max(z, axis=0)
        exp_z = tl.where(mask_e, tl.exp(z - z_max), 0.0)
        sel = exp_z / tl.sum(exp_z, axis=0)

    out_ids, out_vals = _select_topk_u64(sel, mask_e, offs_e, block_k_out)
    if has_corr:
        safe_ids = tl.where(mask_k_out, out_ids, 0).to(tl.int64)
        z_top = _sum_splitk_partials(
            row_partials_ptr,
            safe_ids,
            mask_k_out,
            stride_psk,
            stride_pe,
            split_k,
            partials_cache_modifier,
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
    offs_k_out_i64 = offs_k_out.to(tl.int64)
    tl.store(row_ids_ptr + offs_k_out_i64, out_ids, mask=mask_k_out)
    tl.store(row_weights_ptr + offs_k_out_i64, out_vals, mask=mask_k_out)

    if has_shared:
        _store_shared_experts(
            row_shared_partials_ptr,
            row_ids_ptr,
            row_weights_ptr,
            num_experts,
            top_k,
            num_shared_experts,
            stride_spsk,
            stride_spe,
            split_k=split_k,
            block_s=block_s,
            has_shared_gate=has_shared_gate,
            partials_cache_modifier=partials_cache_modifier,
        )


@triton.jit
def _tc_k_slice(
    x_ptr,
    w_ptr,
    offs_m,
    mask_m,
    offs_n,
    mask_n,
    k_tile_start,
    k_tile_end,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Accumulate one ``[block_m, block_n]`` FP32 TC/WMMA tile over a K split."""
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    if k_tile_start >= k_tile_end:
        return acc
    m_i64 = offs_m.to(tl.int64)
    n_i64 = offs_n.to(tl.int64)
    x_row_ptrs = x_ptr + m_i64[:, None] * stride_xm
    w_row_ptrs = w_ptr + n_i64[:, None] * stride_wn

    # Prefetch first cold weight tile before waiting on preceding PDL producer's x writes.
    offs_k0 = k_tile_start * block_k + tl.arange(0, block_k)
    mask_k0 = offs_k0 < hidden_size
    k0_i64 = offs_k0.to(tl.int64)
    k0_x = k0_i64 if k_contiguous else k0_i64 * stride_xk
    k0_w = k0_i64 if k_contiguous else k0_i64 * stride_wk
    w0 = tl.load(
        w_row_ptrs + k0_w[None, :],
        mask=mask_n[:, None] & mask_k0[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gdc_wait(use_pdl)
    x0 = tl.load(
        x_row_ptrs + k0_x[None, :],
        mask=mask_m[:, None] & mask_k0[None, :],
        other=0.0,
    )
    acc = tl.dot(x0, tl.trans(w0), acc=acc, out_dtype=tl.float32)

    for kt in range(k_tile_start + 1, k_tile_end):
        offs_k = kt * block_k + tl.arange(0, block_k)
        mask_k = offs_k < hidden_size
        k_i64 = offs_k.to(tl.int64)
        k_x = k_i64 if k_contiguous else k_i64 * stride_xk
        k_w = k_i64 if k_contiguous else k_i64 * stride_wk
        x_tile = tl.load(
            x_row_ptrs + k_x[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w_tile = tl.load(
            w_row_ptrs + k_w[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
    return acc


@triton.jit
def _moe_router_splitk_tc_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    partials_ptr,
    rows,
    num_experts,
    num_shared_gates,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
    stride_pm,
    stride_psk,
    stride_pe,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    has_shared_gate: tl.constexpr,
    k_contiguous: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Stage-1 Split-K TC/WMMA router (and optional shared-gate) logit projection."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    mask_m = offs_m < rows
    total_k_tiles = (hidden_size + block_k - 1) // block_k
    k_tile_start, k_tile_end = splitk_tile_bounds(total_k_tiles, pid_k, split_k)
    num_e_tiles = (num_experts + block_n - 1) // block_n

    if has_shared_gate and pid_n >= num_e_tiles:
        offs_s = (pid_n - num_e_tiles) * block_n + tl.arange(0, block_n)
        mask_s = offs_s < num_shared_gates
        acc = _tc_k_slice(
            x_ptr,
            sw_ptr,
            offs_m,
            mask_m,
            offs_s,
            mask_s,
            k_tile_start,
            k_tile_end,
            hidden_size,
            stride_xm,
            stride_xk,
            stride_swe,
            stride_swk,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            k_contiguous=k_contiguous,
            use_pdl=use_pdl,
        )
        out_cols = (num_experts + offs_s).to(tl.int64)
        out_ptrs = (
            partials_ptr
            + offs_m[:, None].to(tl.int64) * stride_pm
            + pid_k.to(tl.int64) * stride_psk
            + out_cols[None, :] * stride_pe
        )
        tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_s[None, :])
        gdc_launch_dependents(use_pdl)
        return

    offs_e = pid_n * block_n + tl.arange(0, block_n)
    mask_e = offs_e < num_experts
    acc = _tc_k_slice(
        x_ptr,
        w_ptr,
        offs_m,
        mask_m,
        offs_e,
        mask_e,
        k_tile_start,
        k_tile_end,
        hidden_size,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wk,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        k_contiguous=k_contiguous,
        use_pdl=use_pdl,
    )
    out_ptrs = (
        partials_ptr
        + offs_m[:, None].to(tl.int64) * stride_pm
        + pid_k.to(tl.int64) * stride_psk
        + offs_e[None, :].to(tl.int64) * stride_pe
    )
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_e[None, :])
    gdc_launch_dependents(use_pdl)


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
    use_pdl: tl.constexpr,
):
    """Accumulate exact FP32 dot product for one weight row across ``block_m`` tokens."""
    acc = tl.zeros((block_m,), dtype=tl.float32)
    if k_tile_start >= k_tile_end:
        return acc
    m_i64 = offs_m.to(tl.int64)
    x_row_ptrs = x_ptr + m_i64[:, None] * stride_xm

    # Prefetch first cold weight vector before waiting on preceding PDL producer's x writes.
    offs_k0 = k_tile_start * block_k + tl.arange(0, block_k)
    mask_k0 = offs_k0 < hidden_size
    k0_i64 = offs_k0.to(tl.int64)
    k0_x = k0_i64 if k_contiguous else k0_i64 * stride_xk
    k0_w = k0_i64 if k_contiguous else k0_i64 * stride_wk
    w0 = tl.load(
        w_row_ptr + k0_w,
        mask=mask_k0,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    gdc_wait(use_pdl)
    x0 = tl.load(
        x_row_ptrs + k0_x[None, :],
        mask=mask_m[:, None] & mask_k0[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(x0 * w0[None, :], axis=1)

    for kt in range(k_tile_start + 1, k_tile_end):
        offs_k = kt * block_k + tl.arange(0, block_k)
        mask_k = offs_k < hidden_size
        k_i64 = offs_k.to(tl.int64)
        k_x = k_i64 if k_contiguous else k_i64 * stride_xk
        k_w = k_i64 if k_contiguous else k_i64 * stride_wk
        w_vec = tl.load(
            w_row_ptr + k_w,
            mask=mask_k,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x_tile = tl.load(
            x_row_ptrs + k_x[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)
    return acc


@triton.jit
def _moe_router_splitk_simt_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    partials_ptr,
    rows,
    num_experts,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
    stride_pm,
    stride_psk,
    stride_pe,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    has_shared_gate: tl.constexpr,
    k_contiguous: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Stage-1 exact FP32 Split-K SIMT router (and optional shared-gate) projection."""
    e_idx = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    mask_m = offs_m < rows
    total_k_tiles = (hidden_size + block_k - 1) // block_k
    k_tile_start, k_tile_end = splitk_tile_bounds(total_k_tiles, pid_k, split_k)

    if has_shared_gate:  # noqa: SIM102 - keep constexpr outer so Triton DCEs branch
        if e_idx >= num_experts:
            s_idx = e_idx - num_experts
            acc = _simt_k_slice(
                x_ptr,
                sw_ptr + s_idx * stride_swe,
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
                use_pdl=use_pdl,
            )
            out_ptrs = (
                partials_ptr
                + offs_m.to(tl.int64) * stride_pm
                + pid_k.to(tl.int64) * stride_psk
                + e_idx * stride_pe
            )
            tl.store(out_ptrs, acc, mask=mask_m)
            gdc_launch_dependents(use_pdl)
            return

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
        use_pdl=use_pdl,
    )
    out_ptrs = (
        partials_ptr
        + offs_m.to(tl.int64) * stride_pm
        + pid_k.to(tl.int64) * stride_psk
        + e_idx * stride_pe
    )
    tl.store(out_ptrs, acc, mask=mask_m)
    gdc_launch_dependents(use_pdl)


@triton.jit(do_not_specialize=["scaling_factor"])
def _moe_router_reduce_topk_kernel(
    partials_ptr,
    shared_partials_ptr,
    bias_ptr,
    corr_ptr,
    ids_ptr,
    weights_ptr,
    rows,
    num_experts,
    top_k,
    num_shared_experts,
    stride_pm,
    stride_psk,
    stride_pe,
    stride_spm,
    stride_spsk,
    stride_spe,
    stride_b,
    stride_c,
    stride_id_m,
    stride_w_m,
    scaling_factor,
    split_k: tl.constexpr,
    block_e: tl.constexpr,
    block_k_out: tl.constexpr,
    block_s: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    has_shared: tl.constexpr,
    has_shared_gate: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Stage-2 fused Split-K reduction, FP32 scoring, ``tl.topk``, and shared-expert append."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    _finalize_router_topk(
        partials_ptr + row * stride_pm,
        shared_partials_ptr + row * stride_spm,
        bias_ptr,
        corr_ptr,
        ids_ptr + row * stride_id_m,
        weights_ptr + row * stride_w_m,
        num_experts,
        top_k,
        num_shared_experts,
        stride_psk,
        stride_pe,
        stride_spsk,
        stride_spe,
        stride_b,
        stride_c,
        scaling_factor,
        split_k=split_k,
        block_e=block_e,
        block_k_out=block_k_out,
        block_s=block_s,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_bias=has_bias,
        has_corr=has_corr,
        has_shared=has_shared,
        has_shared_gate=has_shared_gate,
        partials_cache_modifier="",
        use_pdl_wait=use_pdl,
    )


@triton.jit
def _gemv_m1_tile(
    x_ptr,
    w_row_ptrs,
    sw_ptr,
    n_mask,
    k_start,
    k_end,
    hidden_size,
    stride_xk,
    stride_wk,
    stride_swk,
    do_sg,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    k_contiguous: tl.constexpr,
    piggyback_sg: tl.constexpr,
):
    """Accumulate ``block_n`` GEMV rows over ``[k_start, k_end)`` (plus optional 1 shared gate)."""
    acc = tl.zeros((block_n, block_k), dtype=tl.float32)
    acc_sg = tl.zeros((block_k,), dtype=tl.float32)
    for k0 in range(k_start, k_end, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        k_mask = offs_k < hidden_size
        k_i64 = offs_k.to(tl.int64)
        k_x = k_i64 if k_contiguous else k_i64 * stride_xk
        k_w = k_i64 if k_contiguous else k_i64 * stride_wk
        xv = tl.load(x_ptr + k_x, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            w_row_ptrs[:, None] + k_w[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += wv * xv[None, :]
        if piggyback_sg and do_sg:
            k_sw = k_i64 if k_contiguous else k_i64 * stride_swk
            swv = tl.load(sw_ptr + k_sw, mask=k_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            acc_sg += swv * xv
    sg_res = tl.sum(acc_sg, axis=0) if piggyback_sg else tl.full((), 0.0, dtype=tl.float32)
    return tl.sum(acc, axis=1), sg_res


@triton.jit(do_not_specialize=["scaling_factor"])
def _moe_router_m1_splitk_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    bias_ptr,
    corr_ptr,
    partials_ptr,
    counter_ptr,
    ids_ptr,
    weights_ptr,
    num_experts,
    hidden_size,
    top_k,
    num_shared_experts,
    num_shared_gates,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
    stride_b,
    stride_c,
    scaling_factor,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    block_e: tl.constexpr,
    block_k_out: tl.constexpr,
    block_s: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    has_shared: tl.constexpr,
    has_shared_gate: tl.constexpr,
    piggyback_single_sg: tl.constexpr,
    broadcast_shared: tl.constexpr,
    k_contiguous: tl.constexpr,
    partials_cache_modifier: tl.constexpr,
):
    """Single-kernel ``M=1`` Split-K router: GEMV + atomic finishing-CTA scoring & top-k."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_e_tiles = (num_experts + block_n - 1) // block_n
    total_cols = num_experts + num_shared_gates
    total_ctas = tl.num_programs(0) * split_k

    k_per_split = ((hidden_size + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, hidden_size)
    offs_n_local = tl.arange(0, block_n)
    partial_row_off = pid_k.to(tl.int64) * total_cols

    if has_shared_gate and not piggyback_single_sg and pid_n >= num_e_tiles:
        s_offs = (pid_n - num_e_tiles) * block_n + offs_n_local
        n_mask = s_offs < num_shared_gates
        res, _ = _gemv_m1_tile(
            x_ptr,
            sw_ptr + s_offs.to(tl.int64) * stride_swe,
            sw_ptr,
            n_mask,
            k_start,
            k_end,
            hidden_size,
            stride_xk,
            stride_swk,
            stride_swk,
            False,
            block_n=block_n,
            block_k=block_k,
            k_contiguous=k_contiguous,
            piggyback_sg=False,
        )
        tl.store(
            partials_ptr + partial_row_off + (num_experts + s_offs).to(tl.int64), res, mask=n_mask
        )
    else:
        e_offs = pid_n * block_n + offs_n_local
        n_mask = e_offs < num_experts
        n_i64 = e_offs.to(tl.int64)
        do_sg = pid_n == 0
        res, sg_val = _gemv_m1_tile(
            x_ptr,
            w_ptr + n_i64 * stride_we,
            sw_ptr,
            n_mask,
            k_start,
            k_end,
            hidden_size,
            stride_xk,
            stride_wk,
            stride_swk,
            do_sg,
            block_n=block_n,
            block_k=block_k,
            k_contiguous=k_contiguous,
            piggyback_sg=piggyback_single_sg,
        )
        tl.store(partials_ptr + partial_row_off + n_i64, res, mask=n_mask)
        if piggyback_single_sg and do_sg:
            tl.store(partials_ptr + partial_row_off + num_experts, sg_val)

    # Device-scope finishing-CTA barrier: all prior partials stores happen-before the
    # last CTA's acq_rel atomic (also orders intra-CTA warps when total_ctas == 1);
    # reset counter back to 0 for graph replay / reuse.
    done = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    if done != total_ctas - 1:
        return
    tl.atomic_store(counter_ptr, 0, sem="release", scope="gpu")

    _finalize_router_topk(
        partials_ptr,
        partials_ptr + (num_experts if has_shared_gate else 0),
        bias_ptr,
        corr_ptr,
        ids_ptr,
        weights_ptr,
        num_experts,
        top_k,
        num_shared_experts,
        total_cols,
        1,
        total_cols,
        0 if broadcast_shared else 1,
        stride_b,
        stride_c,
        scaling_factor,
        split_k=split_k,
        block_e=block_e,
        block_k_out=block_k_out,
        block_s=block_s,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_bias=has_bias,
        has_corr=has_corr,
        has_shared=has_shared,
        has_shared_gate=has_shared_gate,
        partials_cache_modifier=partials_cache_modifier,
        use_pdl_wait=False,
    )


def _flatten_input_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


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


def _launch_router_simt_single_split(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    is_rdna4: bool,
    fence_opts: dict[str, object],
) -> torch.Tensor:
    """Compute exact FP32 logits for small-row weights (e.g., 1..8 shared gates) at large M."""
    rows, hidden_size = x_2d.shape
    num_rows = weight.shape[0]
    logits = torch.empty((rows, num_rows), dtype=torch.float32, device=x_2d.device)
    block_m = 16
    max_block_k = 512 if is_rdna4 else 256
    block_k = min(max_block_k, max(64, triton.next_power_of_2(hidden_size)))
    k_contiguous = x_2d.stride(1) == 1 and weight.stride(1) == 1
    with device_context(x_2d.device):
        _moe_router_splitk_simt_kernel[(num_rows, 1, triton.cdiv(rows, block_m))](
            x_2d,
            weight,
            weight,
            logits,
            rows,
            num_rows,
            hidden_size,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            weight.stride(1),
            0,
            0,
            logits.stride(0),
            0,
            logits.stride(1),
            split_k=1,
            block_m=block_m,
            block_k=block_k,
            has_shared_gate=False,
            k_contiguous=k_contiguous,
            use_pdl=False,
            num_warps=4,  # pyright: ignore[reportCallIssue]
            num_stages=1 if is_rdna4 else 2,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )
    return logits


def _launch_router_stage2_topk(
    partials: torch.Tensor,
    shared_partials: torch.Tensor | None,
    *,
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
    split_k: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    use_pdl: bool,
    fence_opts: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = partials.shape[0]
    device = partials.device
    total_k = top_k + num_shared_experts
    topk_ids = torch.empty((rows, total_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, total_k), dtype=torch.float32, device=device)
    sched = select_moe_router_topk_schedule(num_experts, top_k, num_shared_experts)

    has_shared = num_shared_experts > 0
    has_shared_gate = shared_partials is not None
    broadcast_shared = has_shared_gate and shared_partials.shape[-1] == 1

    if partials.ndim == 3:
        stride_pm, stride_psk, stride_pe = (
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
        )
    else:
        stride_pm, stride_psk, stride_pe = partials.stride(0), 0, partials.stride(1)

    if shared_partials is None:
        shared_arg = partials
        stride_spm, stride_spsk, stride_spe = 0, 0, 0
    elif shared_partials.ndim == 3:
        shared_arg = shared_partials
        stride_spm = shared_partials.stride(0)
        stride_spsk = shared_partials.stride(1)
        stride_spe = 0 if broadcast_shared else shared_partials.stride(2)
    else:
        shared_arg = shared_partials
        stride_spm = shared_partials.stride(0)
        stride_spsk = 0
        stride_spe = 0 if broadcast_shared else shared_partials.stride(1)

    bias_arg = partials if bias is None else bias
    corr_arg = partials if correction_bias is None else correction_bias
    stride_b = 0 if bias is None else bias.stride(0)
    stride_c = 0 if correction_bias is None else correction_bias.stride(0)
    pdl_opts = {"launch_pdl": True} if use_pdl else {}

    with device_context(device):
        _moe_router_reduce_topk_kernel[(rows,)](
            partials,
            shared_arg,
            bias_arg,
            corr_arg,
            topk_ids,
            topk_weights,
            rows,
            num_experts,
            top_k,
            num_shared_experts,
            stride_pm,
            stride_psk,
            stride_pe,
            stride_spm,
            stride_spsk,
            stride_spe,
            stride_b,
            stride_c,
            topk_ids.stride(0),
            topk_weights.stride(0),
            float(scaling_factor),
            split_k=split_k,
            block_e=sched.block_e,
            block_k_out=sched.block_k,
            block_s=sched.block_s,
            is_sigmoid=scoring == "sigmoid",
            renormalize=renormalize,
            has_bias=bias is not None,
            has_corr=correction_bias is not None,
            has_shared=has_shared,
            has_shared_gate=has_shared_gate,
            use_pdl=use_pdl,
            num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
            **pdl_opts,
            **fence_opts,
        )
    return topk_ids, topk_weights


def _launch_router_small_batch(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 2-stage Split-K TC/WMMA or SIMT GEMM + fused Stage-2 reduction & top-k."""
    device = x_2d.device
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    has_shared_gate = shared_gate_weight is not None
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    total_cols = num_experts + num_shared_gates

    sched = select_moe_router_small_batch_schedule(
        target,
        num_sms=device_sm_count(device),
        rows=rows,
        num_experts=num_experts,
        hidden_size=hidden_size,
        use_tc=use_tc,
        num_shared_gates=num_shared_gates,
    )
    partials = torch.empty((rows, sched.split_k, total_cols), dtype=torch.float32, device=device)
    sw_arg = weight if shared_gate_weight is None else shared_gate_weight
    stride_swe = 0 if shared_gate_weight is None else shared_gate_weight.stride(0)
    stride_swk = 0 if shared_gate_weight is None else shared_gate_weight.stride(1)
    k_contiguous = (
        x_2d.stride(1) == 1 and weight.stride(1) == 1 and (not has_shared_gate or stride_swk == 1)
    )
    use_pdl = target.supports_pdl
    pdl_opts = {"launch_pdl": True} if use_pdl else {}

    with device_context(device):
        if sched.mode == "tc":
            num_e_tiles = triton.cdiv(num_experts, sched.block_n)
            num_sg_tiles = triton.cdiv(num_shared_gates, sched.block_n) if has_shared_gate else 0
            grid = (
                num_e_tiles + num_sg_tiles,
                sched.split_k,
                triton.cdiv(rows, sched.block_m),
            )
            _moe_router_splitk_tc_kernel[grid](
                x_2d,
                weight,
                sw_arg,
                partials,
                rows,
                num_experts,
                num_shared_gates,
                hidden_size,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                stride_swe,
                stride_swk,
                partials.stride(0),
                partials.stride(1),
                partials.stride(2),
                split_k=sched.split_k,
                block_m=sched.block_m,
                block_n=sched.block_n,
                block_k=sched.block_k,
                has_shared_gate=has_shared_gate,
                k_contiguous=k_contiguous,
                use_pdl=use_pdl,
                num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
                num_stages=sched.num_stages,  # pyright: ignore[reportCallIssue]
                **pdl_opts,
                **fence_opts,
            )
        else:
            grid = (total_cols, sched.split_k, triton.cdiv(rows, sched.block_m))
            _moe_router_splitk_simt_kernel[grid](
                x_2d,
                weight,
                sw_arg,
                partials,
                rows,
                num_experts,
                hidden_size,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                stride_swe,
                stride_swk,
                partials.stride(0),
                partials.stride(1),
                partials.stride(2),
                split_k=sched.split_k,
                block_m=sched.block_m,
                block_k=sched.block_k,
                has_shared_gate=has_shared_gate,
                k_contiguous=k_contiguous,
                use_pdl=use_pdl,
                num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
                num_stages=sched.num_stages,  # pyright: ignore[reportCallIssue]
                **pdl_opts,
                **fence_opts,
            )

    shared_partials = partials[:, :, num_experts:] if has_shared_gate else None
    return _launch_router_stage2_topk(
        partials[:, :, :num_experts],
        shared_partials,
        num_experts=num_experts,
        top_k=top_k,
        num_shared_experts=num_shared_experts,
        split_k=sched.split_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
        use_pdl=use_pdl,
        fence_opts=fence_opts,
    )


def _alloc_graph_slab(device: torch.device) -> _GraphCounterSlab:
    data = torch.zeros((_GRAPH_COUNTER_SLAB_SIZE,), dtype=torch.int32, device=device)
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return _GraphCounterSlab(data=data, init_event=event)


def _get_m1_counter(device: torch.device) -> torch.Tensor:
    """Return a pre-zeroed 1-element int32 atomic counter without per-call memset launches.

    Eager streams each own a dedicated stream-initialized counter (FIFO stream order
    guarantees both initialization and sequential reuse with zero cross-stream sharing).
    Captured graphs reserve permanently exclusive slots from a pre-zeroed slab once its
    initialization event has been observed complete outside capture (zero host readbacks
    and zero CUDA/HIP event queries during capture), falling back to a graph-local
    zeroed counter otherwise.
    """
    with device_context(device):
        dev_idx = torch.cuda.current_device()
        if torch.cuda.is_current_stream_capturing():
            with _COUNTER_LOCK:
                slab = _ACTIVE_GRAPH_SLABS.get(dev_idx)
                if slab is not None and slab.ready and slab.next_slot < _GRAPH_COUNTER_SLAB_SIZE:
                    slot = slab.next_slot
                    slab.next_slot += 1
                    return slab.data[slot : slot + 1]
            return torch.zeros((1,), dtype=torch.int32, device=device)

        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        stream_key = (stream_id, threading.get_ident() if stream_id == 0 else 0)
        with _COUNTER_LOCK:
            # Poll, retire, and replenish graph-capture reserve slabs strictly outside capture.
            slab = _ACTIVE_GRAPH_SLABS.get(dev_idx)
            if (
                slab is not None
                and not slab.ready
                and slab.init_event is not None
                and slab.init_event.query()
            ):
                slab.ready = True
                slab.init_event = None
            if slab is None or slab.next_slot >= _GRAPH_COUNTER_SLAB_SIZE:
                if slab is not None:
                    _RETIRED_GRAPH_SLABS.setdefault(dev_idx, []).append(slab.data)
                _ACTIVE_GRAPH_SLABS[dev_idx] = _alloc_graph_slab(device)

            stream_map = _EAGER_COUNTERS.setdefault(dev_idx, OrderedDict())
            counter = stream_map.get(stream_key)
            if counter is not None:
                stream_map.move_to_end(stream_key)
                return counter

        counter = torch.zeros((1,), dtype=torch.int32, device=device)
        with _COUNTER_LOCK:
            stream_map = _EAGER_COUNTERS.setdefault(dev_idx, OrderedDict())
            existing = stream_map.get(stream_key)
            if existing is not None:
                stream_map.move_to_end(stream_key)
                return existing
            stream_map[stream_key] = counter
            if len(stream_map) > _MAX_EAGER_COUNTER_STREAMS:
                stream_map.popitem(last=False)
        return counter


def _launch_router_m1_fused(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    target: AcceleratorTarget,
    top_k: int,
    bias: torch.Tensor | None,
    scoring: MoERouterScoring,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    scaling_factor: float,
    num_shared_experts: int,
    shared_gate_weight: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the single-kernel Split-K ``M=1`` MoE router."""
    device = x_2d.device
    num_experts, hidden_size = weight.shape
    has_shared = num_shared_experts > 0
    has_shared_gate = shared_gate_weight is not None
    num_shared_gates = shared_gate_weight.shape[0] if shared_gate_weight is not None else 0
    broadcast_shared = has_shared_gate and num_shared_gates == 1 and num_shared_experts > 1
    total_cols = num_experts + num_shared_gates
    total_k = top_k + num_shared_experts

    is_fp32_weight = (weight.dtype is torch.float32) or (
        shared_gate_weight is not None and shared_gate_weight.dtype is torch.float32
    )
    sched = select_moe_router_m1_schedule(
        target,
        num_sms=device_sm_count(device),
        num_experts=num_experts,
        hidden_size=hidden_size,
        is_fp32_weight=is_fp32_weight,
        num_shared_gates=num_shared_gates,
    )

    num_e_tiles = triton.cdiv(num_experts, sched.block_n)
    num_sg_tiles = (
        0
        if (not has_shared_gate or sched.piggyback_single_sg)
        else triton.cdiv(num_shared_gates, sched.block_n)
    )
    total_n_tiles = num_e_tiles + num_sg_tiles

    topk_sched = select_moe_router_topk_schedule(num_experts, top_k, num_shared_experts)
    partials = torch.empty((sched.split_k, total_cols), dtype=torch.float32, device=device)
    counter = _get_m1_counter(device)
    topk_ids = torch.empty((1, total_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((1, total_k), dtype=torch.float32, device=device)

    sw_arg = weight if shared_gate_weight is None else shared_gate_weight
    bias_arg = weight if bias is None else bias
    corr_arg = weight if correction_bias is None else correction_bias

    stride_xk = x_2d.stride(1)
    stride_we = weight.stride(0)
    stride_wk = weight.stride(1)
    stride_swe = 0 if shared_gate_weight is None else shared_gate_weight.stride(0)
    stride_swk = 0 if shared_gate_weight is None else shared_gate_weight.stride(1)
    stride_b = 0 if bias is None else bias.stride(0)
    stride_c = 0 if correction_bias is None else correction_bias.stride(0)
    k_contiguous = stride_xk == 1 and stride_wk == 1 and (not has_shared_gate or stride_swk == 1)

    with device_context(device):
        _moe_router_m1_splitk_kernel[(total_n_tiles, sched.split_k)](
            x_2d,
            weight,
            sw_arg,
            bias_arg,
            corr_arg,
            partials,
            counter,
            topk_ids,
            topk_weights,
            num_experts,
            hidden_size,
            top_k,
            num_shared_experts,
            num_shared_gates,
            stride_xk,
            stride_we,
            stride_wk,
            stride_swe,
            stride_swk,
            stride_b,
            stride_c,
            float(scaling_factor),
            split_k=sched.split_k,
            block_n=sched.block_n,
            block_k=sched.block_k,
            block_e=topk_sched.block_e,
            block_k_out=topk_sched.block_k,
            block_s=topk_sched.block_s,
            is_sigmoid=scoring == "sigmoid",
            renormalize=renormalize,
            has_bias=bias is not None,
            has_corr=correction_bias is not None,
            has_shared=has_shared,
            has_shared_gate=has_shared_gate,
            piggyback_single_sg=sched.piggyback_single_sg,
            broadcast_shared=broadcast_shared,
            k_contiguous=k_contiguous,
            partials_cache_modifier="" if target.is_amd_hip else ".cg",
            num_warps=sched.num_warps,  # pyright: ignore[reportCallIssue]
            num_stages=sched.num_stages,  # pyright: ignore[reportCallIssue]
        )

    return topk_ids, topk_weights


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused MoE routing on a CUDA or ROCm GPU."""
    leading = input.shape[:-1]
    device = input.device
    rows = math.prod(leading)
    total_k = top_k + num_shared_experts
    if rows == 0:
        return (
            torch.empty((*leading, total_k), dtype=torch.int32, device=device),
            torch.empty((*leading, total_k), dtype=torch.float32, device=device),
        )

    num_experts = weight.shape[0]
    x_2d = _flatten_input_2d(input)
    target = AcceleratorTarget.from_device(device)
    fits_triton_topk = (
        num_experts <= _TRITON_MAX_EXPERTS
        and top_k <= _TRITON_MAX_TOP_K
        and num_shared_experts <= _TRITON_MAX_SHARED
    )

    # 1. Single-token decode fast path: 1 fused Split-K kernel with finishing-CTA top-k.
    if rows == 1 and fits_triton_topk:
        ids_2d, weights_2d = _launch_router_m1_fused(
            x_2d,
            weight,
            target=target,
            top_k=top_k,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scaling_factor,
            num_shared_experts=num_shared_experts,
            shared_gate_weight=shared_gate_weight,
        )
        return ids_2d.view(*leading, total_k), weights_2d.view(*leading, total_k)

    is_rdna4 = target.is_hip_architecture(*GFX120X_ARCHITECTURES)
    fence_opts = lds_only_fence_options(is_rdna4)

    # 2. Small-batch / speculative verify fast path: 2-stage Split-K TC/WMMA or SIMT + top-k.
    use_tc = (
        x_2d.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype is x_2d.dtype
        and (shared_gate_weight is None or shared_gate_weight.dtype is x_2d.dtype)
    )
    small_batch_limit = _TC_SPLITK_MAX_ROWS if use_tc else _SIMT_SPLITK_MAX_ROWS
    if fits_triton_topk and rows <= small_batch_limit:
        ids_2d, weights_2d = _launch_router_small_batch(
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
        )
        return ids_2d.view(*leading, total_k), weights_2d.view(*leading, total_k)

    # 3. Large-batch prefill / overflow bounds: exact FP32 BLAS + Stage-2 top-k (or reference).
    with torch.amp.autocast(device_type=device.type, enabled=False):
        logits, x_f32 = _project_logits_blas(x_2d, None, weight)
        if shared_gate_weight is None:
            shared_logits = None
        elif (
            rows <= _SHARED_GATE_TRITON_MAX_ROWS
            and shared_gate_weight.shape[0] <= _SHARED_GATE_TRITON_MAX_GATES
        ):
            shared_logits = _launch_router_simt_single_split(
                x_2d, shared_gate_weight, is_rdna4=is_rdna4, fence_opts=fence_opts
            )
        else:
            shared_logits = _project_logits_blas(x_2d, x_f32, shared_gate_weight)[0]

    if not fits_triton_topk:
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
        return ids_2d.view(*leading, total_k), weights_2d.view(*leading, total_k)

    ids_2d, weights_2d = _launch_router_stage2_topk(
        logits,
        shared_logits,
        num_experts=num_experts,
        top_k=top_k,
        num_shared_experts=num_shared_experts,
        split_k=1,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=correction_bias,
        scaling_factor=scaling_factor,
        use_pdl=False,
        fence_opts=fence_opts,
    )
    return ids_2d.view(*leading, total_k), weights_2d.view(*leading, total_k)


__all__ = [
    "moe_router_gpu",
]
