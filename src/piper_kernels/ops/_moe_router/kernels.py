"""Triton kernels and GPU launch orchestration for fused MoE routing.

Selects between two paths so single-token decode, MTP, and large-batch prefill
all stay close to hardware limits:

1. **Single-token decode (``M == 1`` within register-resident bounds):**
   - A single Split-K Triton kernel (``_moe_router_m1_splitk_kernel``) computes
     expert (and optional shared-gate) partial logits across a 2-D ``(N, K)``
     grid, synchronizes via a device-scope atomic counter, and folds scoring,
     exact FP32 ``tl.topk`` selection, renormalization, scaling, and optional
     shared-expert appending directly into the finishing CTA — eliminating the
     second ``_moe_router_topk_kernel`` launch.
2. **Multi-token MTP / prefill (``M > 1`` or overflow bounds):**
   - **Stage 1 (logit projection):** Split-expert Triton GEMV for small batches
     (``M <= 16`` same-dtype, ``M <= 32`` mixed-dtype/shared-gate) or exact FP32
     BLAS for larger prefill batches.
   - **Stage 2 (fused scoring + top-k):** Register-resident one-token-per-CTA
     Triton kernel handling ``E <= 2048`` and ``top_k <= 64`` with zero register
     spills across SM8x/SM12x and RDNA4.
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
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from .policy import select_moe_router_m1_schedule
from .reference import moe_router_topk_reference
from .validation import MoERouterScoring

# Small-batch crossovers where split-expert Triton GEMV beats BLAS launch/tail latency.
_GEMV_MAX_ROWS_SAME_DTYPE = 16
_GEMV_MAX_ROWS_MIXED_DTYPE = 32
_SHARED_GATE_TRITON_MAX_ROWS = 2048
_SHARED_GATE_TRITON_MAX_GATES = 8
# Register-resident top-k bounds verified zero-spill across SM80-SM121 and gfx1200/gfx1201.
_TRITON_MAX_EXPERTS = 2048
_TRITON_MAX_TOP_K = 64
_TRITON_MAX_SHARED = 64

# Eager streams each own a stream-initialized 1-element counter (FIFO-ordered, never shared).
# Captured graphs draw permanently exclusive (non-wrapping) slots from a pre-zeroed slab only
# after an async D2H sentinel queued behind the slab's zero-fill lands in pinned host RAM,
# avoiding both memset graph nodes and CUDA/HIP event queries during stream capture.
_GRAPH_COUNTER_SLAB_SIZE = 4096
_MAX_EAGER_COUNTER_STREAMS = 256


@dataclass
class _GraphCounterSlab:
    data: torch.Tensor
    done_flag: torch.Tensor | None
    done_src: torch.Tensor | None
    ready: bool = False
    next_slot: int = 0


_COUNTER_LOCK = threading.Lock()
_EAGER_COUNTERS: dict[int, OrderedDict[tuple[int, int], torch.Tensor]] = {}
_ACTIVE_GRAPH_SLABS: dict[int, _GraphCounterSlab] = {}
_RETIRED_GRAPH_SLABS: dict[int, list[torch.Tensor]] = {}


@triton.jit
def _gemv_dot_rows(
    x_ptr,
    w_row_ptr,
    offs_m,
    mask_m,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_wk,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    """Accumulate FP32 dot product for one weight row across ``block_m`` tokens."""
    acc = tl.zeros([block_m], dtype=tl.float32)
    for k0 in range(0, hidden_size, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < hidden_size
        w_vec = tl.load(
            w_row_ptr + offs_k * stride_wk,
            mask=mask_k,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)
    return acc


@triton.jit
def _moe_router_gemv_kernel(
    x_ptr,
    w_ptr,
    sw_ptr,
    logits_ptr,
    rows,
    num_experts,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_swe,
    stride_swk,
    stride_lm,
    stride_le,
    has_shared_gate: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    """Compute exact FP32 router (and optional shared-gate) logits for one row."""
    e_idx = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    offs_m = (pid_m * block_m + tl.arange(0, block_m)).to(tl.int64)
    mask_m = offs_m < rows

    # Keep constexpr has_shared_gate separate from runtime e_idx so Triton DCEs the branch.
    if has_shared_gate:  # noqa: SIM102
        if e_idx >= num_experts:
            s_idx = e_idx - num_experts
            acc = _gemv_dot_rows(
                x_ptr,
                sw_ptr + s_idx * stride_swe,
                offs_m,
                mask_m,
                hidden_size,
                stride_xm,
                stride_xk,
                stride_swk,
                block_m=block_m,
                block_k=block_k,
            )
            tl.store(logits_ptr + offs_m * stride_lm + e_idx * stride_le, acc, mask=mask_m)
            return

    acc = _gemv_dot_rows(
        x_ptr,
        w_ptr + e_idx * stride_we,
        offs_m,
        mask_m,
        hidden_size,
        stride_xm,
        stride_xk,
        stride_wk,
        block_m=block_m,
        block_k=block_k,
    )
    tl.store(logits_ptr + offs_m * stride_lm + e_idx * stride_le, acc, mask=mask_m)


@triton.jit
def _prepare_router_scores(
    z,
    corr_vec,
    mask_e,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_corr: tl.constexpr,
):
    """Compute ``(scores, selection_scores)`` vectors for top-k routing."""
    if is_sigmoid:
        if has_corr:
            scores = tl.where(mask_e, tl.sigmoid(z), 0.0)
            return scores, tl.where(mask_e, scores + corr_vec, -float("inf"))
        # Sigmoid is monotonic; select on raw logits and apply sigmoid only to top-k.
        return z, z
    if renormalize and not has_corr:
        # renorm(topk(softmax(z))) == softmax(topk(z)); skip global exp/sum over all E.
        return z, z
    z_max = tl.max(z, axis=0)
    exp_z = tl.where(mask_e, tl.exp(z - z_max), 0.0)
    scores = exp_z / tl.sum(exp_z, axis=0)
    sel = tl.where(mask_e, scores + corr_vec, -float("inf")) if has_corr else scores
    return scores, sel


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
def _store_shared_experts(
    shared_logits_ptr,
    ids_ptr,
    weights_ptr,
    row,
    num_experts,
    top_k,
    num_shared_experts,
    stride_slm,
    stride_sle,
    stride_id_m,
    stride_w_m,
    block_s: tl.constexpr,
    has_shared_gate: tl.constexpr,
):
    """Append always-on shared-expert IDs and ungated/sigmoid weights after routed top-k."""
    offs_s = tl.arange(0, block_s)
    offs_s_i64 = offs_s.to(tl.int64)
    mask_s = offs_s < num_shared_experts
    shared_ids = num_experts + offs_s.to(tl.int32)
    if has_shared_gate:
        sz = tl.load(
            shared_logits_ptr + row * stride_slm + offs_s_i64 * stride_sle,
            mask=mask_s,
            other=0.0,
        ).to(tl.float32)
        shared_w = tl.sigmoid(sz)
    else:
        shared_w = tl.full([block_s], 1.0, dtype=tl.float32)
    offs_s_out = (top_k + offs_s).to(tl.int64)
    tl.store(ids_ptr + row * stride_id_m + offs_s_out, shared_ids, mask=mask_s)
    tl.store(weights_ptr + row * stride_w_m + offs_s_out, shared_w, mask=mask_s)


@triton.jit
def _moe_router_topk_kernel(
    logits_ptr,
    bias_ptr,
    corr_ptr,
    shared_logits_ptr,
    ids_ptr,
    weights_ptr,
    rows,
    num_experts,
    top_k,
    num_shared_experts,
    stride_lm,
    stride_le,
    stride_b,
    stride_c,
    stride_slm,
    stride_sle,
    stride_id_m,
    stride_w_m,
    scaling_factor,
    block_e: tl.constexpr,
    block_k: tl.constexpr,
    block_s: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
    has_shared: tl.constexpr,
    has_shared_gate: tl.constexpr,
):
    """Fused FP32 router scoring, top-k selection, scaling, and optional shared-expert append."""
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return

    offs_e = tl.arange(0, block_e)
    offs_e_i64 = offs_e.to(tl.int64)
    mask_e = offs_e < num_experts
    offs_k = tl.arange(0, block_k)
    mask_k = offs_k < top_k

    z = tl.load(
        logits_ptr + row * stride_lm + offs_e_i64 * stride_le,
        mask=mask_e,
        other=-float("inf"),
    ).to(tl.float32)
    if has_bias:
        z = z + tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
    z = tl.where(mask_e, z, -float("inf"))

    corr_vec = (
        tl.load(corr_ptr + offs_e_i64 * stride_c, mask=mask_e, other=0.0).to(tl.float32)
        if has_corr
        else tl.zeros([block_e], dtype=tl.float32)
    )
    scores, sel = _prepare_router_scores(
        z,
        corr_vec,
        mask_e,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_corr=has_corr,
    )

    out_ids = tl.zeros([block_k], dtype=tl.int32)
    out_vals = tl.zeros([block_k], dtype=tl.float32)

    for k in range(top_k):
        v_k, i_k = tl.max(sel, axis=0, return_indices=True)
        if has_corr:
            w_k = tl.sum(tl.where(offs_e == i_k, scores, 0.0), axis=0)
        elif is_sigmoid:
            w_k = tl.sigmoid(v_k)
        else:
            w_k = v_k
        sel = tl.where(offs_e == i_k, -float("inf"), sel)
        out_ids = tl.where(offs_k == k, i_k.to(tl.int32), out_ids)
        out_vals = tl.where(offs_k == k, w_k, out_vals)

    out_vals = _normalize_topk_weights(
        out_vals,
        mask_k,
        scaling_factor,
        is_sigmoid=is_sigmoid,
        renormalize=renormalize,
        has_corr=has_corr,
    )

    offs_k_i64 = offs_k.to(tl.int64)
    tl.store(ids_ptr + row * stride_id_m + offs_k_i64, out_ids, mask=mask_k)
    tl.store(weights_ptr + row * stride_w_m + offs_k_i64, out_vals, mask=mask_k)

    if has_shared:
        _store_shared_experts(
            shared_logits_ptr,
            ids_ptr,
            weights_ptr,
            row,
            num_experts,
            top_k,
            num_shared_experts,
            stride_slm,
            stride_sle,
            stride_id_m,
            stride_w_m,
            block_s=block_s,
            has_shared_gate=has_shared_gate,
        )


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
    partials_ptr,
    col_idx,
    mask,
    total_cols,
    split_k: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """Sum ``split_k`` partial logits along ``col_idx`` from the finishing CTA."""
    acc = tl.zeros(col_idx.shape, dtype=tl.float32)
    for sk in tl.static_range(0, split_k):
        acc += tl.load(
            partials_ptr + sk * total_cols + col_idx,
            mask=mask,
            other=0.0,
            cache_modifier=cache_modifier,
        )
    return acc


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
def _finalize_m1_router_topk(
    partials_ptr,
    bias_ptr,
    corr_ptr,
    ids_ptr,
    weights_ptr,
    num_experts,
    top_k,
    num_shared_experts,
    total_cols,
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
    broadcast_shared: tl.constexpr,
    partials_cache_modifier: tl.constexpr,
):
    """Reduce Split-K partials in the finishing CTA and emit ``topk_ids`` / ``topk_weights``."""
    offs_e = tl.arange(0, block_e)
    offs_e_i64 = offs_e.to(tl.int64)
    mask_e = offs_e < num_experts
    offs_k_out = tl.arange(0, block_k_out)
    mask_k_out = offs_k_out < top_k

    # CUDA uses .cg to bypass L1 for L2-coherent loads; HIP relies on the atomic's
    # device-scope global_inv without forcing a second SCOPE_DEV bypass on each load.
    z = _sum_splitk_partials(
        partials_ptr, offs_e_i64, mask_e, total_cols, split_k, partials_cache_modifier
    )
    if has_bias:
        z += tl.load(bias_ptr + offs_e_i64 * stride_b, mask=mask_e, other=0.0).to(tl.float32)
    z = tl.where(mask_e, z, -float("inf"))

    corr_vec = (
        tl.load(corr_ptr + offs_e_i64 * stride_c, mask=mask_e, other=0.0).to(tl.float32)
        if has_corr
        else tl.zeros([block_e], dtype=tl.float32)
    )
    z_max = tl.full((), 0.0, dtype=tl.float32)
    sum_exp = tl.full((), 1.0, dtype=tl.float32)
    if has_corr:
        if is_sigmoid:
            scores = tl.where(mask_e, tl.sigmoid(z), 0.0)
        else:
            z_max = tl.max(z, axis=0)
            exp_z = tl.where(mask_e, tl.exp(z - z_max), 0.0)
            sum_exp = tl.sum(exp_z, axis=0)
            scores = exp_z / sum_exp
        sel = tl.where(mask_e, scores + corr_vec, -float("inf"))
    else:
        _, sel = _prepare_router_scores(
            z, corr_vec, mask_e, is_sigmoid=is_sigmoid, renormalize=renormalize, has_corr=False
        )

    out_ids, out_vals = _select_topk_u64(sel, mask_e, offs_e, block_k_out)
    if has_corr:
        safe_ids = tl.where(mask_k_out, out_ids, 0).to(tl.int64)
        z_top = _sum_splitk_partials(
            partials_ptr, safe_ids, mask_k_out, total_cols, split_k, partials_cache_modifier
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
    tl.store(ids_ptr + offs_k_out_i64, out_ids, mask=mask_k_out)
    tl.store(weights_ptr + offs_k_out_i64, out_vals, mask=mask_k_out)

    if has_shared:
        offs_s = tl.arange(0, block_s)
        mask_s = offs_s < num_shared_experts
        if has_shared_gate:
            s_idx = (
                tl.zeros([block_s], dtype=tl.int64)
                if broadcast_shared
                else tl.where(mask_s, offs_s, 0).to(tl.int64)
            )
            sz = _sum_splitk_partials(
                partials_ptr,
                num_experts + s_idx,
                mask_s,
                total_cols,
                split_k,
                partials_cache_modifier,
            )
            shared_w = tl.sigmoid(sz)
        else:
            shared_w = tl.full([block_s], 1.0, dtype=tl.float32)
        offs_s_out = (top_k + offs_s).to(tl.int64)
        tl.store(ids_ptr + offs_s_out, num_experts + offs_s.to(tl.int32), mask=mask_s)
        tl.store(weights_ptr + offs_s_out, shared_w, mask=mask_s)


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

    _finalize_m1_router_topk(
        partials_ptr,
        bias_ptr,
        corr_ptr,
        ids_ptr,
        weights_ptr,
        num_experts,
        top_k,
        num_shared_experts,
        total_cols,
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
        broadcast_shared=broadcast_shared,
        partials_cache_modifier=partials_cache_modifier,
    )


def _flatten_input_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _select_gemv_schedule(
    rows: int, hidden_size: int, *, is_fp32_weight: bool, is_rdna4: bool = False
) -> tuple[int, int, int]:
    if rows <= 8:
        block_m = 1 if rows == 1 else (2 if rows == 2 else 4)
        max_block_k = (
            (1024 if is_fp32_weight else 2048) if is_rdna4 else (256 if is_fp32_weight else 512)
        )
        block_k = min(max_block_k, max(64, triton.next_power_of_2(hidden_size)))
        num_warps = 4 if (is_rdna4 and block_k >= 512) else 2
        return block_m, block_k, num_warps
    if rows <= 16:
        block_m, max_block_k, num_warps = 8, 256, 2
    else:
        block_m, max_block_k, num_warps = 16, 128, 4
    block_k = min(max_block_k, max(64, triton.next_power_of_2(hidden_size)))
    return block_m, block_k, num_warps


def _select_topk_schedule(
    num_experts: int, top_k: int, num_shared_experts: int
) -> tuple[int, int, int, int]:
    block_e = max(16, triton.next_power_of_2(num_experts))
    # Minimum BLOCK_K/BLOCK_S=2 avoids size-1 arange/vector edge cases when k == 1.
    block_k = max(2, triton.next_power_of_2(top_k))
    block_s = max(2, triton.next_power_of_2(max(1, num_shared_experts)))
    if block_e <= 256:
        num_warps = 1
    elif block_e <= 512:
        num_warps = 2
    else:
        num_warps = 4
    return block_e, block_k, block_s, num_warps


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


def _launch_router_gemv(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    shared_gate_weight: torch.Tensor | None = None,
    *,
    is_rdna4: bool,
    fence_opts: dict[str, object],
) -> torch.Tensor:
    rows, hidden_size = x_2d.shape
    num_experts = weight.shape[0]
    has_shared_gate = shared_gate_weight is not None
    total_cols = num_experts + (shared_gate_weight.shape[0] if has_shared_gate else 0)
    logits = torch.empty((rows, total_cols), dtype=torch.float32, device=x_2d.device)
    is_fp32_weight = (weight.dtype is torch.float32) or (
        shared_gate_weight is not None and shared_gate_weight.dtype is torch.float32
    )
    block_m, block_k, gemv_warps = _select_gemv_schedule(
        rows, hidden_size, is_fp32_weight=is_fp32_weight, is_rdna4=is_rdna4
    )
    sw_arg = weight if shared_gate_weight is None else shared_gate_weight
    stride_swe = 0 if shared_gate_weight is None else shared_gate_weight.stride(0)
    stride_swk = 0 if shared_gate_weight is None else shared_gate_weight.stride(1)
    with device_context(x_2d.device):
        _moe_router_gemv_kernel[(total_cols, triton.cdiv(rows, block_m))](
            x_2d,
            weight,
            sw_arg,
            logits,
            rows,
            num_experts,
            hidden_size,
            x_2d.stride(0),
            x_2d.stride(1),
            weight.stride(0),
            weight.stride(1),
            stride_swe,
            stride_swk,
            logits.stride(0),
            logits.stride(1),
            has_shared_gate=has_shared_gate,
            block_m=block_m,
            block_k=block_k,
            num_warps=gemv_warps,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )
    return logits


def _project_router_logits(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    shared_gate_weight: torch.Tensor | None,
    *,
    is_rdna4: bool,
    fence_opts: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows = x_2d.shape[0]
    num_experts = weight.shape[0]
    has_shared_gate = shared_gate_weight is not None
    is_mixed_dtype = (x_2d.dtype is not weight.dtype) or (
        shared_gate_weight is not None and x_2d.dtype is not shared_gate_weight.dtype
    )
    gemv_max_rows = (
        _GEMV_MAX_ROWS_MIXED_DTYPE
        if (is_mixed_dtype or has_shared_gate)
        else _GEMV_MAX_ROWS_SAME_DTYPE
    )

    if rows <= gemv_max_rows:
        all_logits = _launch_router_gemv(
            x_2d, weight, shared_gate_weight, is_rdna4=is_rdna4, fence_opts=fence_opts
        )
        if has_shared_gate:
            return all_logits[:, :num_experts], all_logits[:, num_experts:]
        return all_logits, None

    with torch.amp.autocast(device_type=x_2d.device.type, enabled=False):
        logits, x_f32 = _project_logits_blas(x_2d, None, weight)
        if shared_gate_weight is None:
            shared_logits = None
        elif (
            rows <= _SHARED_GATE_TRITON_MAX_ROWS
            and shared_gate_weight.shape[0] <= _SHARED_GATE_TRITON_MAX_GATES
        ):
            shared_logits = _launch_router_gemv(
                x_2d, shared_gate_weight, is_rdna4=is_rdna4, fence_opts=fence_opts
            )
        else:
            shared_logits = _project_logits_blas(x_2d, x_f32, shared_gate_weight)[0]
    return logits, shared_logits


def _alloc_graph_slab(device: torch.device) -> _GraphCounterSlab:
    data = torch.zeros((_GRAPH_COUNTER_SLAB_SIZE,), dtype=torch.int32, device=device)
    done_src = torch.ones((1,), dtype=torch.int32, device=device)
    done_flag = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
    done_flag.copy_(done_src, non_blocking=True)
    return _GraphCounterSlab(data=data, done_flag=done_flag, done_src=done_src)


def _poll_slab_ready(slab: _GraphCounterSlab) -> bool:
    if not slab.ready and slab.done_flag is not None and int(slab.done_flag.item()) != 0:
        slab.ready = True
    return slab.ready


def _get_m1_counter(device: torch.device) -> torch.Tensor:
    """Return a pre-zeroed 1-element int32 atomic counter without per-call memset launches.

    Eager streams each own a dedicated stream-initialized counter (FIFO stream order
    guarantees both initialization and sequential reuse with zero cross-stream sharing).
    Captured graphs reserve permanently exclusive slots from a pre-zeroed slab only
    after its async D2H readiness flag lands in pinned host memory (zero CUDA/HIP query
    API calls during capture), falling back to a graph-local zeroed counter otherwise.
    """
    with device_context(device):
        dev_idx = torch.cuda.current_device()
        if torch.cuda.is_current_stream_capturing():
            with _COUNTER_LOCK:
                slab = _ACTIVE_GRAPH_SLABS.get(dev_idx)
                if (
                    slab is not None
                    and slab.next_slot < _GRAPH_COUNTER_SLAB_SIZE
                    and _poll_slab_ready(slab)
                ):
                    slot = slab.next_slot
                    slab.next_slot += 1
                    return slab.data[slot : slot + 1]
            return torch.zeros((1,), dtype=torch.int32, device=device)

        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        stream_key = (stream_id, threading.get_ident() if stream_id == 0 else 0)
        with _COUNTER_LOCK:
            # Release pinned sentinel / retire / replenish graph slabs strictly outside capture.
            slab = _ACTIVE_GRAPH_SLABS.get(dev_idx)
            if slab is not None and _poll_slab_ready(slab) and slab.done_flag is not None:
                slab.done_flag = None
                slab.done_src = None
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

    block_e = max(16, triton.next_power_of_2(num_experts))
    block_k_out = max(2, triton.next_power_of_2(top_k))
    block_s = max(2, triton.next_power_of_2(max(1, num_shared_experts)))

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
            block_e=block_e,
            block_k_out=block_k_out,
            block_s=block_s,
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
    # Single-token decode fast path: 1 fused Split-K kernel with finishing-CTA top-k.
    if (
        rows == 1
        and num_experts <= _TRITON_MAX_EXPERTS
        and top_k <= _TRITON_MAX_TOP_K
        and num_shared_experts <= _TRITON_MAX_SHARED
    ):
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

    # Stage 1: Exact FP32 router (and optional shared-gate) logits.
    logits, shared_logits = _project_router_logits(
        x_2d,
        weight,
        shared_gate_weight,
        is_rdna4=is_rdna4,
        fence_opts=fence_opts,
    )

    # Stage 2: Fused scoring + top-k + renormalization + scaling + optional shared append.
    if (
        num_experts > _TRITON_MAX_EXPERTS
        or top_k > _TRITON_MAX_TOP_K
        or num_shared_experts > _TRITON_MAX_SHARED
    ):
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

    topk_ids = torch.empty((rows, total_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, total_k), dtype=torch.float32, device=device)
    block_e, block_k_out, block_s, topk_warps = _select_topk_schedule(
        num_experts, top_k, num_shared_experts
    )

    has_bias = bias is not None
    has_corr = correction_bias is not None
    has_shared = num_shared_experts > 0
    has_shared_gate = shared_logits is not None
    broadcast_shared = has_shared_gate and shared_logits.shape[1] == 1

    bias_arg = logits if bias is None else bias
    corr_arg = logits if correction_bias is None else correction_bias
    shared_logits_arg = logits if shared_logits is None else shared_logits

    stride_b = 0 if bias is None else bias.stride(0)
    stride_c = 0 if correction_bias is None else correction_bias.stride(0)
    stride_slm = 0 if shared_logits is None else shared_logits.stride(0)
    stride_sle = 0 if (shared_logits is None or broadcast_shared) else shared_logits.stride(1)

    with device_context(device):
        _moe_router_topk_kernel[(rows,)](
            logits,
            bias_arg,
            corr_arg,
            shared_logits_arg,
            topk_ids,
            topk_weights,
            rows,
            num_experts,
            top_k,
            num_shared_experts,
            logits.stride(0),
            logits.stride(1),
            stride_b,
            stride_c,
            stride_slm,
            stride_sle,
            topk_ids.stride(0),
            topk_weights.stride(0),
            float(scaling_factor),
            block_e=block_e,
            block_k=block_k_out,
            block_s=block_s,
            is_sigmoid=scoring == "sigmoid",
            renormalize=renormalize,
            has_bias=has_bias,
            has_corr=has_corr,
            has_shared=has_shared,
            has_shared_gate=has_shared_gate,
            num_warps=topk_warps,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )

    return topk_ids.view(*leading, total_k), topk_weights.view(*leading, total_k)


__all__ = [
    "moe_router_gpu",
]
