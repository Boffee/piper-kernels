"""Triton kernels and GPU launch orchestration for fused MoE routing.

Splits routing into two complementary stages so both cold-DRAM decode/MTP and
large-batch prefill stay close to hardware limits:

1. **Logit projection (`[M, H] @ [E, H]^T -> [M, E]` FP32):**
   - For decode and MTP batches (``M <= 8``), a split-expert Triton GEMV fans
     the router rows across GPU CUs/SMs and natively accumulates mixed
     ``fp16/bf16`` inputs against ``fp32`` router weights in registers without a
     separate cast kernel.
   - For prefill batches (``M > 8``), BLAS computes exact FP32 logits directly
     (``torch.mm(..., out_dtype=torch.float32)`` for ``fp16/bf16``).
2. **Fused scoring + top-k + renormalization + scaling:**
   - A single register-resident Triton kernel processes one token per CTA with
     zero global reloads and one coalesced vectorized write for ``topk_ids`` and
     ``topk_weights`` (handling ``E <= 2048`` and ``top_k <= 64`` with zero
     register spills across SM8x/SM12x and RDNA4).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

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

    if not is_sigmoid and renormalize and not has_corr:
        top_max = tl.max(tl.where(mask_k, out_vals, -float("inf")), axis=0)
        exp_top = tl.where(mask_k, tl.exp(out_vals - top_max), 0.0)
        out_vals = exp_top / tl.sum(exp_top, axis=0)
    elif renormalize:
        denom = tl.sum(tl.where(mask_k, out_vals, 0.0), axis=0)
        out_vals = out_vals / tl.maximum(denom, 1e-20)

    out_vals = out_vals * scaling_factor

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
