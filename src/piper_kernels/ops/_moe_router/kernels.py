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

# Small-batch crossover where split-expert Triton GEMV beats BLAS launch/tail latency.
_GEMV_MAX_ROWS = 8
# Register-resident top-k bounds verified zero-spill across SM80/SM120 and gfx1200/gfx1201.
_TRITON_MAX_EXPERTS = 2048
_TRITON_MAX_TOP_K = 64


@triton.jit
def _moe_router_gemv_kernel(
    x_ptr,
    w_ptr,
    logits_ptr,
    rows,
    hidden_size,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_lm,
    stride_le,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    """Compute exact FP32 router logits for one expert row and ``block_m`` tokens."""
    e_idx = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    offs_m = (pid_m * block_m + tl.arange(0, block_m)).to(tl.int64)
    mask_m = offs_m < rows

    acc = tl.zeros([block_m], dtype=tl.float32)
    for k0 in range(0, hidden_size, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < hidden_size
        w_vec = tl.load(
            w_ptr + e_idx * stride_we + offs_k * stride_wk,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)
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
def _moe_router_topk_kernel(
    logits_ptr,
    bias_ptr,
    corr_ptr,
    ids_ptr,
    weights_ptr,
    rows,
    num_experts,
    top_k,
    stride_lm,
    stride_le,
    stride_b,
    stride_c,
    stride_id_m,
    stride_w_m,
    scaling_factor,
    block_e: tl.constexpr,
    block_k: tl.constexpr,
    is_sigmoid: tl.constexpr,
    renormalize: tl.constexpr,
    has_bias: tl.constexpr,
    has_corr: tl.constexpr,
):
    """Fused FP32 router scoring, top-k selection, renormalization, and scaling."""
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


def _flatten_input_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _select_gemv_schedule(
    rows: int, hidden_size: int, weight_dtype: torch.dtype
) -> tuple[int, int, int]:
    block_m = 1 if rows == 1 else (2 if rows == 2 else 4)
    # Match ~1 KiB per CTA load across fp16/bf16 (512 elems) and fp32 (256 elems).
    max_block_k = 256 if weight_dtype is torch.float32 else 512
    block_k = min(max_block_k, max(64, triton.next_power_of_2(hidden_size)))
    num_warps = 2
    return block_m, block_k, num_warps


def _select_topk_schedule(num_experts: int, top_k: int) -> tuple[int, int, int]:
    block_e = max(16, triton.next_power_of_2(num_experts))
    # Minimum BLOCK_K=2 avoids size-1 arange/vector edge cases when top_k == 1.
    block_k = max(2, triton.next_power_of_2(top_k))
    if block_e <= 256:
        num_warps = 1
    elif block_e <= 512:
        num_warps = 2
    else:
        num_warps = 4
    return block_e, block_k, num_warps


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused MoE routing on a CUDA or ROCm GPU."""
    leading = input.shape[:-1]
    device = input.device
    rows = math.prod(leading)
    if rows == 0:
        return (
            torch.empty((*leading, top_k), dtype=torch.int32, device=device),
            torch.empty((*leading, top_k), dtype=torch.float32, device=device),
        )

    num_experts, hidden_size = weight.shape
    x_2d = _flatten_input_2d(input)
    target = AcceleratorTarget.from_device(device)
    fence_opts = lds_only_fence_options(target.is_hip_architecture(*GFX120X_ARCHITECTURES))

    # Stage 1: Exact FP32 router logits [rows, num_experts].
    if rows <= _GEMV_MAX_ROWS:
        logits = torch.empty((rows, num_experts), dtype=torch.float32, device=device)
        block_m, block_k, gemv_warps = _select_gemv_schedule(rows, hidden_size, weight.dtype)
        grid = (num_experts, triton.cdiv(rows, block_m))
        with device_context(device):
            _moe_router_gemv_kernel[grid](
                x_2d,
                weight,
                logits,
                rows,
                hidden_size,
                x_2d.stride(0),
                x_2d.stride(1),
                weight.stride(0),
                weight.stride(1),
                logits.stride(0),
                logits.stride(1),
                block_m=block_m,
                block_k=block_k,
                num_warps=gemv_warps,  # pyright: ignore[reportCallIssue]
                **fence_opts,
            )
    else:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if x_2d.dtype is weight.dtype:
                if x_2d.dtype is torch.float32:
                    logits = torch.mm(x_2d, weight.T)
                else:
                    logits = torch.mm(x_2d, weight.T, out_dtype=torch.float32)
            else:
                logits = torch.mm(x_2d.to(torch.float32), weight.T)

    # Stage 2: Fused scoring + top-k + renormalization + scaling.
    if num_experts > _TRITON_MAX_EXPERTS or top_k > _TRITON_MAX_TOP_K:
        ids_2d, weights_2d = moe_router_topk_reference(
            logits,
            top_k=top_k,
            bias=bias,
            scoring=scoring,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scaling_factor=scaling_factor,
        )
        return ids_2d.view(*leading, top_k), weights_2d.view(*leading, top_k)

    topk_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    block_e, block_k_out, topk_warps = _select_topk_schedule(num_experts, top_k)

    has_bias = bias is not None
    has_corr = correction_bias is not None
    bias_arg = logits if bias is None else bias
    corr_arg = logits if correction_bias is None else correction_bias
    stride_b = 0 if bias is None else bias.stride(0)
    stride_c = 0 if correction_bias is None else correction_bias.stride(0)

    with device_context(device):
        _moe_router_topk_kernel[(rows,)](
            logits,
            bias_arg,
            corr_arg,
            topk_ids,
            topk_weights,
            rows,
            num_experts,
            top_k,
            logits.stride(0),
            logits.stride(1),
            stride_b,
            stride_c,
            topk_ids.stride(0),
            topk_weights.stride(0),
            float(scaling_factor),
            block_e=block_e,
            block_k=block_k_out,
            is_sigmoid=scoring == "sigmoid",
            renormalize=renormalize,
            has_bias=has_bias,
            has_corr=has_corr,
            num_warps=topk_warps,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )

    return topk_ids.view(*leading, top_k), topk_weights.view(*leading, top_k)


__all__ = [
    "moe_router_gpu",
]
