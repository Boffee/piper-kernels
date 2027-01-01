"""Pure Triton ConvRot INT8 head-epilogue device helper and parallel quantize kernels."""

# Triton's JIT launcher and constexpr options are not fully represented in its typing surface.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    arrive_last_cta,
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit
def _quantize_convrot_stride64_token(
    rot_buf_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_groups,
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
    cache_mod: tl.constexpr = "",
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for one token (D=128, gs=256)."""
    g_idx = tl.arange(0, num_groups_pad)
    g_valid = g_idx < num_groups
    i64 = tl.arange(0, 64)
    gb = (tok * num_groups + g_idx[:, None].to(tl.int64)) * 256 + i64[None, :]
    mask = g_valid[:, None]
    a = tl.load(rot_buf_ptr + gb + 0, mask=mask, other=0.0, cache_modifier=cache_mod)
    b_v = tl.load(rot_buf_ptr + gb + 64, mask=mask, other=0.0, cache_modifier=cache_mod)
    c = tl.load(rot_buf_ptr + gb + 128, mask=mask, other=0.0, cache_modifier=cache_mod)
    dv = tl.load(rot_buf_ptr + gb + 192, mask=mask, other=0.0, cache_modifier=cache_mod)
    p = a + b_v
    qv = a - b_v
    r = c + dv
    sv = c - dv
    y0 = (p + sv) * 0.5
    y1 = (p - sv) * 0.5
    y2 = (qv + r) * 0.5
    y3 = (r - qv) * 0.5
    if has_static_scale:
        scale = tl.load(static_scale_ptr).to(tl.float32)
    else:
        m01 = tl.maximum(tl.abs(y0), tl.abs(y1))
        m23 = tl.maximum(tl.abs(y2), tl.abs(y3))
        amax = tl.max(tl.where(mask, tl.maximum(m01, m23), 0.0))
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    qb = qdata_ptr + gb
    tl.store(qb + 0, round_to_int8(y0 / safe_scale), mask=mask)
    tl.store(qb + 64, round_to_int8(y1 / safe_scale), mask=mask)
    tl.store(qb + 128, round_to_int8(y2 / safe_scale), mask=mask)
    tl.store(qb + 192, round_to_int8(y3 / safe_scale), mask=mask)
    tl.store(scale_ptr + tok, scale)


@triton.jit
def _quantize_convrot_token_last_cta(
    rot_buf_ptr,
    grp_amax_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_q_heads,
    head_dim: tl.constexpr,
    num_heads_pad: tl.constexpr,
    needs_stride64: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Quantize one token's L2-coherent rotated heads to INT8 inside the last finishing CTA."""
    recip_scale: tl.constexpr = accelerator_backend == "hip"
    if needs_stride64:
        num_groups_pad: tl.constexpr = 1 if num_heads_pad < 2 else (num_heads_pad // 2)
        _quantize_convrot_stride64_token(
            rot_buf_ptr,
            static_scale_ptr,
            qdata_ptr,
            scale_ptr,
            tok,
            num_q_heads // 2,
            num_groups_pad,
            has_static_scale,
            recip_scale,
            ".cg",
        )
    else:
        q_blk: tl.constexpr = 4096 if accelerator_backend == "hip" else 1024
        h_idx = tl.arange(0, num_heads_pad)
        amax = tl.max(
            tl.load(
                grp_amax_ptr + tok * num_q_heads + h_idx,
                mask=h_idx < num_q_heads,
                other=0.0,
                cache_modifier=".cg",
            ),
            axis=0,
        )
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        in_feats = num_q_heads * head_dim
        tok_base = tok * in_feats.to(tl.int64)
        q_chunk = tl.arange(0, q_blk)
        for off0 in range(0, in_feats, q_blk):
            col = off0 + q_chunk
            in_col = col < in_feats
            vals = tl.load(
                rot_buf_ptr + tok_base + col.to(tl.int64),
                mask=in_col,
                other=0.0,
                cache_modifier=".cg",
            )
            tl.store(
                qdata_ptr + tok_base + col.to(tl.int64),
                round_to_int8(vals / safe_scale),
                mask=in_col,
            )
        tl.store(scale_ptr + tok, scale)


@triton.jit
def convrot_store_head_epilogue(
    out_final,
    pid,
    tok,
    hq,
    d,
    final_out_ptr,
    scale_ptr,
    rot_buf_ptr,
    grp_amax_ptr,
    done_cnt_ptr,
    static_scale_ptr,
    num_q_heads,
    head_dim: tl.constexpr,
    num_heads_pad: tl.constexpr,
    convrot_h4_groups: tl.constexpr,
    needs_stride64: tl.constexpr,
    has_static_scale: tl.constexpr,
    use_last_cta_quant: tl.constexpr,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Store one head vector directly or apply fused ConvRot H4 + INT8 head epilogue."""
    if convrot_h4_groups > 0:
        # Callers at head_dim=256 on HIP are audited for 1:1 32-lane wave layout
        # (assert_warp32_lane_layout) in their offline compile suites.
        use_w32_h4: tl.constexpr = (
            accelerator_backend == "hip"
            and head_dim == 256
            and (
                convrot_h4_groups == 16  # noqa: PLR1714 - Triton constexpr avoids set membership
                or convrot_h4_groups == 64
                or convrot_h4_groups == 256
            )
        )
        out_final = rotate_hadamard_groups(
            out_final,
            head_dim,
            convrot_h4_groups,
            normalize=True,
            use_warp32=use_w32_h4,
            accelerator_backend=accelerator_backend,
        )
        if has_static_scale and (not needs_stride64):
            scale = tl.load(static_scale_ptr).to(tl.float32)
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(
                final_out_ptr + pid * head_dim + d,
                round_to_int8(out_final / safe_scale),
            )
            if hq == 0:
                tl.store(scale_ptr + tok, scale)
        elif use_last_cta_quant:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final, cache_modifier=".cg")
            if not needs_stride64:
                tl.store(
                    grp_amax_ptr + pid,
                    tl.max(tl.abs(out_final), axis=0),
                    cache_modifier=".cg",
                )
            if arrive_last_cta(
                done_cnt_ptr + tok, num_q_heads, accelerator_backend, reset_on_last=True
            ):
                _quantize_convrot_token_last_cta(
                    rot_buf_ptr,
                    grp_amax_ptr,
                    static_scale_ptr,
                    final_out_ptr,
                    scale_ptr,
                    tok,
                    num_q_heads,
                    head_dim,
                    num_heads_pad,
                    needs_stride64,
                    has_static_scale,
                    accelerator_backend,
                )
        else:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final)
            if not needs_stride64:
                tl.store(grp_amax_ptr + pid, tl.max(tl.abs(out_final), axis=0))
    else:
        tl.store(final_out_ptr + pid * head_dim + d, out_final.to(final_out_ptr.dtype.element_ty))


@triton.jit
def convrot_int8_quantize_head_groups_kernel(
    rot_buf_ptr,  # [total_tokens, Hq, D] fp32 (already ConvRot H4-rotated)
    grp_amax_ptr,  # [total_tokens, Hq] fp32 (per-head absmax)
    qdata_ptr,  # [total_tokens, Hq * D] int8
    scale_ptr,  # [total_tokens] fp32
    num_q_heads,
    num_heads_pad: tl.constexpr,
    head_dim: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Parallel 1-CTA/head dynamic INT8 quantization from L2-hot rotated FP32 and per-head amax."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // num_q_heads
    hq = pid % num_q_heads
    h_idx = tl.arange(0, num_heads_pad)
    amax = tl.max(
        tl.load(grp_amax_ptr + tok * num_q_heads + h_idx, mask=h_idx < num_q_heads, other=0.0),
        axis=0,
    )
    scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    d = tl.arange(0, head_dim)
    vals = tl.load(rot_buf_ptr + pid * head_dim + d)
    tl.store(qdata_ptr + pid * head_dim + d, round_to_int8(vals / safe_scale))
    if hq == 0:
        tl.store(scale_ptr + tok, scale)


@triton.jit
def convrot_int8_quantize_head_stride64_kernel(
    rot_buf_ptr,  # [total_tokens, num_groups * 256] fp32 (H4(64) per 128-elem head)
    static_scale_ptr,
    qdata_ptr,  # [total_tokens, num_groups * 256] int8
    scale_ptr,  # [total_tokens] fp32
    num_groups,
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for D=128, group_size=256."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    _quantize_convrot_stride64_token(
        rot_buf_ptr,
        static_scale_ptr,
        qdata_ptr,
        scale_ptr,
        tl.program_id(0).to(tl.int64),
        num_groups,
        num_groups_pad,
        has_static_scale,
        recip_scale,
        "",
    )


__all__ = [
    "convrot_int8_quantize_head_groups_kernel",
    "convrot_int8_quantize_head_stride64_kernel",
    "convrot_store_head_epilogue",
]
