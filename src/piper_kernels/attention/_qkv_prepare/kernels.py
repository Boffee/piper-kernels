"""Single-launch cross-accelerator Triton kernel for ``prepare_attention_qkv``.

Fuses strided Q/K/V unpacking, optional per-head FP32 RMSNorm (``norm_weight_offset + w``),
full or partial split-half RoPE (per-token or fused ``positions`` lookup), and optional
flat/ring or paged KV-cache scatter into one GPU launch across NVIDIA SM8x/SM12x (with
SM12x PDL) and AMD RDNA4 (``gfx1200``/``gfx1201``).
"""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait


@triton.jit
def _as_i64(x):
    return tl.cast(x, tl.int64)


@triton.jit
def _as_f32(x):
    return tl.cast(x, tl.float32)


@triton.jit
def _resolve_cache_slot(
    slot_ptr,
    b_i64,
    s_i64,
    stride_slotb,
    stride_slots,
    total_cache_slots_i64,
    page_tokens_i64,
    PAGED: tl.constexpr,
):
    slot = tl.load(slot_ptr + b_i64 * stride_slotb + s_i64 * stride_slots).to(tl.int64)
    valid_slot = (slot >= 0) & (slot < total_cache_slots_i64)
    safe_slot = tl.where(valid_slot, slot, 0)
    if PAGED:
        return valid_slot, safe_slot // page_tokens_i64, safe_slot % page_tokens_i64
    return valid_slot, b_i64, safe_slot


@triton.jit
def _run_qk_head_tokens(
    src_ptr,
    norm_w_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    cache_ptr,
    slot_ptr,
    tok_base,
    total_tokens,
    seq_len,
    h_i64,
    out_heads_i64,
    head_dim,
    rope_dim,
    max_pos_i64,
    total_cache_slots_i64,
    page_tokens_i64,
    norm_eps,
    norm_weight_offset,
    tokens_per_cta,
    stride_src_b,
    stride_src_s,
    stride_src_h,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_pb,
    stride_ps,
    stride_c0,
    stride_c1,
    stride_c2,
    stride_slotb,
    stride_slots,
    HAS_NORM: tl.constexpr,
    HAS_PASS: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    PAGED: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
):
    """Apply optional RMSNorm + split-half RoPE + optional scatter for one Q or K head."""
    head_dim_i64 = _as_i64(head_dim)
    inv_head_dim = 1.0 / _as_f32(head_dim)
    out_dtype = out_ptr.dtype.element_ty if WRITE_OUT else cache_ptr.dtype.element_ty

    half_rope = rope_dim // 2
    r_lo = tl.arange(0, HALF_ROPE_PAD)
    r_mask = r_lo < half_rope
    r_hi = half_rope + r_lo

    if HAS_PASS:
        pass_len = head_dim - rope_dim
        p_offs = tl.arange(0, PASS_PAD)
        p_mask = p_offs < pass_len
        p_d = rope_dim + p_offs

    if HAS_NORM:
        w_lo = (
            tl.load(norm_w_ptr + r_lo, mask=r_mask, other=0.0).to(tl.float32) + norm_weight_offset
        )
        w_hi = (
            tl.load(norm_w_ptr + r_hi, mask=r_mask, other=0.0).to(tl.float32) + norm_weight_offset
        )
        if HAS_PASS:
            w_pass = (
                tl.load(norm_w_ptr + p_d, mask=p_mask, other=0.0).to(tl.float32)
                + norm_weight_offset
            )

    n_iters = 1 if SINGLE_TOKEN else tl.minimum(tokens_per_cta, total_tokens - tok_base)
    for t in tl.range(0, n_iters, loop_unroll_factor=1):
        tok_idx = tok_base + t
        b_i64 = _as_i64(tok_idx // seq_len)
        s_i64 = _as_i64(tok_idx % seq_len)

        if WRITE_CACHE:
            valid_slot, c_idx0, c_idx1 = _resolve_cache_slot(
                slot_ptr,
                b_i64,
                s_i64,
                stride_slotb,
                stride_slots,
                total_cache_slots_i64,
                page_tokens_i64,
                PAGED=PAGED,
            )
        else:
            valid_slot = False
            c_idx0 = _as_i64(0)
            c_idx1 = _as_i64(0)

        need_work = True if WRITE_OUT else valid_slot
        if need_work:
            src_base = src_ptr + b_i64 * stride_src_b + s_i64 * stride_src_s + h_i64 * stride_src_h
            x_lo = tl.load(src_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            x_hi = tl.load(src_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            if HAS_PASS:
                x_pass = tl.load(src_base + p_d, mask=p_mask, other=0.0).to(tl.float32)

            if HAS_NORM:
                sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
                if HAS_PASS:
                    sq += tl.sum(x_pass * x_pass, axis=0)
                inv_rms = tl.rsqrt(sq * inv_head_dim + norm_eps)
                x_lo = (x_lo * inv_rms) * w_lo
                x_hi = (x_hi * inv_rms) * w_hi
                if HAS_PASS:
                    x_pass = (x_pass * inv_rms) * w_pass

            if USE_POSITIONS:
                pos = tl.load(pos_ptr + b_i64 * stride_pb + s_i64 * stride_ps).to(tl.int64)
                valid_pos = (pos >= 0) & (pos < max_pos_i64)
                safe_pos = tl.where(valid_pos, pos, 0)
                c_base = cos_ptr + safe_pos * stride_cs
                s_base = sin_ptr + safe_pos * stride_ss
                cs_mask = r_mask & valid_pos
            else:
                c_base = cos_ptr + b_i64 * stride_cb + s_i64 * stride_cs
                s_base = sin_ptr + b_i64 * stride_sb + s_i64 * stride_ss
                cs_mask = r_mask

            c_lo = tl.load(c_base + r_lo, mask=cs_mask, other=1.0).to(tl.float32)
            c_hi = tl.load(c_base + r_hi, mask=cs_mask, other=1.0).to(tl.float32)
            s_lo = tl.load(s_base + r_lo, mask=cs_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(s_base + r_hi, mask=cs_mask, other=0.0).to(tl.float32)

            out_lo = (x_lo * c_lo - x_hi * s_lo).to(out_dtype)
            out_hi = (x_hi * c_hi + x_lo * s_hi).to(out_dtype)
            if HAS_PASS:
                out_pass = x_pass.to(out_dtype)

            if WRITE_OUT:
                out_base = out_ptr + (_as_i64(tok_idx) * out_heads_i64 + h_i64) * head_dim_i64
                tl.store(out_base + r_lo, out_lo, mask=r_mask)
                tl.store(out_base + r_hi, out_hi, mask=r_mask)
                if HAS_PASS:
                    tl.store(out_base + p_d, out_pass, mask=p_mask)

            if WRITE_CACHE:  # noqa: SIM102 - keep constexpr guard outer for Triton
                if valid_slot:
                    cache_base = (
                        cache_ptr + c_idx0 * stride_c0 + c_idx1 * stride_c1 + h_i64 * stride_c2
                    )
                    tl.store(cache_base + r_lo, out_lo, mask=r_mask)
                    tl.store(cache_base + r_hi, out_hi, mask=r_mask)
                    if HAS_PASS:
                        tl.store(cache_base + p_d, out_pass, mask=p_mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "total_tokens",
        "num_q_heads",
        "num_kv_heads",
        "max_pos",
        "total_cache_slots",
        "page_tokens",
        "norm_eps",
        "norm_weight_offset",
        "tokens_per_cta",
        "stride_pb",
        "stride_ps",
        "stride_slotb",
        "stride_slots",
    ]
)
def prepare_attention_qkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_norm_ptr,
    k_norm_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_ptr,
    seq_len,
    total_tokens,
    num_q_heads,
    num_kv_heads,
    head_dim,
    rope_dim,
    max_pos,
    total_cache_slots,
    page_tokens,
    norm_eps,
    norm_weight_offset,
    tokens_per_cta,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_pb,
    stride_ps,
    stride_kc0,
    stride_kc1,
    stride_kc2,
    stride_vc0,
    stride_vc1,
    stride_vc2,
    stride_slotb,
    stride_slots,
    HAS_KEY: tl.constexpr,
    HAS_VALUE_CACHE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    RETURN_K: tl.constexpr,
    HAS_Q_NORM: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    HAS_PASS: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
    PAGED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-launch QK-Norm + split-half RoPE + flat/paged KV-cache scatter kernel."""
    # Head-first (pid_0 = head, pid_1 = token) streams contiguous heads per token on [B, S, H, D].
    pid_h = tl.program_id(0)
    pid_tok = tl.program_id(1)
    tok_base = pid_tok if SINGLE_TOKEN else pid_tok * tokens_per_cta
    max_pos_i64 = _as_i64(max_pos)
    total_cache_slots_i64 = _as_i64(total_cache_slots)
    page_tokens_i64 = _as_i64(page_tokens)

    # Wait for any preceding PDL producer before issuing any global loads (including
    # norm weights, which are not required by the public contract to be static).
    gdc_wait(USE_PDL)
    gdc_launch_dependents(USE_PDL)

    if pid_h < num_q_heads:
        _run_qk_head_tokens(
            q_ptr,
            q_norm_ptr,
            cos_ptr,
            sin_ptr,
            pos_ptr,
            q_out_ptr,
            k_cache_ptr,
            slot_ptr,
            tok_base,
            total_tokens,
            seq_len,
            _as_i64(pid_h),
            _as_i64(num_q_heads),
            head_dim,
            rope_dim,
            max_pos_i64,
            total_cache_slots_i64,
            page_tokens_i64,
            norm_eps,
            norm_weight_offset,
            tokens_per_cta,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_pb,
            stride_ps,
            stride_kc0,
            stride_kc1,
            stride_kc2,
            stride_slotb,
            stride_slots,
            HAS_NORM=HAS_Q_NORM,
            HAS_PASS=HAS_PASS,
            USE_POSITIONS=USE_POSITIONS,
            WRITE_OUT=True,
            WRITE_CACHE=False,
            PAGED=False,
            HALF_ROPE_PAD=HALF_ROPE_PAD,
            PASS_PAD=PASS_PAD,
            SINGLE_TOKEN=SINGLE_TOKEN,
        )
    elif HAS_KEY:
        if pid_h < num_q_heads + num_kv_heads:
            _run_qk_head_tokens(
                k_ptr,
                k_norm_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                k_out_ptr,
                k_cache_ptr,
                slot_ptr,
                tok_base,
                total_tokens,
                seq_len,
                _as_i64(pid_h - num_q_heads),
                _as_i64(num_kv_heads),
                head_dim,
                rope_dim,
                max_pos_i64,
                total_cache_slots_i64,
                page_tokens_i64,
                norm_eps,
                norm_weight_offset,
                tokens_per_cta,
                stride_kb,
                stride_ks,
                stride_kh,
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_pb,
                stride_ps,
                stride_kc0,
                stride_kc1,
                stride_kc2,
                stride_slotb,
                stride_slots,
                HAS_NORM=HAS_K_NORM,
                HAS_PASS=HAS_PASS,
                USE_POSITIONS=USE_POSITIONS,
                WRITE_OUT=RETURN_K,
                WRITE_CACHE=HAS_CACHE,
                PAGED=PAGED,
                HALF_ROPE_PAD=HALF_ROPE_PAD,
                PASS_PAD=PASS_PAD,
                SINGLE_TOKEN=SINGLE_TOKEN,
            )
        elif HAS_VALUE_CACHE:
            kv_h = _as_i64(pid_h - num_q_heads - num_kv_heads)
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim

            n_iters = 1 if SINGLE_TOKEN else tl.minimum(tokens_per_cta, total_tokens - tok_base)
            for t in tl.range(0, n_iters, loop_unroll_factor=1):
                tok_idx = tok_base + t
                b_i64 = _as_i64(tok_idx // seq_len)
                s_i64 = _as_i64(tok_idx % seq_len)
                valid_slot, c_idx0, c_idx1 = _resolve_cache_slot(
                    slot_ptr,
                    b_i64,
                    s_i64,
                    stride_slotb,
                    stride_slots,
                    total_cache_slots_i64,
                    page_tokens_i64,
                    PAGED=PAGED,
                )
                if valid_slot:
                    v_src = v_ptr + b_i64 * stride_vb + s_i64 * stride_vs + kv_h * stride_vh
                    v_dst = (
                        v_cache_ptr + c_idx0 * stride_vc0 + c_idx1 * stride_vc1 + kv_h * stride_vc2
                    )
                    tl.store(
                        v_dst + d_offs,
                        tl.load(v_src + d_offs, mask=d_mask, other=0.0),
                        mask=d_mask,
                    )


__all__ = ["prepare_attention_qkv_kernel"]
