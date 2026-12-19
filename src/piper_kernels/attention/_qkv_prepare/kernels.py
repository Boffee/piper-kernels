"""Single-launch cross-accelerator Triton kernel for ``prepare_attention_qkv``.

Fuses strided Q/K/V unpacking, optional per-head FP32 RMSNorm (weighted ``weight_offset + w``
or weightless), optional full or partial split-half RoPE (per-token or fused ``positions``
lookup, or omitted for NoPE layers), and optional flat/ring or paged KV-cache scatter into one
GPU launch across NVIDIA SM8x/SM12x (with SM12x PDL) and AMD RDNA4 (``gfx1200``/``gfx1201``).
"""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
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
    paged: tl.constexpr,
):
    slot = tl.load(slot_ptr + b_i64 * stride_slotb + s_i64 * stride_slots).to(tl.int64)
    valid_slot = (slot >= 0) & (slot < total_cache_slots_i64)
    safe_slot = tl.where(valid_slot, slot, 0)
    if paged:
        return valid_slot, safe_slot // page_tokens_i64, safe_slot % page_tokens_i64
    return valid_slot, b_i64, safe_slot


@triton.jit
def _apply_rope_rms_norm(
    x_lo,
    x_hi,
    x_pass,
    w_lo,
    w_hi,
    w_pass,
    inv_head_dim,
    norm_eps,
    has_norm_weight: tl.constexpr,
    has_pass: tl.constexpr,
):
    sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
    if has_pass:
        sq += tl.sum(x_pass * x_pass, axis=0)
    inv_rms = tl.rsqrt(sq * inv_head_dim + norm_eps)
    x_lo = x_lo * inv_rms
    x_hi = x_hi * inv_rms
    if has_pass:
        x_pass = x_pass * inv_rms
    if has_norm_weight:
        x_lo = x_lo * w_lo
        x_hi = x_hi * w_hi
        if has_pass:
            x_pass = x_pass * w_pass
    return x_lo, x_hi, x_pass


@triton.jit
def _store_rope_head(
    base, r_lo, r_hi, r_mask, p_d, p_mask, out_lo, out_hi, out_pass, has_pass: tl.constexpr
):
    tl.store(base + r_lo, out_lo, mask=r_mask)
    tl.store(base + r_hi, out_hi, mask=r_mask)
    if has_pass:
        tl.store(base + p_d, out_pass, mask=p_mask)


@triton.jit
def _process_nope_token(
    src_base,
    out_base,
    cache_base,
    d_offs,
    d_mask,
    w,
    inv_head_dim,
    norm_eps,
    valid_slot,
    out_dtype: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    write_out: tl.constexpr,
    write_cache: tl.constexpr,
):
    if has_norm:
        x = tl.load(src_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        x = x * tl.rsqrt(tl.sum(x * x, axis=0) * inv_head_dim + norm_eps)
        if has_norm_weight:
            x = x * w
        out_val = x.to(out_dtype)
    else:
        out_val = tl.load(src_base + d_offs, mask=d_mask, other=0.0)
    if write_out:
        tl.store(out_base + d_offs, out_val, mask=d_mask)
    if write_cache:  # noqa: SIM102 - keep constexpr guard outer for Triton
        if valid_slot:
            tl.store(cache_base + d_offs, out_val, mask=d_mask)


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
    has_rope: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_pass: tl.constexpr,
    use_positions: tl.constexpr,
    write_out: tl.constexpr,
    write_cache: tl.constexpr,
    paged: tl.constexpr,
    block_d: tl.constexpr,
    half_rope_pad: tl.constexpr,
    pass_pad: tl.constexpr,
    single_token: tl.constexpr,
):
    """Apply optional RMSNorm + optional split-half RoPE + optional scatter for one Q or K head."""
    head_dim_i64 = _as_i64(head_dim)
    inv_head_dim = 1.0 / _as_f32(head_dim)
    out_dtype = out_ptr.dtype.element_ty if write_out else cache_ptr.dtype.element_ty

    if has_rope:
        half_rope = rope_dim // 2
        r_lo = tl.arange(0, half_rope_pad)
        r_mask = r_lo < half_rope
        r_hi = half_rope + r_lo
        p_offs = tl.arange(0, pass_pad) if has_pass else 0
        p_mask = (p_offs < (head_dim - rope_dim)) if has_pass else False
        p_d = (rope_dim + p_offs) if has_pass else 0
        if has_norm and has_norm_weight:
            w_lo = (
                tl.load(norm_w_ptr + r_lo, mask=r_mask, other=0.0).to(tl.float32)
                + norm_weight_offset
            )
            w_hi = (
                tl.load(norm_w_ptr + r_hi, mask=r_mask, other=0.0).to(tl.float32)
                + norm_weight_offset
            )
            w_pass = (
                tl.load(norm_w_ptr + p_d, mask=p_mask, other=0.0).to(tl.float32)
                + norm_weight_offset
                if has_pass
                else 0.0
            )
        else:
            w_lo, w_hi, w_pass = 0.0, 0.0, 0.0
    else:
        d_offs = tl.arange(0, block_d)
        d_mask = d_offs < head_dim
        w = (
            tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32) + norm_weight_offset
            if has_norm and has_norm_weight
            else 0.0
        )

    n_iters = 1 if single_token else tl.minimum(tokens_per_cta, total_tokens - tok_base)
    for t in tl.range(0, n_iters, loop_unroll_factor=1):
        tok_idx = tok_base + t
        b_i64 = _as_i64(tok_idx // seq_len)
        s_i64 = _as_i64(tok_idx % seq_len)

        if write_cache:
            valid_slot, c_idx0, c_idx1 = _resolve_cache_slot(
                slot_ptr,
                b_i64,
                s_i64,
                stride_slotb,
                stride_slots,
                total_cache_slots_i64,
                page_tokens_i64,
                paged=paged,
            )
        else:
            valid_slot = False
            c_idx0 = _as_i64(0)
            c_idx1 = _as_i64(0)

        need_work = True if write_out else valid_slot
        if need_work:
            src_base = src_ptr + b_i64 * stride_src_b + s_i64 * stride_src_s + h_i64 * stride_src_h
            out_base = (
                out_ptr + (_as_i64(tok_idx) * out_heads_i64 + h_i64) * head_dim_i64
                if write_out
                else out_ptr
            )
            cache_base = (
                cache_ptr + c_idx0 * stride_c0 + c_idx1 * stride_c1 + h_i64 * stride_c2
                if write_cache
                else cache_ptr
            )

            if has_rope:
                x_lo = tl.load(src_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
                x_hi = tl.load(src_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
                x_pass = (
                    tl.load(src_base + p_d, mask=p_mask, other=0.0).to(tl.float32)
                    if has_pass
                    else 0.0
                )
                if has_norm:
                    x_lo, x_hi, x_pass = _apply_rope_rms_norm(
                        x_lo,
                        x_hi,
                        x_pass,
                        w_lo,
                        w_hi,
                        w_pass,
                        inv_head_dim,
                        norm_eps,
                        has_norm_weight=has_norm_weight,
                        has_pass=has_pass,
                    )

                if use_positions:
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
                out_pass = x_pass.to(out_dtype) if has_pass else out_lo

                if write_out:
                    _store_rope_head(
                        out_base,
                        r_lo,
                        r_hi,
                        r_mask,
                        p_d,
                        p_mask,
                        out_lo,
                        out_hi,
                        out_pass,
                        has_pass=has_pass,
                    )
                if write_cache:  # noqa: SIM102 - keep constexpr guard outer for Triton
                    if valid_slot:
                        _store_rope_head(
                            cache_base,
                            r_lo,
                            r_hi,
                            r_mask,
                            p_d,
                            p_mask,
                            out_lo,
                            out_hi,
                            out_pass,
                            has_pass=has_pass,
                        )
            else:
                _process_nope_token(
                    src_base,
                    out_base,
                    cache_base,
                    d_offs,
                    d_mask,
                    w,
                    inv_head_dim,
                    norm_eps,
                    valid_slot,
                    out_dtype=out_dtype,
                    has_norm=has_norm,
                    has_norm_weight=has_norm_weight,
                    write_out=write_out,
                    write_cache=write_cache,
                )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "total_tokens",
        "num_q_heads",
        "num_kv_heads",
        "max_pos",
        "total_cache_slots",
        "page_tokens",
        "q_norm_eps",
        "q_norm_weight_offset",
        "k_norm_eps",
        "k_norm_weight_offset",
        "tokens_per_cta",
        "stride_pb",
        "stride_ps",
        "stride_slotb",
        "stride_slots",
    ]
)
def qkv_prepare_kernel(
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
    q_norm_eps,
    q_norm_weight_offset,
    k_norm_eps,
    k_norm_weight_offset,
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
    has_key: tl.constexpr,
    has_value_cache: tl.constexpr,
    has_cache: tl.constexpr,
    return_k: tl.constexpr,
    has_rope: tl.constexpr,
    has_q_norm: tl.constexpr,
    has_q_norm_weight: tl.constexpr,
    has_k_norm: tl.constexpr,
    has_k_norm_weight: tl.constexpr,
    has_pass: tl.constexpr,
    use_positions: tl.constexpr,
    paged: tl.constexpr,
    block_d: tl.constexpr,
    half_rope_pad: tl.constexpr,
    pass_pad: tl.constexpr,
    single_token: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Single-launch QK-Norm + optional split-half RoPE + flat/paged KV-cache scatter kernel."""
    # Head-first (pid_0 = head, pid_1 = token) streams contiguous heads per token on [B, S, H, D].
    pid_h = tl.program_id(0)
    pid_tok = tl.program_id(1)
    tok_base = pid_tok if single_token else pid_tok * tokens_per_cta
    max_pos_i64 = _as_i64(max_pos)
    total_cache_slots_i64 = _as_i64(total_cache_slots)
    page_tokens_i64 = _as_i64(page_tokens)

    # Wait for any preceding PDL producer before issuing any global loads (including
    # norm weights, which are not required by the public contract to be static).
    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl)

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
            q_norm_eps,
            q_norm_weight_offset,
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
            has_rope=has_rope,
            has_norm=has_q_norm,
            has_norm_weight=has_q_norm_weight,
            has_pass=has_pass,
            use_positions=use_positions,
            write_out=True,
            write_cache=False,
            paged=False,
            block_d=block_d,
            half_rope_pad=half_rope_pad,
            pass_pad=pass_pad,
            single_token=single_token,
        )
    elif has_key:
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
                k_norm_eps,
                k_norm_weight_offset,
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
                has_rope=has_rope,
                has_norm=has_k_norm,
                has_norm_weight=has_k_norm_weight,
                has_pass=has_pass,
                use_positions=use_positions,
                write_out=return_k,
                write_cache=has_cache,
                paged=paged,
                block_d=block_d,
                half_rope_pad=half_rope_pad,
                pass_pad=pass_pad,
                single_token=single_token,
            )
        elif has_value_cache:
            kv_h = _as_i64(pid_h - num_q_heads - num_kv_heads)
            d_offs = tl.arange(0, block_d)
            d_mask = d_offs < head_dim

            n_iters = 1 if single_token else tl.minimum(tokens_per_cta, total_tokens - tok_base)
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
                    paged=paged,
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


__all__ = ["qkv_prepare_kernel"]
