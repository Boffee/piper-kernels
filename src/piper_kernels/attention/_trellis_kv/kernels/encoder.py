"""Pure shared Triton GPU staging kernel for Trellis KV page freeze."""

# Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._primitives import _signed_hadamard_signs, _wht_inreg_rows


@triton.jit
def _rht_uncentered_pack_side(
    raw_ptr,
    page_ids_ptr,
    x_rot_t_base,
    x_rms_base,
    w_pairs_base,
    raw_s0,
    raw_s1,
    raw_s2,
    cta,
    total_tokens,
    num_pool_pages,
    kv_heads,
    page_tok: tl.constexpr,
    head_dim: tl.constexpr,
    cscale_val: tl.constexpr,
    scale_mult: tl.constexpr,
):
    """Rotate, RMS-normalize, and half2-pack one 8-token group for one K or V side."""
    tok_base = cta * 8
    d = tl.arange(0, head_dim)
    signs_v = _signed_hadamard_signs(d, head_dim)
    if page_tok >= 8:
        page_local = tok_base // (kv_heads * page_tok)
        rem = tok_base % (kv_heads * page_tok)
        h_kv = rem // page_tok
        tok_in_page = rem % page_tok

        dst_page = tl.load(page_ids_ptr + page_local).to(tl.int32)
        if (dst_page < 0) | (dst_page >= num_pool_pages):
            return

        base = page_local * raw_s0 + h_kv * raw_s1
        tok_offs = (tok_in_page + tl.arange(0, 8)[:, None]).to(tl.int64) * raw_s2 + d[None, :]
        x = tl.load(raw_ptr + base + tok_offs).to(tl.float32) * signs_v[None, :]
    else:
        tok_g = tok_base + tl.arange(0, 8).to(tl.int64)
        in_tok = tok_g < total_tokens
        safe_tok = tl.where(in_tok, tok_g, 0)
        page_local = safe_tok // (kv_heads * page_tok)
        rem = safe_tok % (kv_heads * page_tok)
        h_kv = rem // page_tok
        tok_in_page = rem % page_tok

        dst_page = tl.load(page_ids_ptr + page_local, mask=in_tok, other=-1).to(tl.int32)
        valid_tok = in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
        if tl.sum(valid_tok.to(tl.int32), axis=0) == 0:
            return

        tok_base_offs = page_local * raw_s0 + h_kv * raw_s1 + tok_in_page * raw_s2
        x = (
            tl.load(
                raw_ptr + tok_base_offs[:, None] + d[None, :],
                mask=valid_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            * signs_v[None, :]
        )
    x = _wht_inreg_rows(x, 8, head_dim)

    x_max = tl.max(tl.abs(x), axis=1)
    safe_max = tl.where(x_max > 0.0, x_max, 1.0)
    x_scaled = x / safe_max[:, None]
    rms = tl.where(
        x_max > 0.0,
        x_max * tl.sqrt(tl.sum(x_scaled * x_scaled, axis=1) * (1.0 / head_dim)),
        0.0,
    )
    safe_rms = tl.where(rms > 0.0, rms, 1.0)
    x_norm = tl.where(rms[:, None] > 0.0, x / safe_rms[:, None], 0.0)

    grp64 = cta >> 3
    sub64 = ((cta & 7) * 8).to(tl.int64) + tl.arange(0, 8).to(tl.int64)
    tl.store(
        x_rot_t_base + (grp64 * head_dim + d[:, None]) * 64 + sub64[None, :],
        tl.trans(x_norm.to(tl.float16), (1, 0)),
    )
    tl.store(x_rms_base + tok_base + tl.arange(0, 8).to(tl.int64), rms)

    w_u16 = (
        (x_norm * (cscale_val / scale_mult))
        .to(tl.float16)
        .to(tl.uint16, bitcast=True)
        .to(tl.uint32)
    )
    w_pairs = tl.trans(tl.reshape(w_u16, (4, 2, head_dim)), (0, 2, 1))
    lo, hi = tl.split(w_pairs)
    h2 = tl.trans(lo | (hi << 16), (1, 0))
    t_rev = (head_dim - 1) - d
    tl.store(
        w_pairs_base + (cta * head_dim + t_rev[:, None]) * 4 + tl.arange(0, 4)[None, :],
        h2,
    )


@triton.jit
def trellis_kv_rht_uncentered_pack_kernel(
    raw_ptr,  # [num_new_pages, page_tokens, kv_heads, D] fp16/bf16 (K when FUSE_KV)
    raw_v_ptr,  # [num_new_pages, page_tokens, kv_heads, D] fp16/bf16 (aliased when not FUSE_KV)
    page_ids_ptr,  # [num_new_pages] int32
    x_rot_t_ptr,  # [(2,) cdiv(total_tokens, 64), D, 64] fp16 (RMS-normalized)
    x_rms_ptr,  # [(2,) cdiv(total_tokens, 8) * 8] fp32 (per-token rotated RMS scale)
    w_pairs_ptr,  # [(2,) cdiv(total_tokens, 8), D, 4] uint32 (reversed half2 target pairs)
    raw_s0,
    raw_s1,
    raw_s2,
    raw_v_s0,
    raw_v_s1,
    raw_v_s2,
    x_rot_side_stride,
    x_rms_side_stride,
    w_pairs_side_stride,
    num_grp8,
    total_tokens,
    num_pool_pages,
    kv_heads,
    page_tok: tl.constexpr,
    head_dim: tl.constexpr,
    cscale_val: tl.constexpr,
    scale_mult: tl.constexpr,
    fuse_kv: tl.constexpr = False,
):
    """Single-pass uncentered signed RHT + RMS-normalized staging + reversed half2 packing."""
    pid = tl.program_id(0).to(tl.int64)
    if fuse_kv:  # noqa: SIM102
        if pid >= num_grp8:
            _rht_uncentered_pack_side(
                raw_v_ptr,
                page_ids_ptr,
                x_rot_t_ptr + x_rot_side_stride,
                x_rms_ptr + x_rms_side_stride,
                w_pairs_ptr + w_pairs_side_stride,
                raw_v_s0,
                raw_v_s1,
                raw_v_s2,
                pid - num_grp8,
                total_tokens,
                num_pool_pages,
                kv_heads,
                page_tok=page_tok,
                head_dim=head_dim,
                cscale_val=cscale_val,
                scale_mult=scale_mult,
            )
            return
    _rht_uncentered_pack_side(
        raw_ptr,
        page_ids_ptr,
        x_rot_t_ptr,
        x_rms_ptr,
        w_pairs_ptr,
        raw_s0,
        raw_s1,
        raw_s2,
        pid,
        total_tokens,
        num_pool_pages,
        kv_heads,
        page_tok=page_tok,
        head_dim=head_dim,
        cscale_val=cscale_val,
        scale_mult=scale_mult,
    )


__all__ = ["trellis_kv_rht_uncentered_pack_kernel"]
