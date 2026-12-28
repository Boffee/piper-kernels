"""Pure shared Triton staging kernel and Gluon encoder helpers for Trellis KV page freeze."""

# Triton/Gluon JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ._primitives import _signed_hadamard_signs, _wht_inreg_rows
from ._window_bounds import _log2_pow2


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


@gluon.jit
def _page_span_has_valid(
    page_ids_ptr,
    p0_u32,
    end_units_u32,
    num_pool_pages,
    kv_u32,
    max_extra: gl.constexpr,
):
    """Return scalar ``True`` iff any page in ``[p0_u32, end_units_u32 // kv_u32]`` is valid."""
    d0 = gl.load(page_ids_ptr + p0_u32.to(gl.int64)).to(gl.int32)
    ok = (d0 >= 0) & (d0 < num_pool_pages)
    if max_extra > 0:
        for step in gl.static_range(1, max_extra + 1):
            p_i = p0_u32 + step
            if (~ok) & ((p_i * kv_u32) <= end_units_u32):
                d_i = gl.load(page_ids_ptr + p_i.to(gl.int64)).to(gl.int32)
                ok = (d_i >= 0) & (d_i < num_pool_pages)
    return ok


@gluon.jit
def _next_valid_grp_base(
    grp_base,
    grid_slots,
    page_ids_ptr,
    num_grps_per_side,
    total_grps,
    total_tokens,
    num_pool_pages,
    kv_heads,
    groups_per_cta: gl.constexpr,
    toks_per_grp: gl.constexpr,
    page_tok: gl.constexpr,
    fuse_kv: gl.constexpr,
):
    """Advance scalar ``grp_base`` by ``grid_slots`` until a valid page is found or exhausted."""
    cta_toks: gl.constexpr = groups_per_cta * toks_per_grp
    log2_pt: gl.constexpr = _log2_pow2(page_tok)
    # page_tok, toks_per_grp, and groups_per_cta are powers of 2 and total_tokens % page_tok == 0:
    # - cta_toks <= page_tok: num_grps_per_side % groups_per_cta == 0, so a CTA never crosses the
    #   K->V seam and stays inside one page_tok unit (max_extra == 0).
    # - cta_toks > page_tok: grp_side0 * toks_per_grp is a multiple of page_tok, so at most
    #   (cta_toks - 1) // page_tok extra page_tok units are spanned.
    max_extra: gl.constexpr = (cta_toks - 1) // page_tok
    can_straddle_seam: gl.constexpr = fuse_kv and (groups_per_cta > 1) and (cta_toks > page_tok)
    zero64 = gl.zeros((), dtype=gl.int64)
    num_side64 = zero64 + num_grps_per_side
    kv_u32 = (gl.zeros((), dtype=gl.int32) + kv_heads).to(gl.uint32)
    max_units_u32 = (((zero64 + total_tokens) - 1) >> log2_pt).to(gl.uint32)

    searching = grp_base < total_grps
    while searching:
        grp_side0 = (
            ((grp_base - num_side64) if (grp_base >= num_side64) else grp_base)
            if fuse_kv
            else grp_base
        )
        # p0 = (grp_side0 * toks_per_grp) // (kv_heads * page_tok) with one u32 division.
        if toks_per_grp > page_tok:
            page_units0 = (grp_side0 << _log2_pow2(toks_per_grp // page_tok)).to(gl.uint32)
        else:
            page_units0 = (grp_side0 >> _log2_pow2(page_tok // toks_per_grp)).to(gl.uint32)
        p0_u32 = page_units0 // kv_u32
        end_units_u32 = gl.minimum(page_units0 + max_extra, max_units_u32) if max_extra > 0 else 0
        valid = _page_span_has_valid(
            page_ids_ptr, p0_u32, end_units_u32, num_pool_pages, kv_u32, max_extra
        )
        if can_straddle_seam:  # noqa: SIM102 - guard runtime check behind constexpr
            # At most one CTA per launch straddles the K->V seam; the V portion starts at page 0.
            if (~valid) & (grp_base < num_side64) & ((grp_base + groups_per_cta) > num_side64):
                v_grps = gl.minimum(grp_base + groups_per_cta, total_grps) - num_side64
                end_v_u32 = gl.minimum(
                    ((v_grps * toks_per_grp - 1) >> log2_pt).to(gl.uint32), max_units_u32
                )
                max_v_extra: gl.constexpr = ((groups_per_cta - 1) * toks_per_grp - 1) // page_tok
                valid = _page_span_has_valid(
                    page_ids_ptr,
                    gl.zeros((), dtype=gl.uint32),
                    end_v_u32,
                    num_pool_pages,
                    kv_u32,
                    max_v_extra,
                )
        grp_base = gl.where(valid, grp_base, grp_base + grid_slots)
        searching = (~valid) & (grp_base < total_grps)
    return grp_base


@gluon.jit
def _pack_cost_idx_8(c0, c1, c2, c3, ju):
    """Pack 4 ``half2`` state costs and state index ``ju`` into 8 ``(cost << 16) | ju`` keys."""
    return (
        ((c0 & 0xFFFF) << 16) | ju,
        (c0 & 0xFFFF0000) | ju,
        ((c1 & 0xFFFF) << 16) | ju,
        (c1 & 0xFFFF0000) | ju,
        ((c2 & 0xFFFF) << 16) | ju,
        (c2 & 0xFFFF0000) | ju,
        ((c3 & 0xFFFF) << 16) | ju,
        (c3 & 0xFFFF0000) | ju,
    )


@gluon.jit
def _pack_pinned_pair(j, jp0, jp1):
    """Pack one ``half2`` pinned Pass-1 initial cost word (0 at pinned state, +inf elsewhere)."""
    inf16: gl.constexpr = 0x7C00
    return gl.where(j == jp0, 0, inf16).to(gl.uint32) | (
        gl.where(j == jp1, 0, inf16).to(gl.uint32) << 16
    )


@gluon.jit
def _pack_pinned_costs_4(j, jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7):
    """Pack 4 ``half2`` pinned Pass-1 initial cost words for an 8-token Viterbi group."""
    return (
        _pack_pinned_pair(j, jp0, jp1),
        _pack_pinned_pair(j, jp2, jp3),
        _pack_pinned_pair(j, jp4, jp5),
        _pack_pinned_pair(j, jp6, jp7),
    )


@gluon.jit
def _resolve_paged_token_slot(
    tok_global,
    in_tok,
    active_lane,
    page_ids_ptr,
    num_pool_pages,
    kv_heads,
    page_tok: gl.constexpr,
):
    """Resolve global token index to ``(active, safe_tok, dst_page64, h_kv, tok_in_page)``."""
    safe_tok = gl.where(in_tok, tok_global, 0)
    page_unit = (safe_tok >> _log2_pow2(page_tok)).to(gl.uint32)
    kv_u32 = (gl.zeros((), dtype=gl.int32) + kv_heads).to(gl.uint32)
    page_local = (page_unit // kv_u32).to(gl.int64)
    h_kv = (page_unit % kv_u32).to(gl.int64)
    tok_in_page = safe_tok & (page_tok - 1)
    dst_page = gl.load(page_ids_ptr + page_local, mask=active_lane & in_tok, other=-1).to(gl.int32)
    active = active_lane & in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
    dst_page64 = gl.where(active, dst_page, 0).to(gl.int64)
    return active, safe_tok, dst_page64, h_kv, tok_in_page


@gluon.jit
def _store_side_value(
    k_ptr,
    v_ptr,
    off,
    k_val,
    v_val,
    active,
    is_v,
    fuse_kv: gl.constexpr,
    groups_per_cta: gl.constexpr = 1,
):
    """Store one K or V element (bitstream word or scale) under fused or single-side dispatch."""
    if fuse_kv:
        if groups_per_cta == 1:
            if is_v:
                gl.store(v_ptr + off, v_val, mask=active)
            else:
                gl.store(k_ptr + off, k_val, mask=active)
        else:
            gl.store(k_ptr + off, k_val, mask=active & (~is_v))
            gl.store(v_ptr + off, v_val, mask=active & is_v)
    else:
        gl.store(k_ptr + off, k_val, mask=active)


__all__ = ["trellis_kv_rht_uncentered_pack_kernel"]
