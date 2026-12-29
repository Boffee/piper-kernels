"""Portable PyTorch reference oracle for Trellis V=1 L=11 paged & sparse KV pools."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ._pool import (
    SIGNED_HADAMARD_MASK_256,
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_STATE_BITS,
    TrellisKVPagePool,
)


def _signed_hadamard_signs(head_dim: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(head_dim, device=device, dtype=torch.int64)
    words = torch.tensor(
        SIGNED_HADAMARD_MASK_256[: head_dim // 32], device=device, dtype=torch.int64
    )
    w = words[idx >> 5]
    bits = (w >> (idx & 31)) & 1
    return torch.where(bits != 0, 1.0, -1.0).to(torch.float32)


def _inverse_signed_rht(rotated: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Invert ``WHT(x * signs)``: ``WHT(rotated) * signs``."""
    head_dim = rotated.shape[-1]
    x = rotated.to(torch.float32)
    stride = 1
    while stride < head_dim:
        x = x.reshape(*x.shape[:-1], head_dim // (2 * stride), 2, stride)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*rotated.shape)
        stride *= 2
    return (x * (head_dim**-0.5)) * signs


def _decode_side(
    bitstreams: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    head_dim: int,
) -> torch.Tensor:
    """Dequantize one circular token-major Trellis KV side into ``[pages, Hkv, page_tok, D]``."""
    num_pages, kv_heads, page_tokens, wpb = bitstreams.shape
    dev = bitstreams.device
    total_tokens = num_pages * kv_heads * page_tokens
    if total_tokens == 0:
        return torch.empty(
            (num_pages, kv_heads, page_tokens, head_dim), dtype=torch.float32, device=dev
        )

    bs_row = bitstreams.reshape(total_tokens, wpb).to(torch.int64) & 0xFFFFFFFF

    l_mask = (1 << TRELLIS_KV_STATE_BITS) - 1
    elem_idx = torch.arange(head_dim, device=dev, dtype=torch.int64)
    bit_pos = elem_idx * bpw
    word_idx = bit_pos >> 5
    bit_off = bit_pos & 31
    w0 = bs_row[:, word_idx]
    w1 = bs_row[:, (word_idx + 1) % wpb]
    win = ((w0 >> bit_off) | (w1 << (32 - bit_off))) & l_mask

    h0 = (win * TRELLIS_KV_CODE_HASH_MULTIPLIER) & 0xFFFFFFFF
    bsum = (h0 & 0xFF) + ((h0 >> 8) & 0xFF) + ((h0 >> 16) & 0xFF) + ((h0 >> 24) & 0xFF)
    q_int = ((bsum - TRELLIS_KV_CODE_OFFSET) * TRELLIS_KV_MB_FIXED + 128) >> 8

    sc = scales.reshape(total_tokens, 1).to(torch.float32)
    rot = q_int.to(torch.float32) * sc
    rot = rot.reshape(num_pages, kv_heads, page_tokens, head_dim)
    return _inverse_signed_rht(rot, _signed_hadamard_signs(head_dim, dev))


def decode_trellis_kv_pool(pool: TrellisKVPagePool) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize all ``TrellisKVPagePool`` pages into FP32 ``[pages, Hkv, page_tok, D]``."""
    head_dim = int(pool.head_dim)
    key = _decode_side(
        pool.key_bitstreams,
        pool.key_scale,
        bpw=int(pool.key_bpw),
        head_dim=head_dim,
    )
    value = _decode_side(
        pool.value_bitstreams,
        pool.value_scale,
        bpw=int(pool.value_bpw),
        head_dim=head_dim,
    )
    return key, value


@dataclass(frozen=True, slots=True)
class _ReferenceAttnCtx:
    """Shared unpacked tensors and geometry for ``trellis_kv_attention_reference``."""

    dev: torch.device
    seq_q: int
    gqa: int
    head_dim: int
    page_tokens: int
    num_pool_pages: int
    blks_per_page: int
    block_tokens: int
    resolved_scale: float
    is_causal: bool
    has_window: bool
    window_left: int | None
    eff_wr: int | None
    k_pool: torch.Tensor
    v_pool: torch.Tensor
    page_table: torch.Tensor | None
    block_indices: torch.Tensor | None
    num_blocks: torch.Tensor | None
    sparse_per_query: bool
    sparse_is_4d: bool
    sparse_per_head: bool
    tail_key: torch.Tensor | None
    tail_value: torch.Tensor | None


def _gather_sparse_blocks(
    ctx: _ReferenceAttnCtx,
    row_blks: torch.Tensor,
    *,
    b: int,
    h_kv: int,
    active_pages: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather selected ``block_tokens``-token blocks -> ``(k_sel, v_sel, valid_mask, tok_pos)``."""
    blk_ids = row_blks.to(torch.int64)
    if ctx.page_table is not None:
        if active_pages > 0:
            logical_p = blk_ids // ctx.blks_per_page
            in_tbl = (blk_ids >= 0) & (logical_p < active_pages)
            safe_lp = torch.where(in_tbl, logical_p, 0)
            phys_p = ctx.page_table[b, safe_lp].to(torch.int64)
            valid_blk = in_tbl & (phys_p >= 0) & (phys_p < ctx.num_pool_pages)
        else:
            phys_p = torch.zeros_like(blk_ids)
            valid_blk = torch.zeros_like(blk_ids, dtype=torch.bool)
    else:
        phys_p = blk_ids // ctx.blks_per_page
        valid_blk = (blk_ids >= 0) & (phys_p < min(active_pages, ctx.num_pool_pages))
    safe_p = torch.where(valid_blk, phys_p, 0)
    blk_in_p = torch.where(valid_blk, blk_ids % ctx.blks_per_page, 0)
    sub_offs = torch.arange(ctx.block_tokens, device=ctx.dev, dtype=torch.int64)
    tok_offs = blk_in_p[:, None] * ctx.block_tokens + sub_offs[None, :]
    if ctx.num_pool_pages > 0:
        k_sel = ctx.k_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, ctx.head_dim)
        v_sel = ctx.v_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, ctx.head_dim)
    else:
        k_sel = torch.zeros(
            (blk_ids.shape[0] * ctx.block_tokens, ctx.head_dim),
            dtype=torch.float32,
            device=ctx.dev,
        )
        v_sel = torch.zeros(
            (blk_ids.shape[0] * ctx.block_tokens, ctx.head_dim),
            dtype=torch.float32,
            device=ctx.dev,
        )
    v_mask = valid_blk[:, None].expand(-1, ctx.block_tokens).reshape(-1)
    tok_pos = (blk_ids[:, None] * ctx.block_tokens + sub_offs[None, :]).reshape(-1)
    return k_sel, v_sel, v_mask, tok_pos


_INT64_MAX = (1 << 63) - 1


def _window_mask_exact(
    tok_pos: torch.Tensor,
    q_base: int,
    q_offsets: range | int,
    window_left: int | None,
    window_right: int | None,
) -> torch.Tensor:
    """Compute exact integer ``tok_pos in [q_pos - window_left, q_pos + window_right]`` mask."""
    dev = tok_pos.device
    if isinstance(q_offsets, int):
        q_pos = q_base + q_offsets
        ok = torch.ones_like(tok_pos, dtype=torch.bool)
        if window_left is not None:
            lo = q_pos - window_left
            if lo > _INT64_MAX:
                return torch.zeros_like(ok)
            if lo > 0:
                ok = ok & (tok_pos >= lo)
        if window_right is not None:
            hi = q_pos + window_right
            if hi < 0:
                return torch.zeros_like(ok)
            if hi < _INT64_MAX:
                ok = ok & (tok_pos <= hi)
        return ok
    seq_q = len(q_offsets)
    ok = torch.ones((seq_q, tok_pos.shape[0]), dtype=torch.bool, device=dev)
    if window_left is not None:
        lo_vals = [q_base + qi - window_left for qi in q_offsets]
        lo_oob = torch.tensor([v > _INT64_MAX for v in lo_vals], dtype=torch.bool, device=dev)[
            :, None
        ]
        lo_t = torch.tensor(
            [max(0, min(_INT64_MAX, v)) for v in lo_vals], dtype=torch.int64, device=dev
        )[:, None]
        ok = ok & (~lo_oob) & (tok_pos[None, :] >= lo_t)
    if window_right is not None:
        hi_vals = [q_base + qi + window_right for qi in q_offsets]
        hi_neg = torch.tensor([v < 0 for v in hi_vals], dtype=torch.bool, device=dev)[:, None]
        hi_t = torch.tensor(
            [max(0, min(_INT64_MAX, v)) for v in hi_vals], dtype=torch.int64, device=dev
        )[:, None]
        ok = ok & (~hi_neg) & (tok_pos[None, :] <= hi_t)
    return ok


def _sparse_tail_block_mask(
    ctx: _ReferenceAttnCtx,
    active_tail: int,
    q_offsets: range | int,
    row_blks: torch.Tensor,
    *,
    frozen_blocks: int,
) -> torch.Tensor:
    """Return bool mask over tail tokens ``0..active_tail-1`` under exact sparse tail."""
    t_idx = torch.arange(active_tail, device=ctx.dev, dtype=torch.int64)
    tail_blk_ids = frozen_blocks + (t_idx // ctx.block_tokens)
    if row_blks.numel() > 0:
        in_sel = (tail_blk_ids[:, None] == row_blks.to(torch.int64)[None, :]).any(dim=-1)
    else:
        in_sel = torch.zeros((active_tail,), dtype=torch.bool, device=ctx.dev)

    q_list = (q_offsets,) if isinstance(q_offsets, int) else tuple(q_offsets)
    open_starts = [
        (
            max(
                0,
                (
                    min((active_tail - ctx.seq_q) + qi + ctx.eff_wr, active_tail - 1)
                    if ctx.eff_wr is not None
                    else (active_tail - 1)
                )
                + 1,
            )
            // ctx.block_tokens
        )
        * ctx.block_tokens
        for qi in q_list
    ]
    if isinstance(q_offsets, int):
        return in_sel | (t_idx >= open_starts[0])
    open_t = torch.tensor(open_starts, dtype=torch.int64, device=ctx.dev)[:, None]
    return in_sel[None, :] | (t_idx[None, :] >= open_t)


def _slice_sparse_blocks(
    ctx: _ReferenceAttnCtx,
    *,
    b: int,
    q_idx: int,
    h_kv: int,
) -> torch.Tensor:
    assert ctx.block_indices is not None
    max_blks = int(ctx.block_indices.shape[-1])
    active_blks = (
        max(0, min(int(ctx.num_blocks[b, q_idx].item()), max_blks))
        if ctx.num_blocks is not None
        else max_blks
    )
    if ctx.sparse_is_4d:
        return ctx.block_indices[b, q_idx, h_kv if ctx.sparse_per_head else 0, :active_blks]
    return ctx.block_indices[b, q_idx, :active_blks]


def _exact_attention_softmax(
    q_grp: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    mask: torch.Tensor,
    *,
    resolved_scale: float,
    sinks_h: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact FP32 attention softmax + optional sinks for one KV-head group ``[G, Q, D]``."""
    scores = torch.einsum("gsd,td->gst", q_grp, k_all) * resolved_scale
    scores = torch.where(mask, scores, -float("inf"))
    max_s = scores.amax(dim=-1)
    has_any = max_s > -float("inf")
    safe_m = torch.where(has_any, max_s, 0.0)
    exp_s = torch.where(mask, torch.exp(scores - safe_m.unsqueeze(-1)), 0.0)
    denom = exp_s.sum(dim=-1)
    o_grp = torch.einsum("gst,td->gsd", exp_s, v_all) / torch.where(has_any, denom, 1.0).unsqueeze(
        -1
    )
    o_grp = torch.where(has_any.unsqueeze(-1), o_grp, 0.0)
    lse_grp = torch.where(has_any, safe_m + torch.log(torch.clamp(denom, min=1e-30)), -float("inf"))
    if sinks_h is not None:
        o_grp, lse_grp = _apply_sink_to_lse(o_grp, lse_grp, sinks_h)
    return o_grp, lse_grp


def _apply_sink_to_lse(
    o_grp: torch.Tensor,
    lse_grp: torch.Tensor,
    s_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold per-query-head attention sink scores into ``(o_grp, lse_grp)``."""
    m_s = torch.maximum(lse_grp, s_h)
    safe_ms = torch.where(m_s > -float("inf"), m_s, 0.0)
    w_out = torch.where(lse_grp > -float("inf"), torch.exp(lse_grp - safe_ms), 0.0)
    w_sink = torch.where(s_h > -float("inf"), torch.exp(s_h - safe_ms), 0.0)
    den_s = w_out + w_sink
    o_out = o_grp * torch.where(den_s > 0.0, w_out / torch.clamp(den_s, min=1e-30), 0.0).unsqueeze(
        -1
    )
    lse_out = torch.where(
        den_s > 0.0, safe_ms + torch.log(torch.clamp(den_s, min=1e-30)), -float("inf")
    )
    return o_out, lse_out


def _reference_sparse_head_group(
    ctx: _ReferenceAttnCtx,
    q_grp: torch.Tensor,
    sinks_h: torch.Tensor | None,
    *,
    b: int,
    h_kv: int,
    active_pages: int,
    active_tail: int,
    b_q_off: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 sparse attention ``(out, lse)`` for one ``(batch, kv_head)`` group."""
    grp_out = torch.zeros((ctx.seq_q, ctx.gqa, ctx.head_dim), dtype=torch.float32, device=ctx.dev)
    grp_lse = torch.full((ctx.seq_q, ctx.gqa), -float("inf"), dtype=torch.float32, device=ctx.dev)
    frozen_blocks = active_pages * ctx.blks_per_page
    q_groups: list[tuple[int, slice, int | range]] = (
        [(q_i, slice(q_i, q_i + 1), q_i) for q_i in range(ctx.seq_q)]
        if ctx.sparse_per_query
        else [(0, slice(None), range(ctx.seq_q))]
    )
    for q_row, q_slice, q_offs in q_groups:
        q_len = 1 if isinstance(q_offs, int) else len(q_offs)
        row_blks = _slice_sparse_blocks(ctx, b=b, q_idx=q_row, h_kv=h_kv)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []

        if row_blks.numel() > 0:
            k_sel, v_sel, v_mask, tok_pos = _gather_sparse_blocks(
                ctx, row_blks, b=b, h_kv=h_kv, active_pages=active_pages
            )
            sp_mask = v_mask[None, :].expand(q_len, -1)
            if b_q_off is not None:
                win_ok = _window_mask_exact(
                    tok_pos, b_q_off, q_offs, ctx.window_left, ctx.eff_wr
                ).reshape(q_len, -1)
                sp_mask = sp_mask & win_ok
            k_parts.append(k_sel)
            v_parts.append(v_sel)
            mask_parts.append(sp_mask)

        if active_tail > 0 and ctx.tail_key is not None and ctx.tail_value is not None:
            t_idx = torch.arange(active_tail, device=ctx.dev, dtype=torch.int64)
            tail_ok = (
                _window_mask_exact(
                    t_idx, active_tail - ctx.seq_q, q_offs, ctx.window_left, ctx.eff_wr
                )
                & _sparse_tail_block_mask(
                    ctx, active_tail, q_offs, row_blks, frozen_blocks=frozen_blocks
                )
            ).reshape(q_len, -1)
            k_parts.append(ctx.tail_key[b, :active_tail, h_kv].to(torch.float32))
            v_parts.append(ctx.tail_value[b, :active_tail, h_kv].to(torch.float32))
            mask_parts.append(tail_ok)

        if not k_parts:
            if sinks_h is not None:
                grp_lse[q_slice] = sinks_h.transpose(0, 1)
            continue

        k_all = torch.cat(k_parts, dim=0)
        v_all = torch.cat(v_parts, dim=0)
        m_2d = torch.cat(mask_parts, dim=1)
        any_valid = m_2d.any(dim=0)
        k_all = torch.where(any_valid[:, None], k_all, 0.0)
        v_all = torch.where(any_valid[:, None], v_all, 0.0)
        o_grp, lse_grp = _exact_attention_softmax(
            q_grp[:, q_slice, :],
            k_all,
            v_all,
            m_2d[None, :, :].expand(ctx.gqa, q_len, k_all.shape[0]),
            resolved_scale=ctx.resolved_scale,
            sinks_h=sinks_h,
        )
        grp_out[q_slice] = o_grp.transpose(0, 1)
        grp_lse[q_slice] = lse_grp.transpose(0, 1)
    return grp_out, grp_lse


def _reference_dense_head_group(
    ctx: _ReferenceAttnCtx,
    q_grp: torch.Tensor,
    sinks_h: torch.Tensor | None,
    *,
    b: int,
    h_kv: int,
    active_pages: int,
    active_tail: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 dense paged attention ``(out, lse)`` for one ``(batch, kv_head)``."""
    k_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []
    valid_parts: list[torch.Tensor] = []
    frozen_tokens = active_pages * ctx.page_tokens
    if active_pages > 0:
        if ctx.page_table is not None:
            phys_p = ctx.page_table[b, :active_pages].to(torch.int64)
        else:
            phys_p = torch.arange(active_pages, device=ctx.dev, dtype=torch.int64)
        valid_p = (phys_p >= 0) & (phys_p < ctx.num_pool_pages)
        safe_p = torch.where(valid_p, phys_p, 0)
        if ctx.num_pool_pages > 0:
            k_sel = ctx.k_pool[safe_p, h_kv].reshape(-1, ctx.head_dim)
            v_sel = ctx.v_pool[safe_p, h_kv].reshape(-1, ctx.head_dim)
        else:
            k_sel = torch.zeros((frozen_tokens, ctx.head_dim), dtype=torch.float32, device=ctx.dev)
            v_sel = torch.zeros((frozen_tokens, ctx.head_dim), dtype=torch.float32, device=ctx.dev)
        k_parts.append(k_sel)
        v_parts.append(v_sel)
        valid_parts.append(valid_p[:, None].expand(-1, ctx.page_tokens).reshape(-1))

    if active_tail > 0 and ctx.tail_key is not None and ctx.tail_value is not None:
        k_parts.append(ctx.tail_key[b, :active_tail, h_kv].to(torch.float32))
        v_parts.append(ctx.tail_value[b, :active_tail, h_kv].to(torch.float32))
        valid_parts.append(torch.ones((active_tail,), dtype=torch.bool, device=ctx.dev))

    if not k_parts:
        grp_out = torch.zeros(
            (ctx.seq_q, ctx.gqa, ctx.head_dim), dtype=torch.float32, device=ctx.dev
        )
        grp_lse = (
            sinks_h.transpose(0, 1).expand(ctx.seq_q, ctx.gqa)
            if sinks_h is not None
            else torch.full(
                (ctx.seq_q, ctx.gqa), -float("inf"), dtype=torch.float32, device=ctx.dev
            )
        )
        return grp_out, grp_lse

    k_all = torch.cat(k_parts, dim=0)
    v_all = torch.cat(v_parts, dim=0)
    valid_tok = torch.cat(valid_parts, dim=0)
    k_all = torch.where(valid_tok[:, None], k_all, 0.0)
    v_all = torch.where(valid_tok[:, None], v_all, 0.0)
    total_kv = k_all.shape[0]
    mask = valid_tok[None, None, :].expand(ctx.gqa, ctx.seq_q, total_kv).clone()
    q_idx = torch.arange(ctx.seq_q, device=ctx.dev, dtype=torch.int64)[:, None]
    t_idx = torch.arange(total_kv, device=ctx.dev, dtype=torch.int64)[None, :]
    if ctx.has_window:
        win_ok = _window_mask_exact(
            t_idx[0],
            (frozen_tokens + active_tail) - ctx.seq_q,
            range(ctx.seq_q),
            ctx.window_left,
            ctx.eff_wr,
        )
        mask = mask & win_ok[None, :, :]
    elif ctx.is_causal and active_tail > 0:
        tail_pos = t_idx - frozen_tokens
        in_tail = t_idx >= frozen_tokens
        q_tail_pos = active_tail - ctx.seq_q + q_idx
        mask = mask & (~in_tail | (tail_pos <= q_tail_pos))[None, :, :]

    o_grp, lse_grp = _exact_attention_softmax(
        q_grp, k_all, v_all, mask, resolved_scale=ctx.resolved_scale, sinks_h=sinks_h
    )
    return o_grp.transpose(0, 1), lse_grp.transpose(0, 1)


def trellis_kv_attention_reference(  # noqa: PLR0913 - mirrors trellis_attention public ABI
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
    block_tokens: int = 1,
    tail_key: torch.Tensor | None = None,
    tail_value: torch.Tensor | None = None,
    tail_len: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable FP32 attention oracle over dequantized ``TrellisKVPagePool`` + optional live tail.

    Uses token-major ``query`` / ``output`` ``[B, Q, Hq, D]``, ``lse`` ``[B, Q, Hq]``, and
    optional ``tail_key`` / ``tail_value`` ``[B, T, Hkv, D]``. Supports dense paged attention,
    block-sparse attention with ``block_tokens in {1, 2, 4, 8, 16, 32}`` dividing
    ``pool.page_tokens`` (physical or logical via ``page_table``; 3-D ``[B, Q_or_1, K]`` or
    4-D ``[B, Q_or_1, Hkv_or_1, K]`` ``block_indices`` and optional 2-D ``num_blocks``
    ``[B, Q_or_1]``, with optional logical-position ``query_offset`` causal/window masking and
    exact sparse tail masking + open-group tail whenever a live tail is passed in sparse mode),
    causal/sliding windows, and learned attention ``sinks``.
    """
    has_any_tail = tail_key is not None or tail_value is not None or tail_len is not None
    if block_indices is not None and has_any_tail and num_pages is None:
        raise ValueError(
            "num_pages is required when combining sparse block_indices with a live tail"
        )
    if block_indices is None and num_pages is None:
        raise ValueError("num_pages is required for dense paged attention")
    dev = query.device
    batch, seq_q, q_heads, head_dim = query.shape
    kv_heads = int(pool.kv_heads)
    page_tokens = int(pool.page_tokens)
    num_pool_pages = int(pool.num_pages)
    gqa = q_heads // kv_heads

    out = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=torch.float32, device=dev)
    lse = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=torch.float32, device=dev)
    if batch == 0:
        return out.to(query.dtype), lse

    k_pool, v_pool = decode_trellis_kv_pool(pool)
    has_tail = tail_key is not None and tail_value is not None and tail_len is not None
    tail_cap = int(tail_key.shape[1]) if has_tail and tail_key is not None else 0
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    is_sparse = block_indices is not None
    sparse_is_4d = bool(block_indices is not None and block_indices.ndim == 4)
    ctx = _ReferenceAttnCtx(
        dev=dev,
        seq_q=seq_q,
        gqa=gqa,
        head_dim=head_dim,
        page_tokens=page_tokens,
        num_pool_pages=num_pool_pages,
        blks_per_page=page_tokens // block_tokens,
        block_tokens=block_tokens,
        resolved_scale=(head_dim**-0.5) if scale is None else float(scale),
        is_causal=is_causal,
        has_window=(window_left is not None) or (window_right is not None),
        window_left=window_left,
        eff_wr=0 if is_causal else window_right,
        k_pool=k_pool,
        v_pool=v_pool,
        page_table=page_table,
        block_indices=block_indices,
        num_blocks=num_blocks,
        sparse_per_query=bool(block_indices is not None and block_indices.shape[1] > 1),
        sparse_is_4d=sparse_is_4d,
        sparse_per_head=bool(
            sparse_is_4d and block_indices is not None and block_indices.shape[2] > 1
        ),
        tail_key=tail_key,
        tail_value=tail_value,
    )

    q_f = query.to(torch.float32)
    sinks_f = sinks.to(torch.float32) if sinks is not None else None

    for b in range(batch):
        active_tail = (
            max(0, min(int(tail_len[b].item()), tail_cap))
            if has_tail and tail_len is not None
            else 0
        )
        active_pages = (
            max(0, min(int(num_pages[b].item()), max_pages)) if num_pages is not None else max_pages
        )
        b_q_off = (
            None
            if query_offset is None
            else (
                int(query_offset[b].item())
                if isinstance(query_offset, torch.Tensor)
                else int(query_offset)
            )
        )
        for h_kv in range(kv_heads):
            hq_start = h_kv * gqa
            hq_end = hq_start + gqa
            q_grp = q_f[b, :, hq_start:hq_end].transpose(0, 1)
            sinks_h = sinks_f[hq_start:hq_end, None] if sinks_f is not None else None
            if is_sparse:
                grp_out, grp_lse = _reference_sparse_head_group(
                    ctx,
                    q_grp,
                    sinks_h,
                    b=b,
                    h_kv=h_kv,
                    active_pages=active_pages,
                    active_tail=active_tail,
                    b_q_off=b_q_off,
                )
            else:
                grp_out, grp_lse = _reference_dense_head_group(
                    ctx,
                    q_grp,
                    sinks_h,
                    b=b,
                    h_kv=h_kv,
                    active_pages=active_pages,
                    active_tail=active_tail,
                )
            out[b, :, hq_start:hq_end] = grp_out
            lse[b, :, hq_start:hq_end] = grp_lse

    if attn_gate is not None:
        out = out * torch.sigmoid(attn_gate.to(torch.float32))
    return out.to(query.dtype), lse


__all__ = [
    "decode_trellis_kv_pool",
    "trellis_kv_attention_reference",
]
