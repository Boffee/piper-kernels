"""Portable PyTorch reference oracle for Trellis V=1 L=11 paged & sparse KV pools."""

from __future__ import annotations

import torch

from ._pool import (
    SIGNED_HADAMARD_MASK_256,
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_SPARSE_BLOCK_TOKENS,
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


def _gather_sparse_blocks(  # noqa: PLR0913
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    page_table: torch.Tensor | None,
    row_blks: torch.Tensor,
    *,
    b: int,
    h_kv: int,
    head_dim: int,
    num_pool_pages: int,
    max_pages: int,
    blks4_per_page: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather selected 4-token blocks and return ``(k_sel, v_sel, valid_mask, tok_positions)``."""
    blk_ids = row_blks.to(torch.int64)
    if page_table is not None:
        if max_pages > 0:
            logical_p = blk_ids // blks4_per_page
            in_tbl = (blk_ids >= 0) & (logical_p < max_pages)
            safe_lp = torch.where(in_tbl, logical_p, 0)
            phys_p = page_table[b, safe_lp].to(torch.int64)
            valid_blk = in_tbl & (phys_p >= 0) & (phys_p < num_pool_pages)
        else:
            phys_p = torch.zeros_like(blk_ids)
            valid_blk = torch.zeros_like(blk_ids, dtype=torch.bool)
    else:
        phys_p = blk_ids // blks4_per_page
        valid_blk = (blk_ids >= 0) & (phys_p < min(max_pages, num_pool_pages))
    safe_p = torch.where(valid_blk, phys_p, 0)
    b4_in_p = torch.where(valid_blk, blk_ids % blks4_per_page, 0)
    sub_offs = torch.arange(TRELLIS_KV_SPARSE_BLOCK_TOKENS, device=dev, dtype=torch.int64)
    tok_offs = b4_in_p[:, None] * TRELLIS_KV_SPARSE_BLOCK_TOKENS + sub_offs[None, :]
    if num_pool_pages > 0:
        k_sel = k_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
        v_sel = v_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
    else:
        k_sel = torch.zeros(
            (blk_ids.shape[0] * TRELLIS_KV_SPARSE_BLOCK_TOKENS, head_dim),
            dtype=torch.float32,
            device=dev,
        )
        v_sel = torch.zeros(
            (blk_ids.shape[0] * TRELLIS_KV_SPARSE_BLOCK_TOKENS, head_dim),
            dtype=torch.float32,
            device=dev,
        )
    v_mask = valid_blk[:, None].expand(-1, TRELLIS_KV_SPARSE_BLOCK_TOKENS).reshape(-1)
    tok_pos = (blk_ids[:, None] * TRELLIS_KV_SPARSE_BLOCK_TOKENS + sub_offs[None, :]).reshape(-1)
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
    active_tail: int,
    seq_q: int,
    q_offsets: range | int,
    row_blks: torch.Tensor,
    *,
    frozen_blocks: int,
    eff_wr: int | None,
    dev: torch.device,
) -> torch.Tensor:
    """Return bool mask over tail tokens ``0..active_tail-1`` for ``sparse_tail=True``."""
    t_idx = torch.arange(active_tail, device=dev, dtype=torch.int64)
    tail_blk_ids = frozen_blocks + (t_idx // TRELLIS_KV_SPARSE_BLOCK_TOKENS)
    if row_blks.numel() > 0:
        in_sel = (tail_blk_ids[:, None] == row_blks.to(torch.int64)[None, :]).any(dim=-1)
    else:
        in_sel = torch.zeros((active_tail,), dtype=torch.bool, device=dev)

    if isinstance(q_offsets, int):
        q_tail = (active_tail - seq_q) + q_offsets
        eff_hi = min(q_tail + eff_wr, active_tail - 1) if eff_wr is not None else (active_tail - 1)
        open_start = (
            max(0, eff_hi + 1) // TRELLIS_KV_SPARSE_BLOCK_TOKENS
        ) * TRELLIS_KV_SPARSE_BLOCK_TOKENS
        return in_sel | (t_idx >= open_start)

    open_starts = [
        (
            max(
                0,
                (
                    min((active_tail - seq_q) + qi + eff_wr, active_tail - 1)
                    if eff_wr is not None
                    else (active_tail - 1)
                )
                + 1,
            )
            // TRELLIS_KV_SPARSE_BLOCK_TOKENS
        )
        * TRELLIS_KV_SPARSE_BLOCK_TOKENS
        for qi in q_offsets
    ]
    open_t = torch.tensor(open_starts, dtype=torch.int64, device=dev)[:, None]
    return in_sel[None, :] | (t_idx[None, :] >= open_t)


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


def trellis_kv_attention_reference(  # noqa: PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    pool: TrellisKVPagePool,
    page_table: torch.Tensor | None = None,
    num_pages: torch.Tensor | None = None,
    *,
    block_indices: torch.Tensor | None = None,
    num_blocks: torch.Tensor | None = None,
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
    sparse_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable FP32 attention oracle over dequantized ``TrellisKVPagePool`` + optional live tail.

    Uses token-major ``query`` / ``output`` ``[B, Q, Hq, D]``, ``lse`` ``[B, Q, Hq]``, and
    optional ``tail_key`` / ``tail_value`` ``[B, T, Hkv, D]``. Supports dense paged decode,
    4-token micro-block sparse decode (physical or logical via ``page_table``, shared
    ``[B, K]`` / ``[B, Hkv, K]`` or per-query ``[B, Q, K]`` / ``[B, Q, Hkv, K]`` with optional
    logical-position ``query_offset`` causal/window masking and ``sparse_tail=True`` exact
    tail 4-token block masking + open-group tail), causal/sliding windows, and learned
    attention ``sinks``.
    """
    if sparse_tail:
        if block_indices is None or num_blocks is None:
            raise ValueError("sparse_tail=True requires sparse mode (block_indices and num_blocks)")
        if num_pages is None:
            raise ValueError(
                "sparse_tail=True requires num_pages to define the frozen-page boundary"
            )
        if tail_key is None or tail_value is None or tail_len is None:
            raise ValueError("sparse_tail=True requires tail_key, tail_value, and tail_len")
    dev = query.device
    batch, seq_q, q_heads, head_dim = query.shape
    kv_heads = int(pool.kv_heads)
    page_tokens = int(pool.page_tokens)
    num_pool_pages = int(pool.num_pages)
    gqa = q_heads // kv_heads
    resolved_scale = (head_dim**-0.5) if scale is None else float(scale)

    out = torch.zeros((batch, seq_q, q_heads, head_dim), dtype=torch.float32, device=dev)
    lse = torch.full((batch, seq_q, q_heads), -float("inf"), dtype=torch.float32, device=dev)
    if batch == 0:
        return out.to(query.dtype), lse

    k_pool, v_pool = decode_trellis_kv_pool(pool)
    has_tail = tail_key is not None and tail_value is not None and tail_len is not None
    tail_cap = int(tail_key.shape[1]) if has_tail and tail_key is not None else 0
    blks4_per_page = page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    is_sparse = block_indices is not None
    sparse_per_query = bool(is_sparse and num_blocks is not None and num_blocks.ndim == 2)
    sparse_per_head = bool(
        is_sparse
        and block_indices is not None
        and block_indices.ndim == (4 if sparse_per_query else 3)
    )

    q_f = query.to(torch.float32)
    sinks_f = sinks.to(torch.float32) if sinks is not None else None
    eff_wr = 0 if is_causal else window_right

    for b in range(batch):
        active_tail = (
            max(0, min(int(tail_len[b].item()), tail_cap))
            if has_tail and tail_len is not None
            else 0
        )
        active_pages_b = (
            max(0, min(int(num_pages[b].item()), max_pages))
            if (num_pages is not None and (not is_sparse or sparse_tail))
            else max_pages
        )
        frozen_blocks_b = active_pages_b * blks4_per_page
        eff_max_pages = active_pages_b if sparse_tail else max_pages
        b_q_off: int | None = None
        if query_offset is not None:
            b_q_off = (
                int(query_offset[b].item())
                if isinstance(query_offset, torch.Tensor)
                else int(query_offset)
            )

        for h_kv in range(kv_heads):
            hq_start = h_kv * gqa
            hq_end = hq_start + gqa
            q_grp = q_f[b, :, hq_start:hq_end].transpose(0, 1)  # [G, seq_q, D]

            if sparse_per_query:
                assert block_indices is not None
                assert num_blocks is not None
                max_blks = int(block_indices.shape[-1])
                for q_i in range(seq_q):
                    k_parts: list[torch.Tensor] = []
                    v_parts: list[torch.Tensor] = []
                    valid_parts: list[torch.Tensor] = []

                    active_blks = max(0, min(int(num_blocks[b, q_i].item()), max_blks))
                    row_blks = (
                        block_indices[b, q_i, h_kv, :active_blks]
                        if sparse_per_head
                        else block_indices[b, q_i, :active_blks]
                    )
                    if active_blks > 0:
                        k_sel, v_sel, v_mask, tok_pos = _gather_sparse_blocks(
                            k_pool,
                            v_pool,
                            page_table,
                            row_blks,
                            b=b,
                            h_kv=h_kv,
                            head_dim=head_dim,
                            num_pool_pages=num_pool_pages,
                            max_pages=eff_max_pages,
                            blks4_per_page=blks4_per_page,
                            dev=dev,
                        )
                        if b_q_off is not None:
                            v_mask = v_mask & _window_mask_exact(
                                tok_pos, b_q_off, q_i, window_left, eff_wr
                            )
                        k_parts.append(k_sel)
                        v_parts.append(v_sel)
                        valid_parts.append(v_mask)

                    if active_tail > 0 and tail_key is not None and tail_value is not None:
                        t_idx = torch.arange(active_tail, device=dev, dtype=torch.int64)
                        tail_ok = _window_mask_exact(
                            t_idx, active_tail - seq_q, q_i, window_left, eff_wr
                        )
                        if sparse_tail:
                            tail_ok = tail_ok & _sparse_tail_block_mask(
                                active_tail,
                                seq_q,
                                q_i,
                                row_blks,
                                frozen_blocks=frozen_blocks_b,
                                eff_wr=eff_wr,
                                dev=dev,
                            )
                        k_parts.append(tail_key[b, :active_tail, h_kv].to(torch.float32))
                        v_parts.append(tail_value[b, :active_tail, h_kv].to(torch.float32))
                        valid_parts.append(tail_ok)

                    if not k_parts:
                        if sinks_f is not None:
                            lse[b, q_i, hq_start:hq_end] = sinks_f[hq_start:hq_end]
                        continue

                    k_all = torch.cat(k_parts, dim=0)
                    v_all = torch.cat(v_parts, dim=0)
                    valid_tok = torch.cat(valid_parts, dim=0)
                    k_all = torch.where(valid_tok[:, None], k_all, 0.0)
                    v_all = torch.where(valid_tok[:, None], v_all, 0.0)

                    q_tok = q_grp[:, q_i : q_i + 1, :]  # [G, 1, D]
                    scores = torch.einsum("gsd,td->gst", q_tok, k_all) * resolved_scale
                    mask = valid_tok[None, None, :].expand(gqa, 1, k_all.shape[0])
                    scores = torch.where(mask, scores, -float("inf"))
                    max_s = scores.amax(dim=-1)
                    has_any = max_s > -float("inf")
                    safe_m = torch.where(has_any, max_s, 0.0)
                    exp_s = torch.where(mask, torch.exp(scores - safe_m.unsqueeze(-1)), 0.0)
                    denom = exp_s.sum(dim=-1)
                    o_tok = torch.einsum("gst,td->gsd", exp_s, v_all) / torch.where(
                        has_any, denom, 1.0
                    ).unsqueeze(-1)
                    o_tok = torch.where(has_any.unsqueeze(-1), o_tok, 0.0)
                    lse_tok = torch.where(
                        has_any, safe_m + torch.log(torch.clamp(denom, min=1e-30)), -float("inf")
                    )
                    if sinks_f is not None:
                        o_tok, lse_tok = _apply_sink_to_lse(
                            o_tok, lse_tok, sinks_f[hq_start:hq_end, None]
                        )
                    out[b, q_i, hq_start:hq_end] = o_tok[:, 0]
                    lse[b, q_i, hq_start:hq_end] = lse_tok[:, 0]
                continue

            k_parts = []
            v_parts = []
            valid_parts = []
            sparse_tok_pos: torch.Tensor | None = None
            shared_row_blks: torch.Tensor | None = None

            if is_sparse:
                assert block_indices is not None
                assert num_blocks is not None
                max_blks = int(block_indices.shape[-1])
                active_blks = max(0, min(int(num_blocks[b].item()), max_blks))
                row_blks = (
                    block_indices[b, h_kv, :active_blks]
                    if sparse_per_head
                    else block_indices[b, :active_blks]
                )
                shared_row_blks = row_blks
                if active_blks > 0:
                    k_sel, v_sel, v_mask, sparse_tok_pos = _gather_sparse_blocks(
                        k_pool,
                        v_pool,
                        page_table,
                        row_blks,
                        b=b,
                        h_kv=h_kv,
                        head_dim=head_dim,
                        num_pool_pages=num_pool_pages,
                        max_pages=eff_max_pages,
                        blks4_per_page=blks4_per_page,
                        dev=dev,
                    )
                    k_parts.append(k_sel)
                    v_parts.append(v_sel)
                    valid_parts.append(v_mask)
                frozen_tokens = active_blks * TRELLIS_KV_SPARSE_BLOCK_TOKENS
            else:
                assert num_pages is not None
                active_pages = max(0, min(int(num_pages[b].item()), max_pages))
                frozen_tokens = active_pages * page_tokens
                if active_pages > 0:
                    if page_table is not None:
                        phys_p = page_table[b, :active_pages].to(torch.int64)
                    else:
                        phys_p = torch.arange(active_pages, device=dev, dtype=torch.int64)
                    valid_p = (phys_p >= 0) & (phys_p < num_pool_pages)
                    safe_p = torch.where(valid_p, phys_p, 0)
                    if num_pool_pages > 0:
                        k_sel = k_pool[safe_p, h_kv].reshape(-1, head_dim)
                        v_sel = v_pool[safe_p, h_kv].reshape(-1, head_dim)
                    else:
                        k_sel = torch.zeros(
                            (frozen_tokens, head_dim), dtype=torch.float32, device=dev
                        )
                        v_sel = torch.zeros(
                            (frozen_tokens, head_dim), dtype=torch.float32, device=dev
                        )
                    v_mask = valid_p[:, None].expand(-1, page_tokens).reshape(-1)
                    k_parts.append(k_sel)
                    v_parts.append(v_sel)
                    valid_parts.append(v_mask)

            if active_tail > 0 and tail_key is not None and tail_value is not None:
                k_parts.append(tail_key[b, :active_tail, h_kv].to(torch.float32))
                v_parts.append(tail_value[b, :active_tail, h_kv].to(torch.float32))
                valid_parts.append(torch.ones((active_tail,), dtype=torch.bool, device=dev))

            if not k_parts:
                if sinks_f is not None:
                    lse[b, :, hq_start:hq_end] = sinks_f[None, hq_start:hq_end].expand(seq_q, gqa)
                continue

            k_all = torch.cat(k_parts, dim=0)  # [total_kv, D]
            v_all = torch.cat(v_parts, dim=0)
            valid_tok = torch.cat(valid_parts, dim=0)  # [total_kv]
            k_all = torch.where(valid_tok[:, None], k_all, 0.0)
            v_all = torch.where(valid_tok[:, None], v_all, 0.0)
            total_kv = k_all.shape[0]

            scores = torch.einsum("gsd,td->gst", q_grp, k_all) * resolved_scale
            mask = valid_tok[None, None, :].expand(gqa, seq_q, total_kv).clone()

            q_idx = torch.arange(seq_q, device=dev, dtype=torch.int64)[:, None]
            t_idx = torch.arange(total_kv, device=dev, dtype=torch.int64)[None, :]
            if is_sparse:
                if b_q_off is not None and sparse_tok_pos is not None:
                    sp_ok = _window_mask_exact(
                        sparse_tok_pos, b_q_off, range(seq_q), window_left, eff_wr
                    )
                    mask[:, :, :frozen_tokens] = mask[:, :, :frozen_tokens] & sp_ok[None, :, :]
                if active_tail > 0:
                    tail_pos = torch.arange(active_tail, device=dev, dtype=torch.int64)
                    tail_ok = _window_mask_exact(
                        tail_pos, active_tail - seq_q, range(seq_q), window_left, eff_wr
                    )
                    if sparse_tail:
                        assert shared_row_blks is not None
                        tail_ok = tail_ok & _sparse_tail_block_mask(
                            active_tail,
                            seq_q,
                            range(seq_q),
                            shared_row_blks,
                            frozen_blocks=frozen_blocks_b,
                            eff_wr=eff_wr,
                            dev=dev,
                        )
                    mask[:, :, frozen_tokens:] = mask[:, :, frozen_tokens:] & tail_ok[None, :, :]
            else:
                has_window = window_left is not None or window_right is not None
                if has_window:
                    win_ok = _window_mask_exact(
                        t_idx[0],
                        (frozen_tokens + active_tail) - seq_q,
                        range(seq_q),
                        window_left,
                        eff_wr,
                    )
                    mask = mask & win_ok[None, :, :]
                elif is_causal and active_tail > 0:
                    tail_pos = t_idx - frozen_tokens
                    in_tail = t_idx >= frozen_tokens
                    q_tail_pos = active_tail - seq_q + q_idx
                    mask = mask & (~in_tail | (tail_pos <= q_tail_pos))[None, :, :]

            scores = torch.where(mask, scores, -float("inf"))
            max_s = scores.amax(dim=-1)  # [G, seq_q]
            has_any = max_s > -float("inf")
            safe_m = torch.where(has_any, max_s, 0.0)
            exp_s = torch.where(mask, torch.exp(scores - safe_m.unsqueeze(-1)), 0.0)
            denom = exp_s.sum(dim=-1)  # [G, seq_q]
            o_grp = torch.einsum("gst,td->gsd", exp_s, v_all) / torch.where(
                has_any, denom, 1.0
            ).unsqueeze(-1)
            o_grp = torch.where(has_any.unsqueeze(-1), o_grp, 0.0)
            lse_grp = torch.where(
                has_any, safe_m + torch.log(torch.clamp(denom, min=1e-30)), -float("inf")
            )

            if sinks_f is not None:
                o_grp, lse_grp = _apply_sink_to_lse(o_grp, lse_grp, sinks_f[hq_start:hq_end, None])

            out[b, :, hq_start:hq_end] = o_grp.transpose(0, 1)
            lse[b, :, hq_start:hq_end] = lse_grp.transpose(0, 1)

    if attn_gate is not None:
        out = out * torch.sigmoid(attn_gate.to(torch.float32))
    return out.to(query.dtype), lse


__all__ = [
    "decode_trellis_kv_pool",
    "trellis_kv_attention_reference",
]
