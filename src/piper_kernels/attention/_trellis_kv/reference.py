"""Portable PyTorch reference oracle for Trellis V=1 L=11 paged & sparse KV pools."""

from __future__ import annotations

import torch

from ._pool import (
    SIGNED_HADAMARD_MASK_256,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_LCG_M1,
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
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    head_dim: int,
) -> torch.Tensor:
    """Dequantize one uncentered token-major Trellis KV side into ``[pages, Hkv, page_tok, D]``."""
    num_pages, kv_heads, page_tokens, wpb = bitstreams.shape
    dev = bitstreams.device
    total_tokens = num_pages * kv_heads * page_tokens
    if total_tokens == 0:
        return torch.empty(
            (num_pages, kv_heads, page_tokens, head_dim), dtype=torch.float32, device=dev
        )

    bs_row = bitstreams.reshape(total_tokens, wpb).to(torch.int64) & 0xFFFFFFFF
    seed_row = seeds.reshape(total_tokens, 1).to(torch.int64) & 0xFFFF
    words_ext = torch.cat((bs_row, seed_row, torch.zeros_like(seed_row)), dim=1)

    l_mask = (1 << TRELLIS_KV_STATE_BITS) - 1
    elem_idx = torch.arange(head_dim, device=dev, dtype=torch.int64)
    bit_pos = elem_idx * bpw
    word_idx = bit_pos >> 5
    bit_off = bit_pos & 31
    w0 = words_ext[:, word_idx]
    w1 = words_ext[:, word_idx + 1]
    win = ((w0 >> bit_off) | (w1 << (32 - bit_off))) & l_mask

    h0 = (win * TRELLIS_KV_LCG_M1) & 0xFFFFFFFF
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
        pool.key_seeds,
        pool.key_scale,
        bpw=int(pool.key_bpw),
        head_dim=head_dim,
    )
    value = _decode_side(
        pool.value_bitstreams,
        pool.value_seeds,
        pool.value_scale,
        bpw=int(pool.value_bpw),
        head_dim=head_dim,
    )
    return key, value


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
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable FP32 attention oracle over dequantized ``TrellisKVPagePool`` + optional live tail.

    Supports dense paged decode, 4-token micro-block sparse decode (physical or logical via
    ``page_table``, shared ``[B, K]`` or per-KV-head ``[B, Hkv, K]``), causal/sliding windows,
    and learned attention ``sinks``.
    """
    dev = query.device
    batch, q_heads, seq_q, head_dim = query.shape
    kv_heads = int(pool.kv_heads)
    page_tokens = int(pool.page_tokens)
    num_pool_pages = int(pool.num_pages)
    gqa = q_heads // kv_heads
    resolved_scale = (head_dim**-0.5) if scale is None else float(scale)

    out = torch.zeros((batch, q_heads, seq_q, head_dim), dtype=torch.float32, device=dev)
    lse = torch.full((batch, q_heads, seq_q), -float("inf"), dtype=torch.float32, device=dev)
    if batch == 0:
        return out.to(query.dtype), lse

    k_pool, v_pool = decode_trellis_kv_pool(pool)
    has_tail = tail_key is not None and tail_value is not None and tail_len is not None
    tail_cap = int(tail_key.shape[2]) if has_tail and tail_key is not None else 0
    blks4_per_page = page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    is_sparse = block_indices is not None

    q_f = query.to(torch.float32)
    sinks_f = sinks.to(torch.float32) if sinks is not None else None

    for b in range(batch):
        active_tail = (
            max(0, min(int(tail_len[b].item()), tail_cap))
            if has_tail and tail_len is not None
            else 0
        )

        for h_kv in range(kv_heads):
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            valid_parts: list[torch.Tensor] = []

            if is_sparse:
                assert block_indices is not None
                assert num_blocks is not None
                max_blks = int(block_indices.shape[-1])
                active_blks = max(0, min(int(num_blocks[b].item()), max_blks))
                row_blks = (
                    block_indices[b, h_kv, :active_blks]
                    if block_indices.ndim == 3
                    else block_indices[b, :active_blks]
                )
                if active_blks > 0:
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
                        valid_blk = (blk_ids >= 0) & (phys_p < num_pool_pages)
                    safe_p = torch.where(valid_blk, phys_p, 0)
                    b4_in_p = torch.where(valid_blk, blk_ids % blks4_per_page, 0)
                    tok_offs = (
                        b4_in_p[:, None] * TRELLIS_KV_SPARSE_BLOCK_TOKENS
                        + torch.arange(
                            TRELLIS_KV_SPARSE_BLOCK_TOKENS, device=dev, dtype=torch.int64
                        )[None, :]
                    )
                    if num_pool_pages > 0:
                        k_sel = k_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
                        v_sel = v_pool[safe_p[:, None], h_kv, tok_offs].reshape(-1, head_dim)
                    else:
                        k_sel = torch.zeros(
                            (active_blks * 4, head_dim), dtype=torch.float32, device=dev
                        )
                        v_sel = torch.zeros(
                            (active_blks * 4, head_dim), dtype=torch.float32, device=dev
                        )
                    v_mask = (
                        valid_blk[:, None].expand(-1, TRELLIS_KV_SPARSE_BLOCK_TOKENS).reshape(-1)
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
                k_parts.append(tail_key[b, h_kv, :active_tail].to(torch.float32))
                v_parts.append(tail_value[b, h_kv, :active_tail].to(torch.float32))
                valid_parts.append(torch.ones((active_tail,), dtype=torch.bool, device=dev))

            hq_start = h_kv * gqa
            hq_end = hq_start + gqa
            q_grp = q_f[b, hq_start:hq_end]  # [G, seq_q, D]

            if not k_parts:
                if sinks_f is not None:
                    lse[b, hq_start:hq_end] = sinks_f[hq_start:hq_end, None].expand(gqa, seq_q)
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
                # Sparse mode: selected blocks are always visible; causal/window apply to live tail.
                if active_tail > 0:
                    eff_wr = 0 if is_causal else window_right
                    tail_pos = t_idx - frozen_tokens
                    in_tail = t_idx >= frozen_tokens
                    q_tail_pos = active_tail - seq_q + q_idx
                    tail_ok = torch.ones_like(in_tail)
                    if window_left is not None:
                        tail_ok = tail_ok & (tail_pos >= q_tail_pos - window_left)
                    if eff_wr is not None:
                        tail_ok = tail_ok & (tail_pos <= q_tail_pos + eff_wr)
                    mask = mask & (~in_tail | tail_ok)[None, :, :]
            else:
                has_window = window_left is not None or window_right is not None
                if has_window:
                    eff_wr = 0 if is_causal else window_right
                    q_pos = (frozen_tokens + active_tail) - seq_q + q_idx
                    win_ok = torch.ones((seq_q, total_kv), dtype=torch.bool, device=dev)
                    if window_left is not None:
                        win_ok = win_ok & (t_idx >= q_pos - window_left)
                    if eff_wr is not None:
                        win_ok = win_ok & (t_idx <= q_pos + eff_wr)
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
                s_h = sinks_f[hq_start:hq_end, None]  # [G, 1]
                m_s = torch.maximum(lse_grp, s_h)
                safe_ms = torch.where(m_s > -float("inf"), m_s, 0.0)
                w_out = torch.where(lse_grp > -float("inf"), torch.exp(lse_grp - safe_ms), 0.0)
                w_sink = torch.where(s_h > -float("inf"), torch.exp(s_h - safe_ms), 0.0)
                den_s = w_out + w_sink
                o_grp = o_grp * torch.where(
                    den_s > 0.0, w_out / torch.clamp(den_s, min=1e-30), 0.0
                ).unsqueeze(-1)
                lse_grp = torch.where(
                    den_s > 0.0, safe_ms + torch.log(torch.clamp(den_s, min=1e-30)), -float("inf")
                )

            out[b, hq_start:hq_end] = o_grp
            lse[b, hq_start:hq_end] = lse_grp

    return out.to(query.dtype), lse


__all__ = [
    "decode_trellis_kv_pool",
    "trellis_kv_attention_reference",
]
