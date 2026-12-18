"""Triton-free portable PyTorch references for block-pooled sparse indexer operators.

Accumulates in FP32 with autocast disabled and zero host readbacks. Serves as the
canonical mathematical oracle for both block-key compression and scoring + deterministic
``topk_per_row`` selection.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal, overload

import torch

from piper_kernels._rms_norm.validation import Norm, validate_norm_instance

from ._cache import SparseIndexerKeyCache


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _apply_split_half_rope_fp32(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply non-interleaved split-half RoPE on ``x[..., :rope_dim]`` in FP32."""
    rope_dim = cos.shape[-1]
    half = rope_dim // 2
    x_rope = x[..., :rope_dim]
    x1 = x_rope[..., :half]
    x2 = x_rope[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    rotated = x_rope * cos.to(torch.float32) + rot * sin.to(torch.float32)
    if rope_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., rope_dim:]), dim=-1)


@overload
def sparse_indexer_topk_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    block_tokens: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: Literal[False] = False,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def sparse_indexer_topk_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    block_tokens: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: Literal[True],
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


def sparse_indexer_topk_reference(  # noqa: PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None = None,
    block_tokens: int = 1,
    scale: float | None = None,
    is_causal: bool = True,
    window_left: int | None = None,
    window_right: int | None = None,
    query_offset: int | torch.Tensor | None = None,
    num_key_blocks: torch.Tensor | None = None,
    return_open_tail: bool = False,
    key_scales: torch.Tensor | None = None,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Portable FP32 reference for ReLU-sum block scoring + deterministic ``topk_per_row``.

    Matches the exact visibility bounds, short-sequence bypass, open-group tail contract,
    and deterministic tie-breaking (higher score first, smaller block ID on exact tie,
    returned in strictly ascending block ID order padded with ``-1``).
    """
    dev = query.device
    batch, seq_q, _h_idx, head_dim = query.shape
    k_blocks = key.shape[1]
    resolved_scale = (head_dim**-0.5) if scale is None else float(scale)
    eff_right: int | None = 0 if is_causal else window_right

    with _autocast_disabled(dev):
        if query_offset is None:
            q_off = torch.zeros((batch, 1), dtype=torch.int64, device=dev)
        elif isinstance(query_offset, torch.Tensor):
            q_off = query_offset.to(torch.int64).unsqueeze(1)
        else:
            q_off = torch.full((batch, 1), int(query_offset), dtype=torch.int64, device=dev)

        p_q = q_off + torch.arange(seq_q, dtype=torch.int64, device=dev).unsqueeze(0)  # [B, Q]

        if num_key_blocks is None:
            avail = torch.full((batch, 1), k_blocks, dtype=torch.int64, device=dev)
        else:
            avail = num_key_blocks.to(torch.int64).clamp(0, k_blocks).unsqueeze(1)

        if eff_right is not None:
            max_tok = p_q + int(eff_right)
            complete_blocks = torch.where(
                max_tok >= 0,
                torch.div(max_tok + 1, block_tokens, rounding_mode="floor"),
                torch.zeros_like(max_tok),
            )
            b_end = torch.minimum(avail, complete_blocks)
        else:
            max_tok = None
            complete_blocks = avail.expand(batch, seq_q)
            b_end = avail.expand(batch, seq_q)

        if window_left is not None:
            min_tok = p_q - int(window_left)
            raw_b_start = torch.where(
                min_tok > 0,
                torch.div(min_tok, block_tokens, rounding_mode="floor"),
                torch.zeros_like(min_tok),
            )
            b_start = torch.minimum(raw_b_start, b_end)
        else:
            min_tok = None
            b_start = torch.zeros_like(b_end)

        visible = (b_end - b_start).clamp_min(0)
        block_counts = visible.clamp(max=top_k).to(torch.int32)

        tail_starts: torch.Tensor | None = None
        tail_lengths: torch.Tensor | None = None
        if return_open_tail:
            if max_tok is not None:
                raw_tail_start = complete_blocks * block_tokens
                raw_tail_end = (max_tok + 1).clamp_min(0)
                if min_tok is not None:
                    tail_start = torch.maximum(raw_tail_start, min_tok)
                else:
                    tail_start = raw_tail_start
                tail_start = torch.where(max_tok >= 0, tail_start, torch.zeros_like(tail_start))
                tail_len = (raw_tail_end - tail_start).clamp_min(0)
                tail_starts = tail_start.to(torch.int32)
                tail_lengths = tail_len.to(torch.int32)
            else:
                tail_starts = (avail.expand(batch, seq_q) * block_tokens).to(torch.int32)
                tail_lengths = torch.zeros((batch, seq_q), dtype=torch.int32, device=dev)

        if batch == 0 or seq_q == 0 or top_k == 0 or k_blocks == 0:
            block_ids = torch.full((batch, seq_q, top_k), -1, dtype=torch.int32, device=dev)
            if return_open_tail:
                assert tail_starts is not None
                assert tail_lengths is not None
                return block_ids, block_counts, tail_starts, tail_lengths
            return block_ids, block_counts

        # Compute FP32 scores: [B, Q, H, D] x [B, 1, D, K] -> [B, Q, K]
        q_f = query.to(torch.float32)
        if key.dtype is torch.int8:
            if key_scales is None:
                raise ValueError("key_scales is required when key has dtype int8")
            k_f = key.to(torch.float32) * key_scales.to(torch.float32).unsqueeze(-1)
        else:
            k_f = key.to(torch.float32)
        dots = torch.matmul(q_f, k_f.transpose(-1, -2).unsqueeze(1))
        act = torch.relu(dots * resolved_scale)
        if head_weights is not None:
            scores = (act * head_weights.to(torch.float32).unsqueeze(-1)).sum(dim=-2)
        else:
            scores = act.sum(dim=-2)
        # Canonicalize -0.0 to +0.0.
        scores = torch.where(scores == 0.0, torch.zeros_like(scores), scores)

        k_idx = torch.arange(k_blocks, dtype=torch.int64, device=dev).view(1, 1, k_blocks)
        in_vis = (k_idx >= b_start.unsqueeze(-1)) & (k_idx < b_end.unsqueeze(-1))
        masked_scores = scores.masked_fill(~in_vis, -float("inf"))

        k_sel = min(top_k, k_blocks)
        _, sorted_idx = masked_scores.sort(dim=-1, descending=True, stable=True)
        picked = sorted_idx[..., :k_sel]
        # Sort selected valid block IDs ascending per row.
        picked_sorted = picked.sort(dim=-1).values
        if k_sel < top_k:
            pad = torch.full((batch, seq_q, top_k - k_sel), -1, dtype=torch.int64, device=dev)
            picked_sorted = torch.cat((picked_sorted, pad), dim=-1)

        # Short-sequence bypass: when visible <= top_k, emit [b_start, ..., b_end - 1] + -1 pad.
        slot = torch.arange(top_k, dtype=torch.int64, device=dev).view(1, 1, top_k)
        short_ids = torch.where(slot < visible.unsqueeze(-1), b_start.unsqueeze(-1) + slot, -1)
        use_short = (visible <= top_k).unsqueeze(-1)
        block_ids = torch.where(use_short, short_ids, picked_sorted).to(torch.int32)

        if return_open_tail:
            assert tail_starts is not None
            assert tail_lengths is not None
            return block_ids, block_counts, tail_starts, tail_lengths
        return block_ids, block_counts


def update_sparse_indexer_keys_reference_(  # noqa: PLR0912, PLR0915
    raw_keys: torch.Tensor,
    cache: SparseIndexerKeyCache,
    *,
    start_pos: int | torch.Tensor = 0,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Portable FP32 reference for ``mean(block_tokens) -> RMSNorm/LayerNorm -> RoPE`` update."""
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm,
            operator="update_sparse_indexer_keys_reference_",
            allowed_names=("rms", "layer"),
            allow_gate=False,
        )
    )
    dev = raw_keys.device
    batch, seq_len, head_dim = raw_keys.shape
    block_tokens = cache.block_tokens
    max_blocks = cache.max_blocks
    ring_size = cache.tail_ring_size
    num_rope_slots = ring_size // block_tokens if block_tokens > 1 else 0
    has_rope = cos is not None and sin is not None

    with _autocast_disabled(dev):
        if isinstance(start_pos, torch.Tensor):
            pos_vec = start_pos.to(torch.int64).clamp_min(0)
        else:
            pos_vec = torch.full((batch,), max(int(start_pos), 0), dtype=torch.int64, device=dev)

        old_blocks = torch.div(pos_vec, block_tokens, rounding_mode="floor")
        old_tail_len = torch.remainder(pos_vec, block_tokens)
        new_total_tokens = pos_vec + seq_len
        new_total_blocks = torch.div(new_total_tokens, block_tokens, rounding_mode="floor")

        for b in range(batch):
            pos_b = int(pos_vec[b].item())
            ob = int(old_blocks[b].item())
            ot = int(old_tail_len[b].item())
            nb = (ot + seq_len) // block_tokens

            if nb > 0:
                if ot > 0 and cache.tail_keys is not None:
                    group_start = ob * block_tokens
                    tail_idx = [(group_start + i) % ring_size for i in range(ot)]
                    stream_k = torch.cat((cache.tail_keys[b, tail_idx], raw_keys[b]), dim=0)
                else:
                    stream_k = raw_keys[b]
                complete_k = stream_k[: nb * block_tokens].reshape(nb, block_tokens, head_dim)
                # Order: mean raw keys in FP32 -> optional RMSNorm/LayerNorm -> group-start RoPE.
                pooled = complete_k.to(torch.float32).mean(dim=1)

                if resolved_norm is not None:
                    if resolved_norm.name == "layer":
                        mean = pooled.mean(dim=-1, keepdim=True)
                        centered = pooled - mean
                        var = centered.pow(2).mean(dim=-1, keepdim=True)
                        pooled = centered * torch.rsqrt(var + resolved_norm._eps_value)
                    else:
                        var = pooled.pow(2).mean(dim=-1, keepdim=True)
                        pooled = pooled * torch.rsqrt(var + resolved_norm._eps_value)
                    if resolved_norm._weight is not None:
                        pooled = pooled * (
                            resolved_norm._weight_offset_value
                            + resolved_norm._weight.to(torch.float32)
                        )
                    if resolved_norm._bias is not None:
                        pooled = pooled + resolved_norm._bias.to(torch.float32)

                if has_rope:
                    assert cos is not None
                    assert sin is not None
                    cb = 0 if cos.shape[0] == 1 else b
                    cos_list: list[torch.Tensor] = []
                    sin_list: list[torch.Tensor] = []
                    for g in range(nb):
                        if g == 0 and ot > 0:
                            assert cache.tail_cos is not None
                            assert cache.tail_sin is not None
                            rope_slot = ob % num_rope_slots
                            cos_list.append(cache.tail_cos[b, rope_slot])
                            sin_list.append(cache.tail_sin[b, rope_slot])
                        else:
                            raw_idx = g * block_tokens - ot
                            cos_list.append(cos[cb, raw_idx])
                            sin_list.append(sin[cb, raw_idx])
                    g_cos = torch.stack(cos_list, dim=0)
                    g_sin = torch.stack(sin_list, dim=0)
                    pooled = _apply_split_half_rope_fp32(pooled, g_cos, g_sin)

                write_end = min(ob + nb, max_blocks)
                write_cnt = max(0, write_end - ob)
                if write_cnt > 0:
                    vals = pooled[:write_cnt]
                    if cache.dtype is torch.int8:
                        amax = vals.abs().amax(dim=-1)
                        scales = amax / 127.0
                        inv_scales = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
                        scaled = vals * inv_scales.unsqueeze(-1)
                        cache.pooled_keys[b, ob:write_end] = (
                            scaled.round().clamp(-127.0, 127.0).to(torch.int8)
                        )
                        assert cache.key_scales is not None
                        cache.key_scales[b, ob:write_end] = scales
                    else:
                        cache.pooled_keys[b, ob:write_end] = vals.to(cache.dtype)

            if block_tokens > 1 and cache.tail_keys is not None and seq_len > 0:
                write_cnt = min(seq_len, ring_size)
                t_start = seq_len - write_cnt
                cb = 0 if (cos is not None and cos.shape[0] == 1) else b
                for i in range(write_cnt):
                    t = t_start + i
                    p = pos_b + t
                    cache.tail_keys[b, p % ring_size] = raw_keys[b, t]
                    if (
                        has_rope
                        and p % block_tokens == 0
                        and cache.tail_cos is not None
                        and cache.tail_sin is not None
                    ):
                        assert cos is not None
                        assert sin is not None
                        rope_slot = (p // block_tokens) % num_rope_slots
                        cache.tail_cos[b, rope_slot] = cos[cb, t]
                        cache.tail_sin[b, rope_slot] = sin[cb, t]

        return new_total_blocks.clamp(max=max_blocks).to(torch.int32)
