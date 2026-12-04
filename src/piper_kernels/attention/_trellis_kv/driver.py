"""Shared host-side orchestration and backend routing for Trellis V=1 L=11 KV ops."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import triton

from piper_kernels._triton.runtime import device_context

from ._overlap import _SymInt
from ._pool import (
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_SPARSE_BLOCK_TOKENS,
    TRELLIS_KV_STATE_BITS,
    supports_nvidia_trellis_kv,
    supports_rdna4_trellis_kv,
)
from .triton import (
    TRELLIS_KV_CSCALE,
    _live_tail_attn_kernel,
    _prep_query_int8_kernel,
    _rht_uncentered_pack_kernel,
    _split_kv_reduce_unrotate_kernel,
    _v1_traceback_scatter_paged_kernel,
    compute_viterbi_slice_ctas,
    get_v1_l11_codebook_h2,
    scale_mult_for_bpw,
)


@dataclass(frozen=True, slots=True)
class EncoderPlan:
    """Backend-specific Viterbi tuning and forward-kernel launch config."""

    l2_budget_mb: int
    rht_num_warps: int
    traceback_num_warps: int
    is_nvidia: bool
    viterbi_kernel: Any
    viterbi_kwargs: dict[str, object]


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    """Backend-specific decode/prefill schedule, Split-KV policy, and frozen kernel config."""

    block_m: int
    tile_tokens: int
    select_split_k: Callable[[int, int, int], int]
    tail_block_m: int
    tail_block_n: int
    tail_target_ctas: int
    tail_num_warps: int
    tail_num_stages: int | None
    reduce_config: Callable[[bool, int], tuple[int, int]]
    frozen_kernel: Any
    frozen_kwargs: dict[str, object]


EncoderPlanner = Callable[[torch.device, int], EncoderPlan]
AttentionPlanner = Callable[[torch.device, int, int, int | None], AttentionPlan]


def _resolve_encoder_planner(device: torch.device) -> EncoderPlanner:
    if supports_nvidia_trellis_kv(device):
        from ._nvidia.encoder import plan_encoder_nvidia  # noqa: PLC0415

        return plan_encoder_nvidia
    if supports_rdna4_trellis_kv(device):
        from ._amd.encoder import plan_encoder_rdna4  # noqa: PLC0415

        return plan_encoder_rdna4
    raise ValueError(
        f"freeze_trellis_kv_pages_ requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
    )


def _resolve_attention_planner(device: torch.device) -> AttentionPlanner:
    if supports_nvidia_trellis_kv(device):
        from ._nvidia.attention import plan_attention_nvidia  # noqa: PLC0415

        return plan_attention_nvidia
    if supports_rdna4_trellis_kv(device):
        from ._amd.attention import plan_attention_rdna4  # noqa: PLC0415

        return plan_attention_rdna4
    raise ValueError(
        f"trellis_attention_decode requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
    )


def _encode_side(
    raw: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    is_value: bool,
    plan: EncoderPlan,
) -> None:
    num_new_pages, kv_heads, page_tokens, head_dim = raw.shape
    num_pool_pages = bitstreams.shape[0]
    dev = raw.device

    total_tokens = num_new_pages * kv_heads * page_tokens
    l_bits = TRELLIS_KV_STATE_BITS
    m_bits = l_bits - bpw
    cap = 1 << m_bits
    na = 1 << bpw
    wpb = (bpw * head_dim) // 32
    num_ctas = total_tokens // 8
    num_grps64 = (total_tokens + 63) // 64
    scale_mult = scale_mult_for_bpw(bpw)
    slice_ctas = compute_viterbi_slice_ctas(
        num_ctas, head_dim, cap, bpw, l2_budget_mb=plan.l2_budget_mb
    )
    bp_dtype = torch.uint16 if bpw == 2 else torch.uint32
    bp_words = 2 if bpw > 4 else 1
    q0_h2 = get_v1_l11_codebook_h2(dev)

    x_rot_t = torch.empty((num_grps64, head_dim, 64), dtype=torch.float16, device=dev)
    x_rms = torch.zeros((total_tokens,), dtype=torch.float32, device=dev)
    w_pairs = torch.zeros((num_ctas, head_dim + 1, 4), dtype=torch.uint32, device=dev)
    w_pairs_u64 = w_pairs.view(torch.uint64)
    end_j = torch.empty((total_tokens,), dtype=torch.uint16, device=dev)
    bp = torch.empty((slice_ctas, head_dim, cap * bp_words), dtype=bp_dtype, device=dev)

    bs_s0 = bitstreams.stride(0) if num_pool_pages > 1 else 0
    sd_s0 = seeds.stride(0) if num_pool_pages > 1 else 0
    sc_s0 = scales.stride(0) if num_pool_pages > 1 else 0

    with device_context(dev):
        _rht_uncentered_pack_kernel[(num_ctas,)](
            raw,
            page_ids,
            x_rot_t,
            x_rms,
            w_pairs,
            raw.stride(0) if num_new_pages > 1 else 0,
            raw.stride(1) if kv_heads > 1 else 0,
            raw.stride(2),
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            D=head_dim,
            CSCALE_VAL=TRELLIS_KV_CSCALE,
            SCALE_MULT=scale_mult,
            num_warps=plan.rht_num_warps,
        )
        for cta0 in range(0, num_ctas, slice_ctas):
            cur_ctas = min(slice_ctas, num_ctas - cta0)
            cur_grps = (cur_ctas + 7) // 8
            plan.viterbi_kernel[(cur_ctas,)](
                w_pairs_u64,
                q0_h2,
                bp,
                end_j,
                cta0,
                T=head_dim,
                L=l_bits,
                K=bpw,
                CAP=cap,
                NA=na,
                **plan.viterbi_kwargs,
            )
            _v1_traceback_scatter_paged_kernel[(cur_grps,)](
                x_rot_t,
                x_rms,
                bp,
                end_j,
                page_ids,
                bitstreams,
                seeds,
                scales,
                bs_s0,
                sd_s0,
                sc_s0,
                cta0 // 8,
                cur_ctas,
                total_tokens,
                num_pool_pages,
                kv_heads,
                PAGE_TOK=page_tokens,
                T=head_dim,
                L=l_bits,
                K=bpw,
                CAP=cap,
                WPB=wpb,
                INV_SCALE=TRELLIS_KV_INV_CODE_SCALE,
                IS_VALUE=is_value,
                IS_NVIDIA=plan.is_nvidia,
                num_warps=plan.traceback_num_warps,
            )


def freeze_trellis_kv_pages_driver(  # noqa: PLR0913
    key: torch.Tensor,
    value: torch.Tensor,
    page_ids: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    *,
    key_bpw: int,
    value_bpw: int,
    plan_encoder: EncoderPlanner | None = None,
) -> None:
    """Freeze finalized K/V pages into TrellisKVPagePool slots via the active GPU backend."""
    planner = _resolve_encoder_planner(key.device) if plan_encoder is None else plan_encoder
    _encode_side(
        key,
        page_ids,
        key_bitstreams,
        key_seeds,
        key_scale,
        bpw=key_bpw,
        is_value=False,
        plan=planner(key.device, key_bpw),
    )
    _encode_side(
        value,
        page_ids,
        value_bitstreams,
        value_seeds,
        value_scale,
        bpw=value_bpw,
        is_value=True,
        plan=planner(value.device, value_bpw),
    )


def _resolve_decode_windows(
    *,
    has_tail: bool,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
) -> tuple[int, int, int, int]:
    """Return ``(frozen_left, frozen_right, tail_left, tail_right)`` (``-1`` = unbounded)."""
    wl = int(window_left)
    wr = int(window_right)
    if wl >= 0 or wr >= 0:
        eff_wr = 0 if is_causal else wr
        return wl, eff_wr, wl, eff_wr
    if is_causal and has_tail:
        return -1, -1, -1, 0
    return -1, -1, -1, -1


def run_trellis_kv_attention_driver(  # noqa: PLR0913, PLR0915
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    *,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    scale: float,
    is_causal: bool,
    active_pages_hint: _SymInt,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: _SymInt = -1,
    key_bpw: int,
    value_bpw: int,
    plan_attention: AttentionPlanner | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute Trellis V=1 L=11 paged / 4-token sparse attention + live tail via active backend."""
    dev = query.device
    planner = _resolve_attention_planner(dev) if plan_attention is None else plan_attention

    batch, q_heads, seq_q, head_dim = query.shape
    num_pool_pages, kv_heads, page_tokens, _ = key_bitstreams.shape

    final_out = torch.empty((batch, q_heads, seq_q, head_dim), dtype=query.dtype, device=dev)
    final_lse = torch.empty((batch, q_heads, seq_q), dtype=torch.float32, device=dev)
    if batch == 0:
        return final_out, final_lse

    is_sparse = block_indices is not None
    sparse_per_query_routes = bool(is_sparse and num_blocks is not None and num_blocks.ndim == 2)
    sparse_per_head = bool(
        is_sparse
        and block_indices is not None
        and block_indices.ndim == (4 if sparse_per_query_routes else 3)
    )
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    max_blocks = int(block_indices.shape[-1]) if block_indices is not None else 0
    tail_cap = int(tail_key.shape[2]) if tail_key is not None else 0

    has_frozen = (num_pool_pages > 0) and (max_pages > 0) and (not is_sparse or max_blocks > 0)
    has_tail = (
        tail_key is not None and tail_value is not None and tail_len is not None and tail_cap > 0
    )
    has_sinks = sinks is not None

    if not has_frozen and not has_tail:
        final_out.zero_()
        if sinks is not None:
            final_lse.copy_(
                sinks.to(torch.float32).view(1, q_heads, 1).expand(batch, q_heads, seq_q)
            )
        else:
            final_lse.fill_(-float("inf"))
        return final_out, final_lse

    frozen_left, frozen_right, tail_left, tail_right = _resolve_decode_windows(
        has_tail=has_tail,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
    )
    q_off_scalar_int = int(query_offset_scalar)
    has_query_offset = (query_offsets is not None) or (q_off_scalar_int >= 0)
    sparse_left = int(window_left) if (is_sparse and has_query_offset) else -1
    sparse_right = (
        (0 if is_causal else int(window_right)) if (is_sparse and has_query_offset) else -1
    )
    has_sparse_window = (
        is_sparse and has_query_offset and ((sparse_left >= 0) or (sparse_right >= 0))
    )

    gqa = q_heads // kv_heads
    pack_gqa_tail = seq_q < 64
    h_eff_tail = kv_heads if pack_gqa_tail else q_heads
    m_real_tail = (gqa * seq_q) if pack_gqa_tail else seq_q

    use_per_query_frozen = is_sparse and (
        sparse_per_query_routes or (has_sparse_window and seq_q > 1)
    )
    pack_gqa_frozen = True if use_per_query_frozen else pack_gqa_tail
    h_eff_frozen = kv_heads if use_per_query_frozen else h_eff_tail
    m_real_frozen = gqa if use_per_query_frozen else m_real_tail

    plan = planner(dev, head_dim, m_real_frozen, m_real_tail)

    m_pad = 1
    m_pad_per_q = 1
    eff_split_k = 1
    out_rot = final_out
    lse = final_lse

    with device_context(dev):
        if has_frozen:
            tile_tok = plan.tile_tokens
            tile_blks4 = tile_tok // TRELLIS_KV_SPARSE_BLOCK_TOKENS
            if use_per_query_frozen:
                m_blocks_per_q = triton.cdiv(gqa, plan.block_m)
                m_pad_per_q = m_blocks_per_q * plan.block_m
                m_blocks = seq_q * m_blocks_per_q
                m_pad = seq_q * m_pad_per_q
            else:
                m_pad = triton.cdiv(m_real_frozen, plan.block_m) * plan.block_m
                m_blocks = m_pad // plan.block_m

            if is_sparse:
                hint_blks = (
                    max_blocks
                    if active_pages_hint <= 0
                    else min(
                        max_blocks,
                        int(active_pages_hint) * (page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS),
                    )
                )
                total_tiles = max(1, triton.cdiv(hint_blks, tile_blks4))
            else:
                hint_pages = (
                    max_pages if active_pages_hint <= 0 else min(max_pages, int(active_pages_hint))
                )
                if frozen_left >= 0:
                    hint_pages = min(
                        hint_pages,
                        triton.cdiv(seq_q + frozen_left, page_tokens),
                    )
                total_tiles = max(1, triton.cdiv(max(1, hint_pages) * page_tokens, tile_tok))

            base_ctas = batch * h_eff_frozen * m_blocks
            bytes_per_split = batch * h_eff_frozen * m_pad * head_dim * 4
            eff_split_k = plan.select_split_k(base_ctas, total_tiles, bytes_per_split)

            q_int8 = torch.empty(
                (batch, h_eff_frozen, m_pad, head_dim), dtype=torch.int8, device=dev
            )
            q_scale = torch.empty((batch, h_eff_frozen, m_pad), dtype=torch.float32, device=dev)
            out_rot = torch.empty(
                (batch, h_eff_frozen, eff_split_k, m_pad, head_dim), dtype=torch.float32, device=dev
            )
            lse = torch.empty(
                (batch, h_eff_frozen, eff_split_k, m_pad), dtype=torch.float32, device=dev
            )

            _prep_query_int8_kernel[(batch * h_eff_frozen * m_pad,)](
                query,
                q_int8,
                q_scale,
                0 if batch <= 1 else query.stride(0),
                0 if q_heads <= 1 else query.stride(1),
                0 if seq_q <= 1 else query.stride(2),
                q_heads,
                kv_heads,
                seq_q,
                m_pad,
                scale,
                GQA=gqa,
                PACK_GQA=pack_gqa_frozen,
                D=head_dim,
                PACK_PER_QUERY=use_per_query_frozen,
                M_PAD_PER_Q=m_pad_per_q,
                num_warps=1,
            )

            dummy_i32 = num_blocks if is_sparse else num_pages
            assert dummy_i32 is not None
            has_page_table = page_table is not None
            pt_arg = page_table if page_table is not None else dummy_i32
            np_arg = num_pages if num_pages is not None else dummy_i32
            pt_sb = 0 if (page_table is None or batch <= 1) else page_table.stride(0)
            pt_sp = 0 if (page_table is None or max_pages <= 1) else page_table.stride(1)
            bt_arg = block_indices if block_indices is not None else dummy_i32
            nb_arg = num_blocks if num_blocks is not None else dummy_i32
            bt_s0 = 0 if (block_indices is None or batch <= 1) else block_indices.stride(0)
            bt_s1 = (
                0
                if (block_indices is None or not sparse_per_head or kv_heads <= 1)
                else block_indices.stride(1)
            )
            bt_sq = (
                0
                if (block_indices is None or not sparse_per_query_routes or seq_q <= 1)
                else block_indices.stride(2 if sparse_per_head else 1)
            )
            nb_sb = 0 if (num_blocks is None or batch <= 1) else num_blocks.stride(0)
            nb_sq = (
                0
                if (num_blocks is None or not sparse_per_query_routes or seq_q <= 1)
                else num_blocks.stride(1)
            )
            tail_len_arg = tail_len if tail_len is not None else dummy_i32
            has_tail_len = tail_len is not None and tail_cap > 0
            q_offsets_arg = query_offsets if query_offsets is not None else dummy_i32
            q_off_scalar_arg = max(0, q_off_scalar_int)
            eff_frozen_left = sparse_left if is_sparse else frozen_left
            eff_frozen_right = sparse_right if is_sparse else frozen_right

            plan.frozen_kernel[(m_blocks, batch * h_eff_frozen, eff_split_k)](
                q_int8,
                q_scale,
                key_bitstreams,
                key_seeds,
                key_scale,
                value_bitstreams,
                value_seeds,
                value_scale,
                pt_arg,
                np_arg,
                bt_arg,
                nb_arg,
                tail_len_arg,
                q_offsets_arg,
                out_rot,
                lse,
                0 if num_pool_pages <= 1 else key_bitstreams.stride(0),
                0 if num_pool_pages <= 1 else key_seeds.stride(0),
                0 if num_pool_pages <= 1 else key_scale.stride(0),
                0 if num_pool_pages <= 1 else value_bitstreams.stride(0),
                0 if num_pool_pages <= 1 else value_seeds.stride(0),
                0 if num_pool_pages <= 1 else value_scale.stride(0),
                pt_sb,
                pt_sp,
                bt_s0,
                bt_s1,
                bt_sq,
                nb_sb,
                nb_sq,
                seq_q,
                m_pad,
                num_pool_pages,
                max_pages,
                max_blocks,
                tail_cap,
                eff_frozen_left,
                eff_frozen_right,
                q_off_scalar_arg,
                eff_split_k,
                h_eff_frozen,
                GQA=gqa,
                PACK_GQA=pack_gqa_frozen,
                HAS_PAGE_TABLE=has_page_table,
                IS_SPARSE_BLK4=is_sparse,
                SPARSE_PER_HEAD=sparse_per_head,
                SPARSE_PER_QUERY=use_per_query_frozen,
                HAS_Q_OFFSETS=query_offsets is not None,
                HAS_WIN_LEFT=eff_frozen_left >= 0,
                HAS_WIN_RIGHT=eff_frozen_right >= 0,
                HAS_TAIL_LEN=has_tail_len,
                BLOCK_M=plan.block_m,
                HEAD_DIM=head_dim,
                PAGE_TOK=page_tokens,
                K_BPW=key_bpw,
                V_BPW=value_bpw,
                **plan.frozen_kwargs,
            )

        m_pad_tail = 1
        tail_split_k = 1
        tail_out = final_out
        tail_lse = final_lse

        if has_tail:
            assert tail_key is not None
            assert tail_value is not None
            assert tail_len is not None
            block_m_t = plan.tail_block_m
            block_n_t = plan.tail_block_n
            m_pad_tail = triton.cdiv(m_real_tail, block_m_t) * block_m_t
            m_blocks_t = m_pad_tail // block_m_t
            tail_tiles = triton.cdiv(tail_cap, block_n_t)
            base_ctas_t = batch * h_eff_tail * m_blocks_t
            tail_split_k = min(
                max(1, tail_tiles),
                16,
                max(1, triton.cdiv(plan.tail_target_ctas, max(1, base_ctas_t))),
            )
            tail_out = torch.empty(
                (batch, h_eff_tail, tail_split_k, m_pad_tail, head_dim),
                dtype=torch.float32,
                device=dev,
            )
            tail_lse = torch.empty(
                (batch, h_eff_tail, tail_split_k, m_pad_tail), dtype=torch.float32, device=dev
            )
            tail_launch_kwargs: dict[str, object] = {"num_warps": plan.tail_num_warps}
            if plan.tail_num_stages is not None:
                tail_launch_kwargs["num_stages"] = plan.tail_num_stages
            _live_tail_attn_kernel[(m_blocks_t, batch * h_eff_tail, tail_split_k)](
                query,
                tail_key,
                tail_value,
                tail_len,
                tail_out,
                tail_lse,
                0 if batch <= 1 else query.stride(0),
                0 if q_heads <= 1 else query.stride(1),
                0 if seq_q <= 1 else query.stride(2),
                0 if batch <= 1 else tail_key.stride(0),
                0 if kv_heads <= 1 else tail_key.stride(1),
                0 if tail_cap <= 1 else tail_key.stride(2),
                0 if batch <= 1 else tail_value.stride(0),
                0 if kv_heads <= 1 else tail_value.stride(1),
                0 if tail_cap <= 1 else tail_value.stride(2),
                seq_q,
                tail_cap,
                m_pad_tail,
                tail_split_k,
                h_eff_tail,
                scale,
                tail_left,
                tail_right,
                GQA=gqa,
                PACK_GQA=pack_gqa_tail,
                HAS_LEFT=tail_left >= 0,
                HAS_RIGHT=tail_right >= 0,
                BLOCK_M=block_m_t,
                BLOCK_N=block_n_t,
                D=head_dim,
                **tail_launch_kwargs,
            )

        sinks_arg = sinks if sinks is not None else final_lse
        sinks_stride = 0 if (sinks is None or q_heads <= 1) else sinks.stride(0)
        reduce_block_s, reduce_num_warps = plan.reduce_config(has_frozen, eff_split_k)
        _split_kv_reduce_unrotate_kernel[(batch * q_heads * seq_q,)](
            out_rot,
            lse,
            tail_out,
            tail_lse,
            sinks_arg,
            final_out,
            final_lse,
            sinks_stride,
            q_heads,
            kv_heads,
            seq_q,
            m_pad,
            eff_split_k,
            m_pad_tail,
            tail_split_k,
            GQA=gqa,
            PACK_GQA=pack_gqa_tail,
            D=head_dim,
            HAS_FROZEN=has_frozen,
            HAS_TAIL=has_tail,
            HAS_SINKS=has_sinks,
            BLOCK_S=reduce_block_s,
            FROZEN_PER_QUERY=use_per_query_frozen,
            M_PAD_PER_Q=m_pad_per_q,
            num_warps=reduce_num_warps,
        )

    return final_out, final_lse


__all__ = [
    "AttentionPlan",
    "EncoderPlan",
    "_resolve_decode_windows",
    "freeze_trellis_kv_pages_driver",
    "run_trellis_kv_attention_driver",
]
