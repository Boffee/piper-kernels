"""Shared host-side orchestration and backend routing for Trellis V=1 L=11 KV ops."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8.triton import rotate_quantize_input

from ._overlap import _SymInt
from ._pool import (
    TRELLIS_KV_SPARSE_BLOCK_TOKENS,
    supports_nvidia_trellis_kv,
    supports_rdna4_trellis_kv,
)
from .triton import (
    TRELLIS_KV_CSCALE,
    _build_sparse_block_union_kernel,
    _live_tail_attn_kernel,
    _prep_query_int8_kernel,
    _quantize_convrot_groups_kernel,
    _quantize_convrot_stride64_kernel,
    _rht_uncentered_pack_kernel,
    _split_kv_reduce_stage1_kernel,
    _split_kv_reduce_unrotate_kernel,
    get_v1_l11_codebook_h2,
    scale_mult_for_bpw,
)


@dataclass(frozen=True, slots=True)
class _SparseRouteBuffers:
    """Bundled sparse block/mask/count tensors and strides for primary or fallback launches."""

    bt: torch.Tensor
    nb: torch.Tensor
    union_mask: torch.Tensor
    union_cnt: torch.Tensor
    bt_s0: int
    bt_s1: int
    bt_sq: int
    nb_sb: int
    nb_sh: int
    nb_sq: int
    max_blocks: int


def _stride_if(tensor: torch.Tensor | None, dim: int, active: bool) -> int:
    return tensor.stride(dim) if (tensor is not None and active) else 0


@dataclass(frozen=True, slots=True)
class EncoderPlan:
    """Backend-specific Viterbi tuning and fused encoder launcher."""

    rht_num_warps: int
    run_fused: Callable[..., None]


@dataclass(frozen=True, slots=True)
class SparseUnionHashConfig:
    """Optional backend-specific LDS/SMEM hash-table sparse block union kernel config."""

    kernel: Any
    max_ucap: int
    max_dups: int
    kwargs: dict[str, object] | Callable[[int], dict[str, object]]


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
    tail_num_stages: int
    frozen_kernel: Any
    frozen_kwargs: dict[str, object]
    sparse_union_hash: SparseUnionHashConfig | None = None
    reduce_block_s32_warps: int = 4
    reduce_stage1_max_rows: int = 0
    supports_decode_pdl: bool = False
    fused_tail_max_cap_m1: int = 16
    reduce_last_cta_max_tokens: int = 0


def _select_reduce_config(
    has_frozen: bool,
    eff_split_k: int,
    *,
    block_s32_warps: int,
    use_fused_convrot: bool = False,
) -> tuple[int, int]:
    """Select ``(BLOCK_S, num_warps)`` for ``_split_kv_reduce_unrotate_kernel``."""
    if (not has_frozen) or eff_split_k <= 4:
        return 4, 4 if use_fused_convrot else 1
    if eff_split_k > 16:
        return 32, block_s32_warps
    if eff_split_k > 8:
        return 16, block_s32_warps
    return 8, 4 if use_fused_convrot else 2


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


def _select_sparse_union_schedule(
    device: torch.device,
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
) -> tuple[int, int, int] | None:
    """Resolve ``(group_q, block_m, max_union_ratio)`` via the active backend's policy."""
    if supports_nvidia_trellis_kv(device):
        from ._nvidia.policy import select_sparse_union_schedule  # noqa: PLC0415
    elif supports_rdna4_trellis_kv(device):
        from ._amd.policy import select_sparse_union_schedule  # noqa: PLC0415
    else:
        return None
    return select_sparse_union_schedule(
        AcceleratorTarget.from_device(device),
        head_dim=head_dim,
        gqa=gqa,
        seq_q=seq_q,
        max_blocks=max_blocks,
        per_query=per_query,
    )


def _encode_pages(
    raw: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    is_value: bool,
    plan: EncoderPlan,
    raw_v: torch.Tensor | None = None,
    bitstreams_v: torch.Tensor | None = None,
    scales_v: torch.Tensor | None = None,
) -> None:
    fuse_kv = raw_v is not None
    num_new_pages, page_tokens, kv_heads, head_dim = raw.shape
    num_pool_pages = bitstreams.shape[0]
    dev = raw.device

    total_tokens = num_new_pages * kv_heads * page_tokens
    num_ctas = triton.cdiv(total_tokens, 8)
    padded_tokens = num_ctas * 8
    num_grps64 = (total_tokens + 63) // 64
    scale_mult = scale_mult_for_bpw(bpw)
    q0_h2 = get_v1_l11_codebook_h2(dev)

    prefix = (2,) if fuse_kv else ()
    x_rot_t = torch.empty((*prefix, num_grps64, head_dim, 64), dtype=torch.float16, device=dev)
    x_rms = torch.empty((*prefix, padded_tokens), dtype=torch.float32, device=dev)
    w_pairs = torch.empty((*prefix, num_ctas, head_dim, 4), dtype=torch.uint32, device=dev)
    w_pairs_u64 = w_pairs.view(torch.uint64)

    bs_s0 = _stride_if(bitstreams, 0, num_pool_pages > 1)
    sc_s0 = _stride_if(scales, 0, num_pool_pages > 1)
    v_bs_s0 = _stride_if(bitstreams_v, 0, fuse_kv and num_pool_pages > 1)
    v_sc_s0 = _stride_if(scales_v, 0, fuse_kv and num_pool_pages > 1)
    raw_v_arg = raw_v if raw_v is not None else raw

    with device_context(dev):
        _rht_uncentered_pack_kernel[((2 if fuse_kv else 1) * num_ctas,)](
            raw,
            raw_v_arg,
            page_ids,
            x_rot_t,
            x_rms,
            w_pairs,
            _stride_if(raw, 0, num_new_pages > 1),
            _stride_if(raw, 2, kv_heads > 1),
            raw.stride(1),
            _stride_if(raw_v, 0, fuse_kv and num_new_pages > 1),
            _stride_if(raw_v, 2, fuse_kv and kv_heads > 1),
            raw_v.stride(1) if raw_v is not None else 0,
            x_rot_t.stride(0) if fuse_kv else 0,
            x_rms.stride(0) if fuse_kv else 0,
            w_pairs.stride(0) if fuse_kv else 0,
            num_ctas,
            total_tokens,
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            D=head_dim,
            CSCALE_VAL=TRELLIS_KV_CSCALE,
            SCALE_MULT=scale_mult,
            FUSE_KV=fuse_kv,
            num_warps=plan.rht_num_warps,
        )
        plan.run_fused(
            w_pairs_u64=w_pairs_u64,
            q0_h2=q0_h2,
            x_rot_t=x_rot_t,
            x_rms=x_rms,
            page_ids=page_ids,
            bitstreams=bitstreams,
            scales=scales,
            bs_s0=bs_s0,
            sc_s0=sc_s0,
            num_groups=num_ctas,
            total_tokens=total_tokens,
            num_pool_pages=num_pool_pages,
            kv_heads=kv_heads,
            page_tokens=page_tokens,
            head_dim=head_dim,
            is_value=is_value,
            v_bitstreams=bitstreams_v,
            v_scales=scales_v,
            v_bs_s0=v_bs_s0,
            v_sc_s0=v_sc_s0,
        )


def freeze_trellis_kv_pages_driver(
    key: torch.Tensor,
    value: torch.Tensor,
    page_ids: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    *,
    key_bpw: int,
    value_bpw: int,
    plan_encoder: EncoderPlanner | None = None,
) -> None:
    """Freeze finalized K/V pages into TrellisKVPagePool slots via the active GPU backend."""
    planner = _resolve_encoder_planner(key.device) if plan_encoder is None else plan_encoder
    if key_bpw == value_bpw:
        _encode_pages(
            key,
            page_ids,
            key_bitstreams,
            key_scale,
            bpw=key_bpw,
            is_value=False,
            plan=planner(key.device, key_bpw),
            raw_v=value,
            bitstreams_v=value_bitstreams,
            scales_v=value_scale,
        )
        return
    _encode_pages(
        key,
        page_ids,
        key_bitstreams,
        key_scale,
        bpw=key_bpw,
        is_value=False,
        plan=planner(key.device, key_bpw),
    )
    _encode_pages(
        value,
        page_ids,
        value_bitstreams,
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


def _build_sparse_union_buffers(  # noqa: PLR0913
    *,
    dev: torch.device,
    batch: int,
    kv_heads: int,
    seq_q: int,
    max_valid_blk: int,
    frozen_group_q: int,
    n_union_groups: int,
    u_cap: int,
    sparse_per_head: bool,
    sparse_per_query: bool,
    orig: _SparseRouteBuffers,
    q_offsets_arg: torch.Tensor,
    win_left: int,
    win_right: int,
    q_offset_scalar: int,
    has_q_offsets: bool,
    np_arg: torch.Tensor,
    max_pages: int,
    blks4_per_page: int,
    has_frozen_page_cap: bool,
    plan: AttentionPlan,
    use_hash_union: bool = False,
) -> _SparseRouteBuffers:
    """Build exact duplicate-preserving block unions and packed per-token query+window bitmasks."""
    u_shape = (
        (batch, kv_heads, n_union_groups, u_cap)
        if sparse_per_head
        else (batch, n_union_groups, u_cap)
    )
    c_shape = (batch, kv_heads, n_union_groups) if sparse_per_head else (batch, n_union_groups)
    mask_words = 4 if frozen_group_q > 16 else 2
    u_blk = torch.empty(u_shape, dtype=torch.int32, device=dev)
    u_mask = torch.empty((*u_shape, mask_words), dtype=torch.int32, device=dev)
    u_cnt = torch.empty(c_shape, dtype=torch.int32, device=dev)
    union_bh = (batch * kv_heads) if sparse_per_head else batch
    hash_cfg = plan.sparse_union_hash
    common_args = (
        orig.bt,
        orig.nb,
        q_offsets_arg,
        u_blk,
        u_mask,
        u_cnt,
        orig.bt_s0,
        orig.bt_s1,
        orig.bt_sq,
        orig.nb_sb,
        orig.nb_sq,
        seq_q,
        orig.max_blocks,
        max_valid_blk,
        u_cap,
        win_left,
        win_right,
        q_offset_scalar,
        np_arg,
        max_pages,
    )
    common_kwargs = {
        "G_Q": frozen_group_q,
        "SPARSE_PER_HEAD": sparse_per_head,
        "H_KV": kv_heads,
        "HAS_Q_OFFSETS": has_q_offsets,
        "HAS_WIN_LEFT": win_left >= 0,
        "HAS_WIN_RIGHT": win_right >= 0,
        "BLKS4_PER_PAGE": blks4_per_page if has_frozen_page_cap else 16,
        "HAS_FROZEN_PAGE_CAP": has_frozen_page_cap,
    }
    with device_context(dev):
        if use_hash_union and hash_cfg is not None:
            hash_kwargs = hash_cfg.kwargs(u_cap) if callable(hash_cfg.kwargs) else hash_cfg.kwargs
            hash_cfg.kernel[(n_union_groups, union_bh)](
                *common_args,
                MASK_WORDS=mask_words,
                **common_kwargs,
                **hash_kwargs,
            )
        else:
            raw_items = (frozen_group_q * orig.max_blocks) if sparse_per_query else orig.max_blocks
            n_pad_u = max(32, triton.next_power_of_2(raw_items))
            max_nw = 8 if supports_rdna4_trellis_kv(dev) else 16
            union_nw = min(max_nw, max(4, n_pad_u // 256))
            _build_sparse_block_union_kernel[(n_union_groups, union_bh)](
                *common_args,
                N_PAD=n_pad_u,
                SPARSE_PER_QUERY=sparse_per_query,
                **common_kwargs,
                num_warps=union_nw,
            )
    g_dim = 2 if sparse_per_head else 1
    return _SparseRouteBuffers(
        bt=u_blk,
        nb=u_cnt,
        union_mask=u_mask,
        union_cnt=u_cnt,
        bt_s0=_stride_if(u_blk, 0, batch > 1),
        bt_s1=_stride_if(u_blk, 1, sparse_per_head and kv_heads > 1),
        bt_sq=_stride_if(u_blk, g_dim, n_union_groups > 1),
        nb_sb=_stride_if(u_cnt, 0, batch > 1),
        nb_sh=_stride_if(u_cnt, 1, sparse_per_head and kv_heads > 1),
        nb_sq=_stride_if(u_cnt, g_dim, n_union_groups > 1),
        max_blocks=u_cap,
    )


def _alloc_sparse_tail_mask(
    *,
    dev: torch.device,
    batch: int,
    seq_q: int,
    kv_heads: int,
    tail_cap: int,
    per_query: bool,
    per_head: bool,
) -> tuple[torch.Tensor, int, int, int, int, int]:
    """Allocate sparse live-tail bitmask buffer and return ``(buf, sb, sh, sq, words, ctas)``."""
    mask_words = triton.cdiv(tail_cap // TRELLIS_KV_SPARSE_BLOCK_TOKENS, 32)
    tm_q = seq_q if per_query else 1
    tm_h = kv_heads if per_head else 1
    tail_mask_buf = torch.empty((batch, tm_q, tm_h, mask_words), dtype=torch.int32, device=dev)
    tm_sb = _stride_if(tail_mask_buf, 0, batch > 1)
    tm_sq = _stride_if(tail_mask_buf, 1, per_query and seq_q > 1)
    tm_sh = _stride_if(tail_mask_buf, 2, per_head and kv_heads > 1)
    return tail_mask_buf, tm_sb, tm_sh, tm_sq, mask_words, mask_words * batch * tm_q * tm_h


def _launch_parallel_convrot_quantize(
    *,
    rot_buf: torch.Tensor,
    grp_amax: torch.Tensor,
    convrot_input_scale: torch.Tensor | None,
    final_out: torch.Tensor,
    final_qscale: torch.Tensor,
    total_tokens: int,
    q_heads: int,
    head_dim: int,
    needs_stride64: bool,
    target: AcceleratorTarget,
) -> None:
    """Launch parallel ConvRot INT8 quantization after per-head H4 reduce."""
    pdl = target.supports_pdl
    pdl_launch: dict[str, object] = {"launch_pdl": True} if pdl else {}
    with device_context(rot_buf.device):
        if needs_stride64:
            static_scale_arg = (
                convrot_input_scale if convrot_input_scale is not None else final_qscale
            )
            num_groups = q_heads // 2
            num_groups_pad = triton.next_power_of_2(num_groups)
            _quantize_convrot_stride64_kernel[(total_tokens,)](
                rot_buf,
                static_scale_arg,
                final_out,
                final_qscale,
                num_groups,
                NUM_GROUPS_PAD=num_groups_pad,
                HAS_STATIC_SCALE=convrot_input_scale is not None,
                ACCEL_BACKEND=target.backend,
                RECIP_SCALE=target.is_amd_hip,
                PDL_WAIT=pdl,
                PDL_LAUNCH_DEPENDENTS=pdl,
                PDL_MAX_GRID_X=8,
                num_warps=min(8, max(2, num_groups_pad // 2)),
                **lds_only_fence_options(target.is_amd_hip),
                **pdl_launch,
            )
            return
        _quantize_convrot_groups_kernel[(total_tokens * q_heads,)](
            rot_buf,
            grp_amax,
            final_out,
            final_qscale,
            q_heads,
            NUM_HEADS_PAD=triton.next_power_of_2(q_heads),
            D=head_dim,
            ACCEL_BACKEND=target.backend,
            RECIP_SCALE=target.is_amd_hip,
            PDL_WAIT=pdl,
            PDL_LAUNCH_DEPENDENTS=pdl,
            PDL_MAX_GRID_X=8 * q_heads,
            num_warps=1,
            **pdl_launch,
        )


def run_trellis_kv_attention_driver(  # noqa: C901, PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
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
    attn_gate: torch.Tensor | None = None,
    scale: float,
    is_causal: bool,
    active_pages_hint: _SymInt,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: _SymInt = -1,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    key_bpw: int,
    value_bpw: int,
    plan_attention: AttentionPlanner | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Trellis V=1 L=11 paged / 4-token sparse attention + live tail via active backend."""
    dev = query.device
    planner = _resolve_attention_planner(dev) if plan_attention is None else plan_attention

    batch, seq_q, q_heads, head_dim = query.shape
    num_pool_pages, kv_heads, page_tokens, _ = key_bitstreams.shape
    is_convrot = convrot_group_size > 0
    in_features = q_heads * head_dim

    final_lse = torch.empty((batch, seq_q, q_heads), dtype=torch.float32, device=dev)
    if is_convrot:
        final_out = torch.empty((batch, seq_q, in_features), dtype=torch.int8, device=dev)
        final_qscale = torch.empty((batch, seq_q), dtype=torch.float32, device=dev)
    else:
        final_out = torch.empty((batch, seq_q, q_heads, head_dim), dtype=query.dtype, device=dev)
        final_qscale = torch.empty((0,), dtype=torch.float32, device=dev)
    if batch == 0:
        return final_out, final_lse, final_qscale

    is_sparse = block_indices is not None
    sparse_per_query_routes = bool(is_sparse and num_blocks is not None and num_blocks.ndim == 2)
    sparse_per_head = bool(
        is_sparse
        and block_indices is not None
        and block_indices.ndim == (4 if sparse_per_query_routes else 3)
    )
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    max_blocks = int(block_indices.shape[-1]) if block_indices is not None else 0
    tail_cap = int(tail_key.shape[1]) if tail_key is not None else 0

    has_frozen = (num_pool_pages > 0) and (max_pages > 0) and (not is_sparse or max_blocks > 0)
    has_tail = (
        tail_key is not None and tail_value is not None and tail_len is not None and tail_cap > 0
    )
    has_sinks = sinks is not None

    if not has_frozen and not has_tail:
        final_out.zero_()
        if is_convrot:
            if convrot_input_scale is not None:
                final_qscale.copy_(
                    convrot_input_scale.to(torch.float32).reshape(1, 1).expand(batch, seq_q)
                )
            else:
                final_qscale.zero_()
        if sinks is not None:
            final_lse.copy_(
                sinks.to(torch.float32).view(1, 1, q_heads).expand(batch, seq_q, q_heads)
            )
        else:
            final_lse.fill_(-float("inf"))
        return final_out, final_lse, final_qscale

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

    blks4_per_page = page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS
    max_valid_blk = (max_pages if page_table is not None else num_pool_pages) * blks4_per_page
    wants_union = (
        has_frozen
        and plan_attention is None
        and 0 < max_valid_blk <= (1 << 27)
        and (sparse_per_query_routes or (has_sparse_window and seq_q > 1))
    )
    union_cfg = (
        _select_sparse_union_schedule(
            dev,
            head_dim=head_dim,
            gqa=gqa,
            seq_q=seq_q,
            max_blocks=max_blocks,
            per_query=sparse_per_query_routes,
        )
        if wants_union
        else None
    )
    use_sparse_union = union_cfg is not None

    use_per_query_frozen = is_sparse and (
        sparse_per_query_routes or (has_sparse_window and seq_q > 1)
    )
    pack_gqa_frozen = True if use_per_query_frozen else pack_gqa_tail
    h_eff_frozen = kv_heads if use_per_query_frozen else h_eff_tail
    m_real_frozen = (
        union_cfg[1] if union_cfg is not None else (gqa if use_per_query_frozen else m_real_tail)
    )

    plan = planner(dev, head_dim, m_real_frozen, m_real_tail)
    target = AcceleratorTarget.from_device(dev)
    max_fused_tail_cap = plan.fused_tail_max_cap_m1 if seq_q == 1 else 16
    use_fused_small_tail = has_tail and (seq_q <= 8) and (tail_cap <= max_fused_tail_cap)
    launch_separate_tail = has_tail and (not use_fused_small_tail)

    m_pad = 1
    m_out = 1
    m_pad_per_q = 1
    m_out_per_q = 1
    frozen_group_q = 1
    eff_split_k = 1
    out_rot = final_out
    lse = final_lse
    use_decode_pdl = False
    needs_stage1 = False
    decode_pdl_to_reduce = False

    dummy_i32 = (
        num_blocks if num_blocks is not None else (num_pages if num_pages is not None else tail_len)
    )
    assert dummy_i32 is not None
    np_arg = num_pages if num_pages is not None else dummy_i32
    orig_route = _SparseRouteBuffers(
        bt=block_indices if block_indices is not None else dummy_i32,
        nb=num_blocks if num_blocks is not None else dummy_i32,
        union_mask=dummy_i32,
        union_cnt=dummy_i32,
        bt_s0=_stride_if(block_indices, 0, batch > 1),
        bt_s1=_stride_if(
            block_indices,
            2 if sparse_per_query_routes else 1,
            sparse_per_head and kv_heads > 1,
        ),
        bt_sq=_stride_if(
            block_indices,
            1,
            sparse_per_query_routes and seq_q > 1,
        ),
        nb_sb=_stride_if(num_blocks, 0, batch > 1),
        nb_sh=0,
        nb_sq=_stride_if(num_blocks, 1, sparse_per_query_routes and seq_q > 1),
        max_blocks=max_blocks,
    )

    has_frozen_page_cap = is_sparse and (num_pages is not None)
    with device_context(dev):
        use_sparse_tail_mask = (
            has_tail and is_sparse and (tail_cap >= TRELLIS_KV_SPARSE_BLOCK_TOKENS)
        )
        tail_mask_per_query = use_sparse_tail_mask and sparse_per_query_routes and (seq_q > 1)
        tail_mask_per_head = use_sparse_tail_mask and sparse_per_head
        tail_mask_arg, tm_sb, tm_sh, tm_sq, tail_mask_words, tail_mask_ctas = (
            _alloc_sparse_tail_mask(
                dev=dev,
                batch=batch,
                seq_q=seq_q,
                kv_heads=kv_heads,
                tail_cap=tail_cap,
                per_query=tail_mask_per_query,
                per_head=tail_mask_per_head,
            )
            if use_sparse_tail_mask
            else (dummy_i32, 0, 0, 0, 0, 0)
        )

        total_tokens = batch * seq_q
        total_rows = total_tokens * q_heads
        use_fused_convrot = is_convrot and (
            (convrot_group_size <= head_dim) or (in_features <= 4096)
        )
        needs_stride64 = use_fused_convrot and (convrot_group_size == 256) and (head_dim == 128)
        needs_rot_buf = use_fused_convrot and ((convrot_input_scale is None) or needs_stride64)
        use_last_cta_quant = needs_rot_buf and (total_tokens <= plan.reduce_last_cta_max_tokens)
        use_parallel_quant = needs_rot_buf and (not use_last_cta_quant)
        zero_done_in_prep = use_last_cta_quant and (has_frozen or use_sparse_tail_mask)
        if zero_done_in_prep:
            done_cnt = torch.empty((total_tokens,), dtype=torch.int32, device=dev)
        elif use_last_cta_quant:
            done_cnt = torch.zeros((total_tokens,), dtype=torch.int32, device=dev)
        else:
            done_cnt = dummy_i32

        def _launch_prep_and_tail(
            q_in: torch.Tensor,
            qi8: torch.Tensor,
            qsc: torch.Tensor,
            q_ctas: int,
            pdl: bool,
        ) -> None:
            _prep_query_int8_kernel[(q_ctas + tail_mask_ctas,)](
                q_in,
                qi8,
                qsc,
                _stride_if(q_in, 0, has_frozen and batch > 1),
                _stride_if(q_in, 2, has_frozen and q_heads > 1),
                _stride_if(q_in, 1, has_frozen and seq_q > 1),
                q_heads,
                kv_heads,
                seq_q,
                m_pad,
                scale,
                q_ctas,
                np_arg,
                orig_route.bt,
                orig_route.nb,
                tail_mask_arg,
                orig_route.bt_s0,
                orig_route.bt_s1,
                orig_route.bt_sq,
                orig_route.nb_sb,
                orig_route.nb_sq,
                max_pages,
                orig_route.max_blocks,
                tail_mask_words,
                GQA=gqa,
                PACK_GQA=has_frozen and pack_gqa_frozen,
                D=head_dim,
                PACK_PER_QUERY=has_frozen and use_per_query_frozen,
                M_PAD_PER_Q=m_pad_per_q,
                FROZEN_GROUP_Q=frozen_group_q,
                PDL_LAUNCH_DEPENDENTS=pdl,
                PDL_MAX_GRID_X=256,
                HAS_Q_PREP=has_frozen,
                HAS_TAIL_MASK=use_sparse_tail_mask,
                SPARSE_PER_HEAD=tail_mask_per_head,
                SPARSE_PER_QUERY=tail_mask_per_query,
                BLKS4_PER_PAGE=blks4_per_page,
                done_cnt_ptr=done_cnt,
                total_tokens=total_tokens,
                ZERO_DONE_CNT=zero_done_in_prep,
                num_warps=1,
            )

        if has_frozen:
            tile_tok = plan.tile_tokens
            tile_blks4 = tile_tok // TRELLIS_KV_SPARSE_BLOCK_TOKENS
            u_cap = max_blocks
            n_union_groups = 1
            needs_fallback = False
            use_hash_union = False
            fallback_plan: AttentionPlan | None = None
            use_compact_m_out = (plan.block_m == 16) and (not use_sparse_union)
            if union_cfg is not None:
                frozen_group_q, _union_bm, max_union_ratio = union_cfg
                n_union_groups = triton.cdiv(seq_q, frozen_group_q)
                u_cap = min(frozen_group_q * max_blocks, max_union_ratio * max_blocks)
                hash_cfg = plan.sparse_union_hash
                use_hash_union = bool(
                    sparse_per_query_routes and hash_cfg is not None and u_cap <= hash_cfg.max_ucap
                )
                needs_fallback = sparse_per_query_routes and (
                    (u_cap < (frozen_group_q * max_blocks))
                    or (use_hash_union and hash_cfg is not None and max_blocks > hash_cfg.max_dups)
                )
                if needs_fallback:
                    fallback_plan = planner(dev, head_dim, gqa, m_real_tail)
                m_pad_per_q = plan.block_m
                m_out_per_q = m_pad_per_q
                m_blocks = n_union_groups
                # Trailing 16 guard rows keep MODE 0 fallback's 16-row Q loads strictly in-bounds.
                m_pad = n_union_groups * plan.block_m + (16 if needs_fallback else 0)
                m_out = m_pad
            elif use_per_query_frozen:
                m_blocks_per_q = triton.cdiv(gqa, plan.block_m)
                m_pad_per_q = m_blocks_per_q * plan.block_m
                m_out_per_q = gqa if use_compact_m_out else m_pad_per_q
                m_blocks = seq_q * m_blocks_per_q
                m_pad = seq_q * m_pad_per_q
                m_out = seq_q * m_out_per_q
            else:
                m_pad = triton.cdiv(m_real_frozen, plan.block_m) * plan.block_m
                m_out = m_real_frozen if use_compact_m_out else m_pad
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
                est_blks = (
                    min(u_cap, max(hint_blks, hint_blks + (hint_blks // 2)))
                    if (use_sparse_union and sparse_per_query_routes)
                    else hint_blks
                )
                total_tiles = max(1, triton.cdiv(est_blks, tile_blks4))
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
            bytes_per_split = batch * h_eff_frozen * m_out * head_dim * 4
            eff_split_k = plan.select_split_k(base_ctas, total_tiles, bytes_per_split)

            q_int8 = torch.empty(
                (batch, h_eff_frozen, m_pad, head_dim), dtype=torch.int8, device=dev
            )
            q_scale = torch.empty((batch, h_eff_frozen, m_pad), dtype=torch.float32, device=dev)
            out_rot = torch.empty(
                (batch, h_eff_frozen, eff_split_k, m_out, head_dim), dtype=torch.float32, device=dev
            )
            lse = torch.empty(
                (batch, h_eff_frozen, eff_split_k, m_out), dtype=torch.float32, device=dev
            )

            use_decode_pdl = (
                plan.supports_decode_pdl and (not use_sparse_union) and (not needs_fallback)
            )
            needs_stage1 = eff_split_k > 64 and total_rows <= plan.reduce_stage1_max_rows
            decode_pdl_to_reduce = (
                use_decode_pdl and (not launch_separate_tail) and (not needs_stage1)
            )
            _launch_prep_and_tail(
                query, q_int8, q_scale, batch * h_eff_frozen * m_pad, use_decode_pdl
            )

            has_page_table = page_table is not None
            pt_arg = page_table if page_table is not None else dummy_i32
            pt_sb = _stride_if(page_table, 0, batch > 1)
            pt_sp = _stride_if(page_table, 1, max_pages > 1)
            tail_len_arg = tail_len if tail_len is not None else dummy_i32
            has_tail_len = tail_len is not None and tail_cap > 0
            q_offsets_arg = query_offsets if query_offsets is not None else dummy_i32
            q_off_scalar_arg = max(0, q_off_scalar_int)
            eff_frozen_left = sparse_left if is_sparse else frozen_left
            eff_frozen_right = sparse_right if is_sparse else frozen_right

            active_route = orig_route
            if use_sparse_union:
                active_route = _build_sparse_union_buffers(
                    dev=dev,
                    batch=batch,
                    kv_heads=kv_heads,
                    seq_q=seq_q,
                    max_valid_blk=max_valid_blk,
                    frozen_group_q=frozen_group_q,
                    n_union_groups=n_union_groups,
                    u_cap=u_cap,
                    sparse_per_head=sparse_per_head,
                    sparse_per_query=sparse_per_query_routes,
                    orig=orig_route,
                    q_offsets_arg=q_offsets_arg,
                    win_left=eff_frozen_left,
                    win_right=eff_frozen_right,
                    q_offset_scalar=q_off_scalar_arg,
                    has_q_offsets=query_offsets is not None,
                    np_arg=np_arg,
                    max_pages=max_pages,
                    blks4_per_page=blks4_per_page,
                    has_frozen_page_cap=has_frozen_page_cap,
                    plan=plan,
                    use_hash_union=use_hash_union,
                )

            k_bs_s0 = _stride_if(key_bitstreams, 0, num_pool_pages > 1)
            k_sc_s0 = _stride_if(key_scale, 0, num_pool_pages > 1)
            v_bs_s0 = _stride_if(value_bitstreams, 0, num_pool_pages > 1)
            v_sc_s0 = _stride_if(value_scale, 0, num_pool_pages > 1)

            passes: list[tuple[AttentionPlan, bool]] = [(plan, False)]
            if needs_fallback:
                assert fallback_plan is not None
                passes.append((fallback_plan, True))

            for run_plan, is_fb in passes:
                use_u = use_sparse_union and (not is_fb)
                route = orig_route if is_fb else active_route
                pdl_frozen_kwargs: dict[str, object] = (
                    {
                        "PDL_WAIT": True,
                        "PDL_LAUNCH_DEPENDENTS": launch_separate_tail or decode_pdl_to_reduce,
                        "launch_pdl": True,
                    }
                    if (use_decode_pdl and not is_fb)
                    else {}
                )
                run_plan.frozen_kernel[
                    (seq_q if is_fb else m_blocks, batch * h_eff_frozen, eff_split_k)
                ](
                    q_int8,
                    q_scale,
                    key_bitstreams,
                    key_scale,
                    value_bitstreams,
                    value_scale,
                    pt_arg,
                    np_arg,
                    route.bt,
                    route.nb,
                    tail_len_arg,
                    q_offsets_arg,
                    active_route.union_mask if use_u else dummy_i32,
                    active_route.union_cnt if is_fb else dummy_i32,
                    out_rot,
                    lse,
                    k_bs_s0,
                    k_sc_s0,
                    v_bs_s0,
                    v_sc_s0,
                    pt_sb,
                    pt_sp,
                    route.bt_s0,
                    route.bt_s1,
                    route.bt_sq,
                    route.nb_sb,
                    route.nb_sh,
                    route.nb_sq,
                    seq_q,
                    m_pad,
                    num_pool_pages,
                    max_pages,
                    route.max_blocks,
                    tail_cap,
                    eff_frozen_left,
                    eff_frozen_right,
                    q_off_scalar_arg,
                    eff_split_k,
                    h_eff_frozen,
                    n_union_groups,
                    GQA=gqa,
                    PACK_GQA=True if is_fb else pack_gqa_frozen,
                    HAS_PAGE_TABLE=has_page_table,
                    IS_SPARSE_BLK4=True if is_fb else is_sparse,
                    SPARSE_PER_HEAD=sparse_per_head,
                    SPARSE_PER_QUERY=True if is_fb else use_per_query_frozen,
                    HAS_Q_OFFSETS=(not use_u) and (query_offsets is not None),
                    HAS_WIN_LEFT=(not use_u) and (eff_frozen_left >= 0),
                    HAS_WIN_RIGHT=(not use_u) and (eff_frozen_right >= 0),
                    HAS_TAIL_LEN=has_tail_len,
                    BLOCK_M=run_plan.block_m,
                    HEAD_DIM=head_dim,
                    PAGE_TOK=page_tokens,
                    K_BPW=key_bpw,
                    V_BPW=value_bpw,
                    HAS_UNION_MASK=use_u,
                    SPARSE_GROUP_Q=frozen_group_q,
                    IS_FALLBACK_M0=is_fb,
                    FALLBACK_M_PAD=plan.block_m if is_fb else 1,
                    HAS_FROZEN_PAGE_CAP=has_frozen_page_cap,
                    **pdl_frozen_kwargs,
                    **run_plan.frozen_kwargs,
                )
        elif use_sparse_tail_mask:
            _launch_prep_and_tail(dummy_i32, dummy_i32, dummy_i32, 0, False)

        m_pad_tail = 1
        tail_split_k = 1
        tail_out = final_out
        tail_lse = final_lse

        if launch_separate_tail:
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
            if use_sparse_tail_mask:
                tail_split_k = max(tail_split_k, triton.cdiv(tail_tiles, 128 // block_n_t))
            tail_out = torch.empty(
                (batch, h_eff_tail, tail_split_k, m_pad_tail, head_dim),
                dtype=torch.float32,
                device=dev,
            )
            tail_lse = torch.empty(
                (batch, h_eff_tail, tail_split_k, m_pad_tail), dtype=torch.float32, device=dev
            )
            _live_tail_attn_kernel[(m_blocks_t, batch * h_eff_tail, tail_split_k)](
                query,
                tail_key,
                tail_value,
                tail_len,
                tail_out,
                tail_lse,
                _stride_if(query, 0, batch > 1),
                _stride_if(query, 2, q_heads > 1),
                _stride_if(query, 1, seq_q > 1),
                _stride_if(tail_key, 0, batch > 1),
                _stride_if(tail_key, 2, kv_heads > 1),
                _stride_if(tail_key, 1, tail_cap > 1),
                _stride_if(tail_value, 0, batch > 1),
                _stride_if(tail_value, 2, kv_heads > 1),
                _stride_if(tail_value, 1, tail_cap > 1),
                seq_q,
                tail_cap,
                m_pad_tail,
                tail_split_k,
                h_eff_tail,
                scale,
                tail_left,
                tail_right,
                tail_mask_arg,
                tm_sb,
                tm_sh,
                tm_sq,
                tail_mask_words,
                GQA=gqa,
                PACK_GQA=pack_gqa_tail,
                HAS_LEFT=tail_left >= 0,
                HAS_RIGHT=tail_right >= 0,
                BLOCK_M=block_m_t,
                BLOCK_N=block_n_t,
                D=head_dim,
                SPARSE_TAIL=use_sparse_tail_mask,
                SPARSE_PER_HEAD=tail_mask_per_head,
                SPARSE_PER_QUERY=tail_mask_per_query,
                num_warps=plan.tail_num_warps,
                num_stages=plan.tail_num_stages,
                **({"launch_pdl": True} if use_decode_pdl else {}),
            )

        sinks_arg = sinks if sinks is not None else final_lse
        sinks_stride = _stride_if(sinks, 0, q_heads > 1)
        has_gate = attn_gate is not None
        gate_arg = attn_gate if attn_gate is not None else final_lse
        gate_is_scalar = bool(attn_gate is not None and attn_gate.shape[-1] == 1)
        gate_sb = _stride_if(attn_gate, 0, batch > 1)
        gate_sq = _stride_if(attn_gate, 1, seq_q > 1)
        gate_sh = _stride_if(attn_gate, 2, q_heads > 1)
        gate_sd = _stride_if(attn_gate, 3, not gate_is_scalar)
        gate_contig_d = gate_is_scalar or (gate_sd == 1)

        pdl_epilogue = target.supports_pdl

        reduce_out_rot = out_rot
        reduce_lse = lse
        reduce_m_out = m_out
        reduce_split_k = eff_split_k
        reduce_frozen_flat = False
        stage1_pdl = needs_stage1 and pdl_epilogue
        reduce_pdl_wait = stage1_pdl or decode_pdl_to_reduce
        if needs_stage1:
            stage1_chunk_s = 32
            num_chunks = triton.cdiv(eff_split_k, stage1_chunk_s)
            mid_out = torch.empty(
                (total_rows, num_chunks, head_dim), dtype=torch.float32, device=dev
            )
            mid_lse = torch.empty((total_rows, num_chunks), dtype=torch.float32, device=dev)
            _split_kv_reduce_stage1_kernel[(total_rows, num_chunks)](
                out_rot,
                lse,
                mid_out,
                mid_lse,
                q_heads,
                kv_heads,
                seq_q,
                m_out,
                eff_split_k,
                num_chunks,
                GQA=gqa,
                PACK_GQA=pack_gqa_tail,
                D=head_dim,
                CHUNK_S=stage1_chunk_s,
                FROZEN_PER_QUERY=use_per_query_frozen,
                M_PAD_PER_Q=m_out_per_q,
                FROZEN_GROUP_Q=frozen_group_q,
                PDL_LAUNCH_DEPENDENTS=stage1_pdl,
                num_warps=4,
            )
            reduce_out_rot = mid_out
            reduce_lse = mid_lse
            reduce_m_out = 1
            reduce_split_k = num_chunks
            reduce_frozen_flat = True

        fused_tail_kwargs: dict[str, object] = {}
        if use_fused_small_tail:
            assert tail_key is not None
            assert tail_value is not None
            assert tail_len is not None
            fused_tail_kwargs = {
                "q_ptr": query,
                "tk_ptr": tail_key,
                "tv_ptr": tail_value,
                "tail_len_ptr": tail_len,
                "tail_mask_ptr": tail_mask_arg if use_sparse_tail_mask else None,
                "q_sb": _stride_if(query, 0, batch > 1),
                "q_sh": _stride_if(query, 2, q_heads > 1),
                "q_ss": _stride_if(query, 1, seq_q > 1),
                "tk_sb": _stride_if(tail_key, 0, batch > 1),
                "tk_sh": _stride_if(tail_key, 2, kv_heads > 1),
                "tk_st": _stride_if(tail_key, 1, tail_cap > 1),
                "tv_sb": _stride_if(tail_value, 0, batch > 1),
                "tv_sh": _stride_if(tail_value, 2, kv_heads > 1),
                "tv_st": _stride_if(tail_value, 1, tail_cap > 1),
                "tm_sb": tm_sb,
                "tm_sh": tm_sh,
                "tm_sq": tm_sq,
                "tail_cap": tail_cap,
                "sm_scale_log2": scale * math.log2(math.e),
                "tail_left": tail_left,
                "tail_right": tail_right,
                "FUSED_TAIL": True,
                "HAS_TAIL_LEFT": tail_left >= 0,
                "HAS_TAIL_RIGHT": tail_right >= 0,
                "SPARSE_TAIL": use_sparse_tail_mask,
                "SPARSE_PER_HEAD": tail_mask_per_head,
                "SPARSE_PER_QUERY": tail_mask_per_query,
            }

        reduce_block_s, reduce_num_warps = _select_reduce_config(
            has_frozen,
            reduce_split_k,
            block_s32_warps=plan.reduce_block_s32_warps,
            use_fused_convrot=use_last_cta_quant,
        )
        reduce_dst = (
            torch.empty((batch, seq_q, q_heads, head_dim), dtype=query.dtype, device=dev)
            if (is_convrot and not use_fused_convrot)
            else final_out
        )
        rot_buf = (
            torch.empty((total_rows, head_dim), dtype=torch.float32, device=dev)
            if needs_rot_buf
            else final_qscale
        )
        grp_amax = (
            torch.empty((total_tokens, q_heads), dtype=torch.float32, device=dev)
            if (needs_rot_buf and (not needs_stride64))
            else final_qscale
        )
        static_scale_arg = convrot_input_scale if convrot_input_scale is not None else final_qscale
        _split_kv_reduce_unrotate_kernel[(total_rows,)](
            reduce_out_rot,
            reduce_lse,
            tail_out,
            tail_lse,
            sinks_arg,
            reduce_dst,
            final_lse,
            sinks_stride,
            q_heads,
            kv_heads,
            seq_q,
            reduce_m_out,
            reduce_split_k,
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
            M_PAD_PER_Q=m_out_per_q,
            FROZEN_GROUP_Q=frozen_group_q,
            FROZEN_FLAT=reduce_frozen_flat,
            gate_ptr=gate_arg,
            gate_sb=gate_sb,
            gate_sq=gate_sq,
            gate_sh=gate_sh,
            gate_sd=gate_sd,
            HAS_GATE=has_gate,
            GATE_IS_SCALAR=gate_is_scalar,
            GATE_CONTIG_D=gate_contig_d,
            rot_buf_ptr=rot_buf,
            grp_amax_ptr=grp_amax,
            done_cnt_ptr=done_cnt,
            static_scale_ptr=static_scale_arg,
            scale_ptr=final_qscale,
            CONVROT_H4_GROUPS=min(convrot_group_size, head_dim) if use_fused_convrot else 0,
            NEEDS_STRIDE64=needs_stride64,
            HAS_STATIC_SCALE=use_fused_convrot and (convrot_input_scale is not None),
            USE_LAST_CTA_QUANT=use_last_cta_quant,
            NUM_HEADS_PAD=triton.next_power_of_2(q_heads) if use_last_cta_quant else 1,
            ACCEL_BACKEND=target.backend,
            RECIP_SCALE=target.is_amd_hip,
            PDL_WAIT=reduce_pdl_wait,
            PDL_LAUNCH_DEPENDENTS=use_fused_convrot and pdl_epilogue,
            PDL_MAX_GRID_X=8 * q_heads if use_fused_convrot else 0,
            num_warps=reduce_num_warps,
            **fused_tail_kwargs,
            **lds_only_fence_options(target.is_amd_hip),
            **({"launch_pdl": True} if reduce_pdl_wait else {}),
        )
        if use_parallel_quant:
            _launch_parallel_convrot_quantize(
                rot_buf=rot_buf,
                grp_amax=grp_amax,
                convrot_input_scale=convrot_input_scale,
                final_out=final_out,
                final_qscale=final_qscale,
                total_tokens=total_tokens,
                q_heads=q_heads,
                head_dim=head_dim,
                needs_stride64=needs_stride64,
                target=target,
            )
        elif is_convrot and (not use_fused_convrot):
            rotate_quantize_input(
                reduce_dst.reshape(total_tokens, in_features),
                final_out.reshape(total_tokens, in_features),
                final_qscale.reshape(total_tokens),
                convrot_group_size,
                input_scale=convrot_input_scale,
                target=target,
            )

    return final_out, final_lse, final_qscale


__all__ = [
    "AttentionPlan",
    "EncoderPlan",
    "SparseUnionHashConfig",
    "_resolve_decode_windows",
    "freeze_trellis_kv_pages_driver",
    "run_trellis_kv_attention_driver",
]
