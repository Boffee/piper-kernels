"""Shared mechanical Triton kernel launchers for Trellis V=1 L=11 KV ops."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights._convrot.int8._head_epilogue import ConvRotHeadEpilogue

from .contracts import (
    STAGE1_CHUNK_S,
    STAGE1_WARPS,
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_CSCALE,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
    AttentionPlan,
    EncoderOperands,
    EncoderPlan,
    FrozenPassPlan,
)
from .kernels import (
    trellis_kv_live_tail_attn_kernel,
    trellis_kv_prep_query_int8_kernel,
    trellis_kv_rht_uncentered_pack_kernel,
    trellis_kv_sparse_block_union_kernel,
    trellis_kv_split_reduce_stage1_kernel,
    trellis_kv_split_reduce_unrotate_kernel,
)


def _stride_if(tensor: torch.Tensor | None, dim: int, active: bool) -> int:
    """Return ``tensor.stride(dim)`` when ``tensor`` is present and ``active``, else ``0``."""
    return tensor.stride(dim) if (tensor is not None and active) else 0


def _scale_mult_for_bpw(bpw: int) -> float:
    return {2: 1.05, 3: 1.10, 4: 1.15, 5: 1.20, 6: 1.25}[bpw]


@cache
def _get_v1_l11_codebook_h2(device: torch.device) -> torch.Tensor:
    """Build and cache the 2048-entry Fix8+Rnd half2 codebook table (8 KB) on ``device``."""
    with torch.inference_mode(False), torch.no_grad():
        st = torch.arange(1 << TRELLIS_KV_STATE_BITS, dtype=torch.int64, device="cpu")
        h0 = (st * TRELLIS_KV_CODE_HASH_MULTIPLIER) & 0xFFFFFFFF
        bsum = (h0 & 0xFF) + ((h0 >> 8) & 0xFF) + ((h0 >> 16) & 0xFF) + ((h0 >> 24) & 0xFF)
        q_int = ((bsum - TRELLIS_KV_CODE_OFFSET) * TRELLIS_KV_MB_FIXED + 128) >> 8
        q_f = q_int.to(torch.float32) * (TRELLIS_KV_INV_CODE_SCALE * TRELLIS_KV_CSCALE)
        q_h = q_f.to(torch.float16).view(torch.uint16).to(torch.int64)
        q_h2 = (q_h | (q_h << 16)).to(torch.uint32)
        return q_h2.to(device=device)


@dataclass(frozen=True, slots=True)
class _SparseRouteLaunch:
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


@dataclass(frozen=True, slots=True)
class _SparseTailMaskLaunch:
    """Allocated (or inactive dummy) sparse live-tail block bitmask buffer."""

    buf: torch.Tensor
    sb: int
    sh: int
    sq: int
    words: int
    ctas: int
    active: bool
    per_head: bool
    per_query: bool


@dataclass(frozen=True, slots=True)
class TailRuntimeLaunch:
    """Live-tail tensors and resolved window bounds for one attention call."""

    key: torch.Tensor | None
    value: torch.Tensor | None
    length: torch.Tensor | None
    left: int
    right: int


@dataclass(frozen=True, slots=True)
class AttentionStageLaunch:
    """Shared validated tensors, inputs, and 1-shot plan for one attention dispatch."""

    query: torch.Tensor
    inp: AttentionInputs
    num_pool_pages: int
    scale: float
    has_num_blocks: bool
    sparse_per_head: bool
    has_num_pages: bool
    dummy_i32: torch.Tensor
    np_arg: torch.Tensor
    orig_route: _SparseRouteLaunch
    tail_mask: _SparseTailMaskLaunch
    plan: AttentionPlan


def _prepare_sparse_tail_mask(
    inp: AttentionInputs,
    *,
    dev: torch.device,
    sparse_per_head: bool,
    dummy_i32: torch.Tensor,
) -> _SparseTailMaskLaunch:
    """Allocate the sparse live-tail bitmask buffer when active, else return a dummy descriptor."""
    active = inp.has_tail and inp.is_sparse and (inp.tail_cap >= inp.block_tokens)
    if not active:
        return _SparseTailMaskLaunch(
            buf=dummy_i32,
            sb=0,
            sh=0,
            sq=0,
            words=0,
            ctas=0,
            active=False,
            per_head=False,
            per_query=False,
        )
    per_query = inp.sparse_per_query and (inp.seq_q > 1)
    per_head = sparse_per_head
    mask_words = triton.cdiv(inp.tail_cap // inp.block_tokens, 32)
    tm_q = inp.seq_q if per_query else 1
    tm_h = inp.kv_heads if per_head else 1
    buf = torch.empty((inp.batch, tm_q, tm_h, mask_words), dtype=torch.int32, device=dev)
    return _SparseTailMaskLaunch(
        buf=buf,
        sb=_stride_if(buf, 0, inp.batch > 1),
        sh=_stride_if(buf, 2, per_head and inp.kv_heads > 1),
        sq=_stride_if(buf, 1, per_query and inp.seq_q > 1),
        words=mask_words,
        ctas=mask_words * inp.batch * tm_q * tm_h,
        active=True,
        per_head=per_head,
        per_query=per_query,
    )


def prepare_attention_launch(
    query: torch.Tensor,
    inp: AttentionInputs,
    plan: AttentionPlan,
    *,
    num_pool_pages: int,
    scale: float,
    num_pages: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sparse_per_head: bool,
) -> AttentionStageLaunch:
    """Assemble stride-aware route descriptors and sparse tail masks for attention launches."""
    dummy_i32 = (
        num_blocks
        if num_blocks is not None
        else (
            num_pages
            if num_pages is not None
            else (tail_len if tail_len is not None else block_indices)
        )
    )
    assert dummy_i32 is not None
    orig_route = _SparseRouteLaunch(
        bt=block_indices if block_indices is not None else dummy_i32,
        nb=num_blocks if num_blocks is not None else dummy_i32,
        union_mask=dummy_i32,
        union_cnt=dummy_i32,
        bt_s0=_stride_if(block_indices, 0, inp.batch > 1),
        bt_s1=_stride_if(block_indices, 2, sparse_per_head and inp.kv_heads > 1),
        bt_sq=_stride_if(block_indices, 1, inp.sparse_per_query and inp.seq_q > 1),
        nb_sb=_stride_if(num_blocks, 0, inp.batch > 1),
        nb_sh=0,
        nb_sq=_stride_if(num_blocks, 1, inp.sparse_per_query and inp.seq_q > 1),
        max_blocks=inp.max_blocks,
    )
    tail_mask = _prepare_sparse_tail_mask(
        inp, dev=query.device, sparse_per_head=sparse_per_head, dummy_i32=dummy_i32
    )
    return AttentionStageLaunch(
        query=query,
        inp=inp,
        num_pool_pages=num_pool_pages,
        scale=scale,
        has_num_blocks=num_blocks is not None,
        sparse_per_head=sparse_per_head,
        has_num_pages=num_pages is not None,
        dummy_i32=dummy_i32,
        np_arg=num_pages if num_pages is not None else dummy_i32,
        orig_route=orig_route,
        tail_mask=tail_mask,
        plan=plan,
    )


def launch_encode_pages(
    raw: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    is_value: bool,
    plan: EncoderPlan,
    v_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Run signed-RHT packing and vendor Viterbi page encoding into TrellisKVPagePool slots."""
    fuse_kv = v_targets is not None
    raw_v, bitstreams_v, scales_v = v_targets if v_targets is not None else (None, None, None)
    num_new_pages, page_tokens, kv_heads, head_dim = raw.shape
    num_pool_pages = bitstreams.shape[0]
    dev = raw.device

    total_tokens = num_new_pages * kv_heads * page_tokens
    num_ctas = triton.cdiv(total_tokens, 8)
    padded_tokens = num_ctas * 8
    num_grps64 = (total_tokens + 63) // 64
    scale_mult = _scale_mult_for_bpw(bpw)
    q0_h2 = _get_v1_l11_codebook_h2(dev)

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
        trellis_kv_rht_uncentered_pack_kernel[((2 if fuse_kv else 1) * num_ctas,)](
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
            _stride_if(raw_v, 1, fuse_kv),
            x_rot_t.stride(0) if fuse_kv else 0,
            x_rms.stride(0) if fuse_kv else 0,
            w_pairs.stride(0) if fuse_kv else 0,
            num_ctas,
            total_tokens,
            num_pool_pages,
            kv_heads,
            page_tok=page_tokens,
            head_dim=head_dim,
            cscale_val=TRELLIS_KV_CSCALE,
            scale_mult=scale_mult,
            fuse_kv=fuse_kv,
            num_warps=plan.rht_num_warps,
            **lds_only_fence_options(dev),
        )
        plan.run_fused(
            EncoderOperands(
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
        )


def _build_sparse_union_buffers(
    ctx: AttentionStageLaunch,
    *,
    q_offsets_arg: torch.Tensor,
    q_offset_scalar: int,
    has_q_offsets: bool,
    win_left: int,
    win_right: int,
) -> _SparseRouteLaunch:
    """Build exact duplicate-preserving block unions and per-token uint32 query+window bitmasks."""
    dev = ctx.query.device
    inp = ctx.inp
    plan = ctx.plan
    orig = ctx.orig_route
    has_frozen_page_cap = inp.is_sparse and ctx.has_num_pages
    u_shape = (
        (inp.batch, inp.kv_heads, plan.n_union_groups, plan.u_cap)
        if ctx.sparse_per_head
        else (inp.batch, plan.n_union_groups, plan.u_cap)
    )
    c_shape = (
        (inp.batch, inp.kv_heads, plan.n_union_groups)
        if ctx.sparse_per_head
        else (inp.batch, plan.n_union_groups)
    )
    u_blk = torch.empty(u_shape, dtype=torch.int32, device=dev)
    u_mask = torch.empty((*u_shape, inp.block_tokens), dtype=torch.int32, device=dev)
    u_cnt = torch.empty(c_shape, dtype=torch.int32, device=dev)
    union_bh = (inp.batch * inp.kv_heads) if ctx.sparse_per_head else inp.batch
    hash_cfg = plan.hash_union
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
        inp.seq_q,
        orig.max_blocks,
        plan.max_valid_blk,
        plan.u_cap,
        win_left,
        win_right,
        q_offset_scalar,
        ctx.np_arg,
        inp.max_pages,
    )
    common_kwargs = {
        "g_q": plan.frozen_group_q,
        "sparse_per_head": ctx.sparse_per_head,
        "num_kv_heads": inp.kv_heads,
        "has_q_offsets": has_q_offsets,
        "has_win_left": win_left >= 0,
        "has_win_right": win_right >= 0,
        "blks_per_page": plan.blks_per_page if has_frozen_page_cap else 16,
        "has_frozen_page_cap": has_frozen_page_cap,
        "block_tokens": inp.block_tokens,
        "has_num_blocks": ctx.has_num_blocks,
    }
    with device_context(dev):
        if hash_cfg is not None:
            hash_cfg.kernel[(plan.n_union_groups, union_bh)](
                *common_args,
                **common_kwargs,
                **hash_cfg.kwargs,
            )
        else:
            trellis_kv_sparse_block_union_kernel[(plan.n_union_groups, union_bh)](
                *common_args,
                n_pad=plan.bitonic_union_pad,
                sparse_per_query=inp.sparse_per_query,
                **common_kwargs,
                num_warps=plan.bitonic_union_warps,
                **lds_only_fence_options(dev),
            )
    g_dim = 2 if ctx.sparse_per_head else 1
    return _SparseRouteLaunch(
        bt=u_blk,
        nb=u_cnt,
        union_mask=u_mask,
        union_cnt=u_cnt,
        bt_s0=_stride_if(u_blk, 0, inp.batch > 1),
        bt_s1=_stride_if(u_blk, 1, ctx.sparse_per_head and inp.kv_heads > 1),
        bt_sq=_stride_if(u_blk, g_dim, plan.n_union_groups > 1),
        nb_sb=_stride_if(u_cnt, 0, inp.batch > 1),
        nb_sh=_stride_if(u_cnt, 1, ctx.sparse_per_head and inp.kv_heads > 1),
        nb_sq=_stride_if(u_cnt, g_dim, plan.n_union_groups > 1),
        max_blocks=plan.u_cap,
    )


def launch_prep_stage(ctx: AttentionStageLaunch) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run fused signed-RHT INT8 query prep and/or sparse live-tail bitmask packing."""
    dev = ctx.query.device
    inp = ctx.inp
    plan = ctx.plan
    tm = ctx.tail_mask
    if not (inp.has_frozen or tm.active):
        return None
    if inp.has_frozen:
        q_in = ctx.query
        q_int8 = torch.empty(
            (inp.batch, plan.h_eff_frozen, plan.m_pad, inp.head_dim),
            dtype=torch.int8,
            device=dev,
        )
        q_scale = torch.empty(
            (inp.batch, plan.h_eff_frozen, plan.m_pad),
            dtype=torch.float32,
            device=dev,
        )
        q_ctas = inp.batch * plan.h_eff_frozen * plan.m_pad
    else:
        q_in = q_int8 = q_scale = ctx.dummy_i32
        q_ctas = 0
    orig = ctx.orig_route
    with device_context(dev):
        trellis_kv_prep_query_int8_kernel[(q_ctas + tm.ctas,)](
            q_in,
            q_int8,
            q_scale,
            _stride_if(q_in, 0, inp.has_frozen and inp.batch > 1),
            _stride_if(q_in, 2, inp.has_frozen and inp.q_heads > 1),
            _stride_if(q_in, 1, inp.has_frozen and inp.seq_q > 1),
            inp.q_heads,
            inp.kv_heads,
            inp.seq_q,
            plan.m_pad,
            ctx.scale,
            q_ctas,
            ctx.np_arg,
            orig.bt,
            orig.nb,
            tm.buf,
            orig.bt_s0,
            orig.bt_s1,
            orig.bt_sq,
            orig.nb_sb,
            orig.nb_sq,
            inp.max_pages,
            orig.max_blocks,
            tm.words,
            gqa=plan.gqa,
            pack_gqa=inp.has_frozen and plan.pack_gqa_frozen,
            head_dim=inp.head_dim,
            pack_per_query=inp.has_frozen and plan.use_per_query_frozen,
            m_pad_per_q=plan.m_pad_per_q,
            frozen_group_q=plan.frozen_group_q,
            has_q_prep=inp.has_frozen,
            has_tail_mask=tm.active,
            sparse_per_head=tm.per_head,
            sparse_per_query=tm.per_query,
            blks_per_page=plan.blks_per_page,
            has_num_pages=ctx.has_num_pages,
            has_num_blocks=ctx.has_num_blocks,
            accelerator_backend=plan.accel_backend,
            num_warps=1,
            **plan.prep_kwargs,
        )
    return (q_int8, q_scale) if inp.has_frozen else None


def launch_frozen_stage(
    ctx: AttentionStageLaunch,
    q_bufs: tuple[torch.Tensor, torch.Tensor],
    pool_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    page_table: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    query_offsets: torch.Tensor | None,
    q_off_scalar: int,
    frozen_window: tuple[int, int],
    bpw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run optional sparse-union build and primary/fallback frozen KV passes."""
    dev = ctx.query.device
    inp = ctx.inp
    plan = ctx.plan
    assert plan.frozen_pass is not None
    q_int8, q_scale = q_bufs
    key_bitstreams, key_scale, value_bitstreams, value_scale = pool_bufs
    eff_frozen_left, eff_frozen_right = frozen_window
    key_bpw, value_bpw = bpw
    out_rot = torch.empty(
        (inp.batch, plan.h_eff_frozen, plan.eff_split_k, plan.m_out, inp.head_dim),
        dtype=torch.float32,
        device=dev,
    )
    lse = torch.empty(
        (inp.batch, plan.h_eff_frozen, plan.eff_split_k, plan.m_out),
        dtype=torch.float32,
        device=dev,
    )

    has_page_table = page_table is not None
    pt_arg = page_table if page_table is not None else ctx.dummy_i32
    pt_sb = _stride_if(page_table, 0, inp.batch > 1)
    pt_sp = _stride_if(page_table, 1, inp.max_pages > 1)
    tail_len_arg = tail_len if tail_len is not None else ctx.dummy_i32
    has_tail_len = tail_len is not None and inp.tail_cap > 0
    q_offsets_arg = query_offsets if query_offsets is not None else ctx.dummy_i32
    q_off_scalar_arg = max(0, q_off_scalar)
    has_frozen_page_cap = inp.is_sparse and ctx.has_num_pages

    active_route = ctx.orig_route
    if plan.use_sparse_union:
        active_route = _build_sparse_union_buffers(
            ctx,
            q_offsets_arg=q_offsets_arg,
            q_offset_scalar=q_off_scalar_arg,
            has_q_offsets=query_offsets is not None,
            win_left=eff_frozen_left,
            win_right=eff_frozen_right,
        )

    k_bs_s0 = _stride_if(key_bitstreams, 0, ctx.num_pool_pages > 1)
    k_sc_s0 = _stride_if(key_scale, 0, ctx.num_pool_pages > 1)
    v_bs_s0 = _stride_if(value_bitstreams, 0, ctx.num_pool_pages > 1)
    v_sc_s0 = _stride_if(value_scale, 0, ctx.num_pool_pages > 1)

    passes: list[tuple[FrozenPassPlan, bool]] = [(plan.frozen_pass, False)]
    if plan.fallback_pass is not None:
        passes.append((plan.fallback_pass, True))

    with device_context(dev):
        for run_pass, is_fb in passes:
            use_u = plan.use_sparse_union and (not is_fb)
            route = ctx.orig_route if is_fb else active_route
            run_pass.kernel[
                (
                    inp.seq_q if is_fb else plan.m_blocks,
                    inp.batch * plan.h_eff_frozen,
                    plan.eff_split_k,
                )
            ](
                q_int8,
                q_scale,
                key_bitstreams,
                key_scale,
                value_bitstreams,
                value_scale,
                pt_arg,
                ctx.np_arg,
                route.bt,
                route.nb,
                tail_len_arg,
                q_offsets_arg,
                active_route.union_mask if use_u else ctx.dummy_i32,
                active_route.union_cnt if is_fb else ctx.dummy_i32,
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
                inp.seq_q,
                plan.m_pad,
                ctx.num_pool_pages,
                inp.max_pages,
                route.max_blocks,
                inp.tail_cap,
                eff_frozen_left,
                eff_frozen_right,
                q_off_scalar_arg,
                plan.eff_split_k,
                plan.h_eff_frozen,
                plan.n_union_groups,
                gqa=plan.gqa,
                pack_gqa=True if is_fb else plan.pack_gqa_frozen,
                has_page_table=has_page_table,
                is_sparse=True if is_fb else inp.is_sparse,
                sparse_per_head=ctx.sparse_per_head,
                sparse_per_query=True if is_fb else plan.use_per_query_frozen,
                has_q_offsets=(not use_u) and (query_offsets is not None),
                has_win_left=(not use_u) and (eff_frozen_left >= 0),
                has_win_right=(not use_u) and (eff_frozen_right >= 0),
                has_tail_len=has_tail_len,
                block_m=run_pass.block_m,
                head_dim=inp.head_dim,
                page_tok=inp.page_tokens,
                k_bpw=key_bpw,
                v_bpw=value_bpw,
                block_tokens=inp.block_tokens,
                has_num_blocks=True if use_u else ctx.has_num_blocks,
                has_union_mask=use_u,
                sparse_group_q=plan.frozen_group_q,
                is_fallback_m0=is_fb,
                fallback_m_pad=plan.frozen_pass.block_m if is_fb else 1,
                has_frozen_page_cap=has_frozen_page_cap,
                **run_pass.kwargs,
            )
    return out_rot, lse


def launch_separate_tail_stage(
    ctx: AttentionStageLaunch,
    tail: TailRuntimeLaunch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate split-K buffers and run the separate FlashAttention live-tail kernel."""
    assert tail.key is not None
    assert tail.value is not None
    assert tail.length is not None
    dev = ctx.query.device
    inp = ctx.inp
    plan = ctx.plan
    tm = ctx.tail_mask
    m_real_tail = (plan.gqa * inp.seq_q) if plan.pack_gqa_tail else inp.seq_q
    tail_out = torch.empty(
        (inp.batch, plan.h_eff_tail, plan.tail_split_k, m_real_tail, inp.head_dim),
        dtype=torch.float32,
        device=dev,
    )
    tail_lse = torch.empty(
        (inp.batch, plan.h_eff_tail, plan.tail_split_k, m_real_tail),
        dtype=torch.float32,
        device=dev,
    )
    with device_context(dev):
        trellis_kv_live_tail_attn_kernel[
            (plan.m_blocks_tail, inp.batch * plan.h_eff_tail, plan.tail_split_k)
        ](
            ctx.query,
            tail.key,
            tail.value,
            tail.length,
            tail_out,
            tail_lse,
            _stride_if(ctx.query, 0, inp.batch > 1),
            _stride_if(ctx.query, 2, inp.q_heads > 1),
            _stride_if(ctx.query, 1, inp.seq_q > 1),
            _stride_if(tail.key, 0, inp.batch > 1),
            _stride_if(tail.key, 2, inp.kv_heads > 1),
            _stride_if(tail.key, 1, inp.tail_cap > 1),
            _stride_if(tail.value, 0, inp.batch > 1),
            _stride_if(tail.value, 2, inp.kv_heads > 1),
            _stride_if(tail.value, 1, inp.tail_cap > 1),
            inp.seq_q,
            inp.tail_cap,
            m_real_tail,
            plan.tail_split_k,
            plan.h_eff_tail,
            ctx.scale,
            tail.left,
            tail.right,
            tm.buf,
            tm.sb,
            tm.sh,
            tm.sq,
            tm.words,
            gqa=plan.gqa,
            pack_gqa=plan.pack_gqa_tail,
            has_left=tail.left >= 0,
            has_right=tail.right >= 0,
            block_m=plan.tail_block_m,
            block_n=plan.tail_block_n,
            head_dim=inp.head_dim,
            sparse_tail=tm.active,
            sparse_per_head=tm.per_head,
            sparse_per_query=tm.per_query,
            block_tokens=inp.block_tokens,
            num_warps=plan.tail_num_warps,
            num_stages=plan.tail_num_stages,
            **plan.tail_kwargs,
        )
    return tail_out, tail_lse


def _build_fused_tail_kwargs(
    ctx: AttentionStageLaunch, tail: TailRuntimeLaunch
) -> dict[str, object]:
    """Build fused small-tail kwargs passed into ``trellis_kv_split_reduce_unrotate_kernel``."""
    assert tail.key is not None
    assert tail.value is not None
    assert tail.length is not None
    inp = ctx.inp
    tm = ctx.tail_mask
    return {
        "q_ptr": ctx.query,
        "tk_ptr": tail.key,
        "tv_ptr": tail.value,
        "tail_len_ptr": tail.length,
        "tail_mask_ptr": tm.buf if tm.active else None,
        "q_sb": _stride_if(ctx.query, 0, inp.batch > 1),
        "q_sh": _stride_if(ctx.query, 2, inp.q_heads > 1),
        "q_ss": _stride_if(ctx.query, 1, inp.seq_q > 1),
        "tk_sb": _stride_if(tail.key, 0, inp.batch > 1),
        "tk_sh": _stride_if(tail.key, 2, inp.kv_heads > 1),
        "tk_st": _stride_if(tail.key, 1, inp.tail_cap > 1),
        "tv_sb": _stride_if(tail.value, 0, inp.batch > 1),
        "tv_sh": _stride_if(tail.value, 2, inp.kv_heads > 1),
        "tv_st": _stride_if(tail.value, 1, inp.tail_cap > 1),
        "tm_sb": tm.sb,
        "tm_sh": tm.sh,
        "tm_sq": tm.sq,
        "tail_cap": inp.tail_cap,
        "sm_scale_log2": ctx.scale * math.log2(math.e),
        "tail_left": tail.left,
        "tail_right": tail.right,
        "fused_tail": True,
        "has_tail_left": tail.left >= 0,
        "has_tail_right": tail.right >= 0,
        "sparse_tail": tm.active,
        "sparse_per_head": tm.per_head,
        "sparse_per_query": tm.per_query,
        "tail_mask_words": tm.words if tm.active else 1,
        "block_tokens": inp.block_tokens,
    }


def launch_reduce_and_epilogue_stage(
    ctx: AttentionStageLaunch,
    *,
    frozen_bufs: tuple[torch.Tensor, torch.Tensor],
    tail_bufs: tuple[torch.Tensor, torch.Tensor],
    final_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tail: TailRuntimeLaunch,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    convrot_group_size: int,
    convrot_input_scale: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run optional pre-reduce, Split-KV unrotate/reduce, and fused ConvRot INT8 epilogue."""
    dev = ctx.query.device
    inp = ctx.inp
    plan = ctx.plan
    out_rot, lse = frozen_bufs
    tail_out, tail_lse = tail_bufs
    final_out, final_lse, final_qscale = final_bufs

    sinks_arg = sinks if sinks is not None else final_lse
    sinks_stride = _stride_if(sinks, 0, inp.q_heads > 1)
    has_gate = attn_gate is not None
    gate_arg = attn_gate if attn_gate is not None else final_lse
    gate_is_scalar = bool(attn_gate is not None and attn_gate.shape[-1] == 1)
    gate_sd = _stride_if(attn_gate, 3, not gate_is_scalar)

    reduce_out_rot, reduce_lse = out_rot, lse
    reduce_m_out = plan.m_out
    reduce_split_k = plan.eff_split_k
    reduce_frozen_flat = False

    fused_tail_kwargs = _build_fused_tail_kwargs(ctx, tail) if plan.use_fused_small_tail else {}
    epilogue = (
        ConvRotHeadEpilogue.prepare(
            ctx.query,
            final_out=final_out,
            final_qscale=final_qscale,
            group_size=convrot_group_size,
            input_scale=convrot_input_scale,
            use_last_cta=plan.use_last_cta_quant,
            pdl_max_tokens=plan.pdl_epilogue_max_tokens,
        )
        if convrot_group_size > 0
        else None
    )
    epilogue_and_reduce_kwargs = (
        {**plan.reduce_kwargs, **epilogue.kernel_kwargs}
        if (epilogue is not None and epilogue.kernel_kwargs)
        else {**plan.reduce_kwargs, "accelerator_backend": plan.accel_backend}
    )
    with device_context(dev):
        if plan.stage1_chunks > 0:
            mid_out = torch.empty(
                (plan.total_rows, plan.stage1_chunks, inp.head_dim), dtype=torch.float32, device=dev
            )
            mid_lse = torch.empty(
                (plan.total_rows, plan.stage1_chunks), dtype=torch.float32, device=dev
            )
            trellis_kv_split_reduce_stage1_kernel[(plan.total_rows, plan.stage1_chunks)](
                out_rot,
                lse,
                mid_out,
                mid_lse,
                inp.q_heads,
                inp.kv_heads,
                inp.seq_q,
                plan.m_out,
                plan.eff_split_k,
                plan.stage1_chunks,
                gqa=plan.gqa,
                pack_gqa=plan.pack_gqa_tail,
                head_dim=inp.head_dim,
                chunk_s=STAGE1_CHUNK_S,
                frozen_per_query=plan.use_per_query_frozen,
                m_pad_per_q=plan.m_out_per_q,
                frozen_group_q=plan.frozen_group_q,
                num_warps=STAGE1_WARPS,
                **plan.stage1_kwargs,
            )
            reduce_out_rot, reduce_lse = mid_out, mid_lse
            reduce_m_out = 1
            reduce_split_k = plan.stage1_chunks
            reduce_frozen_flat = True
        trellis_kv_split_reduce_unrotate_kernel[(plan.total_rows,)](
            reduce_out_rot,
            reduce_lse,
            tail_out,
            tail_lse,
            sinks_arg,
            epilogue.reduce_dst if epilogue is not None else final_out,
            final_lse,
            sinks_stride,
            inp.q_heads,
            inp.kv_heads,
            inp.seq_q,
            reduce_m_out,
            reduce_split_k,
            plan.tail_split_k,
            gqa=plan.gqa,
            pack_gqa=plan.pack_gqa_tail,
            head_dim=inp.head_dim,
            has_frozen=inp.has_frozen,
            has_tail=inp.has_tail,
            has_sinks=sinks is not None,
            frozen_per_query=plan.use_per_query_frozen,
            m_pad_per_q=plan.m_out_per_q,
            frozen_group_q=plan.frozen_group_q,
            frozen_flat=reduce_frozen_flat,
            gate_ptr=gate_arg,
            gate_sb=_stride_if(attn_gate, 0, inp.batch > 1),
            gate_sq=_stride_if(attn_gate, 1, inp.seq_q > 1),
            gate_sh=_stride_if(attn_gate, 2, inp.q_heads > 1),
            gate_sd=gate_sd,
            has_gate=has_gate,
            gate_is_scalar=gate_is_scalar,
            gate_contig_d=gate_is_scalar or (gate_sd == 1),
            block_s=plan.reduce_block_s,
            num_pages_ptr=ctx.np_arg,
            has_num_pages=ctx.has_num_pages,
            num_warps=plan.reduce_num_warps,
            **fused_tail_kwargs,
            **epilogue_and_reduce_kwargs,
        )
    if epilogue is not None:
        return epilogue.finalize()
    return None


__all__ = [
    "AttentionStageLaunch",
    "TailRuntimeLaunch",
    "launch_encode_pages",
    "launch_frozen_stage",
    "launch_prep_stage",
    "launch_reduce_and_epilogue_stage",
    "launch_separate_tail_stage",
    "prepare_attention_launch",
]
