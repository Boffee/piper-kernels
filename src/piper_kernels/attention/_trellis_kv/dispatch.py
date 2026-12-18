"""Shared vendor-neutral host orchestration and backend routing for Trellis V=1 L=11 KV ops."""

# Triton/Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import torch
import triton

from piper_kernels._triton.runtime import (
    acquire_last_cta_counters,
    device_context,
    supports_device,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8.dispatch import rotate_quantize_input

from ._amd.tuning import resolve_arch_tuning as _resolve_amd_tuning
from ._nvidia.tuning import resolve_arch_tuning as _resolve_nvidia_tuning
from ._overlap import _SymInt
from .contracts import (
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
    TrellisKVBackend,
)
from .kernels import (
    trellis_kv_live_tail_attn_kernel,
    trellis_kv_prep_query_int8_kernel,
    trellis_kv_quantize_convrot_groups_kernel,
    trellis_kv_quantize_convrot_stride64_kernel,
    trellis_kv_rht_uncentered_pack_kernel,
    trellis_kv_sparse_block_union_kernel,
    trellis_kv_split_reduce_unrotate_kernel,
)


def scale_mult_for_bpw(bpw: int) -> float:
    """Return the per-rate Viterbi target multiplier for ``bpw`` in ``2..6``."""
    return {2: 1.05, 3: 1.10, 4: 1.15, 5: 1.20, 6: 1.25}[bpw]


@cache
def get_v1_l11_codebook_h2(device: torch.device) -> torch.Tensor:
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


@cache
def _get_nvidia_backend() -> TrellisKVBackend:
    from ._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


@cache
def _get_amd_backend() -> TrellisKVBackend:
    from ._amd.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def _resolve_backend(device: torch.device, *, op_name: str) -> TrellisKVBackend:
    """Resolve the active vendor backend through its single ``backend.py`` front door."""
    if device.type == "cuda" and supports_device(device):
        target = AcceleratorTarget.from_device(device)
        if _resolve_nvidia_tuning(target) is not None:
            return _get_nvidia_backend()
        if _resolve_amd_tuning(target) is not None:
            return _get_amd_backend()
    raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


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
            raw_v.stride(1) if raw_v is not None else 0,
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


def freeze_trellis_kv_pages_dispatch(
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
    backend: TrellisKVBackend | None = None,
) -> None:
    """Freeze finalized K/V pages into TrellisKVPagePool slots via the active GPU backend."""
    resolved_backend = (
        _resolve_backend(key.device, op_name="freeze_trellis_kv_pages_")
        if backend is None
        else backend
    )
    num_new_pages, page_tokens, kv_heads, head_dim = key.shape
    total_tokens = num_new_pages * kv_heads * page_tokens
    if key_bpw == value_bpw:
        _encode_pages(
            key,
            page_ids,
            key_bitstreams,
            key_scale,
            bpw=key_bpw,
            is_value=False,
            plan=resolved_backend.plan_encoder(
                key.device,
                bpw=key_bpw,
                head_dim=head_dim,
                total_tokens=total_tokens,
                fuse_kv=True,
            ),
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
        plan=resolved_backend.plan_encoder(
            key.device,
            bpw=key_bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=False,
        ),
    )
    _encode_pages(
        value,
        page_ids,
        value_bitstreams,
        value_scale,
        bpw=value_bpw,
        is_value=True,
        plan=resolved_backend.plan_encoder(
            value.device,
            bpw=value_bpw,
            head_dim=head_dim,
            total_tokens=total_tokens,
            fuse_kv=False,
        ),
    )


def _resolve_attention_windows(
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
    has_num_blocks: bool,
    block_tokens: int,
    orig: _SparseRouteBuffers,
    q_offsets_arg: torch.Tensor,
    win_left: int,
    win_right: int,
    q_offset_scalar: int,
    has_q_offsets: bool,
    np_arg: torch.Tensor,
    max_pages: int,
    blks_per_page: int,
    has_frozen_page_cap: bool,
    plan: AttentionPlan,
) -> _SparseRouteBuffers:
    """Build exact duplicate-preserving block unions and per-token uint32 query+window bitmasks."""
    u_shape = (
        (batch, kv_heads, n_union_groups, u_cap)
        if sparse_per_head
        else (batch, n_union_groups, u_cap)
    )
    c_shape = (batch, kv_heads, n_union_groups) if sparse_per_head else (batch, n_union_groups)
    u_blk = torch.empty(u_shape, dtype=torch.int32, device=dev)
    u_mask = torch.empty((*u_shape, block_tokens), dtype=torch.int32, device=dev)
    u_cnt = torch.empty(c_shape, dtype=torch.int32, device=dev)
    union_bh = (batch * kv_heads) if sparse_per_head else batch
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
        "g_q": frozen_group_q,
        "sparse_per_head": sparse_per_head,
        "num_kv_heads": kv_heads,
        "has_q_offsets": has_q_offsets,
        "has_win_left": win_left >= 0,
        "has_win_right": win_right >= 0,
        "blks_per_page": blks_per_page if has_frozen_page_cap else 16,
        "has_frozen_page_cap": has_frozen_page_cap,
        "block_tokens": block_tokens,
        "has_num_blocks": has_num_blocks,
    }
    with device_context(dev):
        if hash_cfg is not None:
            hash_cfg.kernel[(n_union_groups, union_bh)](
                *common_args,
                **common_kwargs,
                **hash_cfg.kwargs,
            )
        else:
            trellis_kv_sparse_block_union_kernel[(n_union_groups, union_bh)](
                *common_args,
                n_pad=plan.bitonic_union_pad,
                sparse_per_query=sparse_per_query,
                **common_kwargs,
                num_warps=plan.bitonic_union_warps,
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


@dataclass(frozen=True, slots=True)
class _SparseTailMask:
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
class _TailRuntime:
    """Live-tail tensors and resolved window bounds for one attention call."""

    key: torch.Tensor | None
    value: torch.Tensor | None
    length: torch.Tensor | None
    left: int
    right: int


@dataclass(frozen=True, slots=True)
class _ConvRotEpilogue:
    """Resolved ConvRot INT8 epilogue flags and operands for the reduce/quantize stage."""

    is_convrot: bool
    use_fused: bool
    needs_stride64: bool
    needs_rot_buf: bool
    use_last_cta: bool
    group_size: int
    input_scale: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _DispatchContext:
    """Shared validated tensors, geometry, and 1-shot plan for one attention dispatch."""

    dev: torch.device
    query: torch.Tensor
    batch: int
    seq_q: int
    q_heads: int
    kv_heads: int
    head_dim: int
    page_tokens: int
    num_pool_pages: int
    max_pages: int
    tail_cap: int
    scale: float
    has_frozen: bool
    has_tail: bool
    is_sparse: bool
    block_tokens: int
    has_num_blocks: bool
    sparse_per_head: bool
    sparse_per_query: bool
    has_num_pages: bool
    has_frozen_page_cap: bool
    dummy_i32: torch.Tensor
    np_arg: torch.Tensor
    orig_route: _SparseRouteBuffers
    tail_mask: _SparseTailMask
    done_cnt: torch.Tensor
    plan: AttentionPlan


def _prepare_sparse_tail_mask(
    *,
    dev: torch.device,
    batch: int,
    seq_q: int,
    kv_heads: int,
    tail_cap: int,
    block_tokens: int,
    active: bool,
    per_query: bool,
    per_head: bool,
    dummy_i32: torch.Tensor,
) -> _SparseTailMask:
    """Allocate the sparse live-tail bitmask buffer when active, else return a dummy descriptor."""
    if not active:
        return _SparseTailMask(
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
    mask_words = triton.cdiv(tail_cap // block_tokens, 32)
    tm_q = seq_q if per_query else 1
    tm_h = kv_heads if per_head else 1
    buf = torch.empty((batch, tm_q, tm_h, mask_words), dtype=torch.int32, device=dev)
    return _SparseTailMask(
        buf=buf,
        sb=_stride_if(buf, 0, batch > 1),
        sh=_stride_if(buf, 2, per_head and kv_heads > 1),
        sq=_stride_if(buf, 1, per_query and seq_q > 1),
        words=mask_words,
        ctas=mask_words * batch * tm_q * tm_h,
        active=True,
        per_head=per_head,
        per_query=per_query,
    )


def _fill_empty_attention_outputs(
    final_out: torch.Tensor,
    final_lse: torch.Tensor,
    final_qscale: torch.Tensor,
    *,
    is_convrot: bool,
    convrot_input_scale: torch.Tensor | None,
    sinks: torch.Tensor | None,
    batch: int,
    seq_q: int,
    q_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Populate zeroed outputs and sink/(-inf) LSE when neither frozen pages nor tail exist."""
    final_out.zero_()
    if is_convrot:
        if convrot_input_scale is not None:
            final_qscale.copy_(
                convrot_input_scale.to(torch.float32).reshape(1, 1).expand(batch, seq_q)
            )
        else:
            final_qscale.zero_()
    if sinks is not None:
        final_lse.copy_(sinks.to(torch.float32).view(1, 1, q_heads).expand(batch, seq_q, q_heads))
    else:
        final_lse.fill_(-float("inf"))
    return final_out, final_lse, final_qscale


def _make_orig_sparse_route(
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    dummy_i32: torch.Tensor,
    *,
    batch: int,
    kv_heads: int,
    seq_q: int,
    max_blocks: int,
    sparse_per_head: bool,
    sparse_per_query: bool,
) -> _SparseRouteBuffers:
    """Build stride-aware sparse block-route descriptors for original input buffers."""
    return _SparseRouteBuffers(
        bt=block_indices if block_indices is not None else dummy_i32,
        nb=num_blocks if num_blocks is not None else dummy_i32,
        union_mask=dummy_i32,
        union_cnt=dummy_i32,
        bt_s0=_stride_if(block_indices, 0, batch > 1),
        bt_s1=_stride_if(block_indices, 2, sparse_per_head and kv_heads > 1),
        bt_sq=_stride_if(block_indices, 1, sparse_per_query and seq_q > 1),
        nb_sb=_stride_if(num_blocks, 0, batch > 1),
        nb_sh=0,
        nb_sq=_stride_if(num_blocks, 1, sparse_per_query and seq_q > 1),
        max_blocks=max_blocks,
    )


def alloc_attention_outputs(
    query: torch.Tensor,
    *,
    is_convrot: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate ``(final_out, final_lse, final_qscale)`` on ``query.device``."""
    batch, seq_q, q_heads, head_dim = query.shape
    dev = query.device
    final_lse = torch.empty((batch, seq_q, q_heads), dtype=torch.float32, device=dev)
    if is_convrot:
        final_out = torch.empty((batch, seq_q, q_heads * head_dim), dtype=torch.int8, device=dev)
        final_qscale = torch.empty((batch, seq_q), dtype=torch.float32, device=dev)
        return final_out, final_lse, final_qscale
    final_out = torch.empty_like(query, memory_format=torch.contiguous_format)
    final_qscale = torch.empty((0,), dtype=torch.float32, device=dev)
    return final_out, final_lse, final_qscale


def _launch_query_prep(
    ctx: _DispatchContext,
    q_in: torch.Tensor,
    qi8: torch.Tensor,
    qsc: torch.Tensor,
    q_ctas: int,
) -> None:
    """Launch fused signed-RHT INT8 query prep and/or sparse live-tail bitmask packing."""
    plan = ctx.plan
    tm = ctx.tail_mask
    orig = ctx.orig_route
    with device_context(ctx.dev):
        trellis_kv_prep_query_int8_kernel[(q_ctas + tm.ctas,)](
            q_in,
            qi8,
            qsc,
            _stride_if(q_in, 0, ctx.has_frozen and ctx.batch > 1),
            _stride_if(q_in, 2, ctx.has_frozen and ctx.q_heads > 1),
            _stride_if(q_in, 1, ctx.has_frozen and ctx.seq_q > 1),
            ctx.q_heads,
            ctx.kv_heads,
            ctx.seq_q,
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
            ctx.max_pages,
            orig.max_blocks,
            tm.words,
            gqa=plan.gqa,
            pack_gqa=ctx.has_frozen and plan.pack_gqa_frozen,
            head_dim=ctx.head_dim,
            pack_per_query=ctx.has_frozen and plan.use_per_query_frozen,
            m_pad_per_q=plan.m_pad_per_q,
            frozen_group_q=plan.frozen_group_q,
            has_q_prep=ctx.has_frozen,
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


def _run_frozen_stage(
    ctx: _DispatchContext,
    pool_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    page_table: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    query_offsets: torch.Tensor | None,
    q_off_scalar: int,
    eff_frozen_left: int,
    eff_frozen_right: int,
    key_bpw: int,
    value_bpw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run query prep, optional sparse-union build, and primary/fallback frozen KV passes."""
    plan = ctx.plan
    assert plan.frozen_pass is not None
    key_bitstreams, key_scale, value_bitstreams, value_scale = pool_bufs
    q_int8 = torch.empty(
        (ctx.batch, plan.h_eff_frozen, plan.m_pad, ctx.head_dim), dtype=torch.int8, device=ctx.dev
    )
    q_scale = torch.empty(
        (ctx.batch, plan.h_eff_frozen, plan.m_pad), dtype=torch.float32, device=ctx.dev
    )
    out_rot = torch.empty(
        (ctx.batch, plan.h_eff_frozen, plan.eff_split_k, plan.m_out, ctx.head_dim),
        dtype=torch.float32,
        device=ctx.dev,
    )
    lse = torch.empty(
        (ctx.batch, plan.h_eff_frozen, plan.eff_split_k, plan.m_out),
        dtype=torch.float32,
        device=ctx.dev,
    )
    _launch_query_prep(ctx, ctx.query, q_int8, q_scale, ctx.batch * plan.h_eff_frozen * plan.m_pad)

    has_page_table = page_table is not None
    pt_arg = page_table if page_table is not None else ctx.dummy_i32
    pt_sb = _stride_if(page_table, 0, ctx.batch > 1)
    pt_sp = _stride_if(page_table, 1, ctx.max_pages > 1)
    tail_len_arg = tail_len if tail_len is not None else ctx.dummy_i32
    has_tail_len = tail_len is not None and ctx.tail_cap > 0
    q_offsets_arg = query_offsets if query_offsets is not None else ctx.dummy_i32
    q_off_scalar_arg = max(0, q_off_scalar)

    active_route = ctx.orig_route
    if plan.use_sparse_union:
        active_route = _build_sparse_union_buffers(
            dev=ctx.dev,
            batch=ctx.batch,
            kv_heads=ctx.kv_heads,
            seq_q=ctx.seq_q,
            max_valid_blk=plan.max_valid_blk,
            frozen_group_q=plan.frozen_group_q,
            n_union_groups=plan.n_union_groups,
            u_cap=plan.u_cap,
            sparse_per_head=ctx.sparse_per_head,
            sparse_per_query=ctx.sparse_per_query,
            has_num_blocks=ctx.has_num_blocks,
            block_tokens=ctx.block_tokens,
            orig=ctx.orig_route,
            q_offsets_arg=q_offsets_arg,
            win_left=eff_frozen_left,
            win_right=eff_frozen_right,
            q_offset_scalar=q_off_scalar_arg,
            has_q_offsets=query_offsets is not None,
            np_arg=ctx.np_arg,
            max_pages=ctx.max_pages,
            blks_per_page=plan.blks_per_page,
            has_frozen_page_cap=ctx.has_frozen_page_cap,
            plan=plan,
        )

    k_bs_s0 = _stride_if(key_bitstreams, 0, ctx.num_pool_pages > 1)
    k_sc_s0 = _stride_if(key_scale, 0, ctx.num_pool_pages > 1)
    v_bs_s0 = _stride_if(value_bitstreams, 0, ctx.num_pool_pages > 1)
    v_sc_s0 = _stride_if(value_scale, 0, ctx.num_pool_pages > 1)

    passes: list[tuple[FrozenPassPlan, bool]] = [(plan.frozen_pass, False)]
    if plan.fallback_pass is not None:
        passes.append((plan.fallback_pass, True))

    with device_context(ctx.dev):
        for run_pass, is_fb in passes:
            use_u = plan.use_sparse_union and (not is_fb)
            route = ctx.orig_route if is_fb else active_route
            run_pass.kernel[
                (
                    ctx.seq_q if is_fb else plan.m_blocks,
                    ctx.batch * plan.h_eff_frozen,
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
                ctx.seq_q,
                plan.m_pad,
                ctx.num_pool_pages,
                ctx.max_pages,
                route.max_blocks,
                ctx.tail_cap,
                eff_frozen_left,
                eff_frozen_right,
                q_off_scalar_arg,
                plan.eff_split_k,
                plan.h_eff_frozen,
                plan.n_union_groups,
                gqa=plan.gqa,
                pack_gqa=True if is_fb else plan.pack_gqa_frozen,
                has_page_table=has_page_table,
                is_sparse=True if is_fb else ctx.is_sparse,
                sparse_per_head=ctx.sparse_per_head,
                sparse_per_query=True if is_fb else plan.use_per_query_frozen,
                has_q_offsets=(not use_u) and (query_offsets is not None),
                has_win_left=(not use_u) and (eff_frozen_left >= 0),
                has_win_right=(not use_u) and (eff_frozen_right >= 0),
                has_tail_len=has_tail_len,
                block_m=run_pass.block_m,
                head_dim=ctx.head_dim,
                page_tok=ctx.page_tokens,
                k_bpw=key_bpw,
                v_bpw=value_bpw,
                block_tokens=ctx.block_tokens,
                has_num_blocks=True if use_u else ctx.has_num_blocks,
                has_union_mask=use_u,
                sparse_group_q=plan.frozen_group_q,
                is_fallback_m0=is_fb,
                fallback_m_pad=plan.frozen_pass.block_m if is_fb else 1,
                has_frozen_page_cap=ctx.has_frozen_page_cap,
                **run_pass.kwargs,
            )
    return out_rot, lse


def _run_separate_tail_stage(
    ctx: _DispatchContext,
    tail: _TailRuntime,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate split-K buffers and run the separate FlashAttention live-tail kernel."""
    assert tail.key is not None
    assert tail.value is not None
    assert tail.length is not None
    plan = ctx.plan
    tm = ctx.tail_mask
    tail_out = torch.empty(
        (ctx.batch, plan.h_eff_tail, plan.tail_split_k, plan.m_pad_tail, ctx.head_dim),
        dtype=torch.float32,
        device=ctx.dev,
    )
    tail_lse = torch.empty(
        (ctx.batch, plan.h_eff_tail, plan.tail_split_k, plan.m_pad_tail),
        dtype=torch.float32,
        device=ctx.dev,
    )
    with device_context(ctx.dev):
        trellis_kv_live_tail_attn_kernel[
            (plan.m_blocks_tail, ctx.batch * plan.h_eff_tail, plan.tail_split_k)
        ](
            ctx.query,
            tail.key,
            tail.value,
            tail.length,
            tail_out,
            tail_lse,
            _stride_if(ctx.query, 0, ctx.batch > 1),
            _stride_if(ctx.query, 2, ctx.q_heads > 1),
            _stride_if(ctx.query, 1, ctx.seq_q > 1),
            _stride_if(tail.key, 0, ctx.batch > 1),
            _stride_if(tail.key, 2, ctx.kv_heads > 1),
            _stride_if(tail.key, 1, ctx.tail_cap > 1),
            _stride_if(tail.value, 0, ctx.batch > 1),
            _stride_if(tail.value, 2, ctx.kv_heads > 1),
            _stride_if(tail.value, 1, ctx.tail_cap > 1),
            ctx.seq_q,
            ctx.tail_cap,
            plan.m_pad_tail,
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
            head_dim=ctx.head_dim,
            sparse_tail=tm.active,
            sparse_per_head=tm.per_head,
            sparse_per_query=tm.per_query,
            block_tokens=ctx.block_tokens,
            num_warps=plan.tail_num_warps,
            num_stages=plan.tail_num_stages,
            **plan.tail_kwargs,
        )
    return tail_out, tail_lse


def _build_fused_tail_kwargs(ctx: _DispatchContext, tail: _TailRuntime) -> dict[str, object]:
    """Build fused small-tail kwargs passed into ``trellis_kv_split_reduce_unrotate_kernel``."""
    assert tail.key is not None
    assert tail.value is not None
    assert tail.length is not None
    tm = ctx.tail_mask
    return {
        "q_ptr": ctx.query,
        "tk_ptr": tail.key,
        "tv_ptr": tail.value,
        "tail_len_ptr": tail.length,
        "tail_mask_ptr": tm.buf if tm.active else None,
        "q_sb": _stride_if(ctx.query, 0, ctx.batch > 1),
        "q_sh": _stride_if(ctx.query, 2, ctx.q_heads > 1),
        "q_ss": _stride_if(ctx.query, 1, ctx.seq_q > 1),
        "tk_sb": _stride_if(tail.key, 0, ctx.batch > 1),
        "tk_sh": _stride_if(tail.key, 2, ctx.kv_heads > 1),
        "tk_st": _stride_if(tail.key, 1, ctx.tail_cap > 1),
        "tv_sb": _stride_if(tail.value, 0, ctx.batch > 1),
        "tv_sh": _stride_if(tail.value, 2, ctx.kv_heads > 1),
        "tv_st": _stride_if(tail.value, 1, ctx.tail_cap > 1),
        "tm_sb": tm.sb,
        "tm_sh": tm.sh,
        "tm_sq": tm.sq,
        "tail_cap": ctx.tail_cap,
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
        "block_tokens": ctx.block_tokens,
    }


def _run_reduce_and_epilogue_stage(
    ctx: _DispatchContext,
    *,
    frozen_bufs: tuple[torch.Tensor, torch.Tensor],
    tail_bufs: tuple[torch.Tensor, torch.Tensor],
    final_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tail: _TailRuntime,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    epilogue: _ConvRotEpilogue,
) -> None:
    """Run optional pre-reduce, Split-KV unrotate/reduce, and ConvRot INT8 quantization."""
    plan = ctx.plan
    out_rot, lse = frozen_bufs
    tail_out, tail_lse = tail_bufs
    final_out, final_lse, final_qscale = final_bufs

    sinks_arg = sinks if sinks is not None else final_lse
    sinks_stride = _stride_if(sinks, 0, ctx.q_heads > 1)
    has_gate = attn_gate is not None
    gate_arg = attn_gate if attn_gate is not None else final_lse
    gate_is_scalar = bool(attn_gate is not None and attn_gate.shape[-1] == 1)
    gate_sd = _stride_if(attn_gate, 3, not gate_is_scalar)

    reduce_out_rot, reduce_lse = out_rot, lse
    reduce_m_out = plan.m_out
    reduce_split_k = plan.eff_split_k
    reduce_frozen_flat = False
    if plan.run_pre_reduce is not None:
        reduce_out_rot, reduce_lse, reduce_split_k = plan.run_pre_reduce(out_rot, lse)
        reduce_m_out = 1
        reduce_frozen_flat = True

    fused_tail_kwargs = _build_fused_tail_kwargs(ctx, tail) if plan.use_fused_small_tail else {}
    reduce_dst = (
        torch.empty(
            (ctx.batch, ctx.seq_q, ctx.q_heads, ctx.head_dim),
            dtype=ctx.query.dtype,
            device=ctx.dev,
        )
        if (epilogue.is_convrot and not epilogue.use_fused)
        else final_out
    )
    rot_buf = (
        torch.empty((plan.total_rows, ctx.head_dim), dtype=torch.float32, device=ctx.dev)
        if epilogue.needs_rot_buf
        else final_qscale
    )
    grp_amax = (
        torch.empty((plan.total_tokens, ctx.q_heads), dtype=torch.float32, device=ctx.dev)
        if (epilogue.needs_rot_buf and (not epilogue.needs_stride64))
        else final_qscale
    )
    static_scale_arg = epilogue.input_scale if epilogue.input_scale is not None else final_qscale
    with device_context(ctx.dev):
        trellis_kv_split_reduce_unrotate_kernel[(plan.total_rows,)](
            reduce_out_rot,
            reduce_lse,
            tail_out,
            tail_lse,
            sinks_arg,
            reduce_dst,
            final_lse,
            sinks_stride,
            ctx.q_heads,
            ctx.kv_heads,
            ctx.seq_q,
            reduce_m_out,
            reduce_split_k,
            plan.m_pad_tail,
            plan.tail_split_k,
            gqa=plan.gqa,
            pack_gqa=plan.pack_gqa_tail,
            head_dim=ctx.head_dim,
            has_frozen=ctx.has_frozen,
            has_tail=ctx.has_tail,
            has_sinks=sinks is not None,
            frozen_per_query=plan.use_per_query_frozen,
            m_pad_per_q=plan.m_out_per_q,
            frozen_group_q=plan.frozen_group_q,
            frozen_flat=reduce_frozen_flat,
            gate_ptr=gate_arg,
            gate_sb=_stride_if(attn_gate, 0, ctx.batch > 1),
            gate_sq=_stride_if(attn_gate, 1, ctx.seq_q > 1),
            gate_sh=_stride_if(attn_gate, 2, ctx.q_heads > 1),
            gate_sd=gate_sd,
            has_gate=has_gate,
            gate_is_scalar=gate_is_scalar,
            gate_contig_d=gate_is_scalar or (gate_sd == 1),
            rot_buf_ptr=rot_buf,
            grp_amax_ptr=grp_amax,
            done_cnt_ptr=ctx.done_cnt,
            static_scale_ptr=static_scale_arg,
            scale_ptr=final_qscale,
            convrot_h4_groups=min(epilogue.group_size, ctx.head_dim) if epilogue.use_fused else 0,
            needs_stride64=epilogue.needs_stride64,
            has_static_scale=epilogue.use_fused and (epilogue.input_scale is not None),
            use_last_cta_quant=epilogue.use_last_cta,
            num_heads_pad=triton.next_power_of_2(ctx.q_heads) if epilogue.use_last_cta else 1,
            block_s=plan.reduce_block_s,
            accelerator_backend=plan.accel_backend,
            recip_scale=plan.recip_scale,
            num_pages_ptr=ctx.np_arg,
            has_num_pages=ctx.has_num_pages,
            num_warps=plan.reduce_num_warps,
            **fused_tail_kwargs,
            **plan.reduce_kwargs,
        )
    if epilogue.needs_rot_buf and (not epilogue.use_last_cta):
        _launch_parallel_convrot_quantize(
            rot_buf=rot_buf,
            grp_amax=grp_amax,
            convrot_input_scale=epilogue.input_scale,
            final_out=final_out,
            final_qscale=final_qscale,
            total_tokens=plan.total_tokens,
            q_heads=ctx.q_heads,
            head_dim=ctx.head_dim,
            needs_stride64=epilogue.needs_stride64,
            plan=plan,
        )
    elif epilogue.is_convrot and (not epilogue.use_fused):
        in_features = ctx.q_heads * ctx.head_dim
        rotate_quantize_input(
            reduce_dst.reshape(plan.total_tokens, in_features),
            final_out.reshape(plan.total_tokens, in_features),
            final_qscale.reshape(plan.total_tokens),
            epilogue.group_size,
            input_scale=epilogue.input_scale,
        )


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
    plan: AttentionPlan,
) -> None:
    """Launch parallel ConvRot INT8 quantization after per-head H4 reduce."""
    with device_context(rot_buf.device):
        if needs_stride64:
            static_scale_arg = (
                convrot_input_scale if convrot_input_scale is not None else final_qscale
            )
            num_groups = q_heads // 2
            num_groups_pad = triton.next_power_of_2(num_groups)
            trellis_kv_quantize_convrot_stride64_kernel[(total_tokens,)](
                rot_buf,
                static_scale_arg,
                final_out,
                final_qscale,
                num_groups,
                num_groups_pad=num_groups_pad,
                has_static_scale=convrot_input_scale is not None,
                recip_scale=plan.recip_scale,
                num_warps=min(8, max(2, num_groups_pad // 2)),
                **plan.quant_stride64_kwargs,
            )
            return
        trellis_kv_quantize_convrot_groups_kernel[(total_tokens * q_heads,)](
            rot_buf,
            grp_amax,
            final_out,
            final_qscale,
            q_heads,
            num_heads_pad=triton.next_power_of_2(q_heads),
            head_dim=head_dim,
            recip_scale=plan.recip_scale,
            num_warps=1,
            **plan.quant_groups_kwargs,
        )


def run_trellis_kv_attention_dispatch(  # noqa: PLR0913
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
    block_tokens: int = 1,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None = None,
    scale: float,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None = None,
    query_offset_scalar: _SymInt = -1,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    key_bpw: int,
    value_bpw: int,
    backend: TrellisKVBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Trellis V=1 L=11 paged / block-sparse attention + live tail via active backend."""
    dev = query.device
    resolved_backend = (
        _resolve_backend(dev, op_name="trellis_attention") if backend is None else backend
    )

    batch, seq_q, q_heads, head_dim = query.shape
    num_pool_pages, kv_heads, page_tokens, _ = key_bitstreams.shape
    is_convrot = convrot_group_size > 0
    in_features = q_heads * head_dim

    final_out, final_lse, final_qscale = alloc_attention_outputs(query, is_convrot=is_convrot)
    if batch == 0:
        return final_out, final_lse, final_qscale

    is_sparse = block_indices is not None
    has_num_blocks = num_blocks is not None
    sparse_per_query = bool(is_sparse and block_indices is not None and block_indices.shape[1] > 1)
    sparse_per_head = bool(
        is_sparse
        and block_indices is not None
        and block_indices.ndim == 4
        and block_indices.shape[2] > 1
    )
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    max_blocks = int(block_indices.shape[-1]) if block_indices is not None else 0
    tail_cap = int(tail_key.shape[1]) if tail_key is not None else 0

    has_frozen = (num_pool_pages > 0) and (max_pages > 0) and (not is_sparse or max_blocks > 0)
    has_tail = (
        tail_key is not None and tail_value is not None and tail_len is not None and tail_cap > 0
    )
    if not has_frozen and not has_tail:
        return _fill_empty_attention_outputs(
            final_out,
            final_lse,
            final_qscale,
            is_convrot=is_convrot,
            convrot_input_scale=convrot_input_scale,
            sinks=sinks,
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
        )

    frozen_left, frozen_right, tail_left, tail_right = _resolve_attention_windows(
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

    use_fused_convrot = is_convrot and ((convrot_group_size <= head_dim) or (in_features <= 4096))
    needs_stride64 = use_fused_convrot and (convrot_group_size == 256) and (head_dim == 128)
    needs_rot_buf = use_fused_convrot and ((convrot_input_scale is None) or needs_stride64)

    plan = resolved_backend.plan_attention(
        dev,
        AttentionInputs(
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_tokens=page_tokens,
            max_pages=max_pages,
            max_blocks=max_blocks,
            tail_cap=tail_cap,
            has_frozen=has_frozen,
            has_tail=has_tail,
            is_sparse=is_sparse,
            sparse_per_query=sparse_per_query,
            has_sparse_window=has_sparse_window,
            frozen_left=frozen_left,
            use_fused_convrot=use_fused_convrot,
            needs_rot_buf=needs_rot_buf,
            block_tokens=block_tokens,
        ),
    )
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
    orig_route = _make_orig_sparse_route(
        block_indices,
        num_blocks,
        dummy_i32,
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
        max_blocks=max_blocks,
        sparse_per_head=sparse_per_head,
        sparse_per_query=sparse_per_query,
    )
    epilogue = _ConvRotEpilogue(
        is_convrot=is_convrot,
        use_fused=use_fused_convrot,
        needs_stride64=needs_stride64,
        needs_rot_buf=needs_rot_buf,
        use_last_cta=plan.use_last_cta_quant,
        group_size=convrot_group_size,
        input_scale=convrot_input_scale,
    )
    tail = _TailRuntime(
        key=tail_key, value=tail_value, length=tail_len, left=tail_left, right=tail_right
    )

    with device_context(dev):
        use_sparse_tail_mask = has_tail and is_sparse and (tail_cap >= block_tokens)
        tail_mask = _prepare_sparse_tail_mask(
            dev=dev,
            batch=batch,
            seq_q=seq_q,
            kv_heads=kv_heads,
            tail_cap=tail_cap,
            block_tokens=block_tokens,
            active=use_sparse_tail_mask,
            per_query=use_sparse_tail_mask and sparse_per_query and (seq_q > 1),
            per_head=use_sparse_tail_mask and sparse_per_head,
            dummy_i32=dummy_i32,
        )
        done_cnt = (
            acquire_last_cta_counters(dev, plan.total_tokens)
            if epilogue.use_last_cta
            else dummy_i32
        )

        ctx = _DispatchContext(
            dev=dev,
            query=query,
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_tokens=page_tokens,
            num_pool_pages=num_pool_pages,
            max_pages=max_pages,
            tail_cap=tail_cap,
            scale=scale,
            has_frozen=has_frozen,
            has_tail=has_tail,
            is_sparse=is_sparse,
            block_tokens=block_tokens,
            has_num_blocks=has_num_blocks,
            sparse_per_head=sparse_per_head,
            sparse_per_query=sparse_per_query,
            has_num_pages=num_pages is not None,
            has_frozen_page_cap=is_sparse and (num_pages is not None),
            dummy_i32=dummy_i32,
            np_arg=num_pages if num_pages is not None else dummy_i32,
            orig_route=orig_route,
            tail_mask=tail_mask,
            done_cnt=done_cnt,
            plan=plan,
        )

        if has_frozen:
            frozen_bufs = _run_frozen_stage(
                ctx,
                (key_bitstreams, key_scale, value_bitstreams, value_scale),
                page_table=page_table,
                tail_len=tail_len,
                query_offsets=query_offsets,
                q_off_scalar=q_off_scalar_int,
                eff_frozen_left=sparse_left if is_sparse else frozen_left,
                eff_frozen_right=sparse_right if is_sparse else frozen_right,
                key_bpw=key_bpw,
                value_bpw=value_bpw,
            )
        else:
            if tail_mask.active:
                _launch_query_prep(ctx, dummy_i32, dummy_i32, dummy_i32, 0)
            frozen_bufs = (final_out, final_lse)

        tail_bufs = (
            _run_separate_tail_stage(ctx, tail)
            if (has_tail and (not plan.use_fused_small_tail))
            else (final_out, final_lse)
        )
        _run_reduce_and_epilogue_stage(
            ctx,
            frozen_bufs=frozen_bufs,
            tail_bufs=tail_bufs,
            final_bufs=(final_out, final_lse, final_qscale),
            tail=tail,
            sinks=sinks,
            attn_gate=attn_gate,
            epilogue=epilogue,
        )

    return final_out, final_lse, final_qscale


__all__ = [
    "alloc_attention_outputs",
    "freeze_trellis_kv_pages_dispatch",
    "run_trellis_kv_attention_dispatch",
]
