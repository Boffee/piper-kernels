"""Shared vendor-neutral host orchestration and backend routing for Trellis V=1 L=11 KV ops."""

from __future__ import annotations

import torch

from piper_kernels._triton.runtime import supports_device
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8._head_epilogue import convrot_head_needs_rot_buf
from piper_kernels.weights._convrot.int8.dispatch import rotate_quantize_input

from ._launch import (
    TailRuntimeLaunch,
    launch_encode_pages,
    launch_frozen_stage,
    launch_prep_stage,
    launch_reduce_and_epilogue_stage,
    launch_separate_tail_stage,
    prepare_attention_launch,
)
from ._overlap import _SymInt
from .contracts import AttentionInputs, TrellisKVBackend


def _resolve_backend(device: torch.device, *, op_name: str) -> TrellisKVBackend:
    """Resolve the active vendor backend through its single ``backend.py`` front door."""
    if device.type == "cuda" and supports_device(device):
        target = AcceleratorTarget.from_device(device)
        if target.is_supported:
            if target.is_nvidia_cuda:
                from ._nvidia.backend import BACKEND as NVIDIA_BACKEND  # noqa: PLC0415

                return NVIDIA_BACKEND
            if target.is_amd_hip:
                from ._amd.backend import BACKEND as AMD_BACKEND  # noqa: PLC0415

                return AMD_BACKEND
    raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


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
    if num_new_pages == 0 or key_bitstreams.shape[0] == 0:
        return
    total_tokens = num_new_pages * kv_heads * page_tokens
    if key_bpw == value_bpw:
        launch_encode_pages(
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
            v_targets=(value, value_bitstreams, value_scale),
        )
        return
    launch_encode_pages(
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
    launch_encode_pages(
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

    final_out, final_lse, final_qscale = alloc_attention_outputs(query, is_convrot=is_convrot)
    if batch == 0:
        return final_out, final_lse, final_qscale

    is_sparse = block_indices is not None
    sparse_per_query = bool(block_indices is not None and block_indices.shape[1] > 1)
    sparse_per_head = bool(
        block_indices is not None and block_indices.ndim == 4 and block_indices.shape[2] > 1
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

    inp = AttentionInputs(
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
        needs_rot_buf=convrot_head_needs_rot_buf(
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=convrot_group_size,
            has_input_scale=convrot_input_scale is not None,
        ),
        block_tokens=block_tokens,
    )
    plan = resolved_backend.plan_attention(dev, inp)
    ctx = prepare_attention_launch(
        query,
        inp,
        plan,
        num_pool_pages=num_pool_pages,
        scale=scale,
        num_pages=num_pages,
        block_indices=block_indices,
        num_blocks=num_blocks,
        tail_len=tail_len,
        sparse_per_head=sparse_per_head,
    )
    tail = TailRuntimeLaunch(
        key=tail_key, value=tail_value, length=tail_len, left=tail_left, right=tail_right
    )

    q_bufs = launch_prep_stage(ctx)
    frozen_bufs = (
        launch_frozen_stage(
            ctx,
            q_bufs,
            (key_bitstreams, key_scale, value_bitstreams, value_scale),
            page_table=page_table,
            tail_len=tail_len,
            query_offsets=query_offsets,
            q_off_scalar=q_off_scalar_int,
            frozen_window=(
                sparse_left if is_sparse else frozen_left,
                sparse_right if is_sparse else frozen_right,
            ),
            bpw=(key_bpw, value_bpw),
        )
        if q_bufs is not None
        else (final_out, final_lse)
    )
    tail_bufs = (
        launch_separate_tail_stage(ctx, tail)
        if (has_tail and (not plan.use_fused_small_tail))
        else (final_out, final_lse)
    )
    # Keep q_int8/q_scale alive past separate live_tail allocations: SM12x PDL
    # overlaps live_tail with decode_m0 without gdc_wait, so releasing them early
    # allows PyTorch's caching allocator (and CUDA Graph pools) to alias tail_lse/
    # tail_out onto live decode_m0 inputs. Downstream stage1/reduce either serialize
    # on the stream or execute gdc_wait before writing any newly allocated buffer.
    del q_bufs
    unfused = launch_reduce_and_epilogue_stage(
        ctx,
        frozen_bufs=frozen_bufs,
        tail_bufs=tail_bufs,
        final_bufs=(final_out, final_lse, final_qscale),
        tail=tail,
        sinks=sinks,
        attn_gate=attn_gate,
        convrot_group_size=convrot_group_size,
        convrot_input_scale=convrot_input_scale,
    )
    if unfused is not None:
        total_tokens = batch * seq_q
        in_features = q_heads * head_dim
        rotate_quantize_input(
            unfused.reshape(total_tokens, in_features),
            final_out.reshape(total_tokens, in_features),
            final_qscale.reshape(total_tokens),
            convrot_group_size,
            input_scale=convrot_input_scale,
        )

    return final_out, final_lse, final_qscale


__all__ = [
    "alloc_attention_outputs",
    "freeze_trellis_kv_pages_dispatch",
    "run_trellis_kv_attention_dispatch",
]
