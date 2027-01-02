"""Shared host orchestration, vendor routing, and kernel launches for sparse indexing."""

# Triton JITFunction grid launches are dynamically typed at the kernel-launch boundary.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton

from piper_kernels._norm.validation import Norm
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count

from . import kernels
from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from ._planning import next_power_of_2
from .contracts import (
    FUSED_SCORE_HIST_MAX_H,
    SparseIndexerBackend,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
    SparseIndexerScorePlan,
    hist_workspace_stride,
)

# Cap transient uint32 score workspace to 64 MiB (16M uint32 entries) so 1M-context prefill
# saturates all CUs/SMs (Q_chunk=64 at 262K blocks) while staying inside L2/Infinity Cache.
_MAX_SCORE_WORKSPACE_BYTES = 64 * 1024 * 1024


def _require_sparse_indexer_target(
    device: torch.device, *, operator: str = "sparse_indexer_topk"
) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def _resolve_backend(
    target: AcceleratorTarget,
    backend: SparseIndexerBackend | None,
) -> SparseIndexerBackend:
    if backend is not None:
        return backend
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR
    if target.is_amd_hip:
        return _AMD_VENDOR
    raise ValueError(f"sparse_indexer_topk has no native backend for {target}")


def select_score_plan(
    target: AcceleratorTarget,
    inputs: SparseIndexerScoreInputs,
    *,
    num_sms: int = 0,
    backend: SparseIndexerBackend | None = None,
) -> SparseIndexerScorePlan:
    """Resolve the vendor score launch plan for ``target`` and ``inputs``."""
    return _resolve_backend(target, backend).plan_score(target, inputs, num_sms=num_sms)


def select_radix_plan(
    target: AcceleratorTarget,
    inputs: SparseIndexerRadixInputs,
    *,
    num_sms: int = 0,
    backend: SparseIndexerBackend | None = None,
) -> SparseIndexerRadixPlan:
    """Resolve the vendor radix launch plan for ``target`` and ``inputs``."""
    return _resolve_backend(target, backend).plan_radix(target, inputs, num_sms=num_sms)


def fused_score_hist_geometry(h_idx: int, d_idx: int) -> tuple[int, int, int]:
    """Return structural ``(block_h, block_d, d_chunks)`` geometry for fused score+hist."""
    block_h = max(16, next_power_of_2(h_idx))
    d_chunks = 1 if d_idx <= 128 else 4
    block_d = max(32, next_power_of_2(d_idx)) if d_chunks == 1 else 64
    return block_h, block_d, d_chunks


@dataclass(frozen=True, slots=True)
class _WindowSpec:
    """Causal and sliding-window bounds shared by every sparse-indexer top-k kernel."""

    q_off_buf: torch.Tensor
    nkb_buf: torch.Tensor
    has_q_off: bool
    has_nkb: bool
    query_offset_scalar: int
    k_blocks: int
    top_k: int
    block_tokens: int
    window_left: int
    eff_right: int


@dataclass(frozen=True, slots=True)
class _TopkOutputs:
    """Pre-allocated output tensors for one ``sparse_indexer_topk`` call."""

    ids: torch.Tensor
    counts: torch.Tensor
    tail_starts: torch.Tensor
    tail_lens: torch.Tensor
    return_open_tail: bool


@dataclass(frozen=True, slots=True)
class _ScoreOperands:
    """Query, key, optional scales/weights, and score scale passed to a scoring kernel."""

    query: torch.Tensor
    key: torch.Tensor
    key_scales: torch.Tensor | None
    head_weights: torch.Tensor | None
    scale: float


@dataclass(frozen=True, slots=True)
class _RadixWorkspaces:
    """Transient chunk score, histogram, and candidate buffers for radix selection."""

    u_buf: torch.Tensor
    hist_buf: torch.Tensor | None
    cand_u: torch.Tensor | None
    cand_ids: torch.Tensor | None


def _allocate_workspaces(
    device: torch.device,
    *,
    batch: int,
    q_chunk_size: int,
    k_blocks: int,
    radix_plan: SparseIndexerRadixPlan,
    use_pdl_zero_hist: bool,
) -> _RadixWorkspaces:
    """Allocate bounded per-chunk score, histogram, and candidate buffers."""
    # Pad row stride to 16 uint32 (64B) so score_kernel avoids SGPR spills on non-div16
    # k_blocks and preserves 64B row alignment across rows (<= 60 B/row overhead).
    u_stride_k = ((k_blocks + 15) // 16) * 16
    u_buf = torch.empty((batch, q_chunk_size, u_stride_k), dtype=torch.uint32, device=device)[
        ..., :k_blocks
    ]
    max_chunk_rows = batch * q_chunk_size
    hist_buf: torch.Tensor | None = None
    if radix_plan.use_parallel_hist:
        hist_shape = (max_chunk_rows, hist_workspace_stride(radix_plan.hist_bits))
        hist_buf = (
            torch.empty(hist_shape, dtype=torch.int32, device=device)
            if use_pdl_zero_hist
            else torch.zeros(hist_shape, dtype=torch.int32, device=device)
        )
    cand_u = (
        torch.empty((max_chunk_rows, radix_plan.cand_cap), dtype=torch.uint32, device=device)
        if radix_plan.cand_cap > 0
        else None
    )
    cand_ids = (
        torch.empty((max_chunk_rows, radix_plan.cand_cap), dtype=torch.int32, device=device)
        if radix_plan.cand_cap > 0
        else None
    )
    return _RadixWorkspaces(u_buf=u_buf, hist_buf=hist_buf, cand_u=cand_u, cand_ids=cand_ids)


def _launch_short_fill(
    window: _WindowSpec,
    out: _TopkOutputs,
    *,
    batch: int,
    seq_q: int,
) -> None:
    """Fast path when ``top_k == 0`` or ``k_blocks <= top_k`` (skips scoring & workspace)."""
    block_n = min(2048, max(64, next_power_of_2(max(window.top_k, 1))))
    with device_context(out.ids.device):
        kernels.sparse_indexer_short_fill_kernel[(seq_q, batch)](
            window.q_off_buf,
            window.nkb_buf,
            out.ids,
            out.counts,
            out.tail_starts,
            out.tail_lens,
            out.ids.stride(0),
            out.ids.stride(1),
            out.counts.stride(0),
            out.counts.stride(1),
            window.query_offset_scalar,
            window.k_blocks,
            window.top_k,
            window.block_tokens,
            window.window_left,
            window.eff_right,
            has_q_offsets=window.has_q_off,
            has_num_key_blocks=window.has_nkb,
            store_open_tail=out.return_open_tail,
            block_n=block_n,
            num_warps=4,
        )


def _quantize_q_int8(
    query: torch.Tensor,
    head_weights: torch.Tensor | None,
    *,
    scale: float,
    use_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize queries to INT8 (acting as a primary-only PDL producer when ``use_pdl=True``)."""
    batch, seq_q, h_idx, d_idx = query.shape
    score_q = torch.empty((batch, seq_q, h_idx, d_idx), dtype=torch.int8, device=query.device)
    score_w = torch.empty((batch, seq_q, h_idx), dtype=torch.float32, device=query.device)
    w_buf = head_weights if head_weights is not None else query
    stride_wb = head_weights.stride(0) if head_weights is not None else 0
    stride_wq = head_weights.stride(1) if head_weights is not None else 0
    stride_wh = head_weights.stride(2) if head_weights is not None else 0
    with device_context(query.device):
        kernels.sparse_indexer_quantize_q_int8_kernel[(seq_q * h_idx, batch)](
            query,
            w_buf,
            score_q,
            score_w,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            stride_wb,
            stride_wq,
            stride_wh,
            score_q.stride(0),
            score_q.stride(1),
            score_q.stride(2),
            score_w.stride(0),
            score_w.stride(1),
            h_idx,
            d_idx,
            scale,
            has_weights=head_weights is not None,
            block_d=max(16, next_power_of_2(d_idx)),
            use_pdl=use_pdl,
            num_warps=4,
            **lds_only_fence_options(query.device),
        )
    return score_q, score_w


def _launch_fused_score_chunk(
    ops: _ScoreOperands,
    ws: _RadixWorkspaces,
    window: _WindowSpec,
    radix_plan: SparseIndexerRadixPlan,
    *,
    q_start: int,
    cur_q: int,
    use_pdl: bool,
    use_fused_hist: bool,
) -> None:
    """Launch decode fused INT8 score+hist (with optional primary-only PDL zero-hist)."""
    batch, _, h_idx, d_idx = ops.query.shape
    use_pdl_zero_hist = use_pdl and use_fused_hist and ws.hist_buf is not None
    fused_bh, fused_bd, fused_d_chunks = fused_score_hist_geometry(h_idx, d_idx)
    w_buf = ops.head_weights if ops.head_weights is not None else ops.query
    k_sc_buf = ops.key_scales if ops.key_scales is not None else ops.query
    h_arg = ws.hist_buf if ws.hist_buf is not None else window.q_off_buf
    h_stride = ws.hist_buf.stride(0) if ws.hist_buf is not None else 0
    # Only set launch_pdl=True when waiting on our own preceding zero_hist kernel.
    pdl_opts = {"launch_pdl": True} if use_pdl_zero_hist else {}
    lds_opts = lds_only_fence_options(
        AcceleratorTarget.from_device(ops.query.device), allow=not use_fused_hist
    )
    with device_context(ops.query.device):
        if use_pdl_zero_hist:
            assert ws.hist_buf is not None
            # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
            # zero_hist waits for any preceding unrelated producer before launching score_hist
            # early.
            kernels.sparse_indexer_zero_hist_kernel[(batch * cur_q,)](
                ws.hist_buf,
                ws.hist_buf.stride(0),
                hist_bits=radix_plan.hist_bits,
                use_pdl=True,
                num_warps=4,
            )

        kernels.sparse_indexer_score_hist_kernel[
            (radix_plan.fused_score_hist_splits, cur_q, batch)
        ](
            ops.query,
            ops.key,
            k_sc_buf,
            w_buf,
            window.q_off_buf,
            window.nkb_buf,
            ws.u_buf,
            h_arg,
            ops.query.stride(0),
            ops.query.stride(1),
            ops.query.stride(2),
            ops.key.stride(0),
            ops.key.stride(1),
            ops.key_scales.stride(0) if ops.key_scales is not None else 0,
            ops.head_weights.stride(0) if ops.head_weights is not None else 0,
            ops.head_weights.stride(1) if ops.head_weights is not None else 0,
            ops.head_weights.stride(2) if ops.head_weights is not None else 0,
            ws.u_buf.stride(0),
            ws.u_buf.stride(1),
            h_stride,
            q_start,
            window.query_offset_scalar,
            cur_q,
            window.k_blocks,
            h_idx,
            d_idx,
            window.top_k,
            radix_plan.fused_score_hist_splits,
            window.block_tokens,
            window.window_left,
            window.eff_right,
            ops.scale,
            has_weights=ops.head_weights is not None,
            has_q_offsets=window.has_q_off,
            has_num_key_blocks=window.has_nkb,
            exact_h=h_idx == fused_bh,
            exact_d=d_idx == fused_bd * fused_d_chunks,
            hist_bits=radix_plan.hist_bits,
            block_h=fused_bh,
            block_k=radix_plan.fused_score_hist_block_k,
            block_d=fused_bd,
            d_chunks=fused_d_chunks,
            compute_hist=use_fused_hist,
            hist_block=1024,
            wait_zero_pdl=use_pdl_zero_hist,
            use_pdl=use_pdl,
            num_warps=radix_plan.fused_score_hist_warps,
            num_stages=radix_plan.fused_score_hist_stages,
            **lds_opts,
            **pdl_opts,
        )


def _launch_score_chunk(
    ops: _ScoreOperands,
    u_buf: torch.Tensor,
    window: _WindowSpec,
    score_plan: SparseIndexerScorePlan,
    *,
    q_start: int,
    cur_q: int,
    use_pdl: bool,
) -> None:
    """Score one query chunk into ``u_buf`` using ``sparse_indexer_score_kernel``."""
    batch, _, h_idx, d_idx = ops.query.shape
    is_int8_keys = ops.key.dtype is torch.int8
    q_subs = score_plan.q_subs if (is_int8_keys and d_idx <= score_plan.block_d) else 1
    num_k_tiles = triton.cdiv(window.k_blocks, score_plan.block_k)
    num_q_tiles = triton.cdiv(cur_q, score_plan.block_q * q_subs)
    score_grid = (
        (num_q_tiles, num_k_tiles, batch)
        if score_plan.swap_grid
        else (num_k_tiles, num_q_tiles, batch)
    )
    w_buf = ops.head_weights if ops.head_weights is not None else ops.query
    k_sc_buf = ops.key_scales if ops.key_scales is not None else ops.query
    # Only set launch_pdl=True when waiting on our own preceding quantize_q_int8 kernel.
    wait_q_pdl = is_int8_keys and use_pdl
    pdl_opts = {"launch_pdl": True} if wait_q_pdl else {}
    with device_context(ops.query.device):
        kernels.sparse_indexer_score_kernel[score_grid](
            ops.query,
            ops.key,
            k_sc_buf,
            w_buf,
            window.q_off_buf,
            window.nkb_buf,
            u_buf,
            ops.query.stride(0),
            ops.query.stride(1),
            ops.query.stride(2),
            ops.key.stride(0),
            ops.key.stride(1),
            ops.key_scales.stride(0) if ops.key_scales is not None else 0,
            ops.head_weights.stride(0) if ops.head_weights is not None else 0,
            ops.head_weights.stride(1) if ops.head_weights is not None else 0,
            ops.head_weights.stride(2) if ops.head_weights is not None else 0,
            u_buf.stride(0),
            u_buf.stride(1),
            q_start,
            window.query_offset_scalar,
            cur_q,
            window.k_blocks,
            h_idx,
            d_idx,
            window.top_k,
            window.block_tokens,
            window.window_left,
            window.eff_right,
            ops.scale,
            is_int8=is_int8_keys,
            has_weights=ops.head_weights is not None,
            has_q_offsets=window.has_q_off,
            has_num_key_blocks=window.has_nkb,
            use_ieee_dot=ops.query.dtype is torch.float32,
            single_h_chunk=h_idx <= score_plan.block_h,
            exact_h=h_idx == score_plan.block_h,
            exact_d=(d_idx % score_plan.block_d) == 0,
            swap_grid=score_plan.swap_grid,
            block_q=score_plan.block_q,
            block_h=score_plan.block_h,
            block_k=score_plan.block_k,
            block_d=score_plan.block_d,
            q_subs=q_subs,
            wait_q_pdl=wait_q_pdl,
            use_pdl=use_pdl,
            num_warps=score_plan.num_warps,
            num_stages=score_plan.num_stages,
            **lds_only_fence_options(ops.query.device),
            **pdl_opts,
        )


def _launch_radix_chunk(
    ws: _RadixWorkspaces,
    window: _WindowSpec,
    out: _TopkOutputs,
    radix_plan: SparseIndexerRadixPlan,
    *,
    q_start: int,
    cur_q: int,
    clear_hist: bool,
    use_pdl: bool,
    use_fused_hist: bool,
) -> None:
    """Select deterministic top-k block IDs for one scored query chunk."""
    cur_rows = ws.u_buf.shape[0] * cur_q
    target = AcceleratorTarget.from_device(ws.u_buf.device)
    pdl_opts = {"launch_pdl": True} if use_pdl else {}
    lds_opts = lds_only_fence_options(target)
    with device_context(ws.u_buf.device):
        if not (radix_plan.use_parallel_hist and ws.hist_buf is not None):
            kernels.sparse_indexer_radix_single_tile_kernel[(cur_rows,)](
                ws.u_buf,
                window.q_off_buf,
                window.nkb_buf,
                out.ids,
                out.counts,
                out.tail_starts,
                out.tail_lens,
                ws.u_buf.stride(0),
                ws.u_buf.stride(1),
                out.ids.stride(0),
                out.ids.stride(1),
                out.counts.stride(0),
                out.counts.stride(1),
                q_start,
                window.query_offset_scalar,
                cur_q,
                window.k_blocks,
                window.top_k,
                window.block_tokens,
                window.window_left,
                window.eff_right,
                has_q_offsets=window.has_q_off,
                has_num_key_blocks=window.has_nkb,
                store_open_tail=out.return_open_tail,
                block_n=radix_plan.block_n,
                use_pdl=use_pdl,
                num_warps=radix_plan.single_tile_warps,
                **lds_opts,
                **pdl_opts,
            )
            return

        if not use_fused_hist:
            kernels.sparse_indexer_radix_hist_kernel[(radix_plan.num_splits, cur_rows)](
                ws.u_buf,
                window.q_off_buf,
                window.nkb_buf,
                ws.hist_buf,
                ws.u_buf.stride(0),
                ws.u_buf.stride(1),
                ws.hist_buf.stride(0),
                q_start,
                window.query_offset_scalar,
                cur_q,
                window.k_blocks,
                window.top_k,
                radix_plan.num_splits,
                window.block_tokens,
                window.window_left,
                window.eff_right,
                has_q_offsets=window.has_q_off,
                has_num_key_blocks=window.has_nkb,
                hist_bits=radix_plan.hist_bits,
                block_n=radix_plan.block_n,
                use_pdl=use_pdl,
                num_warps=radix_plan.hist_warps,
                **lds_opts,
                **pdl_opts,
            )
        if ws.cand_u is not None and ws.cand_ids is not None:
            kernels.sparse_indexer_radix_filter_kernel[(radix_plan.num_splits, cur_rows)](
                ws.u_buf,
                window.q_off_buf,
                window.nkb_buf,
                ws.hist_buf,
                ws.cand_u,
                ws.cand_ids,
                ws.u_buf.stride(0),
                ws.u_buf.stride(1),
                ws.hist_buf.stride(0),
                ws.cand_u.stride(0),
                q_start,
                window.query_offset_scalar,
                cur_q,
                window.k_blocks,
                window.top_k,
                radix_plan.num_splits,
                radix_plan.cand_cap,
                window.block_tokens,
                window.window_left,
                window.eff_right,
                has_q_offsets=window.has_q_off,
                has_num_key_blocks=window.has_nkb,
                hist_bits=radix_plan.hist_bits,
                block_n=radix_plan.block_n,
                use_pdl=use_pdl,
                num_warps=radix_plan.filter_warps,
                **lds_opts,
                **pdl_opts,
            )
            has_cand_workspace = True
            cand_u_arg = ws.cand_u
            cand_ids_arg = ws.cand_ids
            cand_stride = ws.cand_u.stride(0)
            top_k_pad = max(16, next_power_of_2(window.top_k))
        else:
            has_cand_workspace = False
            cand_u_arg = ws.u_buf
            cand_ids_arg = out.ids
            cand_stride = 0
            top_k_pad = 16
        kernels.sparse_indexer_radix_finalize_kernel[(cur_rows,)](
            ws.u_buf,
            ws.hist_buf,
            cand_u_arg,
            cand_ids_arg,
            window.q_off_buf,
            window.nkb_buf,
            out.ids,
            out.counts,
            out.tail_starts,
            out.tail_lens,
            ws.u_buf.stride(0),
            ws.u_buf.stride(1),
            ws.hist_buf.stride(0),
            cand_stride,
            out.ids.stride(0),
            out.ids.stride(1),
            out.counts.stride(0),
            out.counts.stride(1),
            q_start,
            window.query_offset_scalar,
            cur_q,
            window.k_blocks,
            window.top_k,
            radix_plan.cand_cap,
            window.block_tokens,
            window.window_left,
            window.eff_right,
            has_q_offsets=window.has_q_off,
            has_num_key_blocks=window.has_nkb,
            store_open_tail=out.return_open_tail,
            hist_bits=radix_plan.hist_bits,
            block_n=radix_plan.finalize_block_n,
            reg_cap=radix_plan.finalize_reg_cap,
            top_k_pad=top_k_pad,
            has_cand_workspace=has_cand_workspace,
            clear_hist=clear_hist,
            use_pdl=use_pdl,
            num_warps=radix_plan.finalize_warps,
            **lds_only_fence_options(target, allow=not has_cand_workspace),
            **pdl_opts,
        )


def sparse_indexer_topk_dispatch(  # noqa: PLR0913 - validated sparse_indexer_topk operand surface
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None,
    block_tokens: int,
    scale: float,
    window_left: int,
    eff_right: int,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
    key_scales: torch.Tensor | None = None,
    backend: SparseIndexerBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused ReLU-sum scoring + deterministic radix ``topk_per_row`` on GPU."""
    device = query.device
    target = _require_sparse_indexer_target(device, operator="sparse_indexer_topk")

    batch, seq_q, h_idx, d_idx = query.shape
    k_blocks = key.shape[1]

    out_ids = torch.empty((batch, seq_q, top_k), dtype=torch.int32, device=device)
    out_counts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    if return_open_tail:
        out_tail_starts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
        out_tail_lens = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    else:
        out_tail_starts = torch.empty((0,), dtype=torch.int32, device=device)
        out_tail_lens = torch.empty((0,), dtype=torch.int32, device=device)
    out = _TopkOutputs(out_ids, out_counts, out_tail_starts, out_tail_lens, return_open_tail)

    if batch == 0 or seq_q == 0:
        return out.ids, out.counts, out.tail_starts, out.tail_lens

    window = _WindowSpec(
        q_off_buf=query_offsets if query_offsets is not None else out.counts,
        nkb_buf=num_key_blocks if num_key_blocks is not None else out.counts,
        has_q_off=query_offsets is not None,
        has_nkb=num_key_blocks is not None,
        query_offset_scalar=query_offset_scalar,
        k_blocks=k_blocks,
        top_k=top_k,
        block_tokens=block_tokens,
        window_left=window_left,
        eff_right=eff_right,
    )

    if top_k == 0 or k_blocks <= top_k:
        _launch_short_fill(window, out, batch=batch, seq_q=seq_q)
        return out.ids, out.counts, out.tail_starts, out.tail_lens

    # Bounded query chunking so transient uint32 score buffer stays <= 64 MiB.
    max_rows = max(batch, (_MAX_SCORE_WORKSPACE_BYTES // 4) // k_blocks)
    q_chunk_size = min(seq_q, max(1, max_rows // batch))

    num_sms = device_multiprocessor_count(device)
    is_int8_keys = key.dtype is torch.int8
    score_plan = select_score_plan(
        target,
        SparseIndexerScoreInputs(
            q_chunk=q_chunk_size,
            k_blocks=k_blocks,
            h_idx=h_idx,
            d_idx=d_idx,
            is_int8=is_int8_keys,
            is_fp32=not is_int8_keys and query.dtype is torch.float32,
            batch=batch,
        ),
        num_sms=num_sms,
        backend=backend,
    )

    # Only align q_chunk_size down to block_q when workspace limits actually split seq_q.
    if q_chunk_size < seq_q and q_chunk_size > score_plan.block_q:
        q_chunk_size = (q_chunk_size // score_plan.block_q) * score_plan.block_q

    radix_plan = select_radix_plan(
        target,
        SparseIndexerRadixInputs(
            max_chunk_rows=batch * q_chunk_size,
            k_blocks=k_blocks,
            top_k=top_k,
            q_chunk=q_chunk_size,
            d_idx=d_idx,
        ),
        num_sms=num_sms,
        backend=backend,
    )

    clear_hist = seq_q > q_chunk_size
    use_pdl = radix_plan.use_pdl and not clear_hist
    use_fused_score = (
        is_int8_keys
        and radix_plan.fused_score_hist_splits > 0
        and h_idx <= FUSED_SCORE_HIST_MAX_H
        and d_idx <= 256
    )
    use_fused_hist = (
        use_fused_score and radix_plan.use_parallel_hist and radix_plan.fuse_hist_in_score
    )
    ws = _allocate_workspaces(
        device,
        batch=batch,
        q_chunk_size=q_chunk_size,
        k_blocks=k_blocks,
        radix_plan=radix_plan,
        use_pdl_zero_hist=use_pdl and use_fused_hist,
    )

    if is_int8_keys and not use_fused_score:
        score_q, score_w = _quantize_q_int8(query, head_weights, scale=scale, use_pdl=use_pdl)
        score_ops = _ScoreOperands(score_q, key, key_scales, score_w, scale)
    else:
        score_ops = _ScoreOperands(query, key, key_scales, head_weights, scale)

    for q_start in range(0, seq_q, q_chunk_size):
        cur_q = min(q_chunk_size, seq_q - q_start)
        if use_fused_score:
            _launch_fused_score_chunk(
                score_ops,
                ws,
                window,
                radix_plan,
                q_start=q_start,
                cur_q=cur_q,
                use_pdl=use_pdl,
                use_fused_hist=use_fused_hist,
            )
        else:
            _launch_score_chunk(
                score_ops,
                ws.u_buf,
                window,
                score_plan,
                q_start=q_start,
                cur_q=cur_q,
                use_pdl=use_pdl,
            )
        _launch_radix_chunk(
            ws,
            window,
            out,
            radix_plan,
            q_start=q_start,
            cur_q=cur_q,
            clear_hist=clear_hist,
            use_pdl=use_pdl,
            use_fused_hist=use_fused_hist,
        )

    return out.ids, out.counts, out.tail_starts, out.tail_lens


def update_sparse_indexer_keys_dispatch_(  # noqa: PLR0913
    raw_keys: torch.Tensor,
    pooled_keys: torch.Tensor,
    *,
    block_tokens: int,
    tail_keys: torch.Tensor | None,
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    key_scales: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    start_pos_scalar: int,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm: Norm | None,
) -> torch.Tensor:
    """Launch fused block-key compression and circular tail-ring updates on GPU."""
    device = raw_keys.device
    if not torch.compiler.is_compiling():
        _require_sparse_indexer_target(device, operator="update_sparse_indexer_keys_")

    batch, seq_len, d_idx = raw_keys.shape
    max_blocks = pooled_keys.shape[1]

    out_num_blocks = torch.empty((batch,), dtype=torch.int32, device=device)
    if batch == 0:
        return out_num_blocks

    has_tail = block_tokens > 1 and tail_keys is not None
    has_norm = norm is not None
    is_layer_norm = norm is not None and norm.name == "layer"
    norm_weight = None if norm is None else norm._weight
    norm_bias = None if norm is None else norm._bias
    norm_eps = 1e-6 if norm is None else norm._eps_value
    norm_weight_offset = 0.0 if norm is None else norm._weight_offset_value
    has_norm_weight = has_norm and norm_weight is not None
    has_norm_bias = is_layer_norm and norm_bias is not None
    has_rope = cos is not None and sin is not None
    has_start_pos_tensor = start_pos is not None
    is_int8 = pooled_keys.dtype is torch.int8

    d_rope = int(cos.shape[-1]) if has_rope and cos is not None else 0
    block_d = max(16, next_power_of_2(d_idx))
    tail_ring_size = int(tail_keys.shape[1]) if has_tail and tail_keys is not None else 1
    num_rope_slots = tail_ring_size // block_tokens if has_tail else 1

    tk_buf = tail_keys if has_tail and tail_keys is not None else raw_keys
    stride_tkb = tail_keys.stride(0) if has_tail and tail_keys is not None else 0
    stride_tks = tail_keys.stride(1) if has_tail and tail_keys is not None else 0
    ks_buf = key_scales if is_int8 and key_scales is not None else raw_keys
    stride_ksb = key_scales.stride(0) if is_int8 and key_scales is not None else 0

    c_buf = cos if has_rope and cos is not None else raw_keys
    s_buf = sin if has_rope and sin is not None else raw_keys
    stride_cb = (0 if cos.shape[0] == 1 else cos.stride(0)) if has_rope and cos is not None else 0
    stride_cs = cos.stride(1) if has_rope and cos is not None else 0
    stride_sb = (0 if sin.shape[0] == 1 else sin.stride(0)) if has_rope and sin is not None else 0
    stride_ss = sin.stride(1) if has_rope and sin is not None else 0

    tc_buf = tail_cos if has_tail and has_rope and tail_cos is not None else c_buf
    ts_buf = tail_sin if has_tail and has_rope and tail_sin is not None else s_buf
    stride_tcb = tail_cos.stride(0) if has_tail and has_rope and tail_cos is not None else 0
    stride_tcs = tail_cos.stride(1) if has_tail and has_rope and tail_cos is not None else 0
    stride_tsb = tail_sin.stride(0) if has_tail and has_rope and tail_sin is not None else 0
    stride_tss = tail_sin.stride(1) if has_tail and has_rope and tail_sin is not None else 0

    nw_buf = norm_weight if has_norm_weight and norm_weight is not None else raw_keys
    nb_buf = norm_bias if has_norm_bias and norm_bias is not None else raw_keys
    sp_buf = start_pos if has_start_pos_tensor and start_pos is not None else out_num_blocks
    stride_sp = start_pos.stride(0) if has_start_pos_tensor and start_pos is not None else 0

    # Upper bound on newly completed blocks (worst case: old_tail_len = block_tokens - 1).
    # Single launch for all sequence lengths (decode, MTP, dynamic compile, and long prefill):
    # CTA g_idx == 0 compresses block 0 (if any) and then updates the circular tail ring.
    is_symbolic_seq = torch.compiler.is_compiling() or isinstance(seq_len, torch.SymInt)
    raw_max_new_blocks = (seq_len + block_tokens - 1) // block_tokens
    max_new_blocks = (
        torch.sym_max(1, raw_max_new_blocks) if is_symbolic_seq else max(1, raw_max_new_blocks)
    )
    with device_context(device):
        kernels.sparse_indexer_compress_keys_kernel[(max_new_blocks, batch)](
            raw_keys,
            tk_buf,
            pooled_keys,
            ks_buf,
            c_buf,
            s_buf,
            tc_buf,
            ts_buf,
            nw_buf,
            nb_buf,
            sp_buf,
            out_num_blocks,
            raw_keys.stride(0),
            raw_keys.stride(1),
            stride_tkb,
            stride_tks,
            pooled_keys.stride(0),
            pooled_keys.stride(1),
            stride_ksb,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tcs,
            stride_tsb,
            stride_tss,
            stride_sp,
            start_pos_scalar,
            seq_len,
            max_blocks,
            block_tokens,
            tail_ring_size,
            num_rope_slots,
            d_idx,
            d_rope,
            norm_eps,
            norm_weight_offset,
            has_tail=has_tail,
            has_norm=has_norm,
            is_layer_norm=is_layer_norm,
            has_norm_weight=has_norm_weight,
            has_norm_bias=has_norm_bias,
            has_rope=has_rope,
            has_start_pos_tensor=has_start_pos_tensor,
            quantize_int8=is_int8,
            block_d=block_d,
            num_warps=4,
            **lds_only_fence_options(device, allow=not has_tail),
        )

    return out_num_blocks


__all__ = [
    "fused_score_hist_geometry",
    "select_radix_plan",
    "select_score_plan",
    "sparse_indexer_topk_dispatch",
    "update_sparse_indexer_keys_dispatch_",
]
