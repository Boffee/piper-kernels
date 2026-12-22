"""Shared host orchestration, vendor routing, and kernel launches for sparse indexing."""

# Triton JITFunction grid launches are dynamically typed at the kernel-launch boundary.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._rms_norm.validation import Norm
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count

from . import kernels
from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from ._tuning import next_power_of_2
from .contracts import (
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
    backend: SparseIndexerBackend | None = None,
) -> SparseIndexerScorePlan:
    """Resolve the vendor score launch plan for ``target`` and ``inputs``."""
    return _resolve_backend(target, backend).plan_score(target, inputs)


def select_radix_plan(
    target: AcceleratorTarget,
    inputs: SparseIndexerRadixInputs,
    *,
    num_sms: int = 0,
    backend: SparseIndexerBackend | None = None,
) -> SparseIndexerRadixPlan:
    """Resolve the vendor radix launch plan for ``target`` and ``inputs``."""
    return _resolve_backend(target, backend).plan_radix(target, inputs, num_sms=num_sms)


def fused_score_hist_launch_params(
    h_idx: int,
    d_idx: int,
    block_k: int,
) -> tuple[int, int, int, int, int]:
    """Return ``(block_h, block_d, d_chunks, num_warps, num_stages)`` for fused score+hist."""
    block_h = max(16, next_power_of_2(h_idx))
    d_chunks = 1 if d_idx <= 128 else 4
    block_d = max(32, next_power_of_2(d_idx)) if d_chunks == 1 else 64
    # Zero-spill schedule across sm80/86/89/120/121 & gfx1200/1201: D<=128 uses 4w/2s;
    # D>128 (4x64 chunks) uses 4w/1s at BK=64 and 8w/1s at BK=128.
    num_warps = 8 if (d_chunks > 1 and block_k > 64) else 4
    num_stages = 1 if d_chunks > 1 else 2
    return block_h, block_d, d_chunks, num_warps, num_stages


def sparse_indexer_topk_dispatch(  # noqa: PLR0912, PLR0913, PLR0915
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

    if batch == 0 or seq_q == 0:
        return out_ids, out_counts, out_tail_starts, out_tail_lens

    has_q_off = query_offsets is not None
    has_nkb = num_key_blocks is not None
    q_off_buf = query_offsets if query_offsets is not None else out_counts
    nkb_buf = num_key_blocks if num_key_blocks is not None else out_counts

    # Fast short-sequence / empty-key / top_k==0 path: skip scoring and workspace completely.
    if top_k == 0 or k_blocks <= top_k:
        block_n = min(2048, max(64, next_power_of_2(max(top_k, 1))))
        with device_context(device):
            kernels.sparse_indexer_short_fill_kernel[(seq_q, batch)](
                q_off_buf,
                nkb_buf,
                out_ids,
                out_counts,
                out_tail_starts,
                out_tail_lens,
                out_ids.stride(0),
                out_ids.stride(1),
                out_counts.stride(0),
                out_counts.stride(1),
                query_offset_scalar,
                k_blocks,
                top_k,
                block_tokens,
                window_left,
                eff_right,
                has_q_offsets=has_q_off,
                has_num_key_blocks=has_nkb,
                store_open_tail=return_open_tail,
                block_n=block_n,
                num_warps=4,
            )
        return out_ids, out_counts, out_tail_starts, out_tail_lens

    # Bounded query chunking so transient uint32 score buffer stays <= 64 MiB.
    max_rows = max(batch, (_MAX_SCORE_WORKSPACE_BYTES // 4) // k_blocks)
    q_chunk_cap = max(1, max_rows // batch)
    q_chunk_size = min(seq_q, q_chunk_cap)

    is_int8_keys = key.dtype is torch.int8
    is_fp32_score = not is_int8_keys and query.dtype is torch.float32
    score_plan = select_score_plan(
        target,
        SparseIndexerScoreInputs(
            q_chunk=q_chunk_size,
            k_blocks=k_blocks,
            h_idx=h_idx,
            d_idx=d_idx,
            is_int8=is_int8_keys,
            is_fp32=is_fp32_score,
        ),
        backend=backend,
    )

    block_q = score_plan.block_q
    block_h = score_plan.block_h
    block_k = score_plan.block_k
    block_d = score_plan.block_d
    if q_chunk_size > block_q:
        q_chunk_size = (q_chunk_size // block_q) * block_q

    # Pad row stride to 16 uint32 (64B) so score_kernel avoids SGPR spills on non-div16
    # k_blocks and preserves 64B row alignment across rows (<= 60 B/row overhead).
    u_stride_k = ((k_blocks + 15) // 16) * 16
    u_buf = torch.empty((batch, q_chunk_size, u_stride_k), dtype=torch.uint32, device=device)[
        ..., :k_blocks
    ]

    has_weights = head_weights is not None
    w_buf = head_weights if head_weights is not None else query
    stride_wb = head_weights.stride(0) if head_weights is not None else 0
    stride_wq = head_weights.stride(1) if head_weights is not None else 0
    stride_wh = head_weights.stride(2) if head_weights is not None else 0
    use_ieee_dot = query.dtype is torch.float32

    max_chunk_rows = batch * q_chunk_size
    radix_plan = select_radix_plan(
        target,
        SparseIndexerRadixInputs(
            max_chunk_rows=max_chunk_rows,
            k_blocks=k_blocks,
            top_k=top_k,
            q_chunk=q_chunk_size,
        ),
        num_sms=device_sm_count(device),
        backend=backend,
    )

    top_k_pad = max(16, next_power_of_2(top_k))
    clear_hist = seq_q > q_chunk_size
    use_pdl = radix_plan.use_pdl and not clear_hist
    pdl_opts: dict[str, object] = {"launch_pdl": True} if use_pdl else {}
    lds_opts = lds_only_fence_options(target.is_amd_hip)

    # Fused INT8 decode score + inline Q quant (+ optional post-loop Pass-0 hist when parallel).
    use_fused_score = (
        is_int8_keys
        and radix_plan.fused_score_hist_splits > 0
        and h_idx <= radix_plan.fused_score_hist_max_h
        and d_idx <= 256
    )
    use_fused_hist = (
        use_fused_score and radix_plan.use_parallel_hist and radix_plan.fuse_hist_in_score
    )
    use_pdl_zero_hist = use_pdl and use_fused_hist

    hist_buf: torch.Tensor | None = None
    cand_u: torch.Tensor | None = None
    cand_ids: torch.Tensor | None = None
    if radix_plan.use_parallel_hist:
        hist_shape = (max_chunk_rows, hist_workspace_stride(radix_plan.hist_bits))
        hist_buf = (
            torch.empty(hist_shape, dtype=torch.int32, device=device)
            if use_pdl_zero_hist
            else torch.zeros(hist_shape, dtype=torch.int32, device=device)
        )
    if radix_plan.cand_cap > 0:
        cand_u = torch.empty(
            (max_chunk_rows, radix_plan.cand_cap), dtype=torch.uint32, device=device
        )
        cand_ids = torch.empty(
            (max_chunk_rows, radix_plan.cand_cap), dtype=torch.int32, device=device
        )

    score_q = query
    score_w = w_buf
    score_swb, score_swq, score_swh = stride_wb, stride_wq, stride_wh
    score_has_weights = has_weights
    k_sc_buf = key_scales if key_scales is not None else query
    stride_ksb = key_scales.stride(0) if key_scales is not None else 0
    if is_int8_keys and not use_fused_score:
        score_q = torch.empty((batch, seq_q, h_idx, d_idx), dtype=torch.int8, device=device)
        score_w = torch.empty((batch, seq_q, h_idx), dtype=torch.float32, device=device)
        score_swb, score_swq, score_swh = score_w.stride(0), score_w.stride(1), score_w.stride(2)
        score_has_weights = True

    with device_context(device):
        if is_int8_keys and not use_fused_score:
            q_quant_bd = max(16, next_power_of_2(d_idx))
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
                has_weights=has_weights,
                block_d=q_quant_bd,
                use_pdl=use_pdl,
                num_warps=4,
                **pdl_opts,
            )

        for q_start in range(0, seq_q, q_chunk_size):
            cur_q = min(q_chunk_size, seq_q - q_start)
            cur_rows = batch * cur_q

            if use_pdl_zero_hist and hist_buf is not None:
                kernels.sparse_indexer_zero_hist_kernel[(cur_rows,)](
                    hist_buf,
                    hist_buf.stride(0),
                    hist_bits=radix_plan.hist_bits,
                    use_pdl=True,
                    num_warps=4,
                    **pdl_opts,
                )

            if use_fused_score:
                fused_bk = radix_plan.fused_score_hist_block_k
                fused_bh, fused_bd, fused_d_chunks, fused_warps, fused_stages = (
                    fused_score_hist_launch_params(h_idx, d_idx, fused_bk)
                )
                h_arg = hist_buf if hist_buf is not None else out_counts
                h_stride = hist_buf.stride(0) if hist_buf is not None else 0
                kernels.sparse_indexer_score_hist_kernel[
                    (radix_plan.fused_score_hist_splits, cur_q, batch)
                ](
                    query,
                    key,
                    k_sc_buf,
                    w_buf,
                    q_off_buf,
                    nkb_buf,
                    u_buf,
                    h_arg,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    key.stride(0),
                    key.stride(1),
                    stride_ksb,
                    stride_wb,
                    stride_wq,
                    stride_wh,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    h_stride,
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    h_idx,
                    d_idx,
                    top_k,
                    radix_plan.fused_score_hist_splits,
                    block_tokens,
                    window_left,
                    eff_right,
                    scale,
                    has_weights=has_weights,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    exact_h=h_idx == fused_bh,
                    exact_d=d_idx == fused_bd * fused_d_chunks,
                    hist_bits=radix_plan.hist_bits,
                    block_h=fused_bh,
                    block_k=fused_bk,
                    block_d=fused_bd,
                    d_chunks=fused_d_chunks,
                    compute_hist=use_fused_hist,
                    hist_block=1024,
                    wait_zero_pdl=use_pdl_zero_hist,
                    use_pdl=use_pdl,
                    num_warps=fused_warps,
                    num_stages=fused_stages,
                    **(lds_opts if not use_fused_hist else {}),
                    **pdl_opts,
                )
            else:
                q_subs = score_plan.q_subs if (is_int8_keys and d_idx <= block_d) else 1
                num_k_tiles = triton.cdiv(k_blocks, block_k)
                num_q_tiles = triton.cdiv(cur_q, block_q * q_subs)
                score_grid = (
                    (num_q_tiles, num_k_tiles, batch)
                    if score_plan.swap_grid
                    else (num_k_tiles, num_q_tiles, batch)
                )
                kernels.sparse_indexer_score_kernel[score_grid](
                    score_q,
                    key,
                    k_sc_buf,
                    score_w,
                    q_off_buf,
                    nkb_buf,
                    u_buf,
                    score_q.stride(0),
                    score_q.stride(1),
                    score_q.stride(2),
                    key.stride(0),
                    key.stride(1),
                    stride_ksb,
                    score_swb,
                    score_swq,
                    score_swh,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    h_idx,
                    d_idx,
                    top_k,
                    block_tokens,
                    window_left,
                    eff_right,
                    scale,
                    is_int8=is_int8_keys,
                    has_weights=score_has_weights,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    use_ieee_dot=use_ieee_dot,
                    single_h_chunk=h_idx <= block_h,
                    exact_h=h_idx == block_h,
                    exact_d=(d_idx % block_d) == 0,
                    swap_grid=score_plan.swap_grid,
                    block_q=block_q,
                    block_h=block_h,
                    block_k=block_k,
                    block_d=block_d,
                    q_subs=q_subs,
                    wait_q_pdl=is_int8_keys and use_pdl,
                    use_pdl=use_pdl,
                    num_warps=score_plan.num_warps,
                    num_stages=score_plan.num_stages,
                    **lds_opts,
                    **pdl_opts,
                )

            if (
                radix_plan.use_parallel_hist
                and hist_buf is not None
                and cand_u is not None
                and cand_ids is not None
            ):
                if not use_fused_hist:
                    kernels.sparse_indexer_radix_hist_kernel[(radix_plan.num_splits, cur_rows)](
                        u_buf,
                        q_off_buf,
                        nkb_buf,
                        hist_buf,
                        u_buf.stride(0),
                        u_buf.stride(1),
                        hist_buf.stride(0),
                        q_start,
                        query_offset_scalar,
                        cur_q,
                        k_blocks,
                        top_k,
                        radix_plan.num_splits,
                        block_tokens,
                        window_left,
                        eff_right,
                        has_q_offsets=has_q_off,
                        has_num_key_blocks=has_nkb,
                        hist_bits=radix_plan.hist_bits,
                        block_n=radix_plan.block_n,
                        use_pdl=use_pdl,
                        num_warps=radix_plan.hist_warps,
                        **lds_opts,
                        **pdl_opts,
                    )
                kernels.sparse_indexer_radix_filter_kernel[(radix_plan.num_splits, cur_rows)](
                    u_buf,
                    q_off_buf,
                    nkb_buf,
                    hist_buf,
                    cand_u,
                    cand_ids,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    hist_buf.stride(0),
                    cand_u.stride(0),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    radix_plan.num_splits,
                    radix_plan.cand_cap,
                    block_tokens,
                    window_left,
                    eff_right,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    hist_bits=radix_plan.hist_bits,
                    block_n=radix_plan.block_n,
                    use_pdl=use_pdl,
                    num_warps=radix_plan.filter_warps,
                    **lds_opts,
                    **pdl_opts,
                )
                kernels.sparse_indexer_radix_finalize_kernel[(cur_rows,)](
                    u_buf,
                    hist_buf,
                    cand_u,
                    cand_ids,
                    q_off_buf,
                    nkb_buf,
                    out_ids,
                    out_counts,
                    out_tail_starts,
                    out_tail_lens,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    hist_buf.stride(0),
                    cand_u.stride(0),
                    out_ids.stride(0),
                    out_ids.stride(1),
                    out_counts.stride(0),
                    out_counts.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    radix_plan.cand_cap,
                    block_tokens,
                    window_left,
                    eff_right,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    store_open_tail=return_open_tail,
                    hist_bits=radix_plan.hist_bits,
                    block_n=radix_plan.finalize_block_n,
                    reg_cap=radix_plan.finalize_reg_cap,
                    top_k_pad=top_k_pad,
                    clear_hist=clear_hist,
                    use_pdl=use_pdl,
                    num_warps=radix_plan.finalize_warps,
                    **pdl_opts,
                )
            elif k_blocks <= radix_plan.single_cta_block_n:
                kernels.sparse_indexer_radix_single_tile_kernel[(cur_rows,)](
                    u_buf,
                    q_off_buf,
                    nkb_buf,
                    out_ids,
                    out_counts,
                    out_tail_starts,
                    out_tail_lens,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    out_ids.stride(0),
                    out_ids.stride(1),
                    out_counts.stride(0),
                    out_counts.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    block_tokens,
                    window_left,
                    eff_right,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    store_open_tail=return_open_tail,
                    block_n=radix_plan.single_cta_block_n,
                    use_pdl=use_pdl,
                    num_warps=radix_plan.single_cta_warps,
                    **lds_opts,
                    **pdl_opts,
                )
            else:
                cu_1cta = cand_u if cand_u is not None else u_buf
                ci_1cta = cand_ids if cand_ids is not None else out_ids
                stride_cand_1cta = cand_u.stride(0) if cand_u is not None else 0
                kernels.sparse_indexer_radix_1cta_kernel[(cur_rows,)](
                    u_buf,
                    cu_1cta,
                    ci_1cta,
                    q_off_buf,
                    nkb_buf,
                    out_ids,
                    out_counts,
                    out_tail_starts,
                    out_tail_lens,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    stride_cand_1cta,
                    out_ids.stride(0),
                    out_ids.stride(1),
                    out_counts.stride(0),
                    out_counts.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    radix_plan.cand_cap,
                    block_tokens,
                    window_left,
                    eff_right,
                    has_q_offsets=has_q_off,
                    has_num_key_blocks=has_nkb,
                    store_open_tail=return_open_tail,
                    hist_bits=radix_plan.hist_bits,
                    block_n=radix_plan.single_cta_block_n,
                    reg_cap=radix_plan.single_cta_reg_cap,
                    use_pdl=use_pdl,
                    num_warps=radix_plan.single_cta_warps,
                    **pdl_opts,
                )

    return out_ids, out_counts, out_tail_starts, out_tail_lens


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
        )

    return out_num_blocks


__all__ = [
    "fused_score_hist_launch_params",
    "select_radix_plan",
    "select_score_plan",
    "sparse_indexer_topk_dispatch",
    "update_sparse_indexer_keys_dispatch_",
]
