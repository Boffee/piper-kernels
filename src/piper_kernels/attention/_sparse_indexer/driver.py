"""Host-side chunking, scratch workspace, and Triton launch orchestration for sparse indexing."""

# Triton JITFunction grid launches are dynamically typed at the kernel-launch boundary.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

from functools import lru_cache

import torch
import triton

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from ._amd import policy as _amd_policy
from ._nvidia import policy as _nvidia_policy
from .kernels import (
    _compress_and_update_small_kernel,
    _compress_blocks_parallel_kernel,
    _finalize_tail_and_counts_kernel,
    _sparse_indexer_quantize_q_int8_kernel,
    _sparse_indexer_radix_1cta_kernel,
    _sparse_indexer_radix_filter_kernel,
    _sparse_indexer_radix_finalize_kernel,
    _sparse_indexer_radix_hist_kernel,
    _sparse_indexer_score_hist_kernel,
    _sparse_indexer_score_kernel,
    _sparse_indexer_short_fill_kernel,
    _sparse_indexer_zero_hist_kernel,
    hist_workspace_stride,
)
from .policy import (
    next_power_of_2,
    select_portable_radix_schedule,
    select_portable_score_schedule,
)

# Cap transient uint32 score workspace to 64 MiB (16M uint32 entries) so 1M-context prefill
# saturates all CUs/SMs (Q_chunk=64 at 262K blocks) while staying inside L2/Infinity Cache.
_MAX_SCORE_WORKSPACE_BYTES = 64 * 1024 * 1024


@lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@lru_cache(maxsize=16)
def _device_target(device_index: int) -> AcceleratorTarget:
    return AcceleratorTarget.from_device(torch.device("cuda", device_index))


def sparse_indexer_topk_triton(  # noqa: PLR0912, PLR0913, PLR0915
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None,
    k_group: int,
    scale: float,
    window_left: int,
    eff_right: int,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
    key_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused ReLU-sum scoring + deterministic radix ``topk_per_row`` on GPU."""
    batch, seq_q, h_idx, d_idx = query.shape
    k_blocks = key.shape[1]
    device = query.device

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
            _sparse_indexer_short_fill_kernel[(seq_q, batch)](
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
                k_group,
                window_left,
                eff_right,
                HAS_Q_OFFSETS=has_q_off,
                HAS_NUM_KEY_BLOCKS=has_nkb,
                STORE_OPEN_TAIL=return_open_tail,
                BLOCK_N=block_n,
                num_warps=4,
            )
        return out_ids, out_counts, out_tail_starts, out_tail_lens

    # Bounded query chunking so transient uint32 score buffer stays <= 64 MiB.
    max_rows = max(batch, (_MAX_SCORE_WORKSPACE_BYTES // 4) // k_blocks)
    q_chunk_cap = max(1, max_rows // batch)
    q_chunk_size = min(seq_q, q_chunk_cap)

    dev_idx = 0 if device.index is None else int(device.index)
    target = _device_target(dev_idx)
    policy_mod = (
        _nvidia_policy
        if _nvidia_policy.supports_target(target)
        else (_amd_policy if _amd_policy.supports_target(target) else None)
    )
    is_int8_keys = key.dtype is torch.int8
    if policy_mod is not None:
        score_sched = policy_mod.select_score_schedule(
            target,
            q_chunk=q_chunk_size,
            k_blocks=k_blocks,
            h_idx=h_idx,
            d_idx=d_idx,
            dtype=query.dtype,
            key_dtype=key.dtype,
        )
    else:
        score_sched = select_portable_score_schedule(
            q_chunk_size, h_idx, d_idx, query.dtype, key_dtype=key.dtype
        )

    block_q = score_sched.block_q
    block_h = score_sched.block_h
    block_k = score_sched.block_k
    block_d = score_sched.block_d
    if q_chunk_size > block_q:
        q_chunk_size = (q_chunk_size // block_q) * block_q

    u_buf = torch.empty((batch, q_chunk_size, k_blocks), dtype=torch.uint32, device=device)

    has_weights = head_weights is not None
    w_buf = head_weights if head_weights is not None else query
    stride_wb = head_weights.stride(0) if head_weights is not None else 0
    stride_wq = head_weights.stride(1) if head_weights is not None else 0
    stride_wh = head_weights.stride(2) if head_weights is not None else 0
    use_ieee_dot = query.dtype is torch.float32

    max_chunk_rows = batch * q_chunk_size
    if policy_mod is not None:
        radix_sched = policy_mod.select_radix_schedule(
            target,
            max_chunk_rows=max_chunk_rows,
            k_blocks=k_blocks,
            top_k=top_k,
            num_sms=_device_sm_count(dev_idx),
            q_chunk=q_chunk_size,
        )
    else:
        radix_sched = select_portable_radix_schedule(max_chunk_rows, k_blocks, top_k)

    top_k_pad = max(16, next_power_of_2(top_k))
    clear_hist = seq_q > q_chunk_size
    use_pdl = radix_sched.use_pdl and not clear_hist
    pdl_opts: dict[str, object] = {"launch_pdl": True} if use_pdl else {}

    # Fused INT8 decode score + inline Q quant (+ post-loop Pass-0 hist when parallel).
    use_fused_score = (
        is_int8_keys
        and radix_sched.fused_score_hist_splits > 0
        and h_idx <= radix_sched.fused_score_hist_max_h
        and d_idx <= 256
    )
    use_fused_hist = use_fused_score and radix_sched.use_parallel_hist
    use_pdl_zero_hist = use_pdl and use_fused_hist

    hist_buf: torch.Tensor | None = None
    cand_u: torch.Tensor | None = None
    cand_ids: torch.Tensor | None = None
    if radix_sched.use_parallel_hist:
        hist_shape = (max_chunk_rows, hist_workspace_stride(radix_sched.hist_bits))
        hist_buf = (
            torch.empty(hist_shape, dtype=torch.int32, device=device)
            if use_pdl_zero_hist
            else torch.zeros(hist_shape, dtype=torch.int32, device=device)
        )
    if radix_sched.cand_cap > 0:
        cand_u = torch.empty(
            (max_chunk_rows, radix_sched.cand_cap), dtype=torch.uint32, device=device
        )
        cand_ids = torch.empty(
            (max_chunk_rows, radix_sched.cand_cap), dtype=torch.int32, device=device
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
            _sparse_indexer_quantize_q_int8_kernel[(seq_q * h_idx, batch)](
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
                HAS_WEIGHTS=has_weights,
                BLOCK_D=q_quant_bd,
                USE_PDL=use_pdl,
                num_warps=4,
                **pdl_opts,
            )

        for q_start in range(0, seq_q, q_chunk_size):
            cur_q = min(q_chunk_size, seq_q - q_start)
            cur_rows = batch * cur_q

            if use_pdl_zero_hist and hist_buf is not None:
                _sparse_indexer_zero_hist_kernel[(cur_rows,)](
                    hist_buf,
                    hist_buf.stride(0),
                    HIST_BITS=radix_sched.hist_bits,
                    USE_PDL=True,
                    num_warps=4,
                    **pdl_opts,
                )

            if use_fused_score:
                fused_bh = max(16, next_power_of_2(h_idx))
                fused_d_chunks = 1 if d_idx <= 128 else 4
                fused_bd = max(32, next_power_of_2(d_idx)) if fused_d_chunks == 1 else 64
                fused_bk = radix_sched.fused_score_hist_block_k
                # Zero-spill schedule across SM80-121 & gfx120x: D<=128 uses 4w/2s;
                # D>128 (4x64 chunks) uses 4w/1s at BK=64 and 8w/1s at BK=128.
                fused_warps = 8 if (fused_d_chunks > 1 and fused_bk > 64) else 4
                fused_stages = 1 if fused_d_chunks > 1 else 2
                h_arg = hist_buf if hist_buf is not None else out_counts
                h_stride = hist_buf.stride(0) if hist_buf is not None else 0
                _sparse_indexer_score_hist_kernel[
                    (radix_sched.fused_score_hist_splits, cur_q, batch)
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
                    radix_sched.fused_score_hist_splits,
                    k_group,
                    window_left,
                    eff_right,
                    scale,
                    HAS_WEIGHTS=has_weights,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    EXACT_H=h_idx == fused_bh,
                    EXACT_D=d_idx == fused_bd * fused_d_chunks,
                    HIST_BITS=radix_sched.hist_bits,
                    BLOCK_H=fused_bh,
                    BLOCK_K=fused_bk,
                    BLOCK_D=fused_bd,
                    D_CHUNKS=fused_d_chunks,
                    COMPUTE_HIST=use_fused_hist,
                    HIST_BLOCK=1024,
                    WAIT_ZERO_PDL=use_pdl_zero_hist,
                    USE_PDL=use_pdl,
                    num_warps=fused_warps,
                    num_stages=fused_stages,
                    **pdl_opts,
                )
            else:
                q_subs = score_sched.q_subs if (is_int8_keys and d_idx <= block_d) else 1
                num_k_tiles = triton.cdiv(k_blocks, block_k)
                num_q_tiles = triton.cdiv(cur_q, block_q * q_subs)
                score_grid = (
                    (num_q_tiles, num_k_tiles, batch)
                    if score_sched.swap_grid
                    else (num_k_tiles, num_q_tiles, batch)
                )
                _sparse_indexer_score_kernel[score_grid](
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
                    k_group,
                    window_left,
                    eff_right,
                    scale,
                    IS_INT8=is_int8_keys,
                    HAS_WEIGHTS=score_has_weights,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    USE_IEEE_DOT=use_ieee_dot,
                    SINGLE_H_CHUNK=h_idx <= block_h,
                    EXACT_H=h_idx == block_h,
                    EXACT_D=(d_idx % block_d) == 0,
                    SWAP_GRID=score_sched.swap_grid,
                    BLOCK_Q=block_q,
                    BLOCK_H=block_h,
                    BLOCK_K=block_k,
                    BLOCK_D=block_d,
                    Q_SUBS=q_subs,
                    WAIT_Q_PDL=is_int8_keys and use_pdl,
                    USE_PDL=use_pdl,
                    num_warps=score_sched.num_warps,
                    num_stages=score_sched.num_stages,
                    **pdl_opts,
                )

            if (
                radix_sched.use_parallel_hist
                and hist_buf is not None
                and cand_u is not None
                and cand_ids is not None
            ):
                if not use_fused_hist:
                    _sparse_indexer_radix_hist_kernel[(radix_sched.num_splits, cur_rows)](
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
                        radix_sched.num_splits,
                        k_group,
                        window_left,
                        eff_right,
                        HAS_Q_OFFSETS=has_q_off,
                        HAS_NUM_KEY_BLOCKS=has_nkb,
                        HIST_BITS=radix_sched.hist_bits,
                        BLOCK_N=radix_sched.block_n,
                        USE_PDL=use_pdl,
                        num_warps=radix_sched.hist_warps,
                        **pdl_opts,
                    )
                _sparse_indexer_radix_filter_kernel[(radix_sched.num_splits, cur_rows)](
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
                    radix_sched.num_splits,
                    radix_sched.cand_cap,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    HIST_BITS=radix_sched.hist_bits,
                    BLOCK_N=radix_sched.block_n,
                    USE_PDL=use_pdl,
                    num_warps=radix_sched.filter_warps,
                    **pdl_opts,
                )
                _sparse_indexer_radix_finalize_kernel[(cur_rows,)](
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
                    radix_sched.cand_cap,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    STORE_OPEN_TAIL=return_open_tail,
                    HIST_BITS=radix_sched.hist_bits,
                    BLOCK_N=radix_sched.finalize_block_n,
                    REG_CAP=radix_sched.finalize_reg_cap,
                    TOP_K_PAD=top_k_pad,
                    CLEAR_HIST=clear_hist,
                    USE_PDL=use_pdl,
                    num_warps=radix_sched.finalize_warps,
                    **pdl_opts,
                )
            else:
                cu_1cta = cand_u if cand_u is not None else u_buf
                ci_1cta = cand_ids if cand_ids is not None else out_ids
                stride_cand_1cta = cand_u.stride(0) if cand_u is not None else 0
                _sparse_indexer_radix_1cta_kernel[(cur_rows,)](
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
                    radix_sched.cand_cap,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    STORE_OPEN_TAIL=return_open_tail,
                    HIST_BITS=radix_sched.hist_bits,
                    BLOCK_N=radix_sched.single_cta_block_n,
                    REG_CAP=radix_sched.single_cta_reg_cap,
                    SINGLE_TILE_8BIT=k_blocks <= radix_sched.single_cta_block_n,
                    USE_PDL=use_pdl,
                    num_warps=radix_sched.single_cta_warps,
                    **pdl_opts,
                )

    return out_ids, out_counts, out_tail_starts, out_tail_lens


def update_sparse_indexer_keys_triton_(  # noqa: PLR0913
    raw_keys: torch.Tensor,
    pooled_keys: torch.Tensor,
    num_tokens: torch.Tensor,
    *,
    k_group: int,
    tail_keys: torch.Tensor | None,
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    key_scales: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
    valid_tokens: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    """Launch fused Qwen4 block-key compression and open-tail maintenance kernels on GPU."""
    batch, seq_len, d_idx = raw_keys.shape
    max_blocks = pooled_keys.shape[1]
    device = raw_keys.device

    out_num_blocks = torch.empty((batch,), dtype=torch.int32, device=device)
    if batch == 0:
        return out_num_blocks

    has_tail = k_group > 1 and tail_keys is not None
    has_norm = norm_weight is not None
    has_rope = cos is not None and sin is not None
    has_valid = valid_tokens is not None
    is_int8 = pooled_keys.dtype is torch.int8

    d_rope = int(cos.shape[-1]) if has_rope and cos is not None else 0
    has_pass = has_rope and d_rope < d_idx
    block_d = max(16, next_power_of_2(d_idx))
    half_rope_pad = max(16, next_power_of_2(d_rope // 2)) if has_rope else 16
    pass_pad = max(16, next_power_of_2(d_idx - d_rope)) if has_pass else 16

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
    stride_tsb = tail_sin.stride(0) if has_tail and has_rope and tail_sin is not None else 0

    nw_buf = norm_weight if has_norm and norm_weight is not None else raw_keys
    vt_buf = valid_tokens if has_valid and valid_tokens is not None else num_tokens

    use_small = not isinstance(seq_len, torch.SymInt) and seq_len <= k_group
    with device_context(device):
        if use_small:
            _compress_and_update_small_kernel[(batch,)](
                raw_keys,
                tk_buf,
                pooled_keys,
                ks_buf,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                nw_buf,
                num_tokens,
                vt_buf,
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
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                norm_eps,
                norm_weight_offset,
                HAS_TAIL=has_tail,
                HAS_NORM=has_norm,
                HAS_ROPE=has_rope,
                HAS_PASS=has_pass,
                HAS_VALID_TOKENS=has_valid,
                COMMIT=commit,
                QUANTIZE_INT8=is_int8,
                BLOCK_D=block_d,
                HALF_ROPE_PAD=half_rope_pad,
                PASS_PAD=pass_pad,
                num_warps=4,
            )
        else:
            # Upper bound on newly completed blocks (worst case: tail_len = k_group - 1).
            max_new_blocks = max(1, (seq_len + k_group - 1) // k_group)
            _compress_blocks_parallel_kernel[(max_new_blocks, batch)](
                raw_keys,
                tk_buf,
                pooled_keys,
                ks_buf,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                nw_buf,
                num_tokens,
                vt_buf,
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
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                norm_eps,
                norm_weight_offset,
                HAS_TAIL=has_tail,
                HAS_NORM=has_norm,
                HAS_ROPE=has_rope,
                HAS_PASS=has_pass,
                HAS_VALID_TOKENS=has_valid,
                QUANTIZE_INT8=is_int8,
                BLOCK_D=block_d,
                HALF_ROPE_PAD=half_rope_pad,
                PASS_PAD=pass_pad,
                num_warps=4,
            )
            _finalize_tail_and_counts_kernel[(batch,)](
                raw_keys,
                tk_buf,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                num_tokens,
                vt_buf,
                out_num_blocks,
                raw_keys.stride(0),
                raw_keys.stride(1),
                stride_tkb,
                stride_tks,
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_tcb,
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                HAS_TAIL=has_tail,
                HAS_ROPE=has_rope,
                HAS_VALID_TOKENS=has_valid,
                COMMIT=commit,
                BLOCK_D=block_d,
                num_warps=4,
            )

    return out_num_blocks


__all__ = [
    "sparse_indexer_topk_triton",
    "update_sparse_indexer_keys_triton_",
]
