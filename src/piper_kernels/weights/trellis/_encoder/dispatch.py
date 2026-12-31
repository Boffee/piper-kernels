"""Coarse-to-fine Trellis v4 encoder dispatch: rotated FP32 rows to V=2 L=18 trellis blocks.

The encoder minimizes each block's squared weight error (data-free) or Hessian-weighted
output error (Block-LDLQ with intra-block Schur-metric ``m_b`` refit and closed-form
H-optimal ``row_scale``) against the format's exact fixed-point INT8 decode
``q = (n * m_b + 128) >> 8`` (``m_b in [1, 63]``) in three stages:

1. **Analytical scale selection** (fused Triton): a 17-point log-grid search of a
   Bennett-style 4-byte-sum distortion + tail-clipping proxy picks each block's target
   scale ``best_s`` and capped peak, then scores 29 row-scale multipliers
   ``m · s_c0`` (INT8 error plus trellis error at snapped ``m_b in [1, 63]``) to
   fix the row scale ``p2`` and initial uint8 ``block_scales`` code.
2. **Coarse cost check:** one cost-only ``FP16x2`` Viterbi pass (``COST_ONLY``,
   no backpointers or traceback) at ``L_coarse`` (10 for ``k <= 9``, 12 for
   ``k >= 10``) over the 5 nearest ``m_b`` codes (``radius=2``) picks each
   block's winning ``m_b`` against actual V=2 trellis dynamics.
3. **Final L=18 pass & ``m_b`` refit:** QTIP Algorithm 4's wrap overlap over
   ``2 · span`` V=2 steps around the boundary, one constrained 18-bit ``FP16x2``
   Viterbi pass, and an exact integer refit over the 17 nearest ``m_b`` codes
   (``radius=8``) minimizing unweighted L2 error (data-free) or the exact intra-block
   Schur error ``||(w - q) L_bb||^2`` (Hessian-calibrated), followed by closed-form
   H-optimal ``row_scale`` refitting when ``block_factors`` are supplied.
"""

# Triton JIT kernel launches pass constexprs and num_warps outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import device_multiprocessor_count

from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_DIVISOR,
    CODE_RECIPROCAL,
    STATE_BITS,
    VECTOR_DIM,
    TrellisLayout,
)
from .._reference import compute_code_numerators
from ._nvidia.backend import (
    BACKPOINTER_BUDGET_BYTES,
    FP16_SCALE,
    estimate_viterbi_bucket_work,
    run_viterbi,
    supports_encoder_device,
)
from .kernels import (
    trellis_encode_estimate_scales_kernel,
    trellis_encode_pack_states_kernel,
    trellis_encode_refit_scale_kernel,
    trellis_encode_score_multipliers_kernel,
)

_MIN_SCALE = 1e-8
_OVERLAP_WINDOW = 24
_SCALE_SEARCH_RADIUS = 2
_SCALE_REFIT_RADIUS = 8
_ROW_MULTIPLIERS = tuple(2.0 ** (i / 16) for i in range(-4, 25))
"""Row-scale candidates ``m · s_c0``: 29 values in 4.4% steps from 0.84 to 2.83."""
_MAX_CHUNK_WEIGHTS = 1 << 24
_MAX_LDLQ_CHUNK_ROWS = 8192
_MAX_LDLQ_CHUNK_WEIGHTS = 1 << 25
_REFIT_CHUNK_WEIGHTS = 4 * 1024 * 1024
_MAX_RATE_STREAMS = 11
_MAX_STD_Q = CODE_DIVISOR * (BLOCK_SCALE_MASK / float(1 << BLOCK_SCALE_SHIFT))

_RateBucket = tuple[TrellisLayout, torch.Tensor | None]


@dataclass(frozen=True, slots=True)
class EncodeTargets:
    """Preallocated destination buffers for one ``[S, R, K]`` chunk of Trellis encoding."""

    dst_starts: torch.Tensor
    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor


@functools.cache
def _device_stream_pool(device_index: int) -> tuple[torch.cuda.Stream, ...]:
    """Cached per-device worker CUDA streams for concurrent multi-rate bucket encoding."""
    with torch.cuda.device(device_index):
        return tuple(torch.cuda.Stream(device=device_index) for _ in range(_MAX_RATE_STREAMS))


def _worker_streams(device: torch.device, count: int) -> tuple[torch.cuda.Stream, ...]:
    index = torch.cuda.current_device() if device.index is None else device.index
    return _device_stream_pool(index)[:count]


def _round_block_scale_positive(mult: torch.Tensor) -> torch.Tensor:
    """Round pre-scaled multipliers ``M_b`` to positive fixed-point codes ``m_b in [1, 63]``."""
    return (
        torch.round(mult * float(1 << BLOCK_SCALE_SHIFT)).clamp(1, BLOCK_SCALE_MASK).to(torch.uint8)
    )


def _compute_scale_window(codes: torch.Tensor, radius: int) -> torch.Tensor:
    """Positive fixed-point ``m_b`` codes in ``[1, 63]`` within ``radius`` steps of ``codes``."""
    offsets = torch.arange(-radius, radius + 1, device=codes.device, dtype=torch.int32)
    return (
        (codes.to(torch.int32).unsqueeze(-1) + offsets).clamp(1, BLOCK_SCALE_MASK).to(torch.uint8)
    )


def _estimate_initial_scales(
    w_rows: torch.Tensor,
    block_size: int,
    row_c_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical per-block and per-row scale estimation for ``w_rows [R, K]``."""
    rows, cols = w_rows.shape
    blocks_per_row = cols // block_size
    w = w_rows.reshape(-1, block_size)
    num_blocks = w.shape[0]
    device = w.device

    best_s = torch.empty(num_blocks, dtype=torch.float32, device=device)
    cap_amax = torch.empty(num_blocks, dtype=torch.float32, device=device)
    with device_context(device):
        trellis_encode_estimate_scales_kernel[(num_blocks,)](
            w,
            best_s,
            cap_amax,
            num_blocks,
            blocks_per_row,
            row_c_q,
            block_size=block_size,
            num_warps=4,
        )

    s_from_rms = best_s.view(rows, blocks_per_row).amax(-1) / _MAX_STD_Q
    s_from_amax = cap_amax.view(rows, blocks_per_row).amax(-1) / 126.0
    s_c0 = torch.maximum(s_from_rms, s_from_amax).clamp(min=_MIN_SCALE)
    multipliers = torch.tensor(_ROW_MULTIPLIERS, dtype=torch.float32, device=device)
    sc_all = (s_c0[:, None] * multipliers[None, :]).contiguous()
    sc_blk = sc_all.repeat_interleave(blocks_per_row, dim=0)
    cand_codes = _round_block_scale_positive((best_s[:, None] / sc_blk) * CODE_RECIPROCAL)
    eff_s = (
        cand_codes.to(torch.float32) * (CODE_DIVISOR / float(1 << BLOCK_SCALE_SHIFT)) * sc_blk
    ).contiguous()

    blk_errs = torch.empty(num_blocks, len(_ROW_MULTIPLIERS), dtype=torch.float32, device=device)
    with device_context(device):
        trellis_encode_score_multipliers_kernel[(num_blocks,)](
            w,
            sc_all,
            eff_s,
            blk_errs,
            num_blocks,
            blocks_per_row,
            row_c_q,
            block_size=block_size,
            num_mults=len(_ROW_MULTIPLIERS),
            num_warps=4,
        )
    best_m = blk_errs.view(rows, blocks_per_row, len(_ROW_MULTIPLIERS)).double().sum(1).argmin(-1)
    row_scale = sc_all.gather(1, best_m[:, None]).squeeze(1)
    p2 = row_scale.repeat_interleave(blocks_per_row)
    block_codes = _round_block_scale_positive((best_s / p2) * CODE_RECIPROCAL)
    return row_scale, p2, block_codes


def _run_viterbi_stage(
    w_flat: torch.Tensor,
    p2_flat: torch.Tensor,
    block_codes: torch.Tensor,
    layout: TrellisLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stages 2 and 3a: coarse ``m_b`` check and wrap-overlap constrained L=18 V=2 Viterbi."""
    num_steps = layout.num_steps
    num_blocks = w_flat.shape[0]
    step_bits = layout.step_bits
    w_rev_h = (
        ((w_flat / p2_flat[:, None]).clamp(-256.0, 256.0) * FP16_SCALE)
        .to(torch.float16)
        .view(num_blocks, num_steps, VECTOR_DIM)
        .flip(1)
        .contiguous()
    )

    coarse_bits = 10 if step_bits <= 9 else 12
    cand_codes = _compute_scale_window(block_codes, _SCALE_SEARCH_RADIUS)
    num_cands = cand_codes.shape[1]
    costs_coarse = run_viterbi(
        coarse_bits,
        step_bits,
        w_rev_h.repeat(num_cands, 1, 1),
        cand_codes.T.reshape(-1).contiguous(),
        cost_only=True,
    ).view(num_cands, num_blocks)
    block_codes = cand_codes.gather(1, costs_coarse.argmin(0)[:, None]).squeeze(1).contiguous()

    half = num_steps // 2
    span = min(half, max(12, min(_OVERLAP_WINDOW, 144 // step_bits)))
    ov_w_h = w_rev_h.roll(half, 1)[:, half - span : half + span, :].contiguous()
    ov_states = run_viterbi(
        STATE_BITS, step_bits, ov_w_h, block_codes, cost_only=False, write_bp_from=span
    )
    overlap = (ov_states[:, 0] >> step_bits).contiguous()

    v_states = run_viterbi(
        STATE_BITS, step_bits, w_rev_h, block_codes, overlap, cost_only=False, write_bp_from=0
    )
    return v_states.flip(1).contiguous(), block_codes


def _refit_block_scale_l2(
    w_flat: torch.Tensor,
    states: torch.Tensor,
    p2_flat: torch.Tensor,
    block_codes: torch.Tensor,
    *,
    num_steps: int,
    w_orig: torch.Tensor | None = None,
    delta_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused unweighted L2 ``m_b`` refit over ``±radius`` with optional Block-LDLQ delta."""
    num_blocks = w_flat.shape[0]
    final_codes = torch.empty(num_blocks, dtype=torch.uint8, device=w_flat.device)
    write_delta = w_orig is not None and delta_out is not None
    with device_context(w_flat.device):
        trellis_encode_refit_scale_kernel[(num_blocks,)](
            w_flat,
            states,
            p2_flat,
            block_codes,
            final_codes,
            w_orig if w_orig is not None else w_flat,
            delta_out if delta_out is not None else w_flat,
            num_blocks,
            w_orig.stride(0) if w_orig is not None else num_steps * VECTOR_DIM,
            num_steps=num_steps,
            radius=_SCALE_REFIT_RADIUS,
            write_delta=write_delta,
            num_warps=4,
        )
    return final_codes


def _layout_c_q(layout: TrellisLayout) -> float:
    """Bennett distortion scaling factor ``2^(-2 * bpw)`` for ``layout``."""
    return 2.0 ** (-2.0 * layout.block_bits / layout.block_size)


def _decode_quantized_block(numerators: torch.Tensor, mb: torch.Tensor) -> torch.Tensor:
    """Exact Fix8+Rnd INT8 decode ``(n * m_b + 128) >> 8`` for int32 ``numerators``."""
    return (
        (numerators * mb.to(torch.int32).unsqueeze(-1) + BLOCK_SCALE_ROUND) >> BLOCK_SCALE_SHIFT
    ).to(torch.int8)


def _refit_block_scale_schur(
    w_col: torch.Tensor,
    states: torch.Tensor,
    row_scale: torch.Tensor,
    base_codes: torch.Tensor,
    l_bb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refit ``m_b`` minimizing exact intra-block Schur error ``||(w_col - q) L_bb||^2``."""
    numerators = compute_code_numerators(states).to(torch.int32)
    cands = _compute_scale_window(base_codes, _SCALE_REFIT_RADIUS)
    w_proj = torch.matmul(w_col / row_scale.unsqueeze(-1), l_bb)

    best_err = torch.full(base_codes.shape, float("inf"), device=w_col.device, dtype=torch.float64)
    best_mb = base_codes.clone()
    for ci in range(cands.shape[-1]):
        mb = cands[..., ci]
        q_i8 = _decode_quantized_block(numerators, mb)
        diff = w_proj - torch.matmul(q_i8.to(torch.float32), l_bb)
        err = diff.to(torch.float64).square().sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_mb = torch.where(better, mb, best_mb)
    return best_mb, _decode_quantized_block(numerators, best_mb)


def _refit_row_scale_hessian(
    w_orig: torch.Tensor,
    q_i8: torch.Tensor,
    base_scale: torch.Tensor,
    feedback: torch.Tensor,
    block_factors: torch.Tensor,
) -> torch.Tensor:
    """Closed-form H-optimal float32 row scale minimizing ``||(w_orig - scale * q_i8) L||^2``."""
    num_slots, rows_per_slot, cols = w_orig.shape
    blocks, block_size = block_factors.shape[1], block_factors.shape[3]
    num = torch.zeros(base_scale.shape, dtype=torch.float64, device=w_orig.device)
    den = torch.zeros(base_scale.shape, dtype=torch.float64, device=w_orig.device)
    row_step = max(1, _REFIT_CHUNK_WEIGHTS // max(1, num_slots * cols))
    for r0 in range(0, rows_per_slot, row_step):
        r1 = min(rows_per_slot, r0 + row_step)
        y_w = torch.matmul(w_orig[:, r0:r1] / base_scale[:, r0:r1].unsqueeze(-1), feedback)
        y_q = torch.matmul(q_i8[:, r0:r1].to(torch.float32), feedback)
        num_c = num[:, r0:r1]
        den_c = den[:, r0:r1]
        for b in range(blocks):
            s, e = b * block_size, (b + 1) * block_size
            l_bb = block_factors[:, b]
            u_b = torch.matmul(y_w[:, :, s:e], l_bb).to(torch.float64)
            v_b = torch.matmul(y_q[:, :, s:e], l_bb).to(torch.float64)
            num_c.add_((u_b * v_b).sum(dim=-1))
            den_c.add_((v_b * v_b).sum(dim=-1))
        del y_w, y_q
    ratio = num / den.clamp_min(1e-30)
    opt = (base_scale.to(torch.float64) * ratio).to(torch.float32)
    ok = torch.isfinite(opt) & (den > 1e-24) & (ratio > 1e-6) & (ratio < 4.0) & (opt > 0.0)
    return torch.where(ok, opt, base_scale)


def pack_states_into(
    states: torch.Tensor,
    layout: TrellisLayout,
    dst: torch.Tensor,
    dst_row_byte_starts: torch.Tensor,
    *,
    block_byte_offset: int = 0,
    blocks_per_row: int = 1,
) -> None:
    """Pack 18-bit ``states [N, num_steps]`` into 1-D ``dst`` at ``dst_row_byte_starts``."""
    num_blocks = states.shape[0]
    if num_blocks == 0:
        return
    code_bytes = layout.code_bytes
    states_c = states.contiguous()
    block_bytes_pow2 = triton.next_power_of_2(max(code_bytes, 16))
    with device_context(states_c.device):
        trellis_encode_pack_states_kernel[(num_blocks,)](
            states_c,
            dst,
            dst_row_byte_starts.contiguous(),
            num_blocks,
            block_byte_offset,
            blocks_per_row,
            num_steps=layout.num_steps,
            step_bits=layout.step_bits,
            code_bytes=code_bytes,
            block_bytes_pow2=block_bytes_pow2,
            num_warps=4,
        )


def max_encode_chunk_rows(cols: int, *, has_feedback: bool) -> int:
    """Maximum rows encoded per chunk without exceeding encoder VRAM budgets."""
    if has_feedback:
        return max(1, min(_MAX_LDLQ_CHUNK_ROWS, _MAX_LDLQ_CHUNK_WEIGHTS // cols))
    return max(1, _MAX_CHUNK_WEIGHTS // cols)


def _partition_stream_buckets(
    buckets: list[_RateBucket],
    *,
    blocks_per_row: int,
    num_sms: int,
) -> tuple[list[_RateBucket], list[_RateBucket]]:
    """Split buckets into ``(large_sequential, small_concurrent)`` within stream VRAM bounds."""
    candidates: list[tuple[int, _RateBucket]] = []
    large: list[_RateBucket] = []
    for bucket in buckets:
        layout, idx = bucket
        if idx is None:
            large.append(bucket)
            continue
        padded_ctas, bp_bytes = estimate_viterbi_bucket_work(
            STATE_BITS,
            layout.step_bits,
            int(idx.numel()) * blocks_per_row,
            layout.num_steps,
            num_sms,
        )
        if padded_ctas >= num_sms // 2:
            large.append(bucket)
        else:
            candidates.append((bp_bytes, bucket))
    small: list[_RateBucket] = []
    concurrent_bp_bytes = 0
    for bp_bytes, bucket in sorted(candidates, key=lambda item: item[0]):
        if concurrent_bp_bytes + bp_bytes <= BACKPOINTER_BUDGET_BYTES:
            small.append(bucket)
            concurrent_bp_bytes += bp_bytes
        else:
            large.append(bucket)
    return large, small


def _run_streams(
    device: torch.device,
    buckets: list[_RateBucket],
    shared_tensors: tuple[torch.Tensor, ...],
    encode_bucket: Callable[[_RateBucket], None],
    *,
    blocks_per_row: int = 1,
) -> None:
    """Run wide/heavy buckets sequentially on main stream and overlap small low-VRAM buckets."""
    if len(buckets) == 1:
        encode_bucket(buckets[0])
        return
    num_sms = max(1, device_multiprocessor_count(device))
    large, small = _partition_stream_buckets(
        buckets, blocks_per_row=blocks_per_row, num_sms=num_sms
    )
    for bucket in large:
        encode_bucket(bucket)
    if len(small) <= 1:
        if small:
            encode_bucket(small[0])
        return
    main_stream = torch.cuda.current_stream(device)
    streams = _worker_streams(device, len(small))
    ready_ev = main_stream.record_event()
    done_evs: list[torch.cuda.Event] = []
    try:
        for stream, bucket in zip(streams, small, strict=True):
            stream.wait_event(ready_ev)
            for shared in shared_tensors:
                shared.record_stream(stream)
            if bucket[1] is not None:
                bucket[1].record_stream(stream)
            with torch.cuda.stream(stream):
                try:
                    encode_bucket(bucket)
                finally:
                    done_evs.append(stream.record_event())
    finally:
        for ev in done_evs:
            main_stream.wait_event(ev)


def _viterbi_column(
    w_col_flat: torch.Tensor,
    row_scale_flat: torch.Tensor,
    init_codes_flat: torch.Tensor,
    dst_starts_flat: torch.Tensor,
    bitstreams: torch.Tensor,
    buckets: list[_RateBucket],
    block_idx: int,
    states_col: torch.Tensor | None,
    mb0_col: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Viterbi + bitstream pack for one block column across one or more rate buckets."""
    if len(buckets) == 1:
        layout, _ = buckets[0]
        states, mb0 = _run_viterbi_stage(w_col_flat, row_scale_flat, init_codes_flat, layout)
        pack_states_into(
            states,
            layout,
            bitstreams,
            dst_starts_flat,
            block_byte_offset=block_idx * layout.bytes_per_block,
        )
        return states, mb0

    assert states_col is not None
    assert mb0_col is not None

    def _run_bucket(bucket: _RateBucket) -> None:
        layout, idx = bucket
        assert idx is not None
        states, mb0 = _run_viterbi_stage(
            w_col_flat.index_select(0, idx),
            row_scale_flat.index_select(0, idx),
            init_codes_flat.index_select(0, idx),
            layout,
        )
        states_col.index_copy_(0, idx, states)
        mb0_col.index_copy_(0, idx, mb0)
        pack_states_into(
            states,
            layout,
            bitstreams,
            dst_starts_flat.index_select(0, idx),
            block_byte_offset=block_idx * layout.bytes_per_block,
        )

    _run_streams(
        w_col_flat.device,
        buckets,
        (
            w_col_flat,
            row_scale_flat,
            init_codes_flat,
            dst_starts_flat,
            bitstreams,
            states_col,
            mb0_col,
        ),
        _run_bucket,
    )
    return states_col, mb0_col


def _encode_ldlq_chunk(
    w_orig: torch.Tensor,
    row_scale: torch.Tensor,
    row_c_q_flat: torch.Tensor,
    *,
    targets: EncodeTargets,
    buckets: list[_RateBucket],
    block_size: int,
    feedback: torch.Tensor,
    block_factors: torch.Tensor | None,
) -> None:
    """Lockstep Block-LDLQ over ``[S, R, K]`` (``S=1`` for 2-D or shared Hessians)."""
    num_slots, rows_per_slot, cols = w_orig.shape
    total_rows = num_slots * rows_per_slot
    blocks_per_row = cols // block_size
    num_steps = block_size // VECTOR_DIM
    device = w_orig.device

    w_work = w_orig.clone()
    w_orig_2d = w_orig.reshape(total_rows, cols)
    row_scale_flat = row_scale.reshape(total_rows)
    dst_starts_flat = targets.dst_starts.reshape(total_rows)
    delta_block = torch.empty(
        (num_slots, rows_per_slot, block_size), dtype=torch.float32, device=device
    )
    best_s = torch.empty(total_rows, dtype=torch.float32, device=device)
    cap_amax = torch.empty(total_rows, dtype=torch.float32, device=device)
    states_buf = (
        torch.empty((total_rows, num_steps), dtype=torch.int32, device=device)
        if len(buckets) > 1
        else None
    )
    mb0_buf = (
        torch.empty(total_rows, dtype=torch.uint8, device=device) if len(buckets) > 1 else None
    )
    q_i8_all = (
        torch.empty(w_orig.shape, dtype=torch.int8, device=device)
        if block_factors is not None
        else None
    )

    for block_idx in range(blocks_per_row - 1, -1, -1):
        start = block_idx * block_size
        end = start + block_size
        w_col = w_work[:, :, start:end].contiguous()
        w_col_flat = w_col.view(total_rows, block_size)
        with device_context(device):
            trellis_encode_estimate_scales_kernel[(total_rows,)](
                w_col_flat,
                best_s,
                cap_amax,
                total_rows,
                1,
                row_c_q_flat,
                block_size=block_size,
                num_warps=4,
            )
        init_codes_flat = _round_block_scale_positive((best_s / row_scale_flat) * CODE_RECIPROCAL)
        states_col, mb0_u8 = _viterbi_column(
            w_col_flat,
            row_scale_flat,
            init_codes_flat,
            dst_starts_flat,
            targets.bitstreams,
            buckets,
            block_idx,
            states_buf,
            mb0_buf,
        )

        write_delta = block_idx > 0
        if block_factors is not None:
            assert q_i8_all is not None
            final_codes, best_q_i8 = _refit_block_scale_schur(
                w_col,
                states_col.view(num_slots, rows_per_slot, num_steps),
                row_scale,
                mb0_u8.view(num_slots, rows_per_slot),
                block_factors[:, block_idx],
            )
            targets.block_scales[:, :, block_idx] = final_codes
            q_i8_all[:, :, start:end] = best_q_i8
            if write_delta:
                delta_block.copy_(
                    w_orig[:, :, start:end] - best_q_i8.to(torch.float32) * row_scale.unsqueeze(-1)
                )
        else:
            final_codes_flat = _refit_block_scale_l2(
                w_col_flat,
                states_col,
                row_scale_flat,
                mb0_u8,
                num_steps=num_steps,
                w_orig=w_orig_2d[:, start:end] if write_delta else None,
                delta_out=delta_block.view(total_rows, block_size) if write_delta else None,
            )
            targets.block_scales[:, :, block_idx] = final_codes_flat.view(num_slots, rows_per_slot)

        if write_delta:
            w_work[:, :, :start].baddbmm_(delta_block, feedback[:, start:end, :start])

    del w_work, delta_block, best_s, cap_amax, states_buf, mb0_buf
    if block_factors is not None:
        assert q_i8_all is not None
        final_scale = _refit_row_scale_hessian(w_orig, q_i8_all, row_scale, feedback, block_factors)
        targets.scale.copy_(final_scale.unsqueeze(-1))
    else:
        targets.scale.copy_(row_scale.unsqueeze(-1))


def _encode_data_free(
    w_2d: torch.Tensor,
    p2: torch.Tensor,
    block_codes: torch.Tensor,
    row_scale: torch.Tensor,
    buckets: list[_RateBucket],
    targets: EncodeTargets,
) -> None:
    """Data-free encoding across one or more rate buckets."""
    rows, cols = w_2d.shape
    blocks_per_row = cols // buckets[0][0].block_size
    p2_2d = p2.view(rows, blocks_per_row)
    codes_2d = block_codes.view(rows, blocks_per_row)
    bscales_2d = targets.block_scales.view(rows, blocks_per_row)
    dst_starts_flat = targets.dst_starts.reshape(rows)
    targets.scale.copy_(row_scale.view(targets.scale.shape))

    def _encode_df(bucket: _RateBucket) -> None:
        layout, idx = bucket
        if idx is None:
            w_b, p2_b, codes_b, starts_b = (
                w_2d.reshape(-1, layout.block_size),
                p2,
                block_codes,
                dst_starts_flat,
            )
        else:
            w_b = w_2d.index_select(0, idx).reshape(-1, layout.block_size)
            p2_b = p2_2d.index_select(0, idx).reshape(-1)
            codes_b = codes_2d.index_select(0, idx).reshape(-1)
            starts_b = dst_starts_flat.index_select(0, idx)
        states, mb0 = _run_viterbi_stage(w_b, p2_b, codes_b, layout)
        final_codes = _refit_block_scale_l2(
            w_b, states, p2_b, mb0, num_steps=layout.num_steps
        ).view(-1, blocks_per_row)
        if idx is None:
            bscales_2d.copy_(final_codes)
        else:
            bscales_2d.index_copy_(0, idx, final_codes)
        pack_states_into(
            states, layout, targets.bitstreams, starts_b, blocks_per_row=blocks_per_row
        )

    _run_streams(
        w_2d.device,
        buckets,
        (w_2d, p2_2d, codes_2d, dst_starts_flat, bscales_2d, targets.bitstreams),
        _encode_df,
        blocks_per_row=blocks_per_row,
    )


def _build_buckets(
    rate_spec: TrellisLayout | tuple[torch.Tensor, list[int]],
    *,
    total_rows: int,
    block_size: int,
    device: torch.device,
) -> tuple[list[_RateBucket], torch.Tensor]:
    """Build rate buckets and per-row Bennett ``c_q`` for a uniform or mixed-rate chunk."""
    if isinstance(rate_spec, TrellisLayout):
        c_q = torch.full((total_rows,), _layout_c_q(rate_spec), dtype=torch.float32, device=device)
        return [(rate_spec, None)], c_q

    widths_cpu, unique_widths = rate_spec
    flat_widths = widths_cpu.reshape(-1)
    row_c_q_cpu = torch.empty(total_rows, dtype=torch.float32)
    buckets: list[_RateBucket] = []
    for width in unique_widths:
        idx_cpu = torch.nonzero(flat_widths == width, as_tuple=False).reshape(-1)
        count = int(idx_cpu.numel())
        if count == 0:
            continue
        layout = TrellisLayout.from_storage(block_size, width)
        row_c_q_cpu.index_fill_(0, idx_cpu, _layout_c_q(layout))
        buckets.append((layout, None if count == total_rows else idx_cpu.to(device=device)))
    return buckets, row_c_q_cpu.to(device=device)


def encode_chunk(
    rotated: torch.Tensor,
    rate_spec: TrellisLayout | tuple[torch.Tensor, list[int]],
    *,
    block_size: int,
    targets: EncodeTargets,
    feedback: torch.Tensor | None = None,
    block_factors: torch.Tensor | None = None,
) -> None:
    """Encode a finite rotated 3-D FP32 chunk ``[S, R, K]`` (``S=1`` for 2-D or shared H)."""
    num_slots, rows_per_slot, cols = rotated.shape
    total_rows = num_slots * rows_per_slot
    if total_rows == 0:
        return
    rotated_c = rotated.contiguous()
    device = rotated_c.device
    buckets, row_c_q = _build_buckets(
        rate_spec, total_rows=total_rows, block_size=block_size, device=device
    )
    row_scale_flat, p2, block_codes = _estimate_initial_scales(
        rotated_c.view(total_rows, cols), block_size, row_c_q
    )
    with device_context(device):
        if feedback is None:
            _encode_data_free(
                rotated_c.view(total_rows, cols), p2, block_codes, row_scale_flat, buckets, targets
            )
        else:
            _encode_ldlq_chunk(
                rotated_c,
                row_scale_flat.view(num_slots, rows_per_slot),
                row_c_q,
                targets=targets,
                buckets=buckets,
                block_size=block_size,
                feedback=feedback,
                block_factors=block_factors,
            )


__all__ = [
    "EncodeTargets",
    "encode_chunk",
    "max_encode_chunk_rows",
    "pack_states_into",
    "run_viterbi",
    "supports_encoder_device",
]
