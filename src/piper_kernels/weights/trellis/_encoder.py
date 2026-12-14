"""Coarse-to-fine Trellis v4 encoder: rotated FP32 rows to V=2 L=18 trellis blocks.

The encoder minimizes each block's squared weight error (data-free, no Hessian)
against the format's exact fixed-point INT8 decode ``q = (n * m_b + 128) >> 8``
(``m_b in [1, 63]``) in three stages:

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
   Viterbi pass, and a fused exact integer refit over the 17 nearest ``m_b`` codes
   (``radius=8``) for the winning walk.
"""

# Triton's JIT launcher and constexpr arguments are not fully represented by its
# Python typing surface.
# pyright: reportCallIssue=false, reportIndexIssue=false, reportArgumentType=false
# ruff: noqa: ANN001

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels._triton.runtime import device_context

from ._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_DIVISOR,
    CODE_RECIPROCAL,
    STATE_BITS,
    VECTOR_DIM,
    TrellisLayout,
)
from ._nvidia import FP16_SCALE, run_viterbi
from ._triton import _decode_code_numerator_pair_i32

_MIN_SCALE = 1e-8
_OVERLAP_WINDOW = 24
_SCALE_SEARCH_RADIUS = 2
_SCALE_REFIT_RADIUS = 8
_ROW_MULTIPLIERS = tuple(2.0 ** (i / 16) for i in range(-4, 25))
"""Row-scale candidates ``m · s_c0``: 29 values in 4.4% steps from 0.84 to 2.83."""
_MAX_CHUNK_WEIGHTS = 1 << 24
_MAX_LDLQ_CHUNK_ROWS = 16384
_MAX_LDLQ_CHUNK_WEIGHTS = 1 << 27
_MAX_RATE_STREAMS = 11

_MIN_SCALE_TL = tl.constexpr(_MIN_SCALE)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)
_BLOCK_SCALE_ROUND_TL = tl.constexpr(BLOCK_SCALE_ROUND)
_BLOCK_SCALE_SHIFT_TL = tl.constexpr(BLOCK_SCALE_SHIFT)
_STATE_BITS_TL = tl.constexpr(STATE_BITS)
_MAX_STD_Q = CODE_DIVISOR * (BLOCK_SCALE_MASK / float(1 << BLOCK_SCALE_SHIFT))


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


@triton.jit
def trellis_encode_estimate_scales_kernel(
    w_ptr,
    out_scale_ptr,
    out_cap_amax_ptr,
    num_blocks,
    blocks_per_row,
    c_q_ptr,
    block_size: tl.constexpr,
) -> None:
    """Per-block 17-point log-grid search of the 4-byte-sum Bennett + tail-clipping proxy."""
    bid = tl.program_id(0)
    if bid >= num_blocks:
        return
    c_q = tl.load(c_q_ptr + (bid // blocks_per_row)).to(tl.float32)
    t = tl.arange(0, block_size)
    w = tl.load(w_ptr + bid.to(tl.int64) * block_size + t).to(tl.float32)
    w_abs = tl.abs(w)
    amax = tl.max(w_abs, axis=0)
    u_scale = tl.maximum(amax, _MIN_SCALE_TL)
    u_abs = w_abs / u_scale
    u_amax = amax / u_scale
    u_rms = tl.sqrt(tl.sum(u_abs * u_abs, axis=0) / block_size)
    u_floor = _MIN_SCALE_TL / u_scale
    u_lo = tl.maximum(u_rms * 0.85, u_floor)
    u_hi = tl.maximum(tl.maximum(u_rms * 1.35, u_amax / 2.7), u_lo)
    step_mult = tl.exp(tl.log(u_hi / u_lo) * (1.0 / 16.0))

    best_u = tl.maximum(u_rms * 1.05, u_lo)
    best_e = tl.full((), float("inf"), tl.float32)
    u = u_lo
    for _ in range(17):
        z = tl.minimum(u_abs / u, 3.05)
        q_term = tl.sum(tl.exp(0.37 * z * z), axis=0)
        clip = tl.maximum(u_abs - 3.05 * u, 0.0)
        clip_term = tl.sum(clip * clip, axis=0)
        e = 0.62 * c_q * (u * u) * q_term + clip_term
        better = e < best_e
        best_e = tl.where(better, e, best_e)
        best_u = tl.where(better, u, best_u)
        u = u * step_mult

    best_s = tl.maximum(best_u * u_scale, _MIN_SCALE_TL)
    tl.store(out_scale_ptr + bid, best_s)
    tl.store(out_cap_amax_ptr + bid, tl.minimum(amax, 3.05 * best_s))


@triton.jit
def trellis_encode_score_multipliers_kernel(
    w_ptr,
    sc_ptr,
    eff_s_ptr,
    out_err_ptr,
    num_blocks,
    blocks_per_row,
    c_q_ptr,
    block_size: tl.constexpr,
    num_mults: tl.constexpr,
) -> None:
    """Score all ``num_mults`` candidate row scales per block in registers."""
    bid = tl.program_id(0)
    if bid >= num_blocks:
        return
    row = bid // blocks_per_row
    c_q = tl.load(c_q_ptr + row).to(tl.float32)
    s0 = tl.load(sc_ptr + row.to(tl.int64) * num_mults).to(tl.float32)
    t = tl.arange(0, block_size)
    w = tl.load(w_ptr + bid.to(tl.int64) * block_size + t).to(tl.float32)
    wn = w / s0
    wn_abs = tl.abs(wn)
    for m in range(num_mults):
        sc = tl.load(sc_ptr + row.to(tl.int64) * num_mults + m)
        eff_s = tl.load(eff_s_ptr + bid.to(tl.int64) * num_mults + m)
        q = tl.minimum(tl.maximum(libdevice.nearbyint(w / sc), -126.0), 126.0)
        sc_n = sc / s0
        eff_n = eff_s / s0
        d_i8 = wn - q * sc_n
        i8_e = tl.sum(d_i8 * d_i8, axis=0)
        z = tl.minimum(wn_abs / eff_n, 3.05)
        q_term = tl.sum(tl.exp(0.37 * z * z), axis=0)
        clip = tl.maximum(wn_abs - 3.05 * eff_n, 0.0)
        clip_term = tl.sum(clip * clip, axis=0)
        t_e = 0.62 * c_q * (eff_n * eff_n) * q_term + clip_term
        tl.store(out_err_ptr + bid.to(tl.int64) * num_mults + m, i8_e + t_e)


@triton.jit
def trellis_encode_refit_scale_kernel(  # noqa: PLR0913, PLR0917
    w_ptr,
    states_ptr,
    p2_ptr,
    base_codes_ptr,
    out_codes_ptr,
    w_orig_ptr,
    delta_out_ptr,
    num_blocks,
    w_orig_row_stride,
    num_steps: tl.constexpr,
    radius: tl.constexpr,
    write_delta: tl.constexpr = False,
) -> None:
    """Refit fixed-point ``m_b`` within ``±radius`` and optionally emit Block-LDLQ ``delta``."""
    bid = tl.program_id(0)
    if bid >= num_blocks:
        return
    bid64 = bid.to(tl.int64)
    t = tl.arange(0, num_steps)
    w_base = bid64 * (num_steps * 2)
    w0 = tl.load(w_ptr + w_base + t * 2).to(tl.float32)
    w1 = tl.load(w_ptr + w_base + t * 2 + 1).to(tl.float32)
    st = tl.load(states_ptr + bid64 * num_steps + t).to(tl.uint32)
    n0, n1 = _decode_code_numerator_pair_i32(st, use_dp4a=True)
    p2 = tl.load(p2_ptr + bid).to(tl.float32)
    w0_scaled = w0 / p2
    w1_scaled = w1 / p2

    base_mb = (tl.load(base_codes_ptr + bid).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    best_err = tl.full((), float("inf"), tl.float32)
    best_mb = base_mb
    for c in tl.static_range(2 * radius + 1):  # pyright: ignore[reportGeneralTypeIssues]
        mb = tl.minimum(tl.maximum(base_mb + (c - radius), 1), _BLOCK_SCALE_MASK_TL)
        q0 = ((n0 * mb + _BLOCK_SCALE_ROUND_TL) >> _BLOCK_SCALE_SHIFT_TL).to(tl.float32)
        q1 = ((n1 * mb + _BLOCK_SCALE_ROUND_TL) >> _BLOCK_SCALE_SHIFT_TL).to(tl.float32)
        d0 = w0_scaled - q0
        d1 = w1_scaled - q1
        err = tl.sum(d0 * d0 + d1 * d1, axis=0)
        better = err < best_err
        best_err = tl.where(better, err, best_err)
        best_mb = tl.where(better, mb, best_mb)
    tl.store(out_codes_ptr + bid, best_mb.to(tl.uint8))

    if write_delta:
        q0 = ((n0 * best_mb + _BLOCK_SCALE_ROUND_TL) >> _BLOCK_SCALE_SHIFT_TL).to(tl.float32)
        q1 = ((n1 * best_mb + _BLOCK_SCALE_ROUND_TL) >> _BLOCK_SCALE_SHIFT_TL).to(tl.float32)
        orig_base = bid64 * w_orig_row_stride
        wo0 = tl.load(w_orig_ptr + orig_base + t * 2).to(tl.float32)
        wo1 = tl.load(w_orig_ptr + orig_base + t * 2 + 1).to(tl.float32)
        tl.store(delta_out_ptr + w_base + t * 2, wo0 - q0 * p2)
        tl.store(delta_out_ptr + w_base + t * 2 + 1, wo1 - q1 * p2)


@triton.jit(do_not_specialize=["num_blocks", "block_byte_offset", "blocks_per_row"])
def trellis_encode_pack_states_kernel(
    states_ptr,
    dst_ptr,
    dst_row_byte_starts_ptr,
    num_blocks,
    block_byte_offset,
    blocks_per_row,
    num_steps: tl.constexpr,
    step_bits: tl.constexpr,
    code_bytes: tl.constexpr,
    block_bytes_pow2: tl.constexpr,
) -> None:
    """Pack 18-bit V=2 ``states`` into little-endian ``uint8`` streams directly into destination."""
    bid = tl.program_id(0)
    if bid >= num_blocks:
        return
    bid64 = bid.to(tl.int64)
    byte_idx = tl.arange(0, block_bytes_pow2)
    valid = byte_idx < code_bytes
    block_bits: tl.constexpr = code_bytes * 8
    keep_bits: tl.constexpr = _STATE_BITS_TL - step_bits
    st_base = bid64 * num_steps

    acc = tl.zeros([block_bytes_pow2], dtype=tl.uint32)
    for bit in tl.static_range(8):  # pyright: ignore[reportGeneralTypeIssues]
        pos = byte_idx * 8 + bit
        rel = (pos + block_bits - keep_bits) % block_bits
        src_step = rel // step_bits
        src_shift = keep_bits + (rel - src_step * step_bits)
        st = tl.load(states_ptr + st_base + src_step, mask=valid, other=0).to(tl.uint32)
        acc |= ((st >> src_shift) & 1) << bit

    row = bid // blocks_per_row
    blk = bid - row * blocks_per_row
    row_start = tl.load(dst_row_byte_starts_ptr + row).to(tl.int64)
    dst_base = row_start + blk.to(tl.int64) * code_bytes + block_byte_offset
    tl.store(dst_ptr + dst_base + byte_idx, acc.to(tl.uint8), mask=valid)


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
    ratio = best_s[:, None] / sc_blk
    cand_codes = _round_block_scale_positive(ratio * CODE_RECIPROCAL)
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


def _search_and_refit_blocks(
    w_flat: torch.Tensor,
    p2_flat: torch.Tensor,
    block_codes: torch.Tensor,
    layout: TrellisLayout,
    *,
    w_orig: torch.Tensor | None = None,
    delta_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stages 2 and 3: coarse scale search, wrap-overlap L=18 V=2 Viterbi, and ``m_b`` refit."""
    num_steps = layout.num_steps
    num_blocks = w_flat.shape[0]
    step_bits = layout.step_bits
    w_norm_h = (
        ((w_flat / p2_flat[:, None]).clamp(-256.0, 256.0) * FP16_SCALE)
        .to(torch.float16)
        .view(num_blocks, num_steps, VECTOR_DIM)
    )
    w_rev_h = w_norm_h.flip(1).contiguous()

    # 2. Cost-only coarse block-scale refinement (L_coarse = 10 for k <= 9, 12 for k >= 10).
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

    # 3. L=18 wrap overlap (rate-adaptive span: 24 steps at k<=6 down to 12 at k=12),
    #    constrained L=18 V=2 walk, and fused fixed-point refit.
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
    states = v_states.flip(1).contiguous()

    final_codes = torch.empty(num_blocks, dtype=torch.uint8, device=w_flat.device)
    write_delta = w_orig is not None and delta_out is not None
    w_orig_arg = w_orig if w_orig is not None else w_flat
    delta_arg = delta_out if delta_out is not None else w_flat
    orig_stride = w_orig.stride(0) if w_orig is not None else layout.block_size
    with device_context(w_flat.device):
        trellis_encode_refit_scale_kernel[(num_blocks,)](
            w_flat,
            states,
            p2_flat,
            block_codes,
            final_codes,
            w_orig_arg,
            delta_arg,
            num_blocks,
            orig_stride,
            num_steps=num_steps,
            radius=_SCALE_REFIT_RADIUS,
            write_delta=write_delta,
            num_warps=4,
        )
    return states, final_codes


@functools.cache
def _build_pack_tables(
    layout: TrellisLayout, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached ``(source_index, shift_amount)`` little-endian bit-packing tables on ``device``."""
    total = layout.block_bits
    width = layout.step_bits
    sources = [0] * total
    shifts = [0] * total
    for t in range(layout.num_steps):
        offset = width * t
        for i in range(width):
            position = (offset + STATE_BITS - width + i) % total
            sources[position] = t
            shifts[position] = STATE_BITS - width + i
    return (
        torch.tensor(sources, device=device).view(-1, 8),
        torch.tensor(shifts, dtype=torch.int32, device=device).view(-1, 8),
    )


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


def pack_states(states: torch.Tensor, layout: TrellisLayout) -> torch.Tensor:
    """Guard-free little-endian bitstreams ``[N, code_bytes]`` uint8 from 18-bit ``states``."""
    code_bytes = layout.code_bytes
    if states.device.type == "cuda":
        out = torch.empty((states.shape[0], code_bytes), dtype=torch.uint8, device=states.device)
        starts = torch.arange(states.shape[0], dtype=torch.int64, device=states.device) * code_bytes
        pack_states_into(states, layout, out.view(-1), starts)
        return out
    source_index, shift_amount = _build_pack_tables(layout, states.device)
    narrow = states.to(torch.int32)
    packed = torch.zeros(states.shape[0], code_bytes, dtype=torch.int32, device=states.device)
    for bit in range(8):
        value = (narrow[:, source_index[:, bit]] >> shift_amount[:, bit]) & 1
        packed |= value << bit
    return packed.to(torch.uint8)


def max_encode_chunk_rows(cols: int, *, has_feedback: bool) -> int:
    """Maximum rows encoded per chunk without exceeding encoder VRAM budgets."""
    if has_feedback:
        return max(1, min(_MAX_LDLQ_CHUNK_ROWS, _MAX_LDLQ_CHUNK_WEIGHTS // cols))
    return max(1, _MAX_CHUNK_WEIGHTS // cols)


_RateBucket = tuple[TrellisLayout, int, int]


def _run_buckets(
    device: torch.device,
    buckets: list[_RateBucket],
    shared_tensors: tuple[torch.Tensor, ...],
    encode_bucket: Callable[[TrellisLayout, int, int], None],
) -> None:
    """Run 1 bucket on the current stream or multiple rate buckets concurrently across streams."""
    if len(buckets) == 1:
        layout, s_b, e_b = buckets[0]
        encode_bucket(layout, s_b, e_b)
        return
    main_stream = torch.cuda.current_stream(device)
    streams = _worker_streams(device, len(buckets))
    ready_ev = main_stream.record_event()
    done_evs: list[torch.cuda.Event] = []
    for idx_b, (layout, s_b, e_b) in enumerate(buckets):
        stream = streams[idx_b]
        stream.wait_event(ready_ev)
        for shared in shared_tensors:
            shared.record_stream(stream)
        with torch.cuda.stream(stream):
            encode_bucket(layout, s_b, e_b)
            done_evs.append(stream.record_event())
    for ev in done_evs:
        main_stream.wait_event(ev)


def _encode_ldlq_buckets(
    w_perm: torch.Tensor,
    row_scale_perm: torch.Tensor,
    row_c_q_perm: torch.Tensor,
    dst_starts_perm: torch.Tensor,
    bscales_perm: torch.Tensor,
    bitstreams_out: torch.Tensor,
    feedback: torch.Tensor,
    *,
    buckets: list[_RateBucket],
    block_size: int,
) -> None:
    """Lockstep Block-LDLQ across rate buckets: one scale estimate & one GEMM per column."""
    rows, cols = w_perm.shape
    blocks_per_row = cols // block_size
    device = w_perm.device
    w_work = w_perm.clone()
    delta_block = torch.empty((rows, block_size), dtype=torch.float32, device=device)
    best_s = torch.empty(rows, dtype=torch.float32, device=device)
    cap_amax = torch.empty(rows, dtype=torch.float32, device=device)

    for block_idx in range(blocks_per_row - 1, -1, -1):
        start = block_idx * block_size
        end = start + block_size
        w_col = w_work[:, start:end].contiguous()
        with device_context(device):
            trellis_encode_estimate_scales_kernel[(rows,)](
                w_col,
                best_s,
                cap_amax,
                rows,
                1,
                row_c_q_perm,
                block_size=block_size,
                num_warps=4,
            )
        init_codes = _round_block_scale_positive((best_s / row_scale_perm) * CODE_RECIPROCAL)
        write_delta = block_idx > 0

        def _encode_col(
            layout: TrellisLayout,
            s_b: int,
            e_b: int,
            *,
            _w_col: torch.Tensor = w_col,
            _init_codes: torch.Tensor = init_codes,
            _block_idx: int = block_idx,
            _start: int = start,
            _end: int = end,
            _write_delta: bool = write_delta,
        ) -> None:
            states, final_codes = _search_and_refit_blocks(
                _w_col[s_b:e_b],
                row_scale_perm[s_b:e_b],
                _init_codes[s_b:e_b],
                layout,
                w_orig=w_perm[s_b:e_b, _start:_end] if _write_delta else None,
                delta_out=delta_block[s_b:e_b] if _write_delta else None,
            )
            bscales_perm[s_b:e_b, _block_idx] = final_codes
            pack_states_into(
                states,
                layout,
                bitstreams_out,
                dst_starts_perm[s_b:e_b],
                block_byte_offset=_block_idx * layout.bytes_per_block,
            )

        _run_buckets(
            device,
            buckets,
            (
                w_col,
                w_perm,
                row_scale_perm,
                init_codes,
                delta_block,
                dst_starts_perm,
                bscales_perm,
                bitstreams_out,
            ),
            _encode_col,
        )
        if write_delta:
            w_work[:, :start].addmm_(delta_block, feedback[start:end, :start])


def _encode_buckets_chunk(
    w_perm: torch.Tensor,
    buckets: list[_RateBucket],
    row_c_q_perm: torch.Tensor,
    dst_starts_perm: torch.Tensor,
    bitstreams_out: torch.Tensor,
    bscales_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    feedback: torch.Tensor | None = None,
) -> None:
    """Encode a rate-grouped FP32 chunk ``[R, K]`` (1 uniform bucket or multiple variable ones)."""
    block_size = buckets[0][0].block_size
    blocks_per_row = w_perm.shape[1] // block_size
    device = w_perm.device
    row_scale, p2, block_codes = _estimate_initial_scales(w_perm, block_size, row_c_q_perm)
    scale_out.copy_(row_scale[:, None])

    with device_context(device):
        if feedback is None:

            def _encode_df(layout: TrellisLayout, s_b: int, e_b: int) -> None:
                states, final_codes = _search_and_refit_blocks(
                    w_perm[s_b:e_b].reshape(-1, block_size),
                    p2[s_b * blocks_per_row : e_b * blocks_per_row],
                    block_codes[s_b * blocks_per_row : e_b * blocks_per_row],
                    layout,
                )
                bscales_out[s_b:e_b] = final_codes.view(-1, blocks_per_row)
                pack_states_into(
                    states,
                    layout,
                    bitstreams_out,
                    dst_starts_perm[s_b:e_b],
                    blocks_per_row=blocks_per_row,
                )

            _run_buckets(
                device,
                buckets,
                (w_perm, p2, block_codes, dst_starts_perm, bscales_out, bitstreams_out),
                _encode_df,
            )
        else:
            _encode_ldlq_buckets(
                w_perm,
                row_scale,
                row_c_q_perm,
                dst_starts_perm,
                bscales_out,
                bitstreams_out,
                feedback,
                buckets=buckets,
                block_size=block_size,
            )


def encode_variable_matrix(
    rotated: torch.Tensor,
    widths_cpu: torch.Tensor,
    unique_widths: list[int],
    *,
    block_size: int,
    row_byte_starts_gpu: torch.Tensor,
    bitstreams_out: torch.Tensor,
    block_scales_out: torch.Tensor,
    scale_out: torch.Tensor,
    feedback: torch.Tensor | None = None,
) -> None:
    """Encode a finite rotated FP32 chunk ``[R, K]`` with variable per-row widths."""
    rows, cols = rotated.shape
    if rows == 0:
        return
    blocks_per_row = cols // block_size
    device = rotated.device

    buckets: list[_RateBucket] = []
    perm_parts: list[torch.Tensor] = []
    cq_parts: list[torch.Tensor] = []
    cursor = 0
    for width in unique_widths:
        idx = torch.nonzero(widths_cpu == width, as_tuple=False).reshape(-1)
        count = int(idx.numel())
        if count == 0:
            continue
        layout = TrellisLayout.from_storage(block_size, width)
        buckets.append((layout, cursor, cursor + count))
        perm_parts.append(idx)
        cq_parts.append(
            torch.full(
                (count,), 2.0 ** (-2.0 * layout.block_bits / block_size), dtype=torch.float32
            )
        )
        cursor += count

    perm_cpu = torch.cat(perm_parts)
    row_c_q_perm = torch.cat(cq_parts).to(device=device)
    if bool(torch.equal(perm_cpu, torch.arange(rows, dtype=perm_cpu.dtype))):
        _encode_buckets_chunk(
            rotated,
            buckets,
            row_c_q_perm,
            row_byte_starts_gpu,
            bitstreams_out,
            block_scales_out,
            scale_out,
            feedback=feedback,
        )
        return

    perm_gpu = perm_cpu.to(device=device)
    bscales_perm = torch.empty((rows, blocks_per_row), dtype=torch.uint8, device=device)
    scale_perm = torch.empty((rows, 1), dtype=torch.float32, device=device)
    _encode_buckets_chunk(
        rotated.index_select(0, perm_gpu),
        buckets,
        row_c_q_perm,
        row_byte_starts_gpu.index_select(0, perm_gpu),
        bitstreams_out,
        bscales_perm,
        scale_perm,
        feedback=feedback,
    )
    block_scales_out.index_copy_(0, perm_gpu, bscales_perm)
    scale_out.index_copy_(0, perm_gpu, scale_perm)


def encode_matrix(
    rotated: torch.Tensor,
    layout: TrellisLayout,
    *,
    feedback: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trellis v4 storage of a rotated FP32 matrix ``[R, K]`` on an SM80+ CUDA device.

    Returns ``(bitstreams [R, K/T, bytes] uint8, block_scales [R, K/T] uint8,
    scale [R, 1] float32)``. When ``feedback`` is supplied, encodes blocks from right to left
    via Block-LDLQ error feedback. The values must be finite.
    """
    rows, cols = rotated.shape
    blocks_per_row = cols // layout.block_size
    device = rotated.device
    bpb = layout.bytes_per_block
    bitstreams = torch.empty((rows, blocks_per_row, bpb), dtype=torch.uint8, device=device)
    block_scales = torch.empty((rows, blocks_per_row), dtype=torch.uint8, device=device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=device)
    row_starts = torch.arange(rows, dtype=torch.int64, device=device) * (blocks_per_row * bpb)
    c_q = 2.0 ** (-2.0 * layout.block_bits / layout.block_size)
    chunk_rows = max_encode_chunk_rows(cols, has_feedback=feedback is not None)
    for start_row in range(0, rows, chunk_rows):
        end_row = min(rows, start_row + chunk_rows)
        chunk_n = end_row - start_row
        _encode_buckets_chunk(
            rotated[start_row:end_row].contiguous(),
            [(layout, 0, chunk_n)],
            torch.full((chunk_n,), c_q, dtype=torch.float32, device=device),
            row_starts[start_row:end_row],
            bitstreams.view(-1),
            block_scales[start_row:end_row],
            scale[start_row:end_row],
            feedback=feedback,
        )
    return bitstreams, block_scales, scale


__all__ = [
    "encode_matrix",
    "encode_variable_matrix",
    "max_encode_chunk_rows",
    "pack_states",
    "pack_states_into",
    "trellis_encode_estimate_scales_kernel",
    "trellis_encode_pack_states_kernel",
    "trellis_encode_refit_scale_kernel",
    "trellis_encode_score_multipliers_kernel",
]
