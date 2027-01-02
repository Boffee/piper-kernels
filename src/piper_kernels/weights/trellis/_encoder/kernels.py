"""Pure Triton JIT kernels for Trellis v4 scale estimation, refit, and bit-packing.

- ``trellis_encode_estimate_scales_kernel``: 17-point log-grid Bennett + tail-clipping
  per-block scale estimator.
- ``trellis_encode_score_multipliers_kernel``: register-resident scoring of candidate
  row-scale multipliers against INT8 + trellis distortion proxies.
- ``trellis_encode_refit_scale_kernel``: exact fixed-point ``m_b`` refit over ``±radius``
  with optional Block-LDLQ quantization-error emission.
- ``trellis_encode_refit_scale_schur_kernel``: fused lower-triangular ``tf32x3`` Schur
  ``||(w/s - q(m_b)) L_bb||^2`` refit over ``±radius`` emitting ``m_b``, ``q_i8``, and
  optional Block-LDLQ ``delta``.
- ``trellis_encode_pack_states_kernel``: guard-free circular little-endian 18-bit state
  bit-packer directly into variable-row 1-D destination buffers.
"""

# Triton's JIT DSL and constexpr arguments are not fully represented by its
# Python typing surface.
# pyright: reportCallIssue=false, reportIndexIssue=false, reportArgumentType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._constants import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_DIVISOR,
    CODE_RECIPROCAL,
    STATE_BITS,
)
from .._decode.kernels import _decode_code_numerator_pair_i32

_MIN_SCALE_TL = tl.constexpr(1e-8)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)
_BLOCK_SCALE_MAX_F_TL = tl.constexpr(float(BLOCK_SCALE_MASK))
_BLOCK_SCALE_ROUND_TL = tl.constexpr(BLOCK_SCALE_ROUND)
_BLOCK_SCALE_SHIFT_TL = tl.constexpr(BLOCK_SCALE_SHIFT)
_BLOCK_SCALE_SHIFT_F_TL = tl.constexpr(float(1 << BLOCK_SCALE_SHIFT))
_CODE_RECIP_TL = tl.constexpr(CODE_RECIPROCAL)
_CODE_STEP_TL = tl.constexpr(CODE_DIVISOR / float(1 << BLOCK_SCALE_SHIFT))
_STATE_BITS_TL = tl.constexpr(STATE_BITS)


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
    best_s_ptr,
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
    best_s = tl.load(best_s_ptr + bid).to(tl.float32)
    s0 = tl.load(sc_ptr + row.to(tl.int64) * num_mults).to(tl.float32)
    t = tl.arange(0, block_size)
    w = tl.load(w_ptr + bid.to(tl.int64) * block_size + t).to(tl.float32)
    wn = w / s0
    wn_abs = tl.abs(wn)
    for m in range(num_mults):
        sc = tl.load(sc_ptr + row.to(tl.int64) * num_mults + m)
        cand = tl.minimum(
            tl.maximum(
                libdevice.nearbyint(((best_s / sc) * _CODE_RECIP_TL) * _BLOCK_SCALE_SHIFT_F_TL),
                1.0,
            ),
            _BLOCK_SCALE_MAX_F_TL,
        )
        eff_s = cand * _CODE_STEP_TL * sc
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
def trellis_encode_refit_scale_kernel(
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


@triton.jit
def _load_quantized_tile_i32(states_ptr, row_idx, row_mask, half_b, k0, t_kh, mb):
    """Load one ``[bm, bk/2]`` state tile and decode exact fixed-point int32 ``q(m_b)``."""
    st = tl.load(
        states_ptr + row_idx[:, None] * half_b + (k0 // 2 + t_kh)[None, :],
        mask=row_mask[:, None],
        other=0,
    ).to(tl.uint32)
    n0, n1 = _decode_code_numerator_pair_i32(st, use_dp4a=True)
    return (tl.interleave(n0, n1) * mb[:, None] + _BLOCK_SCALE_ROUND_TL) >> _BLOCK_SCALE_SHIFT_TL


@triton.jit(
    do_not_specialize=[
        "rows_per_slot",
        "l_bb_slot_stride",
        "out_codes_slot_stride",
        "out_codes_row_stride",
        "q_slot_stride",
        "q_row_stride",
        "w_orig_slot_stride",
        "w_orig_row_stride",
        "delta_slot_stride",
        "delta_row_stride",
    ]
)
def trellis_encode_refit_scale_schur_kernel(
    w_col_ptr,
    states_ptr,
    row_scale_ptr,
    base_codes_ptr,
    l_bb_ptr,
    out_codes_ptr,
    q_out_ptr,
    w_orig_ptr,
    delta_out_ptr,
    rows_per_slot,
    l_bb_slot_stride,
    out_codes_slot_stride,
    out_codes_row_stride,
    q_slot_stride,
    q_row_stride,
    w_orig_slot_stride,
    w_orig_row_stride,
    delta_slot_stride,
    delta_row_stride,
    block_size: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    radius: tl.constexpr,
    write_delta: tl.constexpr = False,
) -> None:
    """Fused lower-triangular Schur ``m_b`` refit minimizing ``||(w/s - q(m_b)) L_bb||^2``."""
    pid_m = tl.program_id(0)
    slot = tl.program_id(1)
    row_offs = pid_m * bm + tl.arange(0, bm)
    row_mask = row_offs < rows_per_slot
    slot64 = slot.to(tl.int64)
    row_idx = slot64 * rows_per_slot + row_offs.to(tl.int64)
    half_b: tl.constexpr = block_size // 2
    half_k: tl.constexpr = bk // 2
    # Prevent LLVM from unrolling short outer loops (keeps 0 spills on sm80-sm120).
    zero_dyn = rows_per_slot & 0

    rscale = tl.load(row_scale_ptr + row_idx, mask=row_mask, other=1.0).to(tl.float32)
    base_mb = tl.maximum(
        tl.load(base_codes_ptr + row_idx, mask=row_mask, other=1).to(tl.int32)
        & _BLOCK_SCALE_MASK_TL,
        1,
    )
    l_base = l_bb_ptr + slot64 * l_bb_slot_stride

    best_err = tl.full([bm], float("inf"), tl.float32)
    best_mb = base_mb
    t_k = tl.arange(0, bk)
    t_kh = tl.arange(0, half_k)
    t_n = tl.arange(0, bn)

    for c in range(zero_dyn + (2 * radius + 1)):
        mb = tl.minimum(tl.maximum(base_mb + (c - radius), 1), _BLOCK_SCALE_MASK_TL)
        err = tl.zeros([bm], dtype=tl.float32)
        for col0 in range(zero_dyn, block_size, bn):
            acc = tl.zeros([bm, bn], dtype=tl.float32)
            # L_bb is lower-triangular: rows k < col0 are identically zero.
            for k0 in range(col0, block_size, bk):
                q_t = _load_quantized_tile_i32(
                    states_ptr, row_idx, row_mask, half_b, k0, t_kh, mb
                ).to(tl.float32)
                w_t = (
                    tl.load(
                        w_col_ptr + row_idx[:, None] * block_size + (k0 + t_k)[None, :],
                        mask=row_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    / rscale[:, None]
                )
                l_t = tl.load(l_base + (k0 + t_k)[:, None] * block_size + (col0 + t_n)[None, :]).to(
                    tl.float32
                )
                acc = tl.dot(w_t - q_t, l_t, acc, input_precision="tf32x3")
            err += tl.sum(acc * acc, axis=1)
        better = err < best_err
        best_err = tl.where(better, err, best_err)
        best_mb = tl.where(better, mb, best_mb)

    tl.store(
        out_codes_ptr
        + slot64 * out_codes_slot_stride
        + row_offs.to(tl.int64) * out_codes_row_stride,
        best_mb.to(tl.uint8),
        mask=row_mask,
    )
    for k0 in range(zero_dyn, block_size, bk):
        q_best = _load_quantized_tile_i32(states_ptr, row_idx, row_mask, half_b, k0, t_kh, best_mb)
        tl.store(
            q_out_ptr
            + slot64 * q_slot_stride
            + row_offs.to(tl.int64)[:, None] * q_row_stride
            + (k0 + t_k)[None, :],
            q_best.to(tl.int8),
            mask=row_mask[:, None],
        )
        if write_delta:
            wo = tl.load(
                w_orig_ptr
                + slot64 * w_orig_slot_stride
                + row_offs.to(tl.int64)[:, None] * w_orig_row_stride
                + (k0 + t_k)[None, :],
                mask=row_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                delta_out_ptr
                + slot64 * delta_slot_stride
                + row_offs.to(tl.int64)[:, None] * delta_row_stride
                + (k0 + t_k)[None, :],
                wo - q_best.to(tl.float32) * rscale[:, None],
                mask=row_mask[:, None],
            )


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


__all__ = [
    "trellis_encode_estimate_scales_kernel",
    "trellis_encode_pack_states_kernel",
    "trellis_encode_refit_scale_kernel",
    "trellis_encode_refit_scale_schur_kernel",
    "trellis_encode_score_multipliers_kernel",
]
