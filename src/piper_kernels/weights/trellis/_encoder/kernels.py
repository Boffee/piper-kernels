"""Pure Triton JIT kernels for Trellis v4 scale estimation, refit, and bit-packing.

- ``trellis_encode_estimate_scales_kernel``: 17-point log-grid Bennett + tail-clipping
  per-block scale estimator.
- ``trellis_encode_score_multipliers_kernel``: register-resident scoring of candidate
  row-scale multipliers against INT8 + trellis distortion proxies.
- ``trellis_encode_refit_scale_kernel``: exact fixed-point ``m_b`` refit over ``±radius``
  with optional Block-LDLQ quantization-error emission.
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

from .._decode.kernels import _decode_code_numerator_pair_i32
from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    STATE_BITS,
)

_MIN_SCALE_TL = tl.constexpr(1e-8)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)
_BLOCK_SCALE_ROUND_TL = tl.constexpr(BLOCK_SCALE_ROUND)
_BLOCK_SCALE_SHIFT_TL = tl.constexpr(BLOCK_SCALE_SHIFT)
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
    "trellis_encode_score_multipliers_kernel",
]
