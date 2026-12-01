"""FP16x2 persistent Viterbi search in Gluon for Trellis v4 (V=2, L=18, Fix8+Rnd).

One Gluon launch executes all ``T`` V=2 steps for a batch in shared memory, packing two
rows per 32-bit word (``half2``) in both registers and shared memory. Weights are
pre-normalized once by the caller as ``(w / p2) * FP16_SCALE`` with shape ``[N, T, 2]``,
and ``scale_codes`` holds the 6-bit integer block scale ``m_b = code & 63`` (``[N]``).
Every step decodes each 18-bit state via the chained 24-bit 1MAD hash and exact
``Fix8+Rnd`` integer scaling ``q_i = (n_i * m_b + 128) >> 8`` into native ``half2``
values and evaluates ``(w0 - q0)^2 + (w1 - q1)^2`` without host-managed step loops.

Two shared-memory regimes cover the full ``k_t in [4..12]`` (2-6 bpw) range:

- **In-place SMEM** (``L == 18, min_k in {4, 5}``): ``CAP in {16384, 8192}`` matches the
  ``96 KiB + 128 B`` opt-in SMEM ceiling with ``KA <= 6`` (at most 64 incoming candidates
  per output, loaded into registers before the in-place barrier). Backpointers are packed
  as 2x8-bit pairs in ``uint16``.
- **Ping-pong SMEM** (``L == 18, min_k >= 6`` and coarse ``L in {14, 16}``): ``CAP <= 4096``
  fits two alternating SMEM buffers inside ``96 KiB``, allowing arbitrary fan-in up to
  ``KA = 12`` (4096 candidates per output) and ``KE + KA > L`` by tiling over ``a`` chunks
  of 8 states. Backpointers store 2x16-bit pairs directly in ``uint32``.
"""

# Kernel constexprs are short upper-case names (KE = k_t, KA = k_{t+1}). Gluon's
# frontend has no starred unpacking, so per-pair tuples grow by concatenation.
# ruff: noqa: N803, N806, RUF005, ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.runtime import device_context, triton_version
from piper_kernels._triton.targets import AcceleratorTarget

from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    LCG_MULTIPLIER_2,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or LCG_INCREMENT != 0
    or LCG_MULTIPLIER != 0x009E3779
    or LCG_MULTIPLIER_2 != 0x006B43A9
    or CODE_OFFSET != 510
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
    or BLOCK_SCALE_SHIFT != 8
):
    raise AssertionError("NVIDIA persistent Viterbi hardcodes Trellis v4 V=2 Fix8+Rnd constants")

FP16_SCALE = 0.03125
"""Exact 2^-5 multiplier for normalized weights and decoded INT8 codes in FP16."""
_RESERVED_SHARED = 1024
SHARED_NEED = 96 * 1024 + 128
"""Opt-in shared memory per CTA of the largest kernel (96 KiB prefixes + 128 B reduction)."""

_IDENTITY = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

_MIN_TRITON = (3, 9)
_TRITON_VERSION = triton_version()
_BACKPOINTER_BYTES = 1 << 32
_TRACEBACK_SEQUENCES = 64


@gluon.constexpr_function
def _use_pingpong(L: int, min_k: int) -> bool:
    """Use ping-pong SMEM whenever 2 buffers fit in 96 KiB (all coarse L and L=18, min_k>=6)."""
    return (L - min_k) <= 12


@gluon.constexpr_function
def _geometry(L: int, min_k: int) -> tuple[int, int, int]:
    """``(threads, loop_bits, pairs_per_cta)`` for ``(L, min_k)``.

    For in-place mode (``L == 18, min_k in {4, 5}``), ``loop_bits`` is ``LB`` such that
    ``threads * (1 << LB) == 1 << (L - 4)``. For ping-pong mode, ``loop_bits`` is ``0``
    (each step computes its output count from ``(threads, L, KA)`` directly).
    """
    cap_bits = L - min_k
    if cap_bits == 14:
        return (1024, 4, 1)
    if cap_bits == 13:
        return (512, 5, 3)
    if cap_bits == 12:
        return (256, 0, 3)
    if L == 14:
        return (128, 0, 6)
    return (256, 0, 6)


@gluon.constexpr_function
def _thread_layout(threads: int):
    return gl.BlockedLayout([1], [32], [threads // 32], [0])


@gluon.constexpr_function
def _low_pairs(pairs: int) -> int:
    return 1 << (pairs.bit_length() - 1)


@gluon.constexpr_function
def _pair_offset_bytes(p: int, pairs: int, cap: int) -> int:
    low = _low_pairs(pairs)
    return (p - low if p >= low else p) * cap * 4


@gluon.constexpr_function
def _phys_const(v: int) -> int:
    """Bank-conflict-free XOR swizzle bijection on ``[0, 2^k)`` for all ``k >= 0``."""
    return v ^ (((v >> 5) ^ (v >> 7)) & 31)


@gluon.constexpr_function
def _in_offsets_16(group: int) -> tuple[int, ...]:
    return tuple(_phys_const(i << group) for i in range(16))


@gluon.constexpr_function
def _pingpong_parts(threads: int, out_bits: int) -> int:
    """Smallest power-of-2 warp-local ``PARTS`` (1..32) so ``threads // PARTS <= 2^out_bits``."""
    min_parts = threads >> out_bits
    return min_parts if min_parts > 1 else 1


@gluon.constexpr_function
def _bit_length_minus_1(x: int) -> int:
    return x.bit_length() - 1


@gluon.constexpr_function
def _st_u32_asm(offset: int, predicated: bool) -> str:
    store = f"st.shared.u32 [$0+{offset}], $1;"
    return "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p " + store + " }" if predicated else store


@gluon.constexpr_function
def _decode_v2_h2_asm() -> str:
    """Chained 24-bit 1MAD + Fix8+Rnd INT8 -> duplicated FP16x2 pair ``(q0_h2, q1_h2)``."""
    return (
        "{ .reg .u32 h0, h1; .reg .s32 n0, n1; .reg .f32 f0, f1; "
        "mul.lo.u32 h0, $2, 0x009e3779; "
        "and.b32 h1, h0, 0xffffff; "
        "mul.lo.u32 h1, h1, 0x006b43a9; "
        "dp4a.s32.u32 n0, 0x01010101, h0, -510; "
        "dp4a.s32.u32 n1, 0x01010101, h1, -510; "
        "mad.lo.s32 n0, n0, $3, 128; "
        "mad.lo.s32 n1, n1, $3, 128; "
        "shr.s32 n0, n0, 8; "
        "shr.s32 n1, n1, 8; "
        "cvt.rn.f32.s32 f0, n0; "
        "cvt.rn.f32.s32 f1, n1; "
        "mul.rn.f32 f0, f0, 0f3D000000; "
        "mul.rn.f32 f1, f1, 0f3D000000; "
        "cvt.rn.f16x2.f32 $0, f0, f0; "
        "cvt.rn.f16x2.f32 $1, f1, f1; }"
    )


@gluon.constexpr_function
def _h2_v2_min_only_step_asm() -> str:
    """Exact ``min(best, prev + fma(d1, d1, d0 * d0))`` matching PyTorch ``addcmul``."""
    return (
        "{ .reg .b32 d0, d1, e, t; "
        "sub.f16x2 d0, $1, $3; "
        "sub.f16x2 d1, $2, $4; "
        "mul.rn.f16x2 e, d0, d0; "
        "fma.rn.f16x2 e, d1, d1, e; "
        "add.rn.f16x2 t, $5, e; "
        "min.f16x2 $0, $6, t; }"
    )


@gluon.constexpr_function
def _h2_v2_min_only_first_asm() -> str:
    """Exact ``prev + fma(d1, d1, d0 * d0)`` for candidate 0."""
    return (
        "{ .reg .b32 d0, d1, e; "
        "sub.f16x2 d0, $1, $3; "
        "sub.f16x2 d1, $2, $4; "
        "mul.rn.f16x2 e, d0, d0; "
        "fma.rn.f16x2 e, d1, d1, e; "
        "add.rn.f16x2 $0, $5, e; }"
    )


@gluon.constexpr_function
def _h2_v2_argmin_const_asm(c: int) -> str:
    """Exact V=2 argmin update against compile-time candidate index ``c``."""
    cc = (c << 16) | c
    return (
        "{ .reg .b32 d0, d1, e, t, p; "
        "sub.f16x2 d0, $2, $4; "
        "sub.f16x2 d1, $3, $5; "
        "mul.rn.f16x2 e, d0, d0; "
        "fma.rn.f16x2 e, d1, d1, e; "
        "add.rn.f16x2 t, $6, e; "
        "set.lt.u32.f16x2 p, t, $7; "
        "min.f16x2 $0, $7, t; "
        f"lop3.b32 $1, p, {cc}, $8, 0xCA; }}"
    )


@gluon.constexpr_function
def _h2_v2_argmin_dyn_asm() -> str:
    """Exact V=2 argmin update against runtime candidate index ``cand_a_h2``."""
    return (
        "{ .reg .b32 d0, d1, e, t, p; "
        "sub.f16x2 d0, $2, $4; "
        "sub.f16x2 d1, $3, $5; "
        "mul.rn.f16x2 e, d0, d0; "
        "fma.rn.f16x2 e, d1, d1, e; "
        "add.rn.f16x2 t, $6, e; "
        "set.lt.u32.f16x2 p, t, $7; "
        "min.f16x2 $0, $7, t; "
        "lop3.b32 $1, p, $9, $8, 0xCA; }"
    )


@gluon.constexpr_function
def _merge_shfl_asm(mask_val: int) -> str:
    return (
        "{ .reg .b32 ob, oa, p; "
        f"shfl.sync.bfly.b32 ob, $2, {mask_val}, 31, 0xffffffff; "
        f"shfl.sync.bfly.b32 oa, $3, {mask_val}, 31, 0xffffffff; "
        "set.lt.u32.f16x2 p, ob, $2; "
        "min.f16x2 $0, $2, ob; "
        "lop3.b32 $1, p, oa, $3, 0xCA; }"
    )


@gluon.constexpr_function
def _merge_shfl_cost_asm(mask_val: int) -> str:
    return (
        "{ .reg .b32 ob; "
        f"shfl.sync.bfly.b32 ob, $1, {mask_val}, 31, 0xffffffff; "
        "min.f16x2 $0, $1, ob; }"
    )


@gluon.jit
def _phys(v):
    return v ^ (((v >> 5) ^ (v >> 7)) & 31)


@gluon.jit
def _thread_index(THREADS: gl.constexpr):
    """Read ``%tid.x`` inside each step so LLVM does not hoist per-kind address maps."""
    tid = gl.inline_asm(
        "mov.u32 $0, %tid.x;",
        ("=r",),
        [],
        gl.distributed_type(gl.int32, [THREADS], _thread_layout(THREADS)),
        is_pure=False,
    )
    return tid & (THREADS - 1)


@gluon.jit
def _shared_address(buffer):
    return gl.inline_asm("mov.u32 $0, $1;", ("=r", "r"), [buffer], gl.int32, is_pure=False)


@gluon.jit
def _st_shared_u32(addr, val, offset: gl.constexpr):
    gl.inline_asm(_st_u32_asm(offset, False), ("r", "r"), [addr, val], (), is_pure=False)


@gluon.jit
def _st_shared_u32_if(addr, val, keep, offset: gl.constexpr):
    gl.inline_asm(_st_u32_asm(offset, True), ("r", "r", "r"), [addr, val, keep], (), is_pure=False)


@gluon.jit
def _decode_v2_h2(state, mb_i32):
    return gl.inline_asm_elementwise(
        _decode_v2_h2_asm(),
        "=r,=r,r,r",
        [state, mb_i32],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _argmin_v2_16_inplace(w0p, w1p, q0, q1, ins, p: gl.constexpr, COST_ONLY: gl.constexpr):
    best = gl.inline_asm_elementwise(
        _h2_v2_min_only_first_asm(),
        "=r,r,r,r,r,r",
        [w0p, w1p, q0[0], q1[0], ins[p * 16]],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )
    if COST_ONLY:
        for i in gl.static_range(1, 16):
            best = gl.inline_asm_elementwise(
                _h2_v2_min_only_step_asm(),
                "=r,r,r,r,r,r,r",
                [w0p, w1p, q0[i], q1[i], ins[p * 16 + i], best],
                dtype=gl.uint32,
                is_pure=True,
                pack=1,
            )
        return best, best
    arg = gl.zeros_like(best)
    for i in gl.static_range(1, 16):
        best, arg = gl.inline_asm_elementwise(
            _h2_v2_argmin_const_asm(i),
            "=r,=r,r,r,r,r,r,r,r",
            [w0p, w1p, q0[i], q1[i], ins[p * 16 + i], best, arg],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )
    return best, arg


@gluon.jit
def _reduce_parts_bfly(best, arg, PARTS: gl.constexpr, COST_ONLY: gl.constexpr):
    """Warp-local butterfly reduction over ``PARTS`` contiguous lanes (``PARTS <= 32``)."""
    if COST_ONLY:
        for sh in gl.static_range(_bit_length_minus_1(PARTS)):
            best = gl.inline_asm_elementwise(
                _merge_shfl_cost_asm(1 << sh),
                "=r,r",
                [best],
                dtype=gl.uint32,
                is_pure=True,
                pack=1,
            )
        return best, arg
    for sh in gl.static_range(_bit_length_minus_1(PARTS)):
        best, arg = gl.inline_asm_elementwise(
            _merge_shfl_asm(1 << sh),
            "=r,=r,r,r",
            [best, arg],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )
    return best, arg


@gluon.jit
def _step_inplace_h2(
    t, low, high, low_addr, high_addr, pair_idx, mb_i32, w0_pair_ptr, w1_pair_ptr, bp_pair_ptr,
    num_pairs, outputs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    """In-place V=2 step for ``L == 18, MIN_K in {4, 5}`` (``KA in {4, 5, 6}``)."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    LB: gl.constexpr = _geometry(L, MIN_K)[1]
    PARTS: gl.constexpr = 1 << (KA - 4) if KA > 4 else 1
    PART_BITS: gl.constexpr = KA - 4 if KA > 4 else 0
    OUT_BITS: gl.constexpr = L - KA
    GROUP: gl.constexpr = L - KE - KA
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    IDX_BITS: gl.constexpr = OUT_BITS - LB
    OFFSETS: gl.constexpr = _in_offsets_16(GROUP)

    tid = _thread_index(THREADS)
    part = tid & (PARTS - 1)
    idx = tid >> PART_BITS
    j0 = idx << LB

    w0p = ()
    w1p = ()
    bp_base = ()
    do_bp = (not COST_ONLY) and (t >= write_bp_from)
    bp_t = t - write_bp_from
    for p in gl.static_range(PAIRS):
        w_off = t * num_pairs + pair_idx[p]
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)
        if not COST_ONLY:
            pair_off = (bp_t * num_pairs + pair_idx[p]).to(gl.int64) * CAP + idx
            bp_base = bp_base + (bp_pair_ptr + pair_off,)

    in_base = _phys(((part * 16) << GROUP) | (j0 >> KE))
    ins = ()
    for p in gl.static_range(PAIRS):
        buf = low if p < LOW_P else high
        first = (p if p < LOW_P else p - LOW_P) * CAP
        for i in gl.static_range(16):
            ins = ins + (buf.gather(first + (in_base ^ OFFSETS[i]), 0),)
    gl.barrier()

    out_base = _phys(j0)
    s_base = (j0 + ((16 * part) << OUT_BITS)).to(gl.uint32)
    is_owner = (part == 0).to(gl.int32)
    add_a = ((16 * part) | ((16 * part) << 16)).to(gl.uint32)

    for e in range(outputs):
        se = s_base + e.to(gl.uint32)
        q0 = ()
        q1 = ()
        for i in gl.static_range(16):
            r0, r1 = _decode_v2_h2(se + (i << OUT_BITS), mb_i32)
            q0 = q0 + (r0,)
            q1 = q1 + (r1,)
        out_off = 4 * (out_base ^ e)
        bp_off = e << IDX_BITS
        for p in gl.static_range(PAIRS):
            base_addr = low_addr if p < LOW_P else high_addr
            best, arg = _argmin_v2_16_inplace(w0p[p], w1p[p], q0, q1, ins, p, COST_ONLY)
            if PARTS == 1:
                _st_shared_u32(base_addr + out_off, best, _pair_offset_bytes(p, PAIRS, CAP))
                if not COST_ONLY and do_bp:
                    gl.store(
                        bp_base[p] + bp_off, ((arg & 63) | ((arg >> 8) & 0x3F00)).to(gl.uint16)
                    )
            else:
                if not COST_ONLY:
                    arg = arg + add_a
                best, arg = _reduce_parts_bfly(best, arg, PARTS, COST_ONLY)
                _st_shared_u32_if(
                    base_addr + out_off, best, is_owner, _pair_offset_bytes(p, PAIRS, CAP)
                )
                if not COST_ONLY and do_bp:
                    gl.store(
                        bp_base[p] + bp_off,
                        ((arg & 63) | ((arg >> 8) & 0x3F00)).to(gl.uint16),
                        mask=part == 0,
                    )
    gl.barrier()


@gluon.jit
def _step_pingpong_h2(
    t, low, high, low_addr, high_addr, pair_idx, mb_i32, w0_pair_ptr, w1_pair_ptr, bp_pair_ptr,
    num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    """Ping-pong V=2 step supporting arbitrary fan-in ``KA in [4..12]`` and ``KE + KA > L``."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    OUT_BITS: gl.constexpr = L - KA
    PARTS: gl.constexpr = _pingpong_parts(THREADS, OUT_BITS)
    PART_BITS: gl.constexpr = _bit_length_minus_1(PARTS)
    NUM_GROUPS: gl.constexpr = THREADS // PARTS
    OUTPUTS: gl.constexpr = (1 << OUT_BITS) // NUM_GROUPS
    CHUNK: gl.constexpr = 8
    A_STRIDE: gl.constexpr = PARTS * CHUNK
    A_ITERS: gl.constexpr = (1 << KA) // A_STRIDE
    SHIFT: gl.constexpr = KE - OUT_BITS
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    TL: gl.constexpr = _thread_layout(THREADS)

    tid = _thread_index(THREADS)
    part = tid & (PARTS - 1)
    idx = tid >> PART_BITS
    is_owner = (part == 0).to(gl.int32)

    in_phase = t & 1
    out_phase = in_phase ^ 1
    in_lo_off = in_phase * (LOW_P * CAP)
    in_hi_off = in_phase * (HIGH_P * CAP)
    out_lo_addr = low_addr + out_phase * (LOW_P * CAP * 4)
    out_hi_addr = high_addr + out_phase * (HIGH_P * CAP * 4)

    w0p = ()
    w1p = ()
    bp_base = ()
    do_bp = (not COST_ONLY) and (t >= write_bp_from)
    bp_t = t - write_bp_from
    for p in gl.static_range(PAIRS):
        w_off = t * num_pairs + pair_idx[p]
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)
        if not COST_ONLY:
            pair_off = (bp_t * num_pairs + pair_idx[p]).to(gl.int64) * CAP
            bp_base = bp_base + (bp_pair_ptr + pair_off,)

    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)

    for e in range(OUTPUTS):
        j = e * NUM_GROUPS + idx
        bests = ()
        args = ()
        for _ in gl.static_range(PAIRS):
            bests = bests + (inf_h2,)
            args = args + (zero_u32,)

        for a_it in range(A_ITERS):
            a_base = a_it * A_STRIDE + part * CHUNK
            s_base = ((a_base << OUT_BITS) | j).to(gl.uint32)
            q0 = ()
            q1 = ()
            for i in gl.static_range(CHUNK):
                r0, r1 = _decode_v2_h2(s_base + (i << OUT_BITS), mb_i32)
                q0 = q0 + (r0,)
                q1 = q1 + (r1,)

            # Compute distinct SMEM previous-state addresses once across all pairs.
            if SHIFT >= 3:
                p_idx0 = _phys(a_base >> SHIFT)
                p_idxs = (p_idx0, p_idx0, p_idx0, p_idx0, p_idx0, p_idx0, p_idx0, p_idx0)
            elif SHIFT == 2:
                p_idx0 = _phys(a_base >> 2)
                p_idx4 = _phys((a_base + 4) >> 2)
                p_idxs = (p_idx0, p_idx0, p_idx0, p_idx0, p_idx4, p_idx4, p_idx4, p_idx4)
            elif SHIFT == 1:
                p_idx0 = _phys(a_base >> 1)
                p_idx2 = _phys((a_base + 2) >> 1)
                p_idx4 = _phys((a_base + 4) >> 1)
                p_idx6 = _phys((a_base + 6) >> 1)
                p_idxs = (p_idx0, p_idx0, p_idx2, p_idx2, p_idx4, p_idx4, p_idx6, p_idx6)
            else:
                j_hi = j >> KE
                group: gl.constexpr = OUT_BITS - KE
                p_idxs = ()
                for i in gl.static_range(CHUNK):
                    p_idxs = p_idxs + (_phys(((a_base + i) << group) | j_hi),)

            a_base_h2 = (a_base | (a_base << 16)).to(gl.uint32)
            new_bests = ()
            new_args = ()
            for p in gl.static_range(PAIRS):
                buf = low if p < LOW_P else high
                phase_off = in_lo_off if p < LOW_P else in_hi_off
                first = phase_off + (p if p < LOW_P else p - LOW_P) * CAP
                bp_cur = bests[p]
                ap_cur = args[p]
                if SHIFT >= 3:
                    prev0 = buf.gather(first + p_idxs[0], 0)
                    prevs = (prev0, prev0, prev0, prev0, prev0, prev0, prev0, prev0)
                elif SHIFT == 2:
                    prev0 = buf.gather(first + p_idxs[0], 0)
                    prev4 = buf.gather(first + p_idxs[4], 0)
                    prevs = (prev0, prev0, prev0, prev0, prev4, prev4, prev4, prev4)
                elif SHIFT == 1:
                    prev0 = buf.gather(first + p_idxs[0], 0)
                    prev2 = buf.gather(first + p_idxs[2], 0)
                    prev4 = buf.gather(first + p_idxs[4], 0)
                    prev6 = buf.gather(first + p_idxs[6], 0)
                    prevs = (prev0, prev0, prev2, prev2, prev4, prev4, prev6, prev6)
                else:
                    prevs = ()
                    for i in gl.static_range(CHUNK):
                        prevs = prevs + (buf.gather(first + p_idxs[i], 0),)

                for i in gl.static_range(CHUNK):
                    if COST_ONLY:
                        bp_cur = gl.inline_asm_elementwise(
                            _h2_v2_min_only_step_asm(),
                            "=r,r,r,r,r,r,r",
                            [w0p[p], w1p[p], q0[i], q1[i], prevs[i], bp_cur],
                            dtype=gl.uint32,
                            is_pure=True,
                            pack=1,
                        )
                    else:
                        cand_a = a_base_h2 + ((i << 16) | i)
                        bp_cur, ap_cur = gl.inline_asm_elementwise(
                            _h2_v2_argmin_dyn_asm(),
                            "=r,=r,r,r,r,r,r,r,r,r",
                            [w0p[p], w1p[p], q0[i], q1[i], prevs[i], bp_cur, ap_cur, cand_a],
                            dtype=(gl.uint32, gl.uint32),
                            is_pure=True,
                            pack=1,
                        )
                new_bests = new_bests + (bp_cur,)
                new_args = new_args + (ap_cur,)
            bests = new_bests
            args = new_args

        out_off = 4 * _phys(j)
        for p in gl.static_range(PAIRS):
            base_addr = out_lo_addr if p < LOW_P else out_hi_addr
            best = bests[p]
            arg = args[p]
            if PARTS == 1:
                _st_shared_u32(base_addr + out_off, best, _pair_offset_bytes(p, PAIRS, CAP))
                if not COST_ONLY and do_bp:
                    gl.store(bp_base[p] + j, arg)
            else:
                best, arg = _reduce_parts_bfly(best, arg, PARTS, COST_ONLY)
                _st_shared_u32_if(
                    base_addr + out_off, best, is_owner, _pair_offset_bytes(p, PAIRS, CAP)
                )
                if not COST_ONLY and do_bp:
                    gl.store(bp_base[p] + j, arg, mask=part == 0)
    gl.barrier()


@gluon.jit
def _init_smem(
    low_addr, high_addr, pair_idx, start_pair_ptr, constrained,
    THREADS: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = gl.arange(0, THREADS, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)
    h_inf_lo = gl.full([THREADS], 0x00007C00, gl.uint32, TL)
    h_inf_hi = gl.full([THREADS], 0x7C000000, gl.uint32, TL)
    for p in gl.static_range(PAIRS):
        sp = gl.load(start_pair_ptr + pair_idx[p], mask=constrained != 0, other=-1)
        s0 = sp & 0xFFFF
        s1 = (sp >> 16) & 0xFFFF
        base_addr = low_addr if p < LOW_P else high_addr
        if SIZE >= THREADS:
            for i in gl.static_range(SIZE // THREADS):
                v = i * THREADS + tid
                lo = gl.where((v == s0) | (constrained == 0), zero_u32, h_inf_lo)
                hi = gl.where((v == s1) | (constrained == 0), zero_u32, h_inf_hi)
                _st_shared_u32(base_addr + _phys(v) * 4, lo | hi, _pair_offset_bytes(p, PAIRS, CAP))
        else:
            keep = (tid < SIZE).to(gl.int32)
            lo = gl.where((tid == s0) | (constrained == 0), zero_u32, h_inf_lo)
            hi = gl.where((tid == s1) | (constrained == 0), zero_u32, h_inf_hi)
            _st_shared_u32_if(
                base_addr + _phys(tid) * 4, lo | hi, keep, _pair_offset_bytes(p, PAIRS, CAP)
            )


@gluon.jit
def _merge_h2_candidates(b0, b1, a0, a1, COST_ONLY: gl.constexpr):
    if COST_ONLY:
        best = gl.inline_asm_elementwise(
            "min.f16x2 $0, $1, $2;", "=r,r,r", [b0, b1], dtype=gl.uint32, is_pure=True, pack=1
        )
        return best, a0
    return gl.inline_asm_elementwise(
        "{ .reg .b32 m; set.lt.u32.f16x2 m, $3, $2; min.f16x2 $0, $2, $3; "
        "lop3.b32 $1, m, $5, $4, 0xCA; }",
        "=r,=r,r,r,r,r",
        [b0, b1, a0, a1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _reduce_final_min(
    low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
    THREADS: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr,
    COST_ONLY: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    NUM_WARPS: gl.constexpr = THREADS // 32
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = _thread_index(THREADS)
    red_buf = gl.allocate_shared_memory(gl.uint32, [2 * NUM_WARPS], _IDENTITY)
    red_addr = _shared_address(red_buf)
    lane = tid & 31
    warp = tid >> 5
    is_lane0 = (lane == 0).to(gl.int32)
    z_i32 = gl.zeros_like(tid)
    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)

    for p in gl.static_range(PAIRS):
        buf = low if p < LOW_P else high
        phase_off = lo_phase_off if p < LOW_P else hi_phase_off
        first = phase_off + (p if p < LOW_P else p - LOW_P) * CAP
        if SIZE >= THREADS:
            best = buf.gather(first + _phys(tid), 0)
            arg = (tid | (tid << 16)).to(gl.uint32)
            for i in gl.static_range(1, SIZE // THREADS):
                v = i * THREADS + tid
                val = buf.gather(first + _phys(v), 0)
                best, arg = _merge_h2_candidates(
                    best, val, arg, (v | (v << 16)).to(gl.uint32), COST_ONLY
                )
        else:
            safe_tid = gl.where(tid < SIZE, tid, 0)
            raw = buf.gather(first + _phys(safe_tid), 0)
            best = gl.where(tid < SIZE, raw, inf_h2)
            arg = (safe_tid | (safe_tid << 16)).to(gl.uint32)
        for sh in gl.static_range(5):
            if COST_ONLY:
                best = gl.inline_asm_elementwise(
                    _merge_shfl_cost_asm(1 << sh),
                    "=r,r",
                    [best],
                    dtype=gl.uint32,
                    is_pure=True,
                    pack=1,
                )
            else:
                best, arg = gl.inline_asm_elementwise(
                    _merge_shfl_asm(1 << sh),
                    "=r,=r,r,r",
                    [best, arg],
                    dtype=(gl.uint32, gl.uint32),
                    is_pure=True,
                    pack=1,
                )
        _st_shared_u32_if(red_addr + warp * 4, best, is_lane0, 0)
        if not COST_ONLY:
            _st_shared_u32_if(red_addr + (NUM_WARPS + warp) * 4, arg, is_lane0, 0)
        gl.barrier()
        if NUM_WARPS > 1:
            b = red_buf.gather(z_i32, 0)
            a = (
                red_buf.gather(gl.full([THREADS], NUM_WARPS, gl.int32, TL), 0)
                if not COST_ONLY
                else b
            )
            for w_i in gl.static_range(1, NUM_WARPS):
                bw = red_buf.gather(gl.full([THREADS], w_i, gl.int32, TL), 0)
                aw = (
                    red_buf.gather(gl.full([THREADS], NUM_WARPS + w_i, gl.int32, TL), 0)
                    if not COST_ONLY
                    else a
                )
                b, a = _merge_h2_candidates(b, bw, a, aw, COST_ONLY)
            res = b if COST_ONLY else a
        else:
            res = best if COST_ONLY else arg
        gl.store(out_ptr + pair_idx[p] + z_i32, res, mask=tid == 0)
        gl.barrier()


@gluon.jit(
    do_not_specialize=["num_pairs", "length", "outputs", "k0", "constrained", "write_bp_from"]
)
def _forward_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, start_pair_ptr, kinds_ptr, out_ptr, bp_pair_ptr,
    num_pairs, length, outputs, k0, constrained, write_bp_from,
    L: gl.constexpr, MIN_K: gl.constexpr, KINDS: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    """All ``length`` V=2 steps for one CTA's ``PAIRS`` pairs sharing ``mb_cta[cta]``."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    PAIRS: gl.constexpr = _geometry(L, MIN_K)[2]
    PINGPONG: gl.constexpr = _use_pingpong(L, MIN_K)
    MIXED: gl.constexpr = KINDS != 1
    CAP: gl.constexpr = 1 << (L - MIN_K)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    BUF_MULT: gl.constexpr = 2 if PINGPONG else 1

    cta = gl.program_id(0)
    low = gl.allocate_shared_memory(gl.uint32, [BUF_MULT * LOW_P * CAP], _IDENTITY)
    high = (
        gl.allocate_shared_memory(gl.uint32, [BUF_MULT * HIGH_P * CAP], _IDENTITY)
        if HIGH_P > 0
        else low
    )
    low_addr = _shared_address(low)
    high_addr = _shared_address(high)

    mb_i32 = gl.load(mb_cta_ptr + cta)
    pair_idx = ()
    for p in gl.static_range(PAIRS):
        pair_idx = pair_idx + (cta * PAIRS + p,)

    if not MIXED:  # noqa: SIM114 (compile-time vs run-time width selection)
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, CAP, PAIRS,
            L - MIN_K,
        )  # fmt: skip
    elif k0 == MIN_K:
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, CAP, PAIRS,
            L - MIN_K,
        )  # fmt: skip
    else:
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, CAP, PAIRS,
            L - MIN_K - 1,
        )  # fmt: skip
    gl.barrier()

    for t in range(length):
        kind = gl.load(kinds_ptr + t)
        for k in gl.static_range(4):
            if (KINDS >> k) & 1:  # noqa: SIM102
                if kind == k:
                    if PINGPONG:
                        _step_pingpong_h2(
                            t, low, high, low_addr, high_addr, pair_idx, mb_i32,
                            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                            L, CAP, PAIRS, MIN_K, MIN_K + (k >> 1), MIN_K + (k & 1), COST_ONLY,
                        )  # fmt: skip
                    else:
                        _step_inplace_h2(
                            t, low, high, low_addr, high_addr, pair_idx, mb_i32,
                            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, outputs,
                            write_bp_from, L, CAP, PAIRS, MIN_K,
                            MIN_K + (k >> 1), MIN_K + (k & 1), COST_ONLY,
                        )  # fmt: skip

    if COST_ONLY or (constrained == 0):
        final_phase = (length & 1) if PINGPONG else 0
        lo_phase_off = final_phase * (LOW_P * CAP)
        hi_phase_off = final_phase * (HIGH_P * CAP)
        if not MIXED:  # noqa: SIM114
            _reduce_final_min(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, CAP, PAIRS, L - MIN_K, COST_ONLY,
            )  # fmt: skip
        elif k0 == MIN_K:
            _reduce_final_min(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, CAP, PAIRS, L - MIN_K, COST_ONLY,
            )  # fmt: skip
        else:
            _reduce_final_min(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, CAP, PAIRS, L - MIN_K - 1, COST_ONLY,
            )  # fmt: skip


@triton.jit
def _traceback_kernel(
    bp_pair_ptr, slot_ptr, j_ptr, widths_ptr, states_ptr, batch, num_pairs,
    length: tl.constexpr, trace_steps: tl.constexpr, state_bits: tl.constexpr,
    width: tl.constexpr, lb: tl.constexpr, bp_u32: tl.constexpr, block: tl.constexpr,
):  # fmt: skip
    """Trace each sequence backward over the last ``trace_steps`` steps from coalesced pairs."""
    seq = (tl.program_id(0) * block + tl.arange(0, block)).to(tl.int64)
    valid = seq < batch
    slot = tl.load(slot_ptr + seq, mask=valid, other=0).to(tl.int64)
    pair = slot >> 1
    shift_bits = ((slot & 1) << (4 if bp_u32 else 3)).to(tl.int32)
    mask_a: tl.constexpr = 0xFFFF if bp_u32 else 0xFF
    j = tl.load(j_ptr + seq, mask=valid, other=0)
    last_bp = trace_steps - 1
    offset_t = length - trace_steps
    for i in range(trace_steps):
        bp_t = last_bp - i
        t = offset_t + bp_t
        bits = state_bits - tl.load(widths_ptr + t + 1)
        bp_pos = ((j & ((1 << lb) - 1)) << (bits - lb)) | (j >> lb) if lb > 0 else j
        packed = tl.load(
            bp_pair_ptr + (bp_t * num_pairs + pair) * width + bp_pos, mask=valid, other=0
        ).to(tl.uint32)
        a = ((packed >> shift_bits) & mask_a).to(tl.int64)
        state = (a << bits) | j
        tl.store(states_ptr + bp_t * batch + seq, state, mask=valid)
        j = state >> tl.load(widths_ptr + t)


def _supports_properties(capability: tuple[int, int], shared_optin: int) -> bool:
    """Whether an NVIDIA GPU with these properties runs ``_forward_kernel``."""
    return capability >= (8, 0) and shared_optin >= SHARED_NEED


@functools.cache
def _supports_index(index: int) -> bool:
    props = torch.cuda.get_device_properties(index)
    return _supports_properties((props.major, props.minor), props.shared_memory_per_block_optin)


def _index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def supports_device(device: torch.device) -> bool:
    """Whether ``run_viterbi`` runs on ``device``: NVIDIA SM80+ with ``SHARED_NEED`` bytes
    of opt-in shared memory per CTA under Triton 3.9+."""
    if _TRITON_VERSION < _MIN_TRITON:
        return False
    target = AcceleratorTarget.from_device(device)
    if not target.cuda_capability_at_least(8, 0):
        return False
    return _supports_index(_index(device))


def _kinds(step_widths: Sequence[int]) -> list[int]:
    n, k = len(step_widths), min(step_widths)
    return [2 * (step_widths[t] - k) + (step_widths[(t + 1) % n] - k) for t in range(n)]


def _kind_set(step_widths: Sequence[int]) -> int:
    return sum(1 << k for k in set(_kinds(step_widths)))


@functools.cache
def _kinds_tensor(step_widths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(_kinds(step_widths), dtype=torch.int32, device=device)


@functools.cache
def _widths_tensor(step_widths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    n = len(step_widths)
    extended = [step_widths[t % n] for t in range(n + 2)]
    return torch.tensor(extended, dtype=torch.int64, device=device)


type _Specialization = tuple[int, int, int, bool]


def _specialization(
    state_bits: int, step_widths: Sequence[int], cost_only: bool
) -> _Specialization:
    return state_bits, min(step_widths), _kind_set(step_widths), cost_only


def _compile_args(L: int, min_k: int, kinds: int, cost_only: bool) -> dict[str, int | bool]:
    threads = _geometry(L, min_k)[0]
    return {
        "L": L,
        "MIN_K": min_k,
        "KINDS": kinds,
        "COST_ONLY": cost_only,
        "num_warps": threads // 32,
    }


@functools.cache
def _compiled(specialization: _Specialization, index: int) -> CompiledKernel:
    L, min_k, kinds, cost_only = specialization
    u32, i32 = torch.uint32, torch.int32
    bp_dtype = torch.uint32 if _use_pingpong(L, min_k) else torch.uint16
    outputs = 1 << _geometry(L, min_k)[1]
    with torch.cuda.device(index):
        kernel = _forward_kernel.warmup(
            u32, u32, i32, i32, i32, u32, bp_dtype, 1, 1, outputs, min_k, 0, 0, grid=(1,),
            **_compile_args(L, min_k, kinds, cost_only),
        )  # fmt: skip
        # Private: n_regs is populated only once the CUDA module handle is initialized.
        kernel._init_handles()
    return kernel


@functools.cache
def _wave_ctas_for_index(specialization: _Specialization, index: int) -> int:
    kernel = _compiled(specialization, index)
    props = torch.cuda.get_device_properties(index)
    threads = _geometry(specialization[0], specialization[1])[0]
    warp_registers = -(-kernel.n_regs * 32 // 256) * 256
    by_threads = props.max_threads_per_multi_processor // threads
    by_registers = props.regs_per_multiprocessor // (warp_registers * threads // 32)
    by_shared = props.shared_memory_per_multiprocessor // (
        kernel.metadata.shared + _RESERVED_SHARED
    )
    return props.multi_processor_count * min(by_threads, by_registers, by_shared)


def _wave_ctas(
    state_bits: int, step_widths: Sequence[int], cost_only: bool, device: torch.device
) -> int:
    return _wave_ctas_for_index(_specialization(state_bits, step_widths, cost_only), _index(device))


def _bucket_pack_rows(
    scale_codes: torch.Tensor, rows_per_cta: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group rows by 6-bit ``m_b = code & 63``, padding each bucket to ``rows_per_cta``."""
    n = scale_codes.shape[0]
    device = scale_codes.device
    keys = (scale_codes.contiguous().to(torch.int32) & BLOCK_SCALE_MASK).contiguous()
    sorted_key, order = torch.sort(keys, stable=True)
    uniq_keys, counts = torch.unique_consecutive(sorted_key, return_counts=True)
    ctas_per_bucket = (counts + rows_per_cta - 1) // rows_per_cta
    padded_sizes = ctas_per_bucket * rows_per_cta
    total_slots = int(padded_sizes.sum().item())

    bucket_starts_src = torch.cumsum(counts, 0) - counts
    bucket_starts_dst = torch.cumsum(padded_sizes, 0) - padded_sizes
    bucket_ids = torch.arange(uniq_keys.numel(), device=device)

    bucket_of_slot = torch.repeat_interleave(bucket_ids, padded_sizes)
    offset_in_bucket = torch.arange(total_slots, device=device) - bucket_starts_dst[bucket_of_slot]
    slot_to_row = order[
        bucket_starts_src[bucket_of_slot]
        + torch.minimum(offset_in_bucket, counts[bucket_of_slot] - 1)
    ]

    bucket_of_sorted = torch.repeat_interleave(bucket_ids, counts)
    sorted_to_slot = bucket_starts_dst[bucket_of_sorted] + (
        torch.arange(n, device=device) - bucket_starts_src[bucket_of_sorted]
    )
    row_to_slot = torch.empty(n, dtype=torch.int64, device=device)
    row_to_slot[order] = sorted_to_slot

    mb_cta = torch.repeat_interleave(uniq_keys, ctas_per_bucket).contiguous()
    return slot_to_row, row_to_slot, mb_cta


def _pack_w_pairs(
    w_norm_h: torch.Tensor, length: int, num_pairs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[num_slots, T, 2]`` float16 into two ``[T, num_pairs]`` uint32 (``half2``) grids."""
    w_t = w_norm_h.permute(2, 1, 0).contiguous().view(2, length, num_pairs, 2)
    packed = w_t.view(torch.uint32).squeeze(-1)
    return packed[0].contiguous(), packed[1].contiguous()


def _run_cost_only(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    widths: tuple[int, ...],
    kinds_t: torch.Tensor,
    state_bits: int,
    min_k: int,
    lb: int,
    pairs_per_cta: int,
    kind_set: int,
    num_warps: int,
) -> torch.Tensor:
    device = w_norm_h.device
    length = w_norm_h.shape[1]
    rows_per_cta = 2 * pairs_per_cta
    bp_dtype = torch.uint32 if _use_pingpong(state_bits, min_k) else torch.uint16
    with device_context(device):
        slot_to_row, row_to_slot, mb_cta = _bucket_pack_rows(scale_codes, rows_per_cta)
        num_ctas = mb_cta.shape[0]
        num_pairs = num_ctas * pairs_per_cta
        w0_packed, w1_packed = _pack_w_pairs(w_norm_h[slot_to_row], length, num_pairs)
        start_pair = torch.empty(1, dtype=torch.int32, device=device)
        out_pair = torch.empty(num_pairs, dtype=torch.uint32, device=device)
        bp_pair = torch.empty(1, dtype=bp_dtype, device=device)
        _forward_kernel[(num_ctas,)](
            w0_packed, w1_packed, mb_cta, start_pair, kinds_t, out_pair, bp_pair,
            num_pairs, length, 1 << lb, widths[0], 0, 0,
            L=state_bits, MIN_K=min_k, KINDS=kind_set, COST_ONLY=True, num_warps=num_warps,
        )  # fmt: skip
        return out_pair.view(torch.float16).view(-1)[row_to_slot]


def _run_walk(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None,
    widths: tuple[int, ...],
    kinds_t: torch.Tensor,
    widths_t: torch.Tensor,
    state_bits: int,
    min_k: int,
    lb: int,
    pairs_per_cta: int,
    kind_set: int,
    num_warps: int,
    write_bp_from: int,
) -> torch.Tensor:
    device = w_norm_h.device
    length = w_norm_h.shape[1]
    trace_steps = length - write_bp_from
    rows_per_cta = 2 * pairs_per_cta
    cap = 1 << (state_bits - min_k)
    bp_u32 = _use_pingpong(state_bits, min_k)
    bp_dtype = torch.uint32 if bp_u32 else torch.uint16
    bp_bytes_per_pair = 4 if bp_u32 else 2

    with device_context(device):
        slot_to_row, row_to_slot, mb_cta = _bucket_pack_rows(scale_codes, rows_per_cta)
        total_ctas = mb_cta.shape[0]
        total_slots = total_ctas * rows_per_cta

        wave_ctas = max(1, _wave_ctas(state_bits, widths, False, device))
        max_ctas = max(
            1, _BACKPOINTER_BYTES // (pairs_per_cta * trace_steps * cap * bp_bytes_per_pair)
        )
        waves = max(1, max_ctas // wave_ctas)
        batch_ctas = min(total_ctas, waves * wave_ctas)
        if batch_ctas < total_ctas and batch_ctas >= 4:
            batch_ctas = (batch_ctas // 4) * 4

        slot_states = torch.empty(total_slots, trace_steps, dtype=torch.int64, device=device)
        bp_storage = torch.empty(
            trace_steps * batch_ctas * pairs_per_cta * cap, dtype=bp_dtype, device=device
        )
        slot_ids: torch.Tensor | None = None

        for c0 in range(0, total_ctas, batch_ctas):
            c1 = min(total_ctas, c0 + batch_ctas)
            nb_ctas = c1 - c0
            nb_pairs = nb_ctas * pairs_per_cta
            nb_slots = nb_ctas * rows_per_cta
            s_slice = slot_to_row[c0 * rows_per_cta : c1 * rows_per_cta]
            w0_packed, w1_packed = _pack_w_pairs(w_norm_h[s_slice], length, nb_pairs)
            if overlap is None:
                start_pair = torch.empty(1, dtype=torch.int32, device=device)
                constrained = 0
            else:
                ov_b = overlap[s_slice].to(torch.int32).view(nb_pairs, 2)
                start_pair = (ov_b[:, 0] | (ov_b[:, 1] << 16)).contiguous()
                constrained = 1

            out_pair = torch.empty(nb_pairs, dtype=torch.uint32, device=device)
            bp_pair = bp_storage[: trace_steps * nb_pairs * cap].view(trace_steps, nb_pairs, cap)
            _forward_kernel[(nb_ctas,)](
                w0_packed, w1_packed, mb_cta[c0:c1], start_pair, kinds_t, out_pair, bp_pair,
                nb_pairs, length, 1 << lb, widths[0], constrained, write_bp_from,
                L=state_bits, MIN_K=min_k, KINDS=kind_set, COST_ONLY=False, num_warps=num_warps,
            )  # fmt: skip
            j_end = (
                out_pair.view(torch.uint16).view(-1).to(torch.int64).contiguous()
                if overlap is None
                else overlap[s_slice].contiguous()
            )
            if slot_ids is None or slot_ids.numel() != nb_slots:
                slot_ids = torch.arange(nb_slots, dtype=torch.int64, device=device)
            states_t = torch.empty(trace_steps, nb_slots, dtype=torch.int64, device=device)
            _traceback_kernel[(triton.cdiv(nb_slots, _TRACEBACK_SEQUENCES),)](
                bp_pair, slot_ids, j_end, widths_t, states_t, nb_slots, nb_pairs,
                length=length, trace_steps=trace_steps, state_bits=state_bits,
                width=cap, lb=lb, bp_u32=bp_u32, block=_TRACEBACK_SEQUENCES, num_warps=2,
            )  # fmt: skip
            slot_states[c0 * rows_per_cta : c1 * rows_per_cta] = states_t.T
        return slot_states[row_to_slot]


def run_viterbi(
    state_bits: int,
    step_widths: Sequence[int],
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None = None,
    *,
    cost_only: bool = False,
    write_bp_from: int = 0,
) -> torch.Tensor:
    """Run FP16x2 V=2 Viterbi over ``w_norm_h [N, T, 2]`` (float16) and ``scale_codes [N]`` (uint8).

    With ``cost_only=True``, returns minimum final costs ``[N]`` (float16) without writing
    backpointers. Otherwise traces back steps ``write_bp_from..T-1`` and returns 18-bit
    states ``[N, T - write_bp_from]`` (int64).
    """
    if cost_only and overlap is not None:
        raise ValueError("overlap is not supported with cost_only=True")
    if w_norm_h.ndim != 3 or w_norm_h.shape[2] != VECTOR_DIM:
        raise ValueError(
            f"w_norm_h must have shape [N, T, {VECTOR_DIM}], got {tuple(w_norm_h.shape)}"
        )
    n, length, _ = w_norm_h.shape
    device = w_norm_h.device
    trace_steps = length - write_bp_from
    if n == 0:
        if cost_only:
            return torch.empty(0, dtype=torch.float16, device=device)
        return torch.empty(0, trace_steps, dtype=torch.int64, device=device)

    widths = tuple(step_widths)
    min_k = min(widths)
    threads, lb, pairs_per_cta = _geometry(state_bits, min_k)
    spec = _specialization(state_bits, widths, cost_only)
    num_warps = threads // 32
    kinds_t = _kinds_tensor(widths, device)
    if cost_only:
        return _run_cost_only(
            w_norm_h, scale_codes, widths, kinds_t, state_bits, min_k, lb, pairs_per_cta,
            spec[2], num_warps,
        )  # fmt: skip
    return _run_walk(
        w_norm_h, scale_codes, overlap, widths, kinds_t, _widths_tensor(widths, device),
        state_bits, min_k, lb, pairs_per_cta, spec[2], num_warps, write_bp_from,
    )  # fmt: skip


__all__ = ["FP16_SCALE", "SHARED_NEED", "run_viterbi", "supports_device"]
