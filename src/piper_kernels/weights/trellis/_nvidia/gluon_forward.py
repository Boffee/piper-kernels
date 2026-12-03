"""FP16x2 persistent Viterbi search in Gluon for Trellis v4 (V=2, L=18, Fix8+Rnd).

One Gluon launch executes all ``T`` V=2 steps for a batch, packing two rows per 32-bit
word (``half2``) in registers, shared memory, and L2 workspace. Weights are pre-normalized
once by the caller as ``(w / p2) * FP16_SCALE`` with shape ``[N, T, 2]``, and
``scale_codes`` holds the 6-bit integer block scale ``m_b = code & 63`` (``[N]``). Every
step decodes each state via the chained 24-bit 1MAD hash and exact ``Fix8+Rnd`` integer
scaling ``q_i = (n_i * m_b + 128) >> 8`` into native ``half2`` values and evaluates
``(w0 - q0)^2 + (w1 - q1)^2`` without host-managed step loops.

Two unified ping-pong regimes cover the full ``k_t in [4..12]`` (2-6 bpw) range using
state-major ``[2, CAP, PAIRS]`` storage for 128-bit vectorized loads and stores and an
``i``-outer / ``p``-inner loop that amortizes each state decode across 8 or 24 rows
(``PAIRS in {4, 12}``, chosen by batch size to avoid wave-tail stalls on small batches):

- **SMEM ping-pong** (``L - min_k <= 10``, i.e. ``CAP <= 1024``: ``L == 18, min_k >= 8``
  and coarse ``L in {12, 14}``): two alternating ``[CAP, PAIRS]`` SMEM buffers fit inside
  ``96 KiB`` with ``PAIRS <= 12`` (24 rows/CTA) and ``PARTS = 1`` wherever ``CAP >= 64``
  so ``ld.shared.v4.u32`` broadcasts uniformly across warps.
- **Persistent L2 ping-pong** (``L - min_k >= 11``, i.e. ``CAP >= 2048``:
  ``L == 18, min_k in {4, 5, 6, 7}``): one persistent CTA per SM loops over row batches
  using a contiguous L2-resident ``[GRID, 2, CAP, PAIRS]`` workspace (``<= 85 MiB`` on
  SM120's 96 MiB L2) with ``0 KiB`` ping-pong SMEM so the full per-SM L1 cache backs
  ``ld.global.ca.v4.u32`` state reads.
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
def _use_l2(L: int, min_k: int) -> bool:
    """Use persistent L2 ping-pong when ``CAP >= 2048`` (``L == 18, min_k in {4, 5, 6, 7}``)."""
    return (L - min_k) >= 11


@gluon.constexpr_function
def _geometry(L: int, min_k: int) -> tuple[int, int]:
    """``(threads, max_pairs_per_cta)`` for ``(L, min_k)``.

    Every ``pairs_per_cta`` is a multiple of 4 (4 or 12) for 16-byte-aligned
    ``v4.u32`` state loads and stores.
    """
    cap_bits = L - min_k
    if cap_bits >= 14:
        return (512, 4)
    if cap_bits == 13:
        return (1024, 4)
    if cap_bits >= 11:
        return (512, 12)
    if cap_bits >= 8:
        return (256, 12)
    if cap_bits == 7:
        return (128, 12)
    return (64, 12)


def _select_pairs(state_bits: int, min_k: int, num_rows: int, num_sms: int) -> int:
    """Choose ``PAIRS`` (4 or 12) to balance decode amortization against SM occupancy."""
    max_pairs = _geometry(state_bits, min_k)[1]
    if max_pairs <= 4:
        return max_pairs
    # Keep >= 2 waves (L2) or >= 3 waves (SMEM) at max_pairs; otherwise drop to 4 pairs/CTA
    # to eliminate wave-tail and low-occupancy stalls (e.g. Block-LDLQ's 1K-8K-row steps).
    min_waves = 2 if _use_l2(state_bits, min_k) else 3
    return 4 if num_rows < 2 * max_pairs * min_waves * num_sms else max_pairs


@gluon.constexpr_function
def _thread_layout(threads: int):
    return gl.BlockedLayout([1], [32], [threads // 32], [0])


@gluon.constexpr_function
def _low_pairs(pairs: int) -> int:
    return 1 << (pairs.bit_length() - 1)


@gluon.constexpr_function
def _pingpong_parts(threads: int, out_bits: int) -> int:
    """Smallest power-of-2 warp-local ``PARTS`` (1..32) so ``threads // PARTS <= 2^out_bits``."""
    min_parts = threads >> out_bits
    return min_parts if min_parts > 1 else 1


@gluon.constexpr_function
def _bit_length_minus_1(x: int) -> int:
    return x.bit_length() - 1


@gluon.constexpr_function
def _bp_bytes(min_k: int, kinds: int) -> int:
    """Packed pair backpointer width in bytes: 1 (4b/row), 2 (8b/row), or 4 (16b/row)."""
    max_k = min_k + (1 if kinds != 1 else 0)
    if max_k <= 4:
        return 1
    if max_k <= 8:
        return 2
    return 4


@gluon.constexpr_function
def _decode_v2_h2_asm() -> str:
    """Chained 24-bit 1MAD + fused Fix8+Rnd ``dp4a`` + ``0x5000`` ``prmt`` FP16x2 decode.

    ``$3`` is ``mb_x4 = mb * 0x01010101`` and ``$4`` is ``32896 - 510 * mb`` so
    ``u = dp4a(mb_x4, h, $4)`` places ``q + 128`` in unsigned byte 1 (``u >> 8 in [2, 254]``).
    Combining byte 1 with ``0x5000`` (IEEE-754 FP16 ``32.0``, ULP ``= 0.03125 = FP16_SCALE``)
    yields exact ``36.0 + q * FP16_SCALE`` duplicated in ``half2``, and adding ``-36.0``
    (``0xD080D080``) produces the bit-exact ``q * FP16_SCALE`` pair without ``I2F``/``F2FP``.
    """
    return (
        "{ .reg .u32 h0, h1, u0, u1; .reg .b32 r0, r1, neg36; "
        "mov.b32 neg36, 0xD080D080; "
        "mul.lo.u32 h0, $2, 0x009e3779; "
        "and.b32 h1, h0, 0xffffff; "
        "mul.lo.u32 h1, h1, 0x006b43a9; "
        "dp4a.s32.u32 u0, $3, h0, $4; "
        "dp4a.s32.u32 u1, $3, h1, $4; "
        "prmt.b32 r0, u0, 0x00005000, 0x5151; "
        "prmt.b32 r1, u1, 0x00005000, 0x5151; "
        "add.rn.f16x2 $0, r0, neg36; "
        "add.rn.f16x2 $1, r1, neg36; }"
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
def _h2_v2_min_fma_step_asm() -> str:
    """5-op ``min(best, fma(d1, d1, fma(d0, d0, prev)))`` bit-exact with walk cost."""
    return (
        "{ .reg .b32 d0, d1, t; "
        "sub.f16x2 d0, $1, $3; "
        "sub.f16x2 d1, $2, $4; "
        "fma.rn.f16x2 t, d0, d0, $5; "
        "fma.rn.f16x2 t, d1, d1, t; "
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
def _h2_v2_min_fma_first_asm() -> str:
    """4-op ``fma(d1, d1, fma(d0, d0, prev))`` for candidate 0."""
    return (
        "{ .reg .b32 d0, d1, t; "
        "sub.f16x2 d0, $1, $3; "
        "sub.f16x2 d1, $2, $4; "
        "fma.rn.f16x2 t, d0, d0, $5; "
        "fma.rn.f16x2 $0, d1, d1, t; }"
    )


@gluon.constexpr_function
def _h2_v2_argmin_const_asm(c: int) -> str:
    """Fused V=2 argmin update (``fma(d1, d1, fma(d0, d0, prev))``) for constant index ``c``."""
    cc = (c << 16) | c
    return (
        "{ .reg .b32 d0, d1, t, p; "
        "sub.f16x2 d0, $2, $4; "
        "sub.f16x2 d1, $3, $5; "
        "fma.rn.f16x2 t, d0, d0, $6; "
        "fma.rn.f16x2 t, d1, d1, t; "
        "set.lt.u32.f16x2 p, t, $7; "
        "min.f16x2 $0, $7, t; "
        f"lop3.b32 $1, p, {cc}, $8, 0xCA; }}"
    )


@gluon.constexpr_function
def _h2_v2_argmin_dyn_asm() -> str:
    """Fused V=2 argmin update (``fma(d1, d1, fma(d0, d0, prev))``) for runtime ``cand_a``."""
    return (
        "{ .reg .b32 d0, d1, t, p; "
        "sub.f16x2 d0, $2, $4; "
        "sub.f16x2 d1, $3, $5; "
        "fma.rn.f16x2 t, d0, d0, $6; "
        "fma.rn.f16x2 t, d1, d1, t; "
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
def _lds_v4_u32(addr, offset: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ld.shared.v4.u32 {{$0, $1, $2, $3}}, [$4+{offset}];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _st_shared_u32_if(addr, val, keep, offset: gl.constexpr):
    gl.inline_asm(
        f"{{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.u32 [$0+{offset}], $1; }}",
        ("r", "r", "r"),
        [addr, val, keep],
        (),
        is_pure=False,
    )


@gluon.jit
def _sts_v4_u32(addr, v0, v1, v2, v3, offset: gl.constexpr):
    gl.inline_asm(
        f"st.shared.v4.u32 [$0+{offset}], {{$1, $2, $3, $4}};",
        ("r", "r", "r", "r", "r"),
        [addr, v0, v1, v2, v3],
        (),
        is_pure=False,
    )


@gluon.jit
def _sts_v4_u32_if(addr, v0, v1, v2, v3, keep, offset: gl.constexpr):
    gl.inline_asm(
        f"{{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        f"@p st.shared.v4.u32 [$0+{offset}], {{$1, $2, $3, $4}}; }}",
        ("r", "r", "r", "r", "r", "r"),
        [addr, v0, v1, v2, v3, keep],
        (),
        is_pure=False,
    )


@gluon.jit
def _ldg_u32_ca(ptr):
    return gl.inline_asm_elementwise(
        "ld.global.ca.u32 $0, [$1];", "=r,l", [ptr], dtype=gl.uint32, is_pure=False, pack=1
    )


@gluon.jit
def _ldg_v4_u32_ca(ptr, offset_bytes: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ld.global.ca.v4.u32 {{$0, $1, $2, $3}}, [$4+{offset_bytes}];",
        "=r,=r,=r,=r,l",
        [ptr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _stg_v4_u32_wb(ptr, v0, v1, v2, v3, offset_bytes: gl.constexpr):
    gl.inline_asm(
        f"st.global.wb.v4.u32 [$0+{offset_bytes}], {{$1, $2, $3, $4}};",
        ("l", "r", "r", "r", "r"),
        [ptr, v0, v1, v2, v3],
        (),
        is_pure=False,
    )


@gluon.jit
def _load_smem_pairs(lo_addr, hi_addr, idx, LOW_P: gl.constexpr, HIGH_P: gl.constexpr):
    p_lo = lo_addr + idx * (LOW_P * 4)
    p_hi = hi_addr + idx * (HIGH_P * 4)
    vals = ()
    for g in gl.static_range(LOW_P // 4):
        v0, v1, v2, v3 = _lds_v4_u32(p_lo, g * 16)
        vals = vals + (v0, v1, v2, v3)
    for g in gl.static_range(HIGH_P // 4):
        v0, v1, v2, v3 = _lds_v4_u32(p_hi, g * 16)
        vals = vals + (v0, v1, v2, v3)
    return vals


@gluon.jit
def _store_smem_pairs(
    lo_addr, hi_addr, idx, vals, keep,
    PREDICATED: gl.constexpr, LOW_P: gl.constexpr, HIGH_P: gl.constexpr,
):  # fmt: skip
    p_lo = lo_addr + idx * (LOW_P * 4)
    p_hi = hi_addr + idx * (HIGH_P * 4)
    for g in gl.static_range(LOW_P // 4):
        if PREDICATED:
            _sts_v4_u32_if(
                p_lo, vals[4 * g], vals[4 * g + 1], vals[4 * g + 2], vals[4 * g + 3], keep, g * 16
            )
        else:
            _sts_v4_u32(
                p_lo, vals[4 * g], vals[4 * g + 1], vals[4 * g + 2], vals[4 * g + 3], g * 16
            )
    for g in gl.static_range(HIGH_P // 4):
        if PREDICATED:
            _sts_v4_u32_if(
                p_hi,
                vals[LOW_P + 4 * g], vals[LOW_P + 4 * g + 1],
                vals[LOW_P + 4 * g + 2], vals[LOW_P + 4 * g + 3],
                keep, g * 16,
            )  # fmt: skip
        else:
            _sts_v4_u32(
                p_hi,
                vals[LOW_P + 4 * g], vals[LOW_P + 4 * g + 1],
                vals[LOW_P + 4 * g + 2], vals[LOW_P + 4 * g + 3],
                g * 16,
            )  # fmt: skip


@gluon.jit
def _load_l2_pairs(p_ptr, PAIRS: gl.constexpr):
    vals = ()
    for g in gl.static_range(PAIRS // 4):
        v0, v1, v2, v3 = _ldg_v4_u32_ca(p_ptr, g * 16)
        vals = vals + (v0, v1, v2, v3)
    return vals


@gluon.jit
def _decode_v2_h2(state, mb_x4, bias_mb):
    return gl.inline_asm_elementwise(
        _decode_v2_h2_asm(),
        "=r,=r,r,r,r",
        [state, mb_x4, bias_mb],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _pack_bp(arg, BP_BYTES: gl.constexpr):
    if BP_BYTES == 1:
        return ((arg & 0xF) | ((arg >> 12) & 0xF0)).to(gl.uint8)
    elif BP_BYTES == 2:
        return ((arg & 0xFF) | ((arg >> 8) & 0xFF00)).to(gl.uint16)
    else:
        return arg


@gluon.jit
def _update_pairs_h2(
    w0p, w1p, q0, q1, prevs, bests, args, cand_a_h2, zero_u32,
    PAIRS: gl.constexpr, MIN_ONLY: gl.constexpr, EXACT_ADDCMUL: gl.constexpr,
):  # fmt: skip
    new_bests = ()
    new_args = ()
    for p in gl.static_range(PAIRS):
        if MIN_ONLY:
            bp_cur = gl.inline_asm_elementwise(
                _h2_v2_min_only_step_asm() if EXACT_ADDCMUL else _h2_v2_min_fma_step_asm(),
                "=r,r,r,r,r,r,r",
                [w0p[p], w1p[p], q0, q1, prevs[p], bests[p]],
                dtype=gl.uint32,
                is_pure=True,
                pack=1,
            )
            new_bests = new_bests + (bp_cur,)
            new_args = new_args + (zero_u32,)
        else:
            bp_cur, ap_cur = gl.inline_asm_elementwise(
                _h2_v2_argmin_dyn_asm(),
                "=r,=r,r,r,r,r,r,r,r,r",
                [w0p[p], w1p[p], q0, q1, prevs[p], bests[p], args[p], cand_a_h2],
                dtype=(gl.uint32, gl.uint32),
                is_pure=True,
                pack=1,
            )
            new_bests = new_bests + (bp_cur,)
            new_args = new_args + (ap_cur,)
    return new_bests, new_args


@gluon.jit
def _reduce_parts_bfly(best, arg, PARTS: gl.constexpr, MIN_ONLY: gl.constexpr):
    """Warp-local butterfly reduction over ``PARTS`` contiguous lanes (``PARTS <= 32``)."""
    if MIN_ONLY:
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
def _step_pingpong_smem(
    t, low_addr, high_addr, pair_idx, mb_x4, bias_mb, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, MIN_ONLY: gl.constexpr, EXACT_ADDCMUL: gl.constexpr,
    BP_BYTES: gl.constexpr,
):  # fmt: skip
    """SMEM ping-pong step in ``[2, CAP, PAIRS]`` layout with ``i``-outer ``v4.u32`` loads."""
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
    in_lo_addr = low_addr + in_phase * (CAP * LOW_P * 4)
    in_hi_addr = high_addr + in_phase * (CAP * HIGH_P * 4)
    out_lo_addr = low_addr + out_phase * (CAP * LOW_P * 4)
    out_hi_addr = high_addr + out_phase * (CAP * HIGH_P * 4)

    w0p = ()
    w1p = ()
    bp_base = ()
    bp_t = t - write_bp_from
    for p in gl.static_range(PAIRS):
        w_off = t * num_pairs + pair_idx[p]
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)
        if not MIN_ONLY:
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
            a_base = (a_it * A_STRIDE + part * CHUNK).to(gl.uint32)
            s_base = (a_base << OUT_BITS) | j.to(gl.uint32)

            prev_s = ()
            if SHIFT >= 3:
                p_idx0 = (a_base >> SHIFT).to(gl.int32)
                prev_s = _load_smem_pairs(in_lo_addr, in_hi_addr, p_idx0, LOW_P, HIGH_P)

            for i in gl.static_range(CHUNK):
                q0, q1 = _decode_v2_h2(s_base + (i << OUT_BITS), mb_x4, bias_mb)
                if SHIFT >= 3:
                    prevs = prev_s
                else:
                    if SHIFT == 2:
                        p_idx = ((a_base + (i & 4)) >> 2).to(gl.int32)
                    elif SHIFT == 1:
                        p_idx = ((a_base + (i & 6)) >> 1).to(gl.int32)
                    else:
                        p_idx = (((a_base + i).to(gl.int32)) << (OUT_BITS - KE)) | (j >> KE)
                    prevs = _load_smem_pairs(in_lo_addr, in_hi_addr, p_idx, LOW_P, HIGH_P)

                cand_a = a_base + i
                bests, args = _update_pairs_h2(
                    w0p, w1p, q0, q1, prevs, bests, args, cand_a | (cand_a << 16), zero_u32,
                    PAIRS, MIN_ONLY, EXACT_ADDCMUL,
                )  # fmt: skip

        out_u = ()
        for p in gl.static_range(PAIRS):
            best, arg = _reduce_parts_bfly(bests[p], args[p], PARTS, MIN_ONLY)
            out_u = out_u + (best,)
            if not MIN_ONLY:
                if PARTS == 1:
                    gl.store(bp_base[p] + j, _pack_bp(arg, BP_BYTES), eviction_policy="evict_first")
                else:
                    gl.store(
                        bp_base[p] + j,
                        _pack_bp(arg, BP_BYTES),
                        mask=part == 0,
                        eviction_policy="evict_first",
                    )

        _store_smem_pairs(out_lo_addr, out_hi_addr, j, out_u, is_owner, PARTS != 1, LOW_P, HIGH_P)
    gl.barrier()


@gluon.jit
def _step_pingpong_l2(
    t, ws_cta, cta, mb_x4, bias_mb, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, MIN_ONLY: gl.constexpr, EXACT_ADDCMUL: gl.constexpr,
    BP_BYTES: gl.constexpr,
):  # fmt: skip
    """Contiguous L2 ping-pong step in ``[2, CAP, PAIRS]`` layout (``CAP >= 2048, PARTS == 1``)."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    OUT_BITS: gl.constexpr = L - KA
    OUTPUTS: gl.constexpr = (1 << OUT_BITS) // THREADS
    CHUNK: gl.constexpr = 16 if KA == 4 else 8
    A_ITERS: gl.constexpr = (1 << KA) // CHUNK
    GROUP: gl.constexpr = OUT_BITS - KE
    TL: gl.constexpr = _thread_layout(THREADS)

    tid = _thread_index(THREADS)
    in_phase = t & 1
    out_phase = in_phase ^ 1
    in_ptr = ws_cta + in_phase * (CAP * PAIRS)
    out_ptr = ws_cta + out_phase * (CAP * PAIRS)

    w0p = ()
    w1p = ()
    cta_pair0 = cta * PAIRS
    for p in gl.static_range(PAIRS):
        w_off = t * num_pairs + cta_pair0 + p
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)

    bp_t_base = ((t - write_bp_from) * num_pairs + cta_pair0).to(gl.int64)
    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)

    for e in range(OUTPUTS):
        j = e * THREADS + tid
        j_hi = j >> KE
        if A_ITERS == 1:
            s_base = j.to(gl.uint32)
            bests = ()
            args = ()
            for i in gl.static_range(CHUNK):
                q0, q1 = _decode_v2_h2(s_base + (i << OUT_BITS), mb_x4, bias_mb)
                p_idx = (i << GROUP) | j_hi
                prevs = _load_l2_pairs(in_ptr + p_idx.to(gl.int64) * PAIRS, PAIRS)
                new_bests = ()
                new_args = ()
                for p in gl.static_range(PAIRS):
                    if i == 0:
                        bp_cur = gl.inline_asm_elementwise(
                            _h2_v2_min_only_first_asm()
                            if EXACT_ADDCMUL
                            else _h2_v2_min_fma_first_asm(),
                            "=r,r,r,r,r,r",
                            [w0p[p], w1p[p], q0, q1, prevs[p]],
                            dtype=gl.uint32,
                            is_pure=True,
                            pack=1,
                        )
                        new_bests = new_bests + (bp_cur,)
                        new_args = new_args + (zero_u32,)
                    elif MIN_ONLY:
                        bp_cur = gl.inline_asm_elementwise(
                            _h2_v2_min_only_step_asm()
                            if EXACT_ADDCMUL
                            else _h2_v2_min_fma_step_asm(),
                            "=r,r,r,r,r,r,r",
                            [w0p[p], w1p[p], q0, q1, prevs[p], bests[p]],
                            dtype=gl.uint32,
                            is_pure=True,
                            pack=1,
                        )
                        new_bests = new_bests + (bp_cur,)
                        new_args = new_args + (zero_u32,)
                    else:
                        bp_cur, ap_cur = gl.inline_asm_elementwise(
                            _h2_v2_argmin_const_asm(i),
                            "=r,=r,r,r,r,r,r,r,r",
                            [w0p[p], w1p[p], q0, q1, prevs[p], bests[p], args[p]],
                            dtype=(gl.uint32, gl.uint32),
                            is_pure=True,
                            pack=1,
                        )
                        new_bests = new_bests + (bp_cur,)
                        new_args = new_args + (ap_cur,)
                bests = new_bests
                args = new_args
        else:
            bests = ()
            args = ()
            for _ in gl.static_range(PAIRS):
                bests = bests + (inf_h2,)
                args = args + (zero_u32,)

            for a_it in range(A_ITERS):
                a_base = (a_it * CHUNK).to(gl.uint32)
                s_base = (a_base << OUT_BITS) | j.to(gl.uint32)
                for i in gl.static_range(CHUNK):
                    q0, q1 = _decode_v2_h2(s_base + (i << OUT_BITS), mb_x4, bias_mb)
                    p_idx = (((a_base + i).to(gl.int32)) << GROUP) | j_hi
                    prevs = _load_l2_pairs(in_ptr + p_idx.to(gl.int64) * PAIRS, PAIRS)
                    cand_a = a_base + i
                    bests, args = _update_pairs_h2(
                        w0p, w1p, q0, q1, prevs, bests, args, cand_a | (cand_a << 16), zero_u32,
                        PAIRS, MIN_ONLY, EXACT_ADDCMUL,
                    )  # fmt: skip

        out_j = out_ptr + j.to(gl.int64) * PAIRS
        for g in gl.static_range(PAIRS // 4):
            _stg_v4_u32_wb(
                out_j, bests[4 * g], bests[4 * g + 1], bests[4 * g + 2], bests[4 * g + 3], g * 16
            )
        if not MIN_ONLY:
            for p in gl.static_range(PAIRS):
                gl.store(
                    bp_pair_ptr + (bp_t_base + p) * CAP + j,
                    _pack_bp(args[p], BP_BYTES),
                    eviction_policy="evict_first",
                )
    gl.barrier()


@gluon.jit
def _init_smem(
    low_addr, high_addr, pair_idx, start_pair_ptr, constrained,
    THREADS: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = gl.arange(0, THREADS, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)
    h_inf_lo = gl.full([THREADS], 0x00007C00, gl.uint32, TL)
    h_inf_hi = gl.full([THREADS], 0x7C000000, gl.uint32, TL)

    s0s = ()
    s1s = ()
    for p in gl.static_range(PAIRS):
        sp = gl.load(start_pair_ptr + pair_idx[p], mask=constrained != 0, other=-1)
        s0s = s0s + (sp & 0xFFFF,)
        s1s = s1s + ((sp >> 16) & 0xFFFF,)

    if SIZE >= THREADS:
        for i in gl.static_range(SIZE // THREADS):
            v = i * THREADS + tid
            vals = ()
            for p in gl.static_range(PAIRS):
                lo = gl.where((v == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
                hi = gl.where((v == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
                vals = vals + (lo | hi,)
            _store_smem_pairs(low_addr, high_addr, v, vals, tid, False, LOW_P, HIGH_P)
    else:
        keep = (tid < SIZE).to(gl.int32)
        vals = ()
        for p in gl.static_range(PAIRS):
            lo = gl.where((tid == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
            hi = gl.where((tid == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
            vals = vals + (lo | hi,)
        _store_smem_pairs(low_addr, high_addr, tid, vals, keep, True, LOW_P, HIGH_P)


@gluon.jit
def _init_l2(
    ws_cta, cta, start_pair_ptr, constrained, zero_dyn,
    THREADS: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = gl.arange(0, THREADS, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)
    h_inf_lo = gl.full([THREADS], 0x00007C00, gl.uint32, TL)
    h_inf_hi = gl.full([THREADS], 0x7C000000, gl.uint32, TL)

    s0s = ()
    s1s = ()
    cta_pair0 = cta * PAIRS
    for p in gl.static_range(PAIRS):
        sp = gl.load(start_pair_ptr + cta_pair0 + p, mask=constrained != 0, other=-1)
        s0s = s0s + (sp & 0xFFFF,)
        s1s = s1s + ((sp >> 16) & 0xFFFF,)

    for i in range(zero_dyn + (SIZE // THREADS)):
        v = i * THREADS + tid
        vals = ()
        for p in gl.static_range(PAIRS):
            lo = gl.where((v == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
            hi = gl.where((v == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
            vals = vals + (lo | hi,)
        dst = ws_cta + v.to(gl.int64) * PAIRS
        for g in gl.static_range(PAIRS // 4):
            _stg_v4_u32_wb(
                dst, vals[4 * g], vals[4 * g + 1], vals[4 * g + 2], vals[4 * g + 3], g * 16
            )


@gluon.jit
def _finish_pair_reduction(
    best, arg, out_ptr, pair_id, red_buf, red_addr, tid, warp, is_lane0, z_i32,
    THREADS: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    NUM_WARPS: gl.constexpr = THREADS // 32
    best, arg = _reduce_parts_bfly(best, arg, 32, COST_ONLY)
    _st_shared_u32_if(red_addr + warp * 4, best, is_lane0, 0)
    if not COST_ONLY:
        _st_shared_u32_if(red_addr + (NUM_WARPS + warp) * 4, arg, is_lane0, 0)
    gl.barrier()
    if NUM_WARPS > 1:
        b = red_buf.gather(z_i32, 0)
        a = red_buf.gather(gl.full([THREADS], NUM_WARPS, gl.int32, TL), 0) if not COST_ONLY else b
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
    gl.store(out_ptr + pair_id + z_i32, res, mask=tid == 0)
    gl.barrier()


@gluon.jit
def _reduce_final_min_smem(
    low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
    THREADS: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    NUM_WARPS: gl.constexpr = THREADS // 32
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = _thread_index(THREADS)
    red_buf = gl.allocate_shared_memory(gl.uint32, [2 * NUM_WARPS], _IDENTITY)
    red_addr = _shared_address(red_buf)
    warp = tid >> 5
    is_lane0 = ((tid & 31) == 0).to(gl.int32)
    z_i32 = gl.zeros_like(tid)
    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)

    for p in gl.static_range(PAIRS):
        buf = low if p < LOW_P else high
        stride = LOW_P if p < LOW_P else HIGH_P
        first = (lo_phase_off if p < LOW_P else hi_phase_off) + (p if p < LOW_P else p - LOW_P)
        if SIZE >= THREADS:
            best = buf.gather(first + tid * stride, 0)
            arg = (tid | (tid << 16)).to(gl.uint32)
            for i in gl.static_range(1, SIZE // THREADS):
                v = i * THREADS + tid
                val = buf.gather(first + v * stride, 0)
                best, arg = _merge_h2_candidates(
                    best, val, arg, (v | (v << 16)).to(gl.uint32), COST_ONLY
                )
        else:
            safe_tid = gl.where(tid < SIZE, tid, 0)
            raw = buf.gather(first + safe_tid * stride, 0)
            best = gl.where(tid < SIZE, raw, inf_h2)
            arg = (safe_tid | (safe_tid << 16)).to(gl.uint32)
        _finish_pair_reduction(
            best, arg, out_ptr, pair_idx[p], red_buf, red_addr, tid, warp, is_lane0, z_i32,
            THREADS, COST_ONLY,
        )  # fmt: skip


@gluon.jit
def _reduce_final_min_l2(
    ws_final, ws_scratch, cta, out_ptr, zero_dyn,
    THREADS: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    """Zero-SMEM final reduction using the inactive L2 ping-pong phase as scratch."""
    NUM_WARPS: gl.constexpr = THREADS // 32
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = _thread_index(THREADS)
    lane = tid & 31
    warp = tid >> 5
    z_i32 = gl.zeros_like(tid)
    cta_pair0 = cta * PAIRS
    w_slot = lane & (NUM_WARPS - 1)

    for p in range(zero_dyn + PAIRS):
        base_ptr = ws_final + p
        best = _ldg_u32_ca(base_ptr + tid.to(gl.int64) * PAIRS)
        arg = (tid | (tid << 16)).to(gl.uint32)
        for i in range(1, zero_dyn + (SIZE // THREADS)):
            v = i * THREADS + tid
            val = _ldg_u32_ca(base_ptr + v.to(gl.int64) * PAIRS)
            best, arg = _merge_h2_candidates(
                best, val, arg, (v | (v << 16)).to(gl.uint32), COST_ONLY
            )
        best, arg = _reduce_parts_bfly(best, arg, 32, COST_ONLY)
        gl.store(ws_scratch + warp, best, mask=lane == 0)
        if not COST_ONLY:
            gl.store(ws_scratch + NUM_WARPS + warp, arg, mask=lane == 0)
        gl.barrier()
        wb = _ldg_u32_ca(ws_scratch + w_slot)
        wa = _ldg_u32_ca(ws_scratch + NUM_WARPS + w_slot) if not COST_ONLY else wb
        wb, wa = _reduce_parts_bfly(wb, wa, NUM_WARPS, COST_ONLY)
        res = wb if COST_ONLY else wa
        gl.store(out_ptr + cta_pair0 + p + z_i32, res, mask=tid == 0)
        gl.barrier()


@gluon.jit
def _dispatch_smem_step(
    t, low_addr, high_addr, pair_idx, mb_x4, bias_mb, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
    BP_BYTES: gl.constexpr,
):  # fmt: skip
    if HAS_WARMUP and (t < write_bp_from):
        _step_pingpong_smem(
            t, low_addr, high_addr, pair_idx, mb_x4, bias_mb,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            L, CAP, PAIRS, MIN_K, KE, KA, True, False, BP_BYTES,
        )  # fmt: skip
    else:
        _step_pingpong_smem(
            t, low_addr, high_addr, pair_idx, mb_x4, bias_mb,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            L, CAP, PAIRS, MIN_K, KE, KA, COST_ONLY, COST_ONLY, BP_BYTES,
        )  # fmt: skip


@gluon.jit
def _dispatch_l2_step(
    t, ws_cta, cta, mb_x4, bias_mb, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, PAIRS: gl.constexpr, MIN_K: gl.constexpr,
    KE: gl.constexpr, KA: gl.constexpr, COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
    BP_BYTES: gl.constexpr,
):  # fmt: skip
    if HAS_WARMUP and (t < write_bp_from):
        _step_pingpong_l2(
            t, ws_cta, cta, mb_x4, bias_mb,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            L, CAP, PAIRS, MIN_K, KE, KA, True, False, BP_BYTES,
        )  # fmt: skip
    else:
        _step_pingpong_l2(
            t, ws_cta, cta, mb_x4, bias_mb,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            L, CAP, PAIRS, MIN_K, KE, KA, COST_ONLY, COST_ONLY, BP_BYTES,
        )  # fmt: skip


@gluon.jit(do_not_specialize=["num_pairs", "length", "k0", "constrained", "write_bp_from"])
def _forward_smem_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, start_pair_ptr, kinds_ptr, out_ptr, bp_pair_ptr,
    num_pairs, length, k0, constrained, write_bp_from,
    L: gl.constexpr, MIN_K: gl.constexpr, PAIRS: gl.constexpr, KINDS: gl.constexpr,
    COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
):  # fmt: skip
    """SMEM ping-pong forward for ``CAP <= 1024`` (``L == 18, min_k >= 8`` and coarse ``L``)."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    MIXED: gl.constexpr = KINDS != 1
    CAP: gl.constexpr = 1 << (L - MIN_K)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    BP_BYTES: gl.constexpr = _bp_bytes(MIN_K, KINDS)

    cta = gl.program_id(0)
    low = gl.allocate_shared_memory(gl.uint32, [2 * CAP * LOW_P], _IDENTITY)
    high = (
        gl.allocate_shared_memory(gl.uint32, [2 * CAP * HIGH_P], _IDENTITY) if HIGH_P > 0 else low
    )
    low_addr = _shared_address(low)
    high_addr = _shared_address(high)

    mb_i32 = gl.load(mb_cta_ptr + cta)
    mb_u32 = mb_i32.to(gl.uint32)
    mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)
    bias_mb = (32896 - 510 * mb_i32).to(gl.int32)
    pair_idx = ()
    for p in gl.static_range(PAIRS):
        pair_idx = pair_idx + (cta * PAIRS + p,)

    if not MIXED:  # noqa: SIM114 (compile-time vs run-time width selection)
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, PAIRS, L - MIN_K
        )
    elif k0 == MIN_K:
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, PAIRS, L - MIN_K
        )
    else:
        _init_smem(
            low_addr, high_addr, pair_idx, start_pair_ptr, constrained, THREADS, PAIRS,
            L - MIN_K - 1,
        )  # fmt: skip
    gl.barrier()

    for t in range(length):
        if not MIXED:
            _dispatch_smem_step(
                t, low_addr, high_addr, pair_idx, mb_x4, bias_mb,
                w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                L, CAP, PAIRS, MIN_K, MIN_K, MIN_K, COST_ONLY, HAS_WARMUP, BP_BYTES,
            )  # fmt: skip
        else:
            kind = gl.load(kinds_ptr + t)
            for k in gl.static_range(4):
                if (KINDS >> k) & 1:  # noqa: SIM102
                    if kind == k:
                        _dispatch_smem_step(
                            t, low_addr, high_addr, pair_idx, mb_x4, bias_mb,
                            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                            L, CAP, PAIRS, MIN_K, MIN_K + (k >> 1), MIN_K + (k & 1),
                            COST_ONLY, HAS_WARMUP, BP_BYTES,
                        )  # fmt: skip

    if COST_ONLY or (constrained == 0):
        final_phase = length & 1
        lo_phase_off = final_phase * (CAP * LOW_P)
        hi_phase_off = final_phase * (CAP * HIGH_P)
        if not MIXED:  # noqa: SIM114
            _reduce_final_min_smem(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, PAIRS, L - MIN_K, COST_ONLY,
            )  # fmt: skip
        elif k0 == MIN_K:
            _reduce_final_min_smem(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, PAIRS, L - MIN_K, COST_ONLY,
            )  # fmt: skip
        else:
            _reduce_final_min_smem(
                low, high, pair_idx, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, PAIRS, L - MIN_K - 1, COST_ONLY,
            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "num_pairs",
        "total_ctas",
        "grid_size",
        "length",
        "k0",
        "constrained",
        "write_bp_from",
    ]
)
def _forward_l2_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, start_pair_ptr, kinds_ptr, out_ptr, bp_pair_ptr,
    ws_ptr, num_pairs, total_ctas, grid_size, length, k0, constrained, write_bp_from,
    L: gl.constexpr, MIN_K: gl.constexpr, PAIRS: gl.constexpr, KINDS: gl.constexpr,
    COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
):  # fmt: skip
    """Persistent L2 ping-pong forward for ``CAP >= 2048`` (``L == 18, min_k in {4, 5, 6, 7}``)."""
    THREADS: gl.constexpr = _geometry(L, MIN_K)[0]
    MIXED: gl.constexpr = KINDS != 1
    CAP: gl.constexpr = 1 << (L - MIN_K)
    BP_BYTES: gl.constexpr = _bp_bytes(MIN_K, KINDS)

    pid = gl.program_id(0)
    ws_cta = ws_ptr + pid.to(gl.int64) * (2 * CAP * PAIRS)

    zero_dyn = length & 0
    cta = pid
    while cta < total_ctas:
        mb_i32 = gl.load(mb_cta_ptr + cta)
        mb_u32 = mb_i32.to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)
        bias_mb = (32896 - 510 * mb_i32).to(gl.int32)

        if not MIXED:  # noqa: SIM114
            _init_l2(ws_cta, cta, start_pair_ptr, constrained, zero_dyn, THREADS, PAIRS, L - MIN_K)
        elif k0 == MIN_K:
            _init_l2(ws_cta, cta, start_pair_ptr, constrained, zero_dyn, THREADS, PAIRS, L - MIN_K)
        else:
            _init_l2(
                ws_cta, cta, start_pair_ptr, constrained, zero_dyn, THREADS, PAIRS, L - MIN_K - 1
            )
        gl.barrier()

        for t in range(length):
            if not MIXED:
                _dispatch_l2_step(
                    t, ws_cta, cta, mb_x4, bias_mb,
                    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    L, CAP, PAIRS, MIN_K, MIN_K, MIN_K, COST_ONLY, HAS_WARMUP, BP_BYTES,
                )  # fmt: skip
            else:
                kind = gl.load(kinds_ptr + t)
                for k in gl.static_range(4):
                    if (KINDS >> k) & 1:  # noqa: SIM102
                        if kind == k:
                            _dispatch_l2_step(
                                t, ws_cta, cta, mb_x4, bias_mb,
                                w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                                L, CAP, PAIRS, MIN_K, MIN_K + (k >> 1), MIN_K + (k & 1),
                                COST_ONLY, HAS_WARMUP, BP_BYTES,
                            )  # fmt: skip

        if COST_ONLY or (constrained == 0):
            final_phase = length & 1
            ws_final = ws_cta + final_phase * (CAP * PAIRS)
            ws_scratch = ws_cta + (final_phase ^ 1) * (CAP * PAIRS)
            if not MIXED:  # noqa: SIM114
                _reduce_final_min_l2(
                    ws_final, ws_scratch, cta, out_ptr, zero_dyn,
                    THREADS, PAIRS, L - MIN_K, COST_ONLY,
                )  # fmt: skip
            elif k0 == MIN_K:
                _reduce_final_min_l2(
                    ws_final, ws_scratch, cta, out_ptr, zero_dyn,
                    THREADS, PAIRS, L - MIN_K, COST_ONLY,
                )  # fmt: skip
            else:
                _reduce_final_min_l2(
                    ws_final, ws_scratch, cta, out_ptr, zero_dyn,
                    THREADS, PAIRS, L - MIN_K - 1, COST_ONLY,
                )  # fmt: skip
        cta = cta + grid_size


@triton.jit
def _traceback_kernel(
    bp_pair_ptr, slot_ptr, j_ptr, widths_ptr, states_ptr, batch, num_pairs,
    length: tl.constexpr, trace_steps: tl.constexpr, state_bits: tl.constexpr,
    width: tl.constexpr, bp_bytes: tl.constexpr, block: tl.constexpr,
):  # fmt: skip
    """Trace each sequence backward over the last ``trace_steps`` steps from coalesced pairs."""
    seq = (tl.program_id(0) * block + tl.arange(0, block)).to(tl.int64)
    valid = seq < batch
    slot = tl.load(slot_ptr + seq, mask=valid, other=0).to(tl.int64)
    pair = slot >> 1
    shift_bits = ((slot & 1) << (2 if bp_bytes == 1 else (3 if bp_bytes == 2 else 4))).to(tl.int32)
    mask_a: tl.constexpr = 0xF if bp_bytes == 1 else (0xFF if bp_bytes == 2 else 0xFFFF)
    j = tl.load(j_ptr + seq, mask=valid, other=0)
    last_bp = trace_steps - 1
    offset_t = length - trace_steps
    for i in range(trace_steps):
        bp_t = last_bp - i
        t = offset_t + bp_t
        bits = state_bits - tl.load(widths_ptr + t + 1)
        packed = tl.load(
            bp_pair_ptr + (bp_t * num_pairs + pair) * width + j, mask=valid, other=0
        ).to(tl.uint32)
        a = ((packed >> shift_bits) & mask_a).to(tl.int64)
        state = (a << bits) | j
        tl.store(states_ptr + bp_t * batch + seq, state, mask=valid)
        j = state >> tl.load(widths_ptr + t)


def _supports_properties(capability: tuple[int, int], shared_optin: int) -> bool:
    """Whether an NVIDIA GPU with these properties runs the persistent forward kernels."""
    return capability >= (8, 0) and shared_optin >= SHARED_NEED


@functools.cache
def _supports_index(index: int) -> bool:
    props = torch.cuda.get_device_properties(index)
    return _supports_properties((props.major, props.minor), props.shared_memory_per_block_optin)


@functools.cache
def _num_sms(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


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


type _Specialization = tuple[int, int, int, int, bool, bool]


def _specialization(
    state_bits: int,
    step_widths: Sequence[int],
    pairs_per_cta: int,
    cost_only: bool,
    has_warmup: bool,
) -> _Specialization:
    return (
        state_bits,
        min(step_widths),
        pairs_per_cta,
        _kind_set(step_widths),
        cost_only,
        has_warmup,
    )


def _compile_args(
    L: int, min_k: int, pairs: int, kinds: int, cost_only: bool, has_warmup: bool
) -> dict[str, int | bool]:
    threads = _geometry(L, min_k)[0]
    return {
        "L": L,
        "MIN_K": min_k,
        "PAIRS": pairs,
        "KINDS": kinds,
        "COST_ONLY": cost_only,
        "HAS_WARMUP": has_warmup,
        "num_warps": threads // 32,
    }


def _bp_dtype(bp_bytes: int) -> torch.dtype:
    if bp_bytes == 1:
        return torch.uint8
    if bp_bytes == 2:
        return torch.uint16
    return torch.uint32


@functools.cache
def _compiled_smem(specialization: _Specialization, index: int) -> CompiledKernel:
    L, min_k, pairs, kinds, cost_only, has_warmup = specialization
    u32, i32 = torch.uint32, torch.int32
    bp_dtype = _bp_dtype(_bp_bytes(min_k, kinds))
    with torch.cuda.device(index):
        kernel = _forward_smem_kernel.warmup(
            u32, u32, i32, i32, i32, u32, bp_dtype, 1, 1, min_k, 0, 0, grid=(1,),
            **_compile_args(L, min_k, pairs, kinds, cost_only, has_warmup),
        )  # fmt: skip
        # Private: n_regs is populated only once the CUDA module handle is initialized.
        kernel._init_handles()
    return kernel


@functools.cache
def _wave_ctas_for_index(specialization: _Specialization, index: int) -> int:
    L, min_k = specialization[0], specialization[1]
    if _use_l2(L, min_k):
        return _num_sms(index)
    kernel = _compiled_smem(specialization, index)
    props = torch.cuda.get_device_properties(index)
    threads = _geometry(L, min_k)[0]
    warp_registers = -(-kernel.n_regs * 32 // 256) * 256
    by_threads = props.max_threads_per_multi_processor // threads
    by_registers = props.regs_per_multiprocessor // (warp_registers * threads // 32)
    by_shared = props.shared_memory_per_multiprocessor // (
        kernel.metadata.shared + _RESERVED_SHARED
    )
    return props.multi_processor_count * min(by_threads, by_registers, by_shared)


def _wave_ctas(
    state_bits: int,
    step_widths: Sequence[int],
    pairs_per_cta: int,
    cost_only: bool,
    has_warmup: bool,
    device: torch.device,
) -> int:
    return _wave_ctas_for_index(
        _specialization(state_bits, step_widths, pairs_per_cta, cost_only, has_warmup),
        _index(device),
    )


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


def _launch_forward(
    w0_packed: torch.Tensor,
    w1_packed: torch.Tensor,
    mb_cta: torch.Tensor,
    start_pair: torch.Tensor,
    kinds_t: torch.Tensor,
    out_pair: torch.Tensor,
    bp_pair: torch.Tensor,
    ws: torch.Tensor | None,
    nb_ctas: int,
    nb_pairs: int,
    length: int,
    k0: int,
    constrained: int,
    write_bp_from: int,
    *,
    state_bits: int,
    min_k: int,
    pairs_per_cta: int,
    kind_set: int,
    cost_only: bool,
    has_warmup: bool,
    num_warps: int,
    use_l2: bool,
    num_sms: int,
) -> None:
    with device_context(w0_packed.device):
        if use_l2:
            assert ws is not None
            grid = min(nb_ctas, num_sms)
            _forward_l2_kernel[(grid,)](
                w0_packed, w1_packed, mb_cta, start_pair, kinds_t, out_pair, bp_pair, ws,
                nb_pairs, nb_ctas, grid, length, k0, constrained, write_bp_from,
                L=state_bits, MIN_K=min_k, PAIRS=pairs_per_cta, KINDS=kind_set,
                COST_ONLY=cost_only, HAS_WARMUP=has_warmup, num_warps=num_warps,
            )  # fmt: skip
        else:
            _forward_smem_kernel[(nb_ctas,)](
                w0_packed, w1_packed, mb_cta, start_pair, kinds_t, out_pair, bp_pair,
                nb_pairs, length, k0, constrained, write_bp_from,
                L=state_bits, MIN_K=min_k, PAIRS=pairs_per_cta, KINDS=kind_set,
                COST_ONLY=cost_only, HAS_WARMUP=has_warmup, num_warps=num_warps,
            )  # fmt: skip


def _run_cost_only(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    widths: tuple[int, ...],
    kinds_t: torch.Tensor,
    state_bits: int,
    min_k: int,
    pairs_per_cta: int,
    kind_set: int,
    num_warps: int,
) -> torch.Tensor:
    device = w_norm_h.device
    length = w_norm_h.shape[1]
    rows_per_cta = 2 * pairs_per_cta
    bp_dtype = _bp_dtype(_bp_bytes(min_k, kind_set))
    use_l2 = _use_l2(state_bits, min_k)
    num_sms = _num_sms(_index(device))
    cap = 1 << (state_bits - min_k)
    with device_context(device):
        slot_to_row, row_to_slot, mb_cta = _bucket_pack_rows(scale_codes, rows_per_cta)
        num_ctas = mb_cta.shape[0]
        num_pairs = num_ctas * pairs_per_cta
        w0_packed, w1_packed = _pack_w_pairs(w_norm_h[slot_to_row], length, num_pairs)
        start_pair = torch.empty(1, dtype=torch.int32, device=device)
        out_pair = torch.empty(num_pairs, dtype=torch.uint32, device=device)
        bp_pair = torch.empty(1, dtype=bp_dtype, device=device)
        ws = (
            torch.empty(
                min(num_ctas, num_sms) * 2 * cap * pairs_per_cta, dtype=torch.uint32, device=device
            )
            if use_l2
            else None
        )
        _launch_forward(
            w0_packed, w1_packed, mb_cta, start_pair, kinds_t, out_pair, bp_pair, ws,
            num_ctas, num_pairs, length, widths[0], 0, 0,
            state_bits=state_bits, min_k=min_k, pairs_per_cta=pairs_per_cta, kind_set=kind_set,
            cost_only=True, has_warmup=False, num_warps=num_warps, use_l2=use_l2, num_sms=num_sms,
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
    bp_bytes_per_pair = _bp_bytes(min_k, kind_set)
    bp_dtype = _bp_dtype(bp_bytes_per_pair)
    use_l2 = _use_l2(state_bits, min_k)
    has_warmup = write_bp_from > 0
    num_sms = _num_sms(_index(device))

    with device_context(device):
        slot_to_row, row_to_slot, mb_cta = _bucket_pack_rows(scale_codes, rows_per_cta)
        total_ctas = mb_cta.shape[0]
        total_slots = total_ctas * rows_per_cta

        wave_ctas = max(1, _wave_ctas(state_bits, widths, pairs_per_cta, False, has_warmup, device))
        max_ctas = max(
            1, _BACKPOINTER_BYTES // (pairs_per_cta * trace_steps * cap * bp_bytes_per_pair)
        )
        waves = max(1, max_ctas // wave_ctas)
        batch_ctas = min(total_ctas, waves * wave_ctas)

        slot_states = torch.empty(total_slots, trace_steps, dtype=torch.int64, device=device)
        bp_storage = torch.empty(
            trace_steps * batch_ctas * pairs_per_cta * cap, dtype=bp_dtype, device=device
        )
        ws = (
            torch.empty(
                min(batch_ctas, num_sms) * 2 * cap * pairs_per_cta,
                dtype=torch.uint32,
                device=device,
            )
            if use_l2
            else None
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
            _launch_forward(
                w0_packed, w1_packed, mb_cta[c0:c1], start_pair, kinds_t, out_pair, bp_pair, ws,
                nb_ctas, nb_pairs, length, widths[0], constrained, write_bp_from,
                state_bits=state_bits, min_k=min_k, pairs_per_cta=pairs_per_cta, kind_set=kind_set,
                cost_only=False, has_warmup=has_warmup, num_warps=num_warps, use_l2=use_l2,
                num_sms=num_sms,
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
                width=cap, bp_bytes=bp_bytes_per_pair, block=_TRACEBACK_SEQUENCES, num_warps=2,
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
    threads = _geometry(state_bits, min_k)[0]
    pairs_per_cta = _select_pairs(state_bits, min_k, n, _num_sms(_index(device)))
    kind_set = _kind_set(widths)
    num_warps = threads // 32
    kinds_t = _kinds_tensor(widths, device)
    if cost_only:
        return _run_cost_only(
            w_norm_h, scale_codes, widths, kinds_t, state_bits, min_k, pairs_per_cta,
            kind_set, num_warps,
        )  # fmt: skip
    return _run_walk(
        w_norm_h, scale_codes, overlap, widths, kinds_t, _widths_tensor(widths, device),
        state_bits, min_k, pairs_per_cta, kind_set, num_warps, write_bp_from,
    )  # fmt: skip


__all__ = ["FP16_SCALE", "SHARED_NEED", "run_viterbi", "supports_device"]
