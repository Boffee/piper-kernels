"""FP16x2 persistent Viterbi search in Gluon for Trellis v4 (V=2, L=18, Fix8+Rnd).

One Gluon launch executes all ``T`` V=2 steps for a batch, packing two rows per 32-bit
word (``half2``) in registers, shared memory, and L2 workspace. Weights are pre-normalized
once by the caller as ``(w / p2) * FP16_SCALE`` with shape ``[N, T, 2]``, and
``scale_codes`` holds the 6-bit integer block scale ``m_b = code & 63`` (``[N]``). Every
step decodes each state via the parallel 24-bit multiplicative hash and exact ``Fix8+Rnd`` integer
scaling ``q_i = (n_i * m_b + 128) >> 8`` into native ``half2`` values and evaluates
``(w0 - q0)^2 + (w1 - q1)^2`` without host-managed step loops.

Two unified ping-pong regimes cover the full constant-stride ``k in [4..12]`` (2-6 bpw)
range using state-major ``[2, CAP, PAIRS]`` storage for 128-bit vectorized loads and stores
and an ``i``-outer / ``p``-inner loop that amortizes each state decode across 2 to 24 rows
(``PAIRS in {1, 2, 4, 8, 12}``, chosen by batch size to avoid wave-tail stalls):

- **SMEM ping-pong** (``L - k <= 10``, i.e. ``CAP <= 1024``: ``L == 18, k >= 8`` and coarse
  ``L in {10, 12, 14}``): two alternating ``[CAP, PAIRS]`` SMEM buffers fit inside ``96 KiB``
  with ``PAIRS <= 12`` (24 rows/CTA), hoisted ``prevs`` reloads when ``SHIFT > 0``, and
  bit-exact 2-level chunked argmin on ``L == 18, k >= 9`` (5-op ``MIN_ONLY`` over chunks +
  winning-chunk 2-state argmin recovery).
- **Persistent L2 ping-pong** (``L - k >= 11``, i.e. ``CAP >= 2048``:
  ``L == 18, k in {4, 5, 6, 7}``): one persistent CTA per SM loops over row batches using a
  contiguous L2-resident ``[GRID, 2, CAP, PAIRS]`` workspace (``<= 85 MiB`` on SM120's
  96 MiB L2) with ``0 KiB`` ping-pong SMEM, load-before-decode L2 latency hiding,
  ``maxnreg=128`` on 512-thread CTAs, and 2-state ``j`` tiling on ``k in {4, 5}`` so one
  L1/L2 ``prevs`` load feeds two adjacent output states sharing ``j >> k``.
"""

# Kernel constexprs are short upper-case names (L = state_bits, K = step_bits). Gluon's
# frontend has no starred unpacking, so per-pair tuples grow by concatenation.
# ruff: noqa: N803, N806, RUF005, ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

import functools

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
    HASH_MULTIPLIER_0,
    HASH_MULTIPLIER_1,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or HASH_MULTIPLIER_0 != 0x009E3779
    or HASH_MULTIPLIER_1 != 0x00DA9423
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
_SMEM_MAX_CAP_PAIRS = (96 * 1024) // 8  # 12288: 2 phases * CAP * PAIRS * 4B <= 96 KiB.
_MAX_MB_BINS = 64
_MAX_MB_BINS_TL = tl.constexpr(_MAX_MB_BINS)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)
_BUCKET_SCATTER_BLOCK = 256
_PACK_W_BLOCK = 128


@gluon.constexpr_function
def _use_l2(L: int, K: int, PAIRS: int) -> bool:
    """Use persistent L2 ping-pong whenever two ``[CAP, PAIRS]`` phases exceed 96 KiB SMEM."""
    return ((1 << (L - K)) * PAIRS) > _SMEM_MAX_CAP_PAIRS


@gluon.constexpr_function
def _geometry(L: int, K: int) -> tuple[int, int]:
    """Large-batch ``(threads, max_pairs_per_cta)`` for ``(L, K)``."""
    cap_bits = L - K
    if cap_bits >= 14:
        return (512, 4)
    if cap_bits == 13:
        return (512, 8)
    if cap_bits >= 11:
        return (512, 12)
    if cap_bits >= 8:
        return (256, 12)
    if cap_bits == 7 or (cap_bits == 6 and K >= 10):
        return (128, 12)
    return (32 if cap_bits == 0 else 64, 12)


def _threads_for_schedule(L: int, K: int, pairs: int) -> int:
    """Zero-spill CTA thread count for ``(L, K, pairs)``.

    For ``L == 18`` and ``pairs in {1, 2, 4}``, 512 threads on ``PAIRS=4`` for L2 ``K in {4, 5}``
    and 2-level SMEM ``K >= 9`` avoids 64-reg spills; remaining small/medium tiers use 1024
    threads (1 CTA/SM) to avoid multi-CTA SM pile-up during concurrent multi-rate encoding.
    """
    if L != 18 or pairs >= 8:
        return _geometry(L, K)[0]
    if pairs == 4 and (K <= 5 or K >= 9):
        return 512
    return 1024


def _select_schedule(
    state_bits: int,
    step_bits: int,
    num_rows: int,
    num_sms: int,
    *,
    cost_only: bool = False,
) -> tuple[int, int, bool]:
    """Choose ``(threads, pairs_per_cta, use_l2)`` balancing decode reuse against SM occupancy."""
    max_pairs = _geometry(state_bits, step_bits)[1]
    if state_bits == 18 and not cost_only:
        # Leave small headroom for m_b-bucket rounding so 1-wave small/medium batches stay 1-wave.
        if num_rows <= 2 * max(1, num_sms - 16):
            pairs = 1
        elif num_rows <= 4 * max(1, num_sms - 12):
            pairs = 2
        elif step_bits == 6 and num_rows < 2 * max_pairs * 2 * num_sms:
            # K=6 PAIRS=2 stays in SMEM (1024t) and beats PAIRS=4 L2 up to ~2 waves of PAIRS=12.
            pairs = 2
        else:
            min_waves = 2 if step_bits in (5, 6) else 3
            if max_pairs > 4 and num_rows >= 2 * max_pairs * min_waves * num_sms:
                pairs = max_pairs
            else:
                pairs = 4
    elif max_pairs <= 4:
        pairs = max_pairs
    else:
        min_waves = 2 if _use_l2(state_bits, step_bits, max_pairs) else 3
        pairs = 4 if num_rows < 2 * max_pairs * min_waves * num_sms else max_pairs
    threads = _threads_for_schedule(state_bits, step_bits, pairs)
    return threads, pairs, _use_l2(state_bits, step_bits, pairs)


@gluon.constexpr_function
def _smem_2level_chunk(L: int, K: int, pairs: int, min_only: bool) -> int:
    """Chunk size for bit-exact 2-level SMEM argmin (0 = direct 1-level update)."""
    if min_only or L != 18 or K < 9:
        return 0
    if K == 9:
        return 4
    if K == 10:
        return 8
    return 16 if pairs >= 8 else 8


@gluon.constexpr_function
def _prev_reload_period(shift: int, chunk: int) -> int:
    """Consecutive ``i`` steps within ``chunk`` sharing one SMEM ``prevs`` load."""
    if shift <= 0:
        return 1
    period = 1 << shift
    return chunk if period >= chunk else period


@gluon.constexpr_function
def _l2_states_per_thread(L: int, K: int, threads: int) -> int:
    """Adjacent output states tiled per thread sharing one L1/L2 ``prevs`` load."""
    return 2 if (L == 18 and threads == 512 and K in (4, 5)) else 1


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
def _bp_bytes(step_bits: int) -> int:
    """Packed pair backpointer width in bytes: 1 (4b/row), 2 (8b/row), or 4 (16b/row)."""
    if step_bits <= 4:
        return 1
    if step_bits <= 8:
        return 2
    return 4


@gluon.constexpr_function
def _decode_v2_h2_asm() -> str:
    """Parallel 24-bit hash + fused Fix8+Rnd ``dp4a`` + ``0x5000`` ``prmt`` FP16x2 decode.

    ``$3`` is ``mb_x4 = mb * 0x01010101`` so ``u = dp4a.s32.s32(mb_x4, h, 32896)`` places
    ``q + 128`` in unsigned byte 1 (``u >> 8 in [2, 253]``). Combining byte 1 with ``0x5000``
    (IEEE-754 FP16 ``32.0``, ULP ``= 0.03125 = FP16_SCALE``) yields exact
    ``36.0 + q * FP16_SCALE`` duplicated in ``half2``, and adding ``-36.0`` (``0xD080D080``)
    produces the bit-exact ``q * FP16_SCALE`` pair without ``I2F``/``F2FP``.
    """
    return (
        "{ .reg .u32 h0, h1, u0, u1; .reg .b32 r0, r1, neg36; "
        "mov.b32 neg36, 0xD080D080; "
        "mul.lo.u32 h0, $2, 0x009e3779; "
        "mul.lo.u32 h1, $2, 0x00da9423; "
        "dp4a.s32.s32 u0, $3, h0, 32896; "
        "dp4a.s32.s32 u1, $3, h1, 32896; "
        "prmt.b32 r0, u0, 0x00005000, 0x5151; "
        "prmt.b32 r1, u1, 0x00005000, 0x5151; "
        "add.rn.f16x2 $0, r0, neg36; "
        "add.rn.f16x2 $1, r1, neg36; }"
    )


@gluon.constexpr_function
def _decode_v2_two_h2_asm() -> str:
    """Decode two independent states (``$2`` lo half, ``$3`` hi half) into packed ``half2``."""
    return (
        "{ .reg .u32 h0l, h1l, h0h, h1h, u0l, u1l, u0h, u1h; .reg .b32 t0, t1, r0, r1, neg36; "
        "mov.b32 neg36, 0xD080D080; "
        "mul.lo.u32 h0l, $2, 0x009e3779; "
        "mul.lo.u32 h1l, $2, 0x00da9423; "
        "mul.lo.u32 h0h, $3, 0x009e3779; "
        "mul.lo.u32 h1h, $3, 0x00da9423; "
        "dp4a.s32.s32 u0l, $4, h0l, 32896; "
        "dp4a.s32.s32 u1l, $4, h1l, 32896; "
        "dp4a.s32.s32 u0h, $4, h0h, 32896; "
        "dp4a.s32.s32 u1h, $4, h1h, 32896; "
        "prmt.b32 t0, u0l, u0h, 0x0501; "
        "prmt.b32 t1, u1l, u1h, 0x0501; "
        "lop3.b32 r0, t0, 0x00FF00FF, 0x50005000, 0xEA; "
        "lop3.b32 r1, t1, 0x00FF00FF, 0x50005000, 0xEA; "
        "add.rn.f16x2 $0, r0, neg36; "
        "add.rn.f16x2 $1, r1, neg36; }"
    )


@gluon.constexpr_function
def _h2_v2_asm(mode: str, const_c: int = 0) -> str:
    """Build V=2 ``(w0-q0)^2 + (w1-q1)^2 + prev`` PTX for ``first``/``min``/``const``/``dyn``."""
    o = 1 if mode in ("first", "min") else 2
    head = (
        f"sub.f16x2 d0, ${o}, ${o + 2}; "
        f"sub.f16x2 d1, ${o + 1}, ${o + 3}; "
        f"fma.rn.f16x2 t, d0, d0, ${o + 4}; "
    )
    if mode == "first":
        return f"{{ .reg .b32 d0, d1, t; {head}fma.rn.f16x2 $0, d1, d1, t; }}"
    if mode == "min":
        return f"{{ .reg .b32 d0, d1, t; {head}fma.rn.f16x2 t, d1, d1, t; min.f16x2 $0, $6, t; }}"
    cand = str((const_c << 16) | const_c) if mode == "const" else "$9"
    return (
        f"{{ .reg .b32 d0, d1, t, p; {head}fma.rn.f16x2 t, d1, d1, t; "
        f"set.lt.u32.f16x2 p, t, $7; min.f16x2 $0, $7, t; lop3.b32 $1, p, {cand}, $8, 0xCA; }}"
    )


@gluon.constexpr_function
def _tiebreak_merge_asm(mask_val: int = 0) -> str:
    """Deterministic smallest-index FP16x2 min+argmin merge (indices <= 16383).

    Adding ``0x0400`` to each packed uint16 index maps ``[0, 16383]`` monotonically into normal
    positive FP16 ``[0x0400, 0x43FF]`` with zero inter-half carry, enabling 2-way tie-break
    comparison via ``set.lt.u32.f16x2``. When ``mask_val > 0``, fetches the peer lane via
    ``shfl.sync.bfly.b32`` so all ``PARTS`` schedules match sequential ``PARTS == 1``.
    """
    if mask_val > 0:
        decl = ".reg .b32 ob, oa, "
        fetch = (
            f"shfl.sync.bfly.b32 ob, $2, {mask_val}, 31, 0xffffffff; "
            f"shfl.sync.bfly.b32 oa, $3, {mask_val}, 31, 0xffffffff; "
        )
        b0, a0, b1, a1 = "$2", "$3", "ob", "oa"
    else:
        decl = ".reg .b32 "
        fetch = ""
        b0, a0, b1, a1 = "$2", "$4", "$3", "$5"
    return (
        f"{{ {decl}p_lt, p_eq, fa0, fa1, p_a, p; {fetch}"
        f"set.lt.u32.f16x2 p_lt, {b1}, {b0}; "
        f"set.eq.u32.f16x2 p_eq, {b1}, {b0}; "
        f"add.u32 fa0, {a0}, 0x04000400; "
        f"add.u32 fa1, {a1}, 0x04000400; "
        f"set.lt.u32.f16x2 p_a, fa1, fa0; "
        f"lop3.b32 p, p_lt, p_eq, p_a, 0xF8; "
        f"min.f16x2 $0, {b0}, {b1}; "
        f"lop3.b32 $1, p, {a1}, {a0}, 0xCA; }}"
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
    """Read ``%tid.x`` inside each step so LLVM keeps address registers local."""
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


@gluon.constexpr_function
def _ld_vec_spec(n: int, offset: int, shared: bool) -> tuple[str, str]:
    op = "ld.shared" if shared else "ld.global.ca"
    ptr_c = "r" if shared else "l"
    if n == 1:
        return f"{op}.u32 $0, [$1+{offset}];", f"=r,{ptr_c}"
    if n == 2:
        return f"{op}.v2.u32 {{$0, $1}}, [$2+{offset}];", f"=r,=r,{ptr_c}"
    return f"{op}.v4.u32 {{$0, $1, $2, $3}}, [$4+{offset}];", f"=r,=r,=r,=r,{ptr_c}"


@gluon.constexpr_function
def _st_vec_asm(n: int, offset: int, shared: bool, predicated: bool) -> str:
    op = "st.shared" if shared else "st.global.wb"
    vec = ".u32" if n == 1 else f".v{n}.u32"
    rhs = "$1" if n == 1 else "{" + ", ".join(f"${i + 1}" for i in range(n)) + "}"
    inst = f"{op}{vec} [$0+{offset}], {rhs};"
    return f"{{ .reg .pred p; setp.ne.b32 p, ${n + 1}, 0; @p {inst} }}" if predicated else inst


@gluon.constexpr_function
def _st_vec_cons(n: int, shared: bool, predicated: bool) -> tuple[str, ...]:
    return ("r" if shared else "l",) + ("r",) * (n + (1 if predicated else 0))


@gluon.jit
def _load_u32_vec(addr, N: gl.constexpr, offset: gl.constexpr, SHARED: gl.constexpr):
    asm: gl.constexpr = _ld_vec_spec(N, offset, SHARED)[0]
    cons: gl.constexpr = _ld_vec_spec(N, offset, SHARED)[1]
    if N == 1:
        return (
            gl.inline_asm_elementwise(asm, cons, [addr], dtype=gl.uint32, is_pure=False, pack=1),
        )
    elif N == 2:
        return gl.inline_asm_elementwise(
            asm, cons, [addr], dtype=(gl.uint32, gl.uint32), is_pure=False, pack=1
        )
    else:
        return gl.inline_asm_elementwise(
            asm,
            cons,
            [addr],
            dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
            is_pure=False,
            pack=1,
        )


@gluon.jit
def _store_u32_vec(
    addr, vals, start: gl.constexpr, N: gl.constexpr, offset: gl.constexpr,
    SHARED: gl.constexpr, keep, PREDICATED: gl.constexpr,
):  # fmt: skip
    asm: gl.constexpr = _st_vec_asm(N, offset, SHARED, PREDICATED)
    cons: gl.constexpr = _st_vec_cons(N, SHARED, PREDICATED)
    if N == 1:
        args = [addr, vals[start], keep] if PREDICATED else [addr, vals[start]]
    elif N == 2:
        args = (
            [addr, vals[start], vals[start + 1], keep]
            if PREDICATED
            else [addr, vals[start], vals[start + 1]]
        )
    else:
        args = (
            [addr, vals[start], vals[start + 1], vals[start + 2], vals[start + 3], keep]
            if PREDICATED
            else [addr, vals[start], vals[start + 1], vals[start + 2], vals[start + 3]]
        )
    gl.inline_asm(asm, cons, args, (), is_pure=False)


@gluon.jit
def _load_smem_pairs(lo_addr, hi_addr, idx, LOW_P: gl.constexpr, HIGH_P: gl.constexpr):
    p_lo = lo_addr + idx * (LOW_P * 4)
    if LOW_P < 4:
        return _load_u32_vec(p_lo, LOW_P, 0, True)
    else:
        p_hi = hi_addr + idx * (HIGH_P * 4)
        vals = ()
        for g in gl.static_range(LOW_P // 4):
            vals = vals + _load_u32_vec(p_lo, 4, g * 16, True)
        for g in gl.static_range(HIGH_P // 4):
            vals = vals + _load_u32_vec(p_hi, 4, g * 16, True)
        return vals


@gluon.jit
def _store_smem_pairs(
    lo_addr, hi_addr, idx, vals, keep,
    PREDICATED: gl.constexpr, LOW_P: gl.constexpr, HIGH_P: gl.constexpr,
):  # fmt: skip
    p_lo = lo_addr + idx * (LOW_P * 4)
    if LOW_P < 4:
        _store_u32_vec(p_lo, vals, 0, LOW_P, 0, True, keep, PREDICATED)
    else:
        p_hi = hi_addr + idx * (HIGH_P * 4)
        for g in gl.static_range(LOW_P // 4):
            _store_u32_vec(p_lo, vals, 4 * g, 4, g * 16, True, keep, PREDICATED)
        for g in gl.static_range(HIGH_P // 4):
            _store_u32_vec(p_hi, vals, LOW_P + 4 * g, 4, g * 16, True, keep, PREDICATED)


@gluon.jit
def _load_l2_pairs(p_ptr, PAIRS: gl.constexpr):
    if PAIRS < 4:
        return _load_u32_vec(p_ptr, PAIRS, 0, False)
    else:
        vals = ()
        for g in gl.static_range(PAIRS // 4):
            vals = vals + _load_u32_vec(p_ptr, 4, g * 16, False)
        return vals


@gluon.jit
def _store_l2_pairs(p_ptr, vals, PAIRS: gl.constexpr):
    if PAIRS < 4:
        _store_u32_vec(p_ptr, vals, 0, PAIRS, 0, False, 0, False)
    else:
        for g in gl.static_range(PAIRS // 4):
            _store_u32_vec(p_ptr, vals, 4 * g, 4, g * 16, False, 0, False)


@gluon.jit
def _decode_v2_h2(state, mb_x4):
    return gl.inline_asm_elementwise(
        _decode_v2_h2_asm(),
        "=r,=r,r,r",
        [state, mb_x4],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _decode_v2_two_h2(s_lo, s_hi, mb_x4):
    return gl.inline_asm_elementwise(
        _decode_v2_two_h2_asm(),
        "=r,=r,r,r,r",
        [s_lo, s_hi, mb_x4],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _merge_chunk_min(best, cb, win_a, a_base_h2):
    """3-op per-chunk strict-``<`` winner update preserving smallest-index tie-breaking."""
    return gl.inline_asm_elementwise(
        "{ .reg .b32 p; "
        "set.lt.u32.f16x2 p, $3, $2; "
        "min.f16x2 $0, $2, $3; "
        "lop3.b32 $1, p, $5, $4, 0xCA; }",
        "=r,=r,r,r,r,r",
        [best, cb, win_a, a_base_h2],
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
def _v2_update_one(
    w0, w1, q0, q1, prev, best, arg, cand_a_h2, zero_u32,
    MIN_ONLY: gl.constexpr, CONST_I: gl.constexpr,
):  # fmt: skip
    """Single-pair V=2 FMA update: ``CONST_I == 0`` first, ``> 0`` const argmin, ``< 0`` dyn."""
    if CONST_I == 0:
        b = gl.inline_asm_elementwise(
            _h2_v2_asm("first"),
            "=r,r,r,r,r,r",
            [w0, w1, q0, q1, prev],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        return b, zero_u32
    elif MIN_ONLY:
        b = gl.inline_asm_elementwise(
            _h2_v2_asm("min"),
            "=r,r,r,r,r,r,r",
            [w0, w1, q0, q1, prev, best],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        return b, zero_u32
    elif CONST_I > 0:
        return gl.inline_asm_elementwise(
            _h2_v2_asm("const", CONST_I),
            "=r,=r,r,r,r,r,r,r,r",
            [w0, w1, q0, q1, prev, best, arg],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )
    else:
        return gl.inline_asm_elementwise(
            _h2_v2_asm("dyn"),
            "=r,=r,r,r,r,r,r,r,r,r",
            [w0, w1, q0, q1, prev, best, arg, cand_a_h2],
            dtype=(gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )


@gluon.jit
def _update_v2_pairs(
    w0p, w1p, q0, q1, prevs, bests, args, cand_a_h2, zero_u32,
    OFFSET: gl.constexpr, PAIRS: gl.constexpr, MIN_ONLY: gl.constexpr, CONST_I: gl.constexpr,
):  # fmt: skip
    new_bests = ()
    new_args = ()
    for p in gl.static_range(PAIRS):
        b_in = zero_u32 if CONST_I == 0 else bests[OFFSET + p]
        a_in = zero_u32 if (CONST_I == 0 or MIN_ONLY) else args[OFFSET + p]
        bp_cur, ap_cur = _v2_update_one(
            w0p[p], w1p[p], q0, q1, prevs[p], b_in, a_in, cand_a_h2, zero_u32, MIN_ONLY, CONST_I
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
            _tiebreak_merge_asm(1 << sh),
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
        _tiebreak_merge_asm(0),
        "=r,=r,r,r,r,r",
        [b0, b1, a0, a1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _smem_prev_idx(a, j, SHIFT: gl.constexpr, OUT_BITS: gl.constexpr, K: gl.constexpr):
    if SHIFT >= 1:
        return (a >> SHIFT).to(gl.int32)
    return (a.to(gl.int32) << (OUT_BITS - K)) | (j >> K)


@gluon.jit
def _refine_smem_chunk(
    in_lo_addr, in_hi_addr, j, j_u32, w0, w1, win_a_p, mb_x4, zero_u32,
    P_IDX: gl.constexpr, LOW_P: gl.constexpr, HIGH_P: gl.constexpr,
    SHIFT: gl.constexpr, OUT_BITS: gl.constexpr, K: gl.constexpr,
    CHUNK: gl.constexpr, RELOAD_P: gl.constexpr,
):  # fmt: skip
    """Pass 2 of 2-level SMEM argmin: recover exact winning offset inside ``win_a_p``'s chunk."""
    lo_base = win_a_p & 0xFFFF
    hi_base = win_a_p >> 16
    s_lo0 = (lo_base << OUT_BITS) | j_u32
    s_hi0 = (hi_base << OUT_BITS) | j_u32
    p_base_addr = (in_lo_addr + P_IDX * 4) if P_IDX < LOW_P else (in_hi_addr + (P_IDX - LOW_P) * 4)
    p_stride = (LOW_P if P_IDX < LOW_P else HIGH_P) * 4
    b_loc = zero_u32
    a_loc = zero_u32
    for grp in gl.static_range(CHUNK // RELOAD_P):
        idx_l = _smem_prev_idx(lo_base + (grp * RELOAD_P), j, SHIFT, OUT_BITS, K)
        idx_h = _smem_prev_idx(hi_base + (grp * RELOAD_P), j, SHIFT, OUT_BITS, K)
        pl = _load_u32_vec(p_base_addr + idx_l * p_stride, 1, 0, True)[0]
        ph = _load_u32_vec(p_base_addr + idx_h * p_stride, 1, 0, True)[0]
        pv = (pl & 0xFFFF) | (ph & 0xFFFF0000)
        for sub in gl.static_range(RELOAD_P):
            q0, q1 = _decode_v2_two_h2(
                s_lo0 + ((grp * RELOAD_P + sub) << OUT_BITS),
                s_hi0 + ((grp * RELOAD_P + sub) << OUT_BITS),
                mb_x4,
            )
            b_loc, a_loc = _v2_update_one(
                w0, w1, q0, q1, pv, b_loc, a_loc, zero_u32, zero_u32, False, grp * RELOAD_P + sub
            )
    return win_a_p + a_loc


@gluon.jit
def _step_pingpong_smem(
    t, low_addr, high_addr, cta, mb_x4, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, THREADS: gl.constexpr, PAIRS: gl.constexpr, K: gl.constexpr,
    MIN_ONLY: gl.constexpr, BP_BYTES: gl.constexpr,
):  # fmt: skip
    """SMEM ping-pong step in ``[2, CAP, PAIRS]`` layout with hoisted loads and 2-level argmin."""
    gl.static_assert((L & 1) == 0)
    OUT_BITS: gl.constexpr = L - K
    PARTS: gl.constexpr = _pingpong_parts(THREADS, OUT_BITS)
    gl.static_assert(PARTS <= 32)
    PART_BITS: gl.constexpr = _bit_length_minus_1(PARTS)
    NUM_GROUPS: gl.constexpr = THREADS // PARTS
    OUTPUTS: gl.constexpr = (1 << OUT_BITS) // NUM_GROUPS
    TWO_LEVEL: gl.constexpr = _smem_2level_chunk(L, K, PAIRS, MIN_ONLY)
    CHUNK: gl.constexpr = TWO_LEVEL if TWO_LEVEL > 0 else 8
    A_STRIDE: gl.constexpr = PARTS * CHUNK
    gl.static_assert((1 << K) >= A_STRIDE)
    A_ITERS: gl.constexpr = (1 << K) // A_STRIDE
    SHIFT: gl.constexpr = K - OUT_BITS
    RELOAD_P: gl.constexpr = _prev_reload_period(SHIFT, CHUNK)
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
    cta_pair0 = cta * PAIRS
    bp_t = t - write_bp_from
    for p in gl.static_range(PAIRS):
        w_off = t * num_pairs + cta_pair0 + p
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)
        if not MIN_ONLY:
            pair_off = (bp_t * num_pairs + cta_pair0 + p).to(gl.int64) * CAP
            bp_base = bp_base + (bp_pair_ptr + pair_off,)

    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)
    zero_u32 = gl.full([THREADS], 0, gl.uint32, TL)

    for e in range(OUTPUTS):
        j = e * NUM_GROUPS + idx
        j_u32 = j.to(gl.uint32)
        bests = ()
        args = ()
        for _ in gl.static_range(PAIRS):
            bests = bests + (inf_h2,)
            args = args + (zero_u32,)

        for a_it in range(A_ITERS):
            a_base = (a_it * A_STRIDE + part * CHUNK).to(gl.uint32)
            s_base = (a_base << OUT_BITS) | j_u32
            cb = bests
            ca = args
            for grp in gl.static_range(CHUNK // RELOAD_P):
                p_idx = _smem_prev_idx(a_base + (grp * RELOAD_P), j, SHIFT, OUT_BITS, K)
                prevs = _load_smem_pairs(in_lo_addr, in_hi_addr, p_idx, LOW_P, HIGH_P)
                for sub in gl.static_range(RELOAD_P):
                    q0, q1 = _decode_v2_h2(s_base + ((grp * RELOAD_P + sub) << OUT_BITS), mb_x4)
                    cand_a = a_base + (grp * RELOAD_P + sub)
                    cb, ca = _update_v2_pairs(
                        w0p, w1p, q0, q1, prevs, cb, ca, cand_a | (cand_a << 16), zero_u32,
                        0, PAIRS, True if TWO_LEVEL > 0 else MIN_ONLY,
                        0 if (TWO_LEVEL > 0 and grp == 0 and sub == 0) else -1,
                    )  # fmt: skip
            if TWO_LEVEL > 0:
                a_base_h2 = a_base | (a_base << 16)
                new_bests = ()
                new_args = ()
                for p in gl.static_range(PAIRS):
                    b_cur, wa_cur = _merge_chunk_min(bests[p], cb[p], args[p], a_base_h2)
                    new_bests = new_bests + (b_cur,)
                    new_args = new_args + (wa_cur,)
                bests = new_bests
                args = new_args
            else:
                bests = cb
                args = ca

        out_u = ()
        for p in gl.static_range(PAIRS):
            arg_p = (
                _refine_smem_chunk(
                    in_lo_addr,
                    in_hi_addr,
                    j,
                    j_u32,
                    w0p[p],
                    w1p[p],
                    args[p],
                    mb_x4,
                    zero_u32,
                    p,
                    LOW_P,
                    HIGH_P,
                    SHIFT,
                    OUT_BITS,
                    K,
                    CHUNK,
                    RELOAD_P,
                )
                if TWO_LEVEL > 0
                else args[p]
            )
            best, arg = _reduce_parts_bfly(bests[p], arg_p, PARTS, MIN_ONLY)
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
def _l2_eval_cand(
    in_ptr, cand_a, cand_a_h2, j_hi, j_u32, mb_x4, w0p, w1p, bests, args, zero_u32,
    GROUP: gl.constexpr, OUT_BITS: gl.constexpr, LANES_PER_G: gl.constexpr,
    S: gl.constexpr, PAIRS: gl.constexpr, MIN_ONLY: gl.constexpr, CONST_I: gl.constexpr,
):  # fmt: skip
    p_idx = (cand_a.to(gl.int32) << GROUP) | j_hi
    prevs = _load_l2_pairs(in_ptr + p_idx.to(gl.int64) * PAIRS, PAIRS)
    s_hi = (cand_a << OUT_BITS) | j_u32
    new_bests = ()
    new_args = ()
    for si in gl.static_range(S):
        q0, q1 = _decode_v2_h2(s_hi + (si * LANES_PER_G), mb_x4)
        bs, ag = _update_v2_pairs(
            w0p, w1p, q0, q1, prevs, bests, args, cand_a_h2, zero_u32,
            si * PAIRS, PAIRS, MIN_ONLY, CONST_I,
        )  # fmt: skip
        new_bests = new_bests + bs
        new_args = new_args + ag
    return new_bests, new_args


@gluon.jit
def _step_pingpong_l2(
    t, ws_cta, cta, mb_x4, w0_pair_ptr, w1_pair_ptr,
    bp_pair_ptr, num_pairs, write_bp_from,
    L: gl.constexpr, CAP: gl.constexpr, THREADS: gl.constexpr, PAIRS: gl.constexpr, K: gl.constexpr,
    MIN_ONLY: gl.constexpr, BP_BYTES: gl.constexpr,
):  # fmt: skip
    """Contiguous L2 ping-pong step in ``[2, CAP, PAIRS]`` layout with ``S``-state ``j`` tiling."""
    OUT_BITS: gl.constexpr = L - K
    S: gl.constexpr = _l2_states_per_thread(L, K, THREADS)
    OUTPUTS: gl.constexpr = (1 << OUT_BITS) // (THREADS * S)
    CHUNK: gl.constexpr = 16 if K == 4 else 8
    A_ITERS: gl.constexpr = (1 << K) // CHUNK
    GROUP: gl.constexpr = OUT_BITS - K
    LANES_PER_G: gl.constexpr = (1 << K) // S
    LANE_MASK: gl.constexpr = LANES_PER_G - 1
    LANE_BITS: gl.constexpr = _bit_length_minus_1(LANES_PER_G)
    GROUPS_PER_STEP: gl.constexpr = THREADS // LANES_PER_G
    TL: gl.constexpr = _thread_layout(THREADS)

    tid = _thread_index(THREADS)
    lane_in_g = tid & LANE_MASK
    g_in_step = tid >> LANE_BITS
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
        j_hi = e * GROUPS_PER_STEP + g_in_step
        j_base = (j_hi << K) | lane_in_g
        j_u32 = j_base.to(gl.uint32)
        bests = ()
        args = ()
        if A_ITERS == 1:
            for i in gl.static_range(CHUNK):
                bests, args = _l2_eval_cand(
                    in_ptr, gl.full([THREADS], i, gl.uint32, TL), zero_u32, j_hi, j_u32, mb_x4,
                    w0p, w1p, bests, args, zero_u32, GROUP, OUT_BITS, LANES_PER_G,
                    S, PAIRS, MIN_ONLY, i,
                )  # fmt: skip
        else:
            for _ in gl.static_range(S * PAIRS):
                bests = bests + (inf_h2,)
                args = args + (zero_u32,)
            for a_it in range(A_ITERS):
                a_base = (a_it * CHUNK).to(gl.uint32)
                for i in gl.static_range(CHUNK):
                    cand_a = a_base + i
                    bests, args = _l2_eval_cand(
                        in_ptr, cand_a, cand_a | (cand_a << 16), j_hi, j_u32, mb_x4,
                        w0p, w1p, bests, args, zero_u32, GROUP, OUT_BITS, LANES_PER_G,
                        S, PAIRS, MIN_ONLY, -1,
                    )  # fmt: skip

        for si in gl.static_range(S):
            j_s = j_base + si * LANES_PER_G
            b_slice = ()
            for p in gl.static_range(PAIRS):
                b_slice = b_slice + (bests[si * PAIRS + p],)
            _store_l2_pairs(out_ptr + j_s.to(gl.int64) * PAIRS, b_slice, PAIRS)
            if not MIN_ONLY:
                for p in gl.static_range(PAIRS):
                    gl.store(
                        bp_pair_ptr + (bp_t_base + p) * CAP + j_s,
                        _pack_bp(args[si * PAIRS + p], BP_BYTES),
                        eviction_policy="evict_first",
                    )
    gl.barrier()


@gluon.jit
def _load_start_states(start_pair_ptr, cta_pair0, constrained, PAIRS: gl.constexpr):
    s0s = ()
    s1s = ()
    for p in gl.static_range(PAIRS):
        sp = gl.load(start_pair_ptr + cta_pair0 + p, mask=constrained != 0, other=-1)
        s0s = s0s + (sp & 0xFFFF,)
        s1s = s1s + ((sp >> 16) & 0xFFFF,)
    return s0s, s1s


@gluon.jit
def _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, PAIRS: gl.constexpr):
    vals = ()
    for p in gl.static_range(PAIRS):
        lo = gl.where((v == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
        hi = gl.where((v == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
        vals = vals + (lo | hi,)
    return vals


@gluon.jit
def _init_smem(
    low_addr, high_addr, cta, start_pair_ptr, constrained,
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
    s0s, s1s = _load_start_states(start_pair_ptr, cta * PAIRS, constrained, PAIRS)

    if SIZE >= THREADS:
        for i in gl.static_range(SIZE // THREADS):
            v = i * THREADS + tid
            vals = _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, PAIRS)
            _store_smem_pairs(low_addr, high_addr, v, vals, tid, False, LOW_P, HIGH_P)
    else:
        keep = (tid < SIZE).to(gl.int32)
        vals = _init_cost_vals(tid, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, PAIRS)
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
    s0s, s1s = _load_start_states(start_pair_ptr, cta * PAIRS, constrained, PAIRS)

    for init_i in range(zero_dyn + (SIZE // THREADS)):
        v = init_i * THREADS + tid
        vals = _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, PAIRS)
        _store_l2_pairs(ws_cta + v.to(gl.int64) * PAIRS, vals, PAIRS)


@gluon.jit
def _reduce_final_min_smem(
    low, high, red_buf, cta, out_ptr, lo_phase_off, hi_phase_off,
    THREADS: gl.constexpr, PAIRS: gl.constexpr, WIDTH0: gl.constexpr, COST_ONLY: gl.constexpr,
):  # fmt: skip
    TL: gl.constexpr = _thread_layout(THREADS)
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    NUM_WARPS: gl.constexpr = THREADS // 32
    SIZE: gl.constexpr = 1 << WIDTH0
    tid = _thread_index(THREADS)
    red_addr = _shared_address(red_buf)
    lane = tid & 31
    warp = tid >> 5
    is_lane0 = (lane == 0).to(gl.int32)
    z_i32 = gl.zeros_like(tid)
    w_slot = lane & (NUM_WARPS - 1)
    inf_h2 = gl.full([THREADS], 0x7C007C00, gl.uint32, TL)
    cta_pair0 = cta * PAIRS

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
            best = gl.where(tid < SIZE, buf.gather(first + safe_tid * stride, 0), inf_h2)
            arg = (safe_tid | (safe_tid << 16)).to(gl.uint32)
        best, arg = _reduce_parts_bfly(best, arg, 32, COST_ONLY)
        _store_u32_vec(red_addr + warp * 4, (best,), 0, 1, 0, True, is_lane0, True)
        if not COST_ONLY:
            _store_u32_vec(red_addr + (NUM_WARPS + warp) * 4, (arg,), 0, 1, 0, True, is_lane0, True)
        gl.barrier()
        if NUM_WARPS > 1:
            wb = red_buf.gather(w_slot, 0)
            wa = red_buf.gather(NUM_WARPS + w_slot, 0) if not COST_ONLY else wb
            wb, wa = _reduce_parts_bfly(wb, wa, NUM_WARPS, COST_ONLY)
            res = wb if COST_ONLY else wa
        else:
            res = best if COST_ONLY else arg
        gl.store(out_ptr + cta_pair0 + p + z_i32, res, mask=tid == 0)
        gl.barrier()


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
        best = _load_u32_vec(base_ptr + tid.to(gl.int64) * PAIRS, 1, 0, False)[0]
        arg = (tid | (tid << 16)).to(gl.uint32)
        for i in range(1, zero_dyn + (SIZE // THREADS)):
            v = i * THREADS + tid
            val = _load_u32_vec(base_ptr + v.to(gl.int64) * PAIRS, 1, 0, False)[0]
            best, arg = _merge_h2_candidates(
                best, val, arg, (v | (v << 16)).to(gl.uint32), COST_ONLY
            )
        best, arg = _reduce_parts_bfly(best, arg, 32, COST_ONLY)
        gl.store(ws_scratch + warp, best, mask=lane == 0)
        if not COST_ONLY:
            gl.store(ws_scratch + NUM_WARPS + warp, arg, mask=lane == 0)
        gl.barrier()
        wb = _load_u32_vec(ws_scratch + w_slot, 1, 0, False)[0]
        wa = _load_u32_vec(ws_scratch + NUM_WARPS + w_slot, 1, 0, False)[0] if not COST_ONLY else wb
        wb, wa = _reduce_parts_bfly(wb, wa, NUM_WARPS, COST_ONLY)
        res = wb if COST_ONLY else wa
        gl.store(out_ptr + cta_pair0 + p + z_i32, res, mask=tid == 0)
        gl.barrier()


@gluon.jit(do_not_specialize=["num_pairs", "cta_offset", "length", "constrained", "write_bp_from"])
def _forward_smem_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    num_pairs, cta_offset, length, constrained, write_bp_from,
    L: gl.constexpr, K: gl.constexpr, THREADS: gl.constexpr, PAIRS: gl.constexpr,
    COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
):  # fmt: skip
    """SMEM ping-pong forward whenever two ``[CAP, PAIRS]`` phases fit inside 96 KiB SMEM."""
    OUT_BITS: gl.constexpr = L - K
    CAP: gl.constexpr = 1 << OUT_BITS
    LOW_P: gl.constexpr = _low_pairs(PAIRS)
    HIGH_P: gl.constexpr = PAIRS - LOW_P
    NUM_WARPS: gl.constexpr = THREADS // 32
    BP_BYTES: gl.constexpr = _bp_bytes(K)

    low = gl.allocate_shared_memory(gl.uint32, [2 * CAP * LOW_P], _IDENTITY)
    high = (
        gl.allocate_shared_memory(gl.uint32, [2 * CAP * HIGH_P], _IDENTITY) if HIGH_P > 0 else low
    )
    red_buf = gl.allocate_shared_memory(gl.uint32, [2 * NUM_WARPS], _IDENTITY)

    cta = gl.program_id(0)
    active_ctas = gl.load(active_ctas_ptr)
    if cta_offset + cta < active_ctas:
        low_addr = _shared_address(low)
        high_addr = _shared_address(high)

        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_smem(low_addr, high_addr, cta, start_pair_ptr, constrained, THREADS, PAIRS, OUT_BITS)
        gl.barrier()

        for t in range(length):
            if HAS_WARMUP and (t < write_bp_from):
                _step_pingpong_smem(
                    t, low_addr, high_addr, cta, mb_x4,
                    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    L, CAP, THREADS, PAIRS, K, True, BP_BYTES,
                )  # fmt: skip
            else:
                _step_pingpong_smem(
                    t, low_addr, high_addr, cta, mb_x4,
                    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    L, CAP, THREADS, PAIRS, K, COST_ONLY, BP_BYTES,
                )  # fmt: skip

        if COST_ONLY or (constrained == 0):
            final_phase = length & 1
            lo_phase_off = final_phase * (CAP * LOW_P)
            hi_phase_off = final_phase * (CAP * HIGH_P)
            _reduce_final_min_smem(
                low, high, red_buf, cta, out_ptr, lo_phase_off, hi_phase_off,
                THREADS, PAIRS, OUT_BITS, COST_ONLY,
            )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "num_pairs",
        "cta_offset",
        "total_ctas",
        "grid_size",
        "length",
        "constrained",
        "write_bp_from",
    ]
)
def _forward_l2_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    ws_ptr, num_pairs, cta_offset, total_ctas, grid_size, length, constrained, write_bp_from,
    L: gl.constexpr, K: gl.constexpr, THREADS: gl.constexpr, PAIRS: gl.constexpr,
    COST_ONLY: gl.constexpr, HAS_WARMUP: gl.constexpr,
):  # fmt: skip
    """Persistent L2 ping-pong forward when two ``[CAP, PAIRS]`` phases exceed 96 KiB SMEM."""
    OUT_BITS: gl.constexpr = L - K
    CAP: gl.constexpr = 1 << OUT_BITS
    BP_BYTES: gl.constexpr = _bp_bytes(K)

    pid = gl.program_id(0)
    ws_cta = ws_ptr + pid.to(gl.int64) * (2 * CAP * PAIRS)
    active_ctas = gl.load(active_ctas_ptr)
    rem_ctas = active_ctas - cta_offset
    batch_active = gl.minimum(total_ctas, gl.where(rem_ctas > 0, rem_ctas, 0))

    zero_dyn = length & 0
    cta = pid
    while cta < batch_active:
        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_l2(ws_cta, cta, start_pair_ptr, constrained, zero_dyn, THREADS, PAIRS, OUT_BITS)
        gl.barrier()

        for t in range(length):
            if HAS_WARMUP and (t < write_bp_from):
                _step_pingpong_l2(
                    t, ws_cta, cta, mb_x4,
                    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    L, CAP, THREADS, PAIRS, K, True, BP_BYTES,
                )  # fmt: skip
            else:
                _step_pingpong_l2(
                    t, ws_cta, cta, mb_x4,
                    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    L, CAP, THREADS, PAIRS, K, COST_ONLY, BP_BYTES,
                )  # fmt: skip

        if COST_ONLY or (constrained == 0):
            final_phase = length & 1
            ws_final = ws_cta + final_phase * (CAP * PAIRS)
            ws_scratch = ws_cta + (final_phase ^ 1) * (CAP * PAIRS)
            _reduce_final_min_l2(
                ws_final, ws_scratch, cta, out_ptr, zero_dyn,
                THREADS, PAIRS, OUT_BITS, COST_ONLY,
            )  # fmt: skip
        cta = cta + grid_size


@triton.jit(do_not_specialize=["n"])
def _bucket_hist_kernel(scale_codes_ptr, counts_ptr, n, block: tl.constexpr):
    """Accumulate 64-bin histogram of ``scale_codes & 63`` into ``counts_ptr``."""
    off = tl.program_id(0) * block + tl.arange(0, block)
    valid = off < n
    keys = (tl.load(scale_codes_ptr + off, mask=valid, other=0).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    hist = tl.histogram(keys, _MAX_MB_BINS_TL, mask=valid)
    bins = tl.arange(0, _MAX_MB_BINS_TL)
    tl.atomic_add(counts_ptr + bins, hist, mask=hist > 0)


@triton.jit
def _bucket_plan_kernel(
    counts_ptr,
    bin_slot_base_ptr,
    bin_cursor_ptr,
    active_ctas_ptr,
    rows_per_cta: tl.constexpr,
):
    """Prefix-sum 64-bin counts into padded slot offsets, CTA count, and zeroed cursors."""
    bins = tl.arange(0, _MAX_MB_BINS_TL)
    counts = tl.load(counts_ptr + bins).to(tl.int32)
    ctas = (counts + rows_per_cta - 1) // rows_per_cta
    cta_starts = tl.cumsum(ctas, axis=0) - ctas
    total_ctas = tl.sum(ctas, axis=0)
    tl.store(bin_slot_base_ptr + bins, cta_starts * rows_per_cta)
    tl.store(bin_cursor_ptr + bins, tl.zeros([_MAX_MB_BINS_TL], dtype=tl.int32))
    tl.store(active_ctas_ptr, total_ctas)


@triton.jit(do_not_specialize=["n"])
def _bucket_scatter_kernel(
    scale_codes_ptr,
    counts_ptr,
    bin_slot_base_ptr,
    bin_cursor_ptr,
    slot_to_row_ptr,
    row_to_slot_ptr,
    mb_cta_ptr,
    n,
    rows_per_cta: tl.constexpr,
    block: tl.constexpr,
):
    """Scatter rows into padded per-``m_b`` CTAs, filling ``mb_cta`` and trailing pad slots."""
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < n
    key = (tl.load(scale_codes_ptr + row, mask=valid, other=0).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    pos = tl.atomic_add(bin_cursor_ptr + key, 1, mask=valid)
    slot_base = tl.load(bin_slot_base_ptr + key, mask=valid, other=0)
    slot = slot_base + pos
    tl.store(slot_to_row_ptr + slot, row, mask=valid)
    tl.store(row_to_slot_ptr + row, slot, mask=valid)
    tl.store(
        mb_cta_ptr + (slot // rows_per_cta),
        key,
        mask=valid & ((pos % rows_per_cta) == 0),
    )
    cnt = tl.load(counts_ptr + key, mask=valid, other=0)
    is_last = valid & (pos == cnt - 1)
    if tl.sum(is_last.to(tl.int32)) > 0:
        rem = rows_per_cta - 1 - (pos % rows_per_cta)
        for d in tl.static_range(1, rows_per_cta):
            tl.store(slot_to_row_ptr + slot + d, row, mask=is_last & (d <= rem))


@triton.jit(do_not_specialize=["batch_pairs", "length", "slot_offset"])
def _pack_w_pairs_kernel(
    w_u32_ptr,
    slot_to_row_ptr,
    active_ctas_ptr,
    w0_packed_ptr,
    w1_packed_ptr,
    batch_pairs,
    length,
    slot_offset,
    pairs_per_cta: tl.constexpr,
    block_p: tl.constexpr,
):
    """Pack ``w_norm_h [N, T, 2]`` (as uint32) into ``[T, batch_pairs]`` half2 grids."""
    t = tl.program_id(0)
    p = tl.program_id(1) * block_p + tl.arange(0, block_p)
    active_pairs = tl.load(active_ctas_ptr) * pairs_per_cta - (slot_offset >> 1)
    valid = (p < batch_pairs) & (p < active_pairs)
    s0 = slot_offset + (p << 1)
    r0 = tl.load(slot_to_row_ptr + s0, mask=valid, other=0).to(tl.int64)
    r1 = tl.load(slot_to_row_ptr + s0 + 1, mask=valid, other=0).to(tl.int64)
    v0 = tl.load(w_u32_ptr + r0 * length + t, mask=valid, other=0)
    v1 = tl.load(w_u32_ptr + r1 * length + t, mask=valid, other=0)
    w0_h2 = (v0 & 0xFFFF) | ((v1 & 0xFFFF) << 16)
    w1_h2 = (v0 >> 16) | (v1 & 0xFFFF0000)
    out_off = t.to(tl.int64) * batch_pairs + p
    tl.store(w0_packed_ptr + out_off, w0_h2, mask=valid)
    tl.store(w1_packed_ptr + out_off, w1_h2, mask=valid)


@triton.jit(do_not_specialize=["batch", "num_pairs", "trace_steps", "slot_offset", "nb_slots"])
def _traceback_kernel(
    bp_pair_ptr,
    row_to_slot_ptr,
    out_pair_ptr,
    overlap_ptr,
    states_ptr,
    batch,
    num_pairs,
    trace_steps,
    slot_offset,
    nb_slots,
    state_bits: tl.constexpr,
    step_bits: tl.constexpr,
    width: tl.constexpr,
    bp_bytes: tl.constexpr,
    block: tl.constexpr,
    has_overlap: tl.constexpr,
):
    """Trace rows owned by slots ``[slot_offset, slot_offset + nb_slots)`` directly to output."""
    row = (tl.program_id(0) * block + tl.arange(0, block)).to(tl.int64)
    in_range = row < batch
    slot = tl.load(row_to_slot_ptr + row, mask=in_range, other=-1).to(tl.int64)
    local_slot = slot - slot_offset
    valid = in_range & (local_slot >= 0) & (local_slot < nb_slots)
    pair = local_slot >> 1
    lane = (local_slot & 1).to(tl.int32)
    shift_bits = (lane << (2 if bp_bytes == 1 else (3 if bp_bytes == 2 else 4))).to(tl.int32)
    mask_a: tl.constexpr = 0xF if bp_bytes == 1 else (0xFF if bp_bytes == 2 else 0xFFFF)
    bits: tl.constexpr = state_bits - step_bits
    if has_overlap:
        j = tl.load(overlap_ptr + row, mask=valid, other=0).to(tl.int64)
    else:
        out_u32 = tl.load(out_pair_ptr + pair, mask=valid, other=0).to(tl.uint32)
        j = ((out_u32 >> (lane << 4)) & 0xFFFF).to(tl.int64)
    last_bp = trace_steps - 1
    for i in range(trace_steps):
        bp_t = last_bp - i
        packed = tl.load(
            bp_pair_ptr + (bp_t * num_pairs + pair) * width + j, mask=valid, other=0
        ).to(tl.uint32)
        a = ((packed >> shift_bits) & mask_a).to(tl.int64)
        state = (a << bits) | j
        tl.store(states_ptr + bp_t * batch + row, state, mask=valid)
        j = state >> step_bits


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


type _Specialization = tuple[int, int, int, int, bool, bool]


def _compile_args(
    L: int, K: int, threads: int, pairs: int, cost_only: bool, has_warmup: bool
) -> dict[str, int | bool]:
    return {
        "L": L,
        "K": K,
        "THREADS": threads,
        "PAIRS": pairs,
        "COST_ONLY": cost_only,
        "HAS_WARMUP": has_warmup,
        "num_warps": threads // 32,
    }


def _bp_dtype(bp_bytes: int) -> torch.dtype:
    return {1: torch.uint8, 2: torch.uint16, 4: torch.uint32}[bp_bytes]


@functools.cache
def _compiled_smem(specialization: _Specialization, index: int) -> CompiledKernel:
    L, K, threads, pairs, cost_only, has_warmup = specialization
    u32, i32 = torch.uint32, torch.int32
    bp_dtype = _bp_dtype(_bp_bytes(K))
    with torch.cuda.device(index):
        kernel = _forward_smem_kernel.warmup(
            u32, u32, i32, i32, i32, u32, bp_dtype, 1, 0, 1, 0, 0, grid=(1,),
            **_compile_args(L, K, threads, pairs, cost_only, has_warmup),
        )  # fmt: skip
        # Private: n_regs is populated only once the CUDA module handle is initialized.
        kernel._init_handles()
    return kernel


@functools.cache
def _wave_ctas_for_index(specialization: _Specialization, index: int) -> int:
    L, K, threads, pairs, _, _ = specialization
    if _use_l2(L, K, pairs):
        return _num_sms(index)
    kernel = _compiled_smem(specialization, index)
    props = torch.cuda.get_device_properties(index)
    warp_registers = -(-kernel.n_regs * 32 // 256) * 256
    by_threads = props.max_threads_per_multi_processor // threads
    by_registers = props.regs_per_multiprocessor // (warp_registers * threads // 32)
    by_shared = props.shared_memory_per_multiprocessor // (
        kernel.metadata.shared + _RESERVED_SHARED
    )
    return props.multi_processor_count * min(by_threads, by_registers, by_shared)


def _max_bucket_ctas(n: int, rows_per_cta: int) -> int:
    """Exact tight upper bound on padded CTA count across up to 64 ``m_b`` bins."""
    active_bins = min(_MAX_MB_BINS, n)
    return active_bins + (n - active_bins) // rows_per_cta


def _bucket_pack_rows(
    scale_codes: torch.Tensor,
    rows_per_cta: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Zero-sync GPU ``m_b``-bucket packing for ``scale_codes [N]``."""
    n = scale_codes.shape[0]
    device = scale_codes.device
    max_ctas = _max_bucket_ctas(n, rows_per_cta)
    max_slots = max_ctas * rows_per_cta
    codes = scale_codes.contiguous()

    with device_context(device):
        counts = torch.zeros(_MAX_MB_BINS, dtype=torch.int32, device=device)
        bin_slot_base = torch.empty(_MAX_MB_BINS, dtype=torch.int32, device=device)
        bin_cursor = torch.empty(_MAX_MB_BINS, dtype=torch.int32, device=device)
        active_ctas = torch.empty(1, dtype=torch.int32, device=device)
        slot_to_row = torch.zeros(max_slots, dtype=torch.int32, device=device)
        row_to_slot = torch.empty(n, dtype=torch.int32, device=device)
        mb_cta = torch.empty(max_ctas, dtype=torch.int32, device=device)

        _bucket_hist_kernel[(triton.cdiv(n, 1024),)](codes, counts, n, block=1024, num_warps=4)
        _bucket_plan_kernel[(1,)](
            counts,
            bin_slot_base,
            bin_cursor,
            active_ctas,
            rows_per_cta=rows_per_cta,
            num_warps=2,
        )
        _bucket_scatter_kernel[(triton.cdiv(n, _BUCKET_SCATTER_BLOCK),)](
            codes,
            counts,
            bin_slot_base,
            bin_cursor,
            slot_to_row,
            row_to_slot,
            mb_cta,
            n,
            rows_per_cta=rows_per_cta,
            block=_BUCKET_SCATTER_BLOCK,
            num_warps=4,
        )

    return slot_to_row, row_to_slot, mb_cta, active_ctas, max_ctas


def _pack_w_pairs(
    w_norm_h: torch.Tensor,
    slot_to_row: torch.Tensor,
    active_ctas: torch.Tensor,
    *,
    pairs_per_cta: int,
    batch_pairs: int,
    slot_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``w_norm_h [N, T, 2]`` float16 into ``[T, batch_pairs]`` uint32 (``half2``) grids."""
    w_contig = w_norm_h.contiguous()
    if w_contig.data_ptr() % 4 != 0:
        w_contig = w_contig.clone()
    length = w_contig.shape[1]
    device = w_contig.device
    w_u32 = w_contig.view(torch.uint32)
    w0_packed = torch.empty((length, batch_pairs), dtype=torch.uint32, device=device)
    w1_packed = torch.empty((length, batch_pairs), dtype=torch.uint32, device=device)
    grid = (length, triton.cdiv(batch_pairs, _PACK_W_BLOCK))
    with device_context(device):
        _pack_w_pairs_kernel[grid](
            w_u32,
            slot_to_row,
            active_ctas,
            w0_packed,
            w1_packed,
            batch_pairs,
            length,
            slot_offset,
            pairs_per_cta=pairs_per_cta,
            block_p=_PACK_W_BLOCK,
            num_warps=4,
        )
    return w0_packed, w1_packed


def _launch_forward(
    w0_packed: torch.Tensor,
    w1_packed: torch.Tensor,
    mb_cta: torch.Tensor,
    active_ctas: torch.Tensor,
    start_pair: torch.Tensor,
    out_pair: torch.Tensor,
    bp_pair: torch.Tensor,
    ws: torch.Tensor | None,
    nb_ctas: int,
    nb_pairs: int,
    cta_offset: int,
    length: int,
    constrained: int,
    write_bp_from: int,
    *,
    state_bits: int,
    step_bits: int,
    threads: int,
    pairs_per_cta: int,
    cost_only: bool,
    has_warmup: bool,
    use_l2: bool,
    num_sms: int,
) -> None:
    kwargs = _compile_args(state_bits, step_bits, threads, pairs_per_cta, cost_only, has_warmup)
    with device_context(w0_packed.device):
        if use_l2:
            assert ws is not None
            grid = min(nb_ctas, num_sms)
            # Persistent L2 launches at most 1 CTA/SM, so give 512-thread CTAs the full 128-reg
            # budget to avoid 64-reg spills and hide L2 load latency.
            if threads <= 512:
                kwargs["maxnreg"] = min(255, 65536 // threads)
            _forward_l2_kernel[(grid,)](
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair, ws,
                nb_pairs, cta_offset, nb_ctas, grid, length, constrained, write_bp_from, **kwargs,
            )  # fmt: skip
        else:
            _forward_smem_kernel[(nb_ctas,)](
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair,
                nb_pairs, cta_offset, length, constrained, write_bp_from, **kwargs,
            )  # fmt: skip


def _run_cost_only(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    state_bits: int,
    step_bits: int,
    threads: int,
    pairs_per_cta: int,
    use_l2: bool,
) -> torch.Tensor:
    device = w_norm_h.device
    length = w_norm_h.shape[1]
    bp_dtype = _bp_dtype(_bp_bytes(step_bits))
    num_sms = _num_sms(_index(device))
    cap = 1 << (state_bits - step_bits)
    slot_to_row, row_to_slot, mb_cta, active_ctas, num_ctas = _bucket_pack_rows(
        scale_codes, 2 * pairs_per_cta
    )
    num_pairs = num_ctas * pairs_per_cta
    with device_context(device):
        w0_packed, w1_packed = _pack_w_pairs(
            w_norm_h,
            slot_to_row,
            active_ctas,
            pairs_per_cta=pairs_per_cta,
            batch_pairs=num_pairs,
            slot_offset=0,
        )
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
            w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair, ws,
            num_ctas, num_pairs, 0, length, 0, 0,
            state_bits=state_bits, step_bits=step_bits, threads=threads,
            pairs_per_cta=pairs_per_cta, cost_only=True, has_warmup=False,
            use_l2=use_l2, num_sms=num_sms,
        )  # fmt: skip
        return out_pair.view(torch.float16).view(-1)[row_to_slot]


def _run_walk(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None,
    state_bits: int,
    step_bits: int,
    threads: int,
    pairs_per_cta: int,
    use_l2: bool,
    write_bp_from: int,
    *,
    max_backpointer_bytes: int = _BACKPOINTER_BYTES,
) -> torch.Tensor:
    device = w_norm_h.device
    n, length, _ = w_norm_h.shape
    trace_steps = length - write_bp_from
    rows_per_cta = 2 * pairs_per_cta
    cap = 1 << (state_bits - step_bits)
    bp_bytes_per_pair = _bp_bytes(step_bits)
    bp_dtype = _bp_dtype(bp_bytes_per_pair)
    has_warmup = write_bp_from > 0
    num_sms = _num_sms(_index(device))
    slot_to_row, row_to_slot, mb_cta, active_ctas, total_ctas = _bucket_pack_rows(
        scale_codes, rows_per_cta
    )

    with device_context(device):
        wave_ctas = max(
            1,
            _wave_ctas_for_index(
                (state_bits, step_bits, threads, pairs_per_cta, False, has_warmup), _index(device)
            ),
        )
        max_bp_ctas = max(
            1, max_backpointer_bytes // (pairs_per_cta * trace_steps * cap * bp_bytes_per_pair)
        )
        waves = max(1, max_bp_ctas // wave_ctas)
        batch_ctas = min(total_ctas, waves * wave_ctas)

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
        overlap_c = None if overlap is None else overlap.contiguous()
        dummy_ov = torch.empty(1, dtype=torch.int64, device=device)
        states_t = torch.empty((trace_steps, n), dtype=torch.int64, device=device)

        for c0 in range(0, total_ctas, batch_ctas):
            c1 = min(total_ctas, c0 + batch_ctas)
            nb_ctas = c1 - c0
            nb_pairs = nb_ctas * pairs_per_cta
            nb_slots = nb_ctas * rows_per_cta
            slot_offset = c0 * rows_per_cta
            w0_packed, w1_packed = _pack_w_pairs(
                w_norm_h,
                slot_to_row,
                active_ctas,
                pairs_per_cta=pairs_per_cta,
                batch_pairs=nb_pairs,
                slot_offset=slot_offset,
            )
            if overlap_c is None:
                start_pair = torch.empty(1, dtype=torch.int32, device=device)
                constrained = 0
            else:
                s_slice = slot_to_row[slot_offset : slot_offset + nb_slots]
                ov_b = overlap_c[s_slice].to(torch.int32).view(nb_pairs, 2)
                start_pair = (ov_b[:, 0] | (ov_b[:, 1] << 16)).contiguous()
                constrained = 1
            out_pair = torch.empty(nb_pairs, dtype=torch.uint32, device=device)
            bp_pair = bp_storage[: trace_steps * nb_pairs * cap].view(trace_steps, nb_pairs, cap)
            _launch_forward(
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair,
                ws, nb_ctas, nb_pairs, c0, length, constrained, write_bp_from,
                state_bits=state_bits, step_bits=step_bits, threads=threads,
                pairs_per_cta=pairs_per_cta, cost_only=False, has_warmup=has_warmup,
                use_l2=use_l2, num_sms=num_sms,
            )  # fmt: skip
            _traceback_kernel[(triton.cdiv(n, _TRACEBACK_SEQUENCES),)](
                bp_pair,
                row_to_slot,
                out_pair,
                dummy_ov if overlap_c is None else overlap_c,
                states_t,
                n,
                nb_pairs,
                trace_steps,
                slot_offset,
                nb_slots,
                state_bits=state_bits,
                step_bits=step_bits,
                width=cap,
                bp_bytes=bp_bytes_per_pair,
                block=_TRACEBACK_SEQUENCES,
                has_overlap=overlap_c is not None,
                num_warps=2,
            )
        return states_t.T.contiguous()


def run_viterbi(
    state_bits: int,
    step_bits: int,
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None = None,
    *,
    cost_only: bool = False,
    write_bp_from: int = 0,
) -> torch.Tensor:
    """Run constant-stride FP16x2 V=2 Viterbi over ``w_norm_h [N, T, 2]`` and ``scale_codes [N]``.

    With ``cost_only=True``, returns minimum final costs ``[N]`` (float16) without writing
    backpointers. Otherwise traces back steps ``write_bp_from..T-1`` and returns ``state_bits``-bit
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

    threads, pairs_per_cta, use_l2 = _select_schedule(
        state_bits, step_bits, n, _num_sms(_index(device)), cost_only=cost_only
    )
    if cost_only:
        return _run_cost_only(
            w_norm_h, scale_codes, state_bits, step_bits, threads, pairs_per_cta, use_l2
        )
    return _run_walk(
        w_norm_h, scale_codes, overlap, state_bits, step_bits, threads, pairs_per_cta,
        use_l2, write_bp_from,
    )  # fmt: skip


__all__ = ["FP16_SCALE", "SHARED_NEED", "run_viterbi", "supports_device"]
