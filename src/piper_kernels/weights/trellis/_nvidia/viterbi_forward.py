"""FP16x2 unified SMEM & multi-step butterfly Viterbi search in Gluon for Trellis v4 (V=2, L=18).

One Gluon launch executes all ``T`` V=2 steps for a batch, packing two rows per 32-bit
word (``half2``) in registers, shared memory, and (for large state tables) global/L2
ping-pong workspace. Weights are pre-normalized once by the caller as
``(w / p2) * FP16_SCALE`` with shape ``[N, T, 2]``, and ``scale_codes`` holds the 6-bit
integer block scale ``m_b = code & 63`` (``[N]``). Every step decodes each state via the
parallel 24-bit multiplicative hash and exact ``Fix8+Rnd`` integer scaling
``q_i = (n_i * m_b + 128) >> 8`` into native ``half2`` values and evaluates
``(w0 - q0)^2 + (w1 - q1)^2`` without host-managed step loops.

One unified SMEM inner step covers the entire constant-stride ``k in [2..12]`` (1.0-6.0 bpw)
range using power-of-2 state-major ``[PHASES, TILE_CAP, PAIRS]`` storage for 128-bit
vectorized loads and stores and an ``i``-outer / ``p``-inner loop that amortizes each state
decode across 2 to 32 rows (``PAIRS in {1, 2, 4, 8, 16}``, chosen by batch size to avoid
wave-tail stalls):

- **Pure SMEM** (``CAP * PAIRS <= 8192``, i.e. ``<= 64 KiB``: ``L == 18, k >= 8``, coarse
  ``L in {10, 12}``, and small/medium batches on ``k in {5, 6, 7}``): two alternating
  ``[CAP, PAIRS]`` SMEM buffers with hoisted ``prevs`` reloads when ``SHIFT > 0`` and
  bit-exact 2-level chunked argmin on ``L == 18, k >= 9``.
- **Group-parallel SMEM butterfly** (``CAP * PAIRS > 8192``: large batches on
  ``L == 18, k in {2..7}``): batches ``GROUPS`` outer butterfly tiles simultaneously in
  ``<= 64 KiB`` SMEM (16 independent warp-local tiles with ``M = 1`` for ``k in {5, 6, 7}``;
  coalesced-gather multi-step tiles with ``M = 2`` for ``k == 4``, ``M = 3`` for ``k == 3``,
  and ``M = 4`` for ``k == 2``), touching the persistent global/L2 ``[GRID, 2, CAP, PAIRS]``
  ping-pong buffer once per ``M`` steps and storing backpointers in tile-contiguous order
  (2-bit packed for ``k == 2``).
"""

# Gluon's frontend has no starred unpacking, so per-pair tuples grow by concatenation.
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
from piper_kernels._triton.targets import (
    NVIDIA_CTA_RESERVED_SMEM_BYTES,
    NVIDIA_WARP_REG_ALLOC_GRANULARITY,
    WARP_SIZE,
    AcceleratorTarget,
    device_multiprocessor_count,
    nvidia_single_cta_maxnreg,
)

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
SHARED_NEED = 64 * 1024
"""Opt-in shared memory per CTA of the largest kernel (64 KiB; reduction reuses inactive SMEM)."""

_IDENTITY = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

_MIN_TRITON = (3, 9)
_TRITON_VERSION = triton_version()
_BACKPOINTER_BYTES = 1 << 32
_TRACEBACK_SEQUENCES = 64
_SMEM_MAX_CAP_PAIRS = (64 * 1024) // 8  # 8192: 2 phases * CAP * PAIRS * 4B <= 64 KiB.
_MAX_MB_BINS = 64
_MAX_MB_BINS_TL = tl.constexpr(_MAX_MB_BINS)
_BLOCK_SCALE_MASK_TL = tl.constexpr(BLOCK_SCALE_MASK)
_BUCKET_SCATTER_BLOCK = 256
_PACK_W_BLOCK = 128


@gluon.constexpr_function
def _butterfly_steps(state_bits: int, step_bits: int, pairs: int) -> int:
    """Steps fused inside SMEM per outer butterfly tile (0 = pure SMEM, no global ping-pong)."""
    out_bits = state_bits - step_bits
    if ((1 << out_bits) * pairs) <= _SMEM_MAX_CAP_PAIRS:
        return 0
    if step_bits >= 5:
        return 1
    m = (8 + step_bits - 1) // step_bits
    while m * step_bits >= out_bits or ((1 << (m * step_bits)) * pairs) > _SMEM_MAX_CAP_PAIRS:
        m -= 1
    return m if m >= 1 else 1


@gluon.constexpr_function
def _butterfly_groups(
    state_bits: int, step_bits: int, m_steps: int, pairs: int, threads: int
) -> int:
    """Power-of-2 concurrent outer butterfly tiles processed per CTA inside 64 KiB SMEM."""
    if m_steps == 0:
        return 1
    out_bits = state_bits - step_bits
    tile_bits = m_steps * step_bits
    smem_phases = 1 if m_steps == 1 else 2
    max_smem_g = (2 * _SMEM_MAX_CAP_PAIRS) // (smem_phases * (1 << tile_bits) * pairs)
    max_warps = threads // 32
    max_outer = 1 << (out_bits - tile_bits)
    limit = min(max_smem_g, max_warps, max_outer)
    return 1 << (limit.bit_length() - 1)


@gluon.constexpr_function
def _geometry(state_bits: int, step_bits: int) -> tuple[int, int]:
    """Large-batch ``(threads, max_pairs_per_cta)`` for ``(L, K)`` (power-of-2 pairs)."""
    cap_bits = state_bits - step_bits
    if cap_bits >= 15:
        return (512, 4)
    if cap_bits >= 11:
        return (512, 8)
    if cap_bits == 10:
        return (256, 8)
    if cap_bits >= 8:
        return (256, 16)
    if cap_bits == 7 or (cap_bits == 6 and step_bits >= 10):
        return (128, 16)
    return (32 if cap_bits == 0 else 64, 16)


def _threads_for_schedule(state_bits: int, step_bits: int, pairs: int) -> int:
    """Zero-spill CTA thread count for ``(L, K, pairs)``."""
    if _butterfly_steps(state_bits, step_bits, pairs) > 0:
        return 512
    if state_bits != 18 or pairs >= 8:
        return _geometry(state_bits, step_bits)[0]
    if pairs == 4 and step_bits >= 9:
        return 512
    return 1024


def _select_schedule(
    state_bits: int,
    step_bits: int,
    num_rows: int,
    num_sms: int,
    *,
    cost_only: bool = False,
) -> tuple[int, int, int]:
    """Choose ``(threads, pairs_per_cta, m_steps)`` balancing decode reuse against SM occupancy."""
    max_pairs = _geometry(state_bits, step_bits)[1]
    min_waves = 2 if _butterfly_steps(state_bits, step_bits, max_pairs) > 0 else 3
    if state_bits == 18 and not cost_only and num_rows <= 2 * max(1, num_sms - 16):
        # Leave small headroom for m_b-bucket rounding so 1-wave small/medium batches stay 1-wave.
        pairs = 1
    elif state_bits == 18 and not cost_only and num_rows <= 4 * max(1, num_sms - 12):
        pairs = 2
    elif max_pairs > 4 and num_rows >= 2 * max_pairs * min_waves * num_sms:
        pairs = max_pairs
    else:
        pairs = min(4, max_pairs)
    threads = _threads_for_schedule(state_bits, step_bits, pairs)
    return threads, pairs, _butterfly_steps(state_bits, step_bits, pairs)


@gluon.constexpr_function
def _smem_2level_chunk(state_bits: int, step_bits: int, pairs: int, min_only: bool) -> int:
    """Chunk size for bit-exact 2-level SMEM argmin (0 = direct 1-level update)."""
    if min_only or state_bits != 18 or step_bits < 9:
        return 0
    if step_bits == 9:
        return 4
    if step_bits == 10:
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
def _thread_layout(threads: int):
    return gl.BlockedLayout([1], [32], [threads // 32], [0])


@gluon.constexpr_function
def _pingpong_parts(threads: int, tile_bits: int) -> int:
    """Smallest power-of-2 warp-local ``PARTS`` (1..32) so ``threads // PARTS <= 2^tile_bits``."""
    min_parts = threads >> tile_bits
    return min_parts if min_parts > 1 else 1


@gluon.constexpr_function
def _bit_length_minus_1(x: int) -> int:
    return x.bit_length() - 1


@gluon.constexpr_function
def _bp_bytes(step_bits: int) -> int:
    """Stored backpointer element width in bytes: 1 (2b/4b per row), 2 (8b), or 4 (16b)."""
    if step_bits <= 4:
        return 1
    if step_bits <= 8:
        return 2
    return 4


@gluon.constexpr_function
def _bp_pack2(step_bits: int) -> bool:
    """Whether ``step_bits == 2`` packs 2 adjacent states (4 x 2-bit BPs) into each uint8."""
    return step_bits == 2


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
    """Deterministic smallest-uint16-index FP16x2 min+argmin merge (full 0..65535 range)."""
    if mask_val > 0:
        fetch = (
            f"shfl.sync.bfly.b32 ob, $2, {mask_val}, 31, 0xffffffff; "
            f"shfl.sync.bfly.b32 oa, $3, {mask_val}, 31, 0xffffffff; "
        )
        decl = ".reg .b32 ob, oa, "
        b0, a0, b1, a1 = "$2", "$3", "ob", "oa"
    else:
        fetch = ""
        decl = ".reg .b32 "
        b0, a0, b1, a1 = "$2", "$4", "$3", "$5"
    return (
        f"{{ {decl}p_lt, p_eq, p_a, p; .reg .u32 lo0, lo1, hi0, hi1, plo, phi; {fetch}"
        f"set.lt.u32.f16x2 p_lt, {b1}, {b0}; "
        f"set.eq.u32.f16x2 p_eq, {b1}, {b0}; "
        f"and.b32 lo0, {a0}, 0xffff; and.b32 lo1, {a1}, 0xffff; "
        f"shr.u32 hi0, {a0}, 16; shr.u32 hi1, {a1}, 16; "
        "set.lt.u32.u32 plo, lo1, lo0; "
        "set.lt.u32.u32 phi, hi1, hi0; "
        "prmt.b32 p_a, plo, phi, 0x5410; "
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
def _thread_index(threads: gl.constexpr):
    """Read ``%tid.x`` inside each step so LLVM keeps address registers local."""
    tid = gl.inline_asm(
        "mov.u32 $0, %tid.x;",
        ("=r",),
        [],
        gl.distributed_type(gl.int32, [threads], _thread_layout(threads)),
        is_pure=False,
    )
    return tid & (threads - 1)


@gluon.jit
def _shared_address(buffer):
    return gl.inline_asm("mov.u32 $0, $1;", ("=r", "r"), [buffer], gl.int32, is_pure=False)


@gluon.jit
def _warp_sync():
    gl.inline_asm("bar.warp.sync 0xffffffff;", "", [], (), is_pure=False)


@gluon.constexpr_function
def _ld_vec_spec(n: int, offset: int, shared: bool, streaming: bool = False) -> tuple[str, str]:
    op = "ld.shared" if shared else ("ld.global.cs" if streaming else "ld.global.ca")
    ptr_c = "r" if shared else "l"
    if n == 1:
        return f"{op}.u32 $0, [$1+{offset}];", f"=r,{ptr_c}"
    if n == 2:
        return f"{op}.v2.u32 {{$0, $1}}, [$2+{offset}];", f"=r,=r,{ptr_c}"
    return f"{op}.v4.u32 {{$0, $1, $2, $3}}, [$4+{offset}];", f"=r,=r,=r,=r,{ptr_c}"


@gluon.constexpr_function
def _st_vec_asm(
    n: int, offset: int, shared: bool, predicated: bool, streaming: bool = False
) -> str:
    op = "st.shared" if shared else ("st.global.cs" if streaming else "st.global.wb")
    vec = ".u32" if n == 1 else f".v{n}.u32"
    rhs = "$1" if n == 1 else "{" + ", ".join(f"${i + 1}" for i in range(n)) + "}"
    inst = f"{op}{vec} [$0+{offset}], {rhs};"
    return f"{{ .reg .pred p; setp.ne.b32 p, ${n + 1}, 0; @p {inst} }}" if predicated else inst


@gluon.constexpr_function
def _st_vec_cons(n: int, shared: bool, predicated: bool) -> tuple[str, ...]:
    return ("r" if shared else "l", *(("r",) * (n + (1 if predicated else 0))))


@gluon.jit
def _load_u32_vec(
    addr,
    n: gl.constexpr,
    offset: gl.constexpr,
    shared: gl.constexpr,
    streaming: gl.constexpr = False,
):
    asm: gl.constexpr = _ld_vec_spec(n, offset, shared, streaming)[0]
    cons: gl.constexpr = _ld_vec_spec(n, offset, shared, streaming)[1]
    if n == 1:
        return (
            gl.inline_asm_elementwise(asm, cons, [addr], dtype=gl.uint32, is_pure=False, pack=1),
        )
    elif n == 2:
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
    addr, vals, start: gl.constexpr, n: gl.constexpr, offset: gl.constexpr,
    shared: gl.constexpr, keep, predicated: gl.constexpr, streaming: gl.constexpr = False,
):  # fmt: skip
    asm: gl.constexpr = _st_vec_asm(n, offset, shared, predicated, streaming)
    cons: gl.constexpr = _st_vec_cons(n, shared, predicated)
    if n == 1:
        args = [addr, vals[start], keep] if predicated else [addr, vals[start]]
    elif n == 2:
        args = (
            [addr, vals[start], vals[start + 1], keep]
            if predicated
            else [addr, vals[start], vals[start + 1]]
        )
    else:
        args = (
            [addr, vals[start], vals[start + 1], vals[start + 2], vals[start + 3], keep]
            if predicated
            else [addr, vals[start], vals[start + 1], vals[start + 2], vals[start + 3]]
        )
    gl.inline_asm(asm, cons, args, (), is_pure=False)


@gluon.jit
def _load_pairs(
    base, idx, pairs: gl.constexpr, shared: gl.constexpr, streaming: gl.constexpr = False
):
    ptr = (base + idx * (pairs * 4)) if shared else (base + idx.to(gl.int64) * pairs)
    if pairs < 4:
        return _load_u32_vec(ptr, pairs, 0, shared, streaming)
    else:
        vals = ()
        for g in gl.static_range(pairs // 4):
            vals = vals + _load_u32_vec(ptr, 4, g * 16, shared, streaming)
        return vals


@gluon.jit
def _store_pairs(
    base, idx, vals, pairs: gl.constexpr, shared: gl.constexpr,
    keep=0, predicated: gl.constexpr = False, streaming: gl.constexpr = False,
):  # fmt: skip
    ptr = (base + idx * (pairs * 4)) if shared else (base + idx.to(gl.int64) * pairs)
    if pairs < 4:
        _store_u32_vec(ptr, vals, 0, pairs, 0, shared, keep, predicated, streaming)
    else:
        for g in gl.static_range(pairs // 4):
            _store_u32_vec(ptr, vals, 4 * g, 4, g * 16, shared, keep, predicated, streaming)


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
def _pack_bp(arg, bp_bytes: gl.constexpr):
    if bp_bytes == 1:
        return ((arg & 0xF) | ((arg >> 12) & 0xF0)).to(gl.uint8)
    elif bp_bytes == 2:
        return ((arg & 0xFF) | ((arg >> 8) & 0xFF00)).to(gl.uint16)
    else:
        return arg


@gluon.jit
def _pack_bp_2states(arg):
    """Pack 2-bit pair BPs from adjacent lanes ``(2k, 2k+1)`` into 1 uint8 on lane ``2k``."""
    nib = (arg & 0x3) | ((arg >> 14) & 0xC)
    packed = gl.inline_asm_elementwise(
        "{ .reg .u32 peer; "
        "shfl.sync.bfly.b32 peer, $1, 1, 31, 0xffffffff; "
        "shl.b32 peer, peer, 4; "
        "or.b32 $0, $1, peer; }",
        "=r,r",
        [nib],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )
    return packed.to(gl.uint8)


@gluon.jit
def _v2_update_one(
    w0, w1, q0, q1, prev, best, arg, cand_a_h2, zero_u32,
    min_only: gl.constexpr, const_i: gl.constexpr,
):  # fmt: skip
    """Single-pair V=2 FMA update: ``CONST_I == 0`` first, ``> 0`` const argmin, ``< 0`` dyn."""
    if const_i == 0:
        b = gl.inline_asm_elementwise(
            _h2_v2_asm("first"),
            "=r,r,r,r,r,r",
            [w0, w1, q0, q1, prev],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        return b, zero_u32
    elif min_only:
        b = gl.inline_asm_elementwise(
            _h2_v2_asm("min"),
            "=r,r,r,r,r,r,r",
            [w0, w1, q0, q1, prev, best],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
        return b, zero_u32
    elif const_i > 0:
        return gl.inline_asm_elementwise(
            _h2_v2_asm("const", const_i),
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
    pairs: gl.constexpr, min_only: gl.constexpr, const_i: gl.constexpr,
):  # fmt: skip
    new_bests = ()
    new_args = ()
    for p in gl.static_range(pairs):
        b_in = zero_u32 if const_i == 0 else bests[p]
        a_in = zero_u32 if (const_i == 0 or min_only) else args[p]
        bp_cur, ap_cur = _v2_update_one(
            w0p[p], w1p[p], q0, q1, prevs[p], b_in, a_in, cand_a_h2, zero_u32, min_only, const_i
        )
        new_bests = new_bests + (bp_cur,)  # noqa: RUF005
        new_args = new_args + (ap_cur,)  # noqa: RUF005
    return new_bests, new_args


@gluon.jit
def _reduce_parts_bfly(best, arg, parts: gl.constexpr, min_only: gl.constexpr):
    """Warp-local butterfly reduction over ``PARTS`` contiguous lanes (``PARTS <= 32``)."""
    if min_only:
        for sh in gl.static_range(_bit_length_minus_1(parts)):
            best = gl.inline_asm_elementwise(
                _merge_shfl_cost_asm(1 << sh),
                "=r,r",
                [best],
                dtype=gl.uint32,
                is_pure=False,
                pack=1,
            )
        return best, arg
    for sh in gl.static_range(_bit_length_minus_1(parts)):
        best, arg = gl.inline_asm_elementwise(
            _tiebreak_merge_asm(1 << sh),
            "=r,=r,r,r",
            [best, arg],
            dtype=(gl.uint32, gl.uint32),
            is_pure=False,
            pack=1,
        )
    return best, arg


@gluon.jit
def _merge_h2_candidates(b0, b1, a0, a1, cost_only: gl.constexpr):
    if cost_only:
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
def _smem_prev_idx(a, j, shift: gl.constexpr, tile_bits: gl.constexpr, step_bits: gl.constexpr):
    a_i32 = a.to(gl.int32) if isinstance(a, gl.tensor) else a
    if shift >= 1:
        return a_i32 >> shift
    return (a_i32 << (tile_bits - step_bits)) | (j >> step_bits)


@gluon.jit
def _refine_smem_chunk(
    in_addr, j, j_u32, w0, w1, win_a_p, mb_x4, zero_u32,
    p_idx: gl.constexpr, pairs: gl.constexpr, shift: gl.constexpr, out_bits: gl.constexpr,
    step_bits: gl.constexpr, chunk: gl.constexpr, reload_p: gl.constexpr,
):  # fmt: skip
    """Pass 2 of 2-level SMEM argmin: recover exact winning offset inside ``win_a_p``'s chunk."""
    lo_base = win_a_p & 0xFFFF
    hi_base = win_a_p >> 16
    s_lo0 = (lo_base << out_bits) | j_u32
    s_hi0 = (hi_base << out_bits) | j_u32
    p_base_addr = in_addr + p_idx * 4
    p_stride: gl.constexpr = pairs * 4
    b_loc = zero_u32
    a_loc = zero_u32
    for grp in gl.static_range(chunk // reload_p):
        idx_l = _smem_prev_idx(lo_base + (grp * reload_p), j, shift, out_bits, step_bits)
        idx_h = _smem_prev_idx(hi_base + (grp * reload_p), j, shift, out_bits, step_bits)
        pl = _load_u32_vec(p_base_addr + idx_l * p_stride, 1, 0, True)[0]
        ph = _load_u32_vec(p_base_addr + idx_h * p_stride, 1, 0, True)[0]
        pv = (pl & 0xFFFF) | (ph & 0xFFFF0000)
        for sub in gl.static_range(reload_p):
            q0, q1 = _decode_v2_two_h2(
                s_lo0 + ((grp * reload_p + sub) << out_bits),
                s_hi0 + ((grp * reload_p + sub) << out_bits),
                mb_x4,
            )
            b_loc, a_loc = _v2_update_one(
                w0, w1, q0, q1, pv, b_loc, a_loc, zero_u32, zero_u32, False, grp * reload_p + sub
            )
    return win_a_p + a_loc


@gluon.jit
def _step_smem_tile(
    t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
    state_bits: gl.constexpr, tile_bits: gl.constexpr, outer_bits: gl.constexpr,
    threads: gl.constexpr, groups: gl.constexpr, pairs: gl.constexpr, step_bits: gl.constexpr,
    min_only: gl.constexpr, bp_bytes: gl.constexpr, bp_pack2: gl.constexpr,
    write_global: gl.constexpr, streaming: gl.constexpr,
):  # fmt: skip
    """Unified SMEM step for both pure SMEM (``GROUPS == 1``) and group-parallel butterfly tiles."""
    gl.static_assert((state_bits & 1) == 0)
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    bp_width: gl.constexpr = (cap >> 1) if bp_pack2 else cap
    grp_threads: gl.constexpr = threads // groups
    parts: gl.constexpr = _pingpong_parts(grp_threads, tile_bits)
    gl.static_assert(parts <= 32)
    part_bits: gl.constexpr = _bit_length_minus_1(parts)
    num_lanes: gl.constexpr = grp_threads // parts
    outputs: gl.constexpr = (1 << tile_bits) // num_lanes
    two_level: gl.constexpr = _smem_2level_chunk(state_bits, step_bits, pairs, min_only)
    max_a_per_part: gl.constexpr = (1 << step_bits) // parts
    chunk: gl.constexpr = (
        two_level if two_level > 0 else (8 if max_a_per_part >= 8 else max_a_per_part)
    )
    a_stride: gl.constexpr = parts * chunk
    gl.static_assert((1 << step_bits) >= a_stride)
    a_iters: gl.constexpr = (1 << step_bits) // a_stride
    shift: gl.constexpr = step_bits - tile_bits
    reload_p: gl.constexpr = _prev_reload_period(shift, chunk)
    tile_layout: gl.constexpr = _thread_layout(threads)

    tid = _thread_index(threads)
    ltid = tid if groups == 1 else (tid & (grp_threads - 1))
    part = ltid & (parts - 1)
    idx = ltid >> part_bits
    is_owner = (part == 0).to(gl.int32)
    is_even_lane = (tid & 1) == 0

    w0p = ()
    w1p = ()
    cta_pair0 = cta * pairs
    bp_t_base = ((t - write_bp_from) * num_pairs + cta_pair0).to(gl.int64)
    for p in gl.static_range(pairs):
        w_off = t * num_pairs + cta_pair0 + p
        w0p = w0p + (gl.load(w0_pair_ptr + w_off),)  # noqa: RUF005
        w1p = w1p + (gl.load(w1_pair_ptr + w_off),)  # noqa: RUF005

    inf_h2 = gl.full([threads], 0x7C007C00, gl.uint32, tile_layout)
    zero_u32 = gl.full([threads], 0, gl.uint32, tile_layout)
    if outer_bits > 0:
        j_hi_u32 = j_hi.to(gl.uint32)
        c_bits_u32 = c_bits.to(gl.uint32)
        low_mask = (gl.full((), 1, gl.uint32) << c_bits_u32) - 1
        hi_shift = (outer_bits + c_bits).to(gl.uint32)
        bp_group_base = j_hi.to(gl.int32) << tile_bits
    else:
        j_hi_u32 = 0
        c_bits_u32 = 0
        low_mask = 0
        hi_shift = 0
        bp_group_base = 0

    for e in range(outputs):
        j = e * num_lanes + idx
        j_u32 = j.to(gl.uint32)
        if outer_bits > 0:
            low_c = j_u32 & low_mask
            high_a = j_u32 >> c_bits_u32
            j_actual = (high_a << hi_shift) | (j_hi_u32 << c_bits_u32) | low_c
            bp_idx = bp_group_base + j
        else:
            j_actual = j_u32
            bp_idx = j

        bests = ()
        args = ()
        for _ in gl.static_range(pairs):
            bests = bests + (inf_h2,)  # noqa: RUF005
            args = args + (zero_u32,)  # noqa: RUF005
        for a_it in range(a_iters):
            a_base = (a_it * a_stride + part * chunk).to(gl.uint32)
            s_base = (a_base << out_bits) | j_actual
            cb = bests
            ca = args
            for grp in gl.static_range(chunk // reload_p):
                p_idx = _smem_prev_idx(a_base + (grp * reload_p), j, shift, tile_bits, step_bits)
                prevs = _load_pairs(in_addr, p_idx, pairs, True)
                for sub in gl.static_range(reload_p):
                    q0, q1 = _decode_v2_h2(s_base + ((grp * reload_p + sub) << out_bits), mb_x4)
                    cand_a = a_base + (grp * reload_p + sub)
                    cb, ca = _update_v2_pairs(
                        w0p, w1p, q0, q1, prevs, cb, ca, cand_a | (cand_a << 16), zero_u32,
                        pairs, True if two_level > 0 else min_only,
                        0 if (two_level > 0 and grp == 0 and sub == 0) else -1,
                    )  # fmt: skip
            if two_level > 0:
                a_base_h2 = a_base | (a_base << 16)
                new_bests = ()
                new_args = ()
                for p in gl.static_range(pairs):
                    b_cur, wa_cur = _merge_chunk_min(bests[p], cb[p], args[p], a_base_h2)
                    new_bests = new_bests + (b_cur,)  # noqa: RUF005
                    new_args = new_args + (wa_cur,)  # noqa: RUF005
                bests = new_bests
                args = new_args
            else:
                bests = cb
                args = ca

        out_u = ()
        for p in gl.static_range(pairs):
            arg_p = (
                _refine_smem_chunk(
                    in_addr,
                    j,
                    j_u32,
                    w0p[p],
                    w1p[p],
                    args[p],
                    mb_x4,
                    zero_u32,
                    p,
                    pairs,
                    shift,
                    out_bits,
                    step_bits,
                    chunk,
                    reload_p,
                )
                if two_level > 0
                else args[p]
            )
            best, arg = _reduce_parts_bfly(bests[p], arg_p, parts, min_only)
            out_u = out_u + (best,)  # noqa: RUF005
            if not min_only:
                bp_p_ptr = bp_pair_ptr + (bp_t_base + p) * bp_width
                if bp_pack2:
                    gl.store(
                        bp_p_ptr + (bp_idx >> 1),
                        _pack_bp_2states(arg),
                        mask=is_even_lane,
                        eviction_policy="evict_first",
                    )
                elif parts == 1:
                    gl.store(
                        bp_p_ptr + bp_idx,
                        _pack_bp(arg, bp_bytes),
                        eviction_policy="evict_first",
                    )
                else:
                    gl.store(
                        bp_p_ptr + bp_idx,
                        _pack_bp(arg, bp_bytes),
                        mask=part == 0,
                        eviction_policy="evict_first",
                    )

        if write_global:
            _store_pairs(out_g_ptr, j_actual, out_u, pairs, False, is_owner, parts != 1, streaming)
        else:
            _store_pairs(out_addr, j, out_u, pairs, True, is_owner, parts != 1)


@gluon.jit
def _dispatch_step(
    t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
    w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
    state_bits: gl.constexpr, tile_bits: gl.constexpr, outer_bits: gl.constexpr,
    threads: gl.constexpr, groups: gl.constexpr, pairs: gl.constexpr, step_bits: gl.constexpr,
    cost_only: gl.constexpr, has_warmup: gl.constexpr, bp_bytes: gl.constexpr,
    bp_pack2: gl.constexpr, write_global: gl.constexpr, streaming: gl.constexpr,
):  # fmt: skip
    """Dispatch one ``_step_smem_tile``, suppressing BP writes during warmup steps."""
    if has_warmup and (t < write_bp_from):
        _step_smem_tile(
            t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
            True, bp_bytes, bp_pack2, write_global, streaming,
        )  # fmt: skip
    else:
        _step_smem_tile(
            t, in_addr, out_addr, out_g_ptr, j_hi, c_bits, cta, mb_x4,
            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
            cost_only, bp_bytes, bp_pack2, write_global, streaming,
        )  # fmt: skip


@gluon.jit
def _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs: gl.constexpr):
    vals = ()
    for p in gl.static_range(pairs):
        lo = gl.where((v == s0s[p]) | (constrained == 0), zero_u32, h_inf_lo)
        hi = gl.where((v == s1s[p]) | (constrained == 0), zero_u32, h_inf_hi)
        vals = vals + (lo | hi,)  # noqa: RUF005
    return vals


@gluon.jit
def _init_costs(
    buf_base, cta, start_pair_ptr, constrained, zero_dyn,
    threads: gl.constexpr, pairs: gl.constexpr, width0: gl.constexpr, shared: gl.constexpr,
):  # fmt: skip
    """Initialize phase-0 path costs (0 everywhere if unconstrained, else 0 at start state)."""
    tile_layout: gl.constexpr = _thread_layout(threads)
    size: gl.constexpr = 1 << width0
    tid = gl.arange(0, threads, tile_layout)
    zero_u32 = gl.full([threads], 0, gl.uint32, tile_layout)
    h_inf_lo = gl.full([threads], 0x00007C00, gl.uint32, tile_layout)
    h_inf_hi = gl.full([threads], 0x7C000000, gl.uint32, tile_layout)
    cta_pair0 = cta * pairs
    s0s = ()
    s1s = ()
    for p in gl.static_range(pairs):
        sp = gl.load(start_pair_ptr + cta_pair0 + p, mask=constrained != 0, other=0)
        s0s = s0s + ((sp & 0xFFFF).to(gl.int32),)  # noqa: RUF005
        s1s = s1s + (((sp >> 16) & 0xFFFF).to(gl.int32),)  # noqa: RUF005

    if size >= threads:
        for i in range(zero_dyn + (size // threads)):
            v = i * threads + tid
            vals = _init_cost_vals(v, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs)
            _store_pairs(buf_base, v, vals, pairs, shared)
    else:
        keep = (tid < size).to(gl.int32)
        vals = _init_cost_vals(tid, s0s, s1s, constrained, zero_u32, h_inf_lo, h_inf_hi, pairs)
        _store_pairs(buf_base, tid, vals, pairs, shared, keep, True)


@gluon.jit
def _load_one_pair(p_base, idx, pairs: gl.constexpr, shared: gl.constexpr):
    ptr = (p_base + idx * (pairs * 4)) if shared else (p_base + idx.to(gl.int64) * pairs)
    return _load_u32_vec(ptr, 1, 0, shared)[0]


@gluon.jit
def _reduce_final_min(
    buf_base, red_addr, cta, out_ptr, zero_dyn,
    threads: gl.constexpr, pairs: gl.constexpr, width0: gl.constexpr,
    cost_only: gl.constexpr, shared: gl.constexpr,
):  # fmt: skip
    """Final min/argmin reduction across ``[CAP, PAIRS]`` in SMEM or global workspace."""
    tile_layout: gl.constexpr = _thread_layout(threads)
    num_warps: gl.constexpr = threads // 32
    size: gl.constexpr = 1 << width0
    tid = _thread_index(threads)
    lane = tid & 31
    warp = tid >> 5
    is_lane0 = (lane == 0).to(gl.int32)
    z_i32 = gl.zeros_like(tid)
    w_slot = lane & (num_warps - 1)
    inf_h2 = gl.full([threads], 0x7C007C00, gl.uint32, tile_layout)
    cta_pair0 = cta * pairs

    for p in range(zero_dyn + pairs):
        p_base = (buf_base + p * 4) if shared else (buf_base + p)
        if size >= threads:
            best = _load_one_pair(p_base, tid, pairs, shared)
            arg = (tid | (tid << 16)).to(gl.uint32)
            for i in range(1, zero_dyn + (size // threads)):
                v = i * threads + tid
                val = _load_one_pair(p_base, v, pairs, shared)
                best, arg = _merge_h2_candidates(
                    best, val, arg, (v | (v << 16)).to(gl.uint32), cost_only
                )
        else:
            safe_tid = gl.where(tid < size, tid, 0)
            best = gl.where(tid < size, _load_one_pair(p_base, safe_tid, pairs, shared), inf_h2)
            arg = (safe_tid | (safe_tid << 16)).to(gl.uint32)
        if size > 1:
            best, arg = _reduce_parts_bfly(best, arg, 32, cost_only)
        if num_warps > 1:
            _store_u32_vec(red_addr + warp * 4, (best,), 0, 1, 0, True, is_lane0, True)
            if not cost_only:
                _store_u32_vec(
                    red_addr + (num_warps + warp) * 4, (arg,), 0, 1, 0, True, is_lane0, True
                )
            gl.barrier()
            wb = _load_u32_vec(red_addr + w_slot * 4, 1, 0, True)[0]
            wa = (
                _load_u32_vec(red_addr + (num_warps + w_slot) * 4, 1, 0, True)[0]
                if not cost_only
                else wb
            )
            wb, wa = _reduce_parts_bfly(wb, wa, num_warps, cost_only)
            res = wb if cost_only else wa
        else:
            res = best if cost_only else arg
        gl.store(out_ptr + cta_pair0 + p + z_i32, res, mask=tid == 0)
        if num_warps > 1:
            gl.barrier()


@gluon.jit(do_not_specialize=["num_pairs", "cta_offset", "length", "constrained", "write_bp_from"])
def trellis_viterbi_forward_smem_nvidia_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    num_pairs, cta_offset, length, constrained, write_bp_from,
    state_bits: gl.constexpr, step_bits: gl.constexpr, threads: gl.constexpr, pairs: gl.constexpr,
    cost_only: gl.constexpr, has_warmup: gl.constexpr,
) -> None:  # fmt: skip
    """Pure SMEM ping-pong forward whenever two ``[CAP, PAIRS]`` phases fit inside 64 KiB SMEM."""
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    num_warps: gl.constexpr = threads // 32
    bp_bytes: gl.constexpr = _bp_bytes(step_bits)
    bp_pack2: gl.constexpr = _bp_pack2(step_bits)
    gl.static_assert(num_warps == 1 or (cap * pairs) >= (2 * num_warps))

    smem = gl.allocate_shared_memory(gl.uint32, [2 * cap * pairs], _IDENTITY)

    cta = gl.program_id(0)
    active_ctas = gl.load(active_ctas_ptr)
    if cta_offset + cta < active_ctas:
        smem_addr = _shared_address(smem)
        zero_dyn = length & 0

        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_costs(
            smem_addr, cta, start_pair_ptr, constrained, zero_dyn, threads, pairs, out_bits, True
        )
        gl.barrier()

        for t in range(length):
            in_phase = t & 1
            in_addr = smem_addr + in_phase * (cap * pairs * 4)
            out_addr = smem_addr + (in_phase ^ 1) * (cap * pairs * 4)
            _dispatch_step(
                t, in_addr, out_addr, out_ptr, 0, step_bits, cta, mb_x4,
                w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                state_bits, out_bits, 0, threads, 1, pairs, step_bits,
                cost_only, has_warmup, bp_bytes, bp_pack2, False, False,
            )  # fmt: skip
            gl.barrier()

        if cost_only or (constrained == 0):
            final_phase = length & 1
            final_addr = smem_addr + final_phase * (cap * pairs * 4)
            red_addr = smem_addr + (final_phase ^ 1) * (cap * pairs * 4)
            _reduce_final_min(
                final_addr, red_addr, cta, out_ptr, zero_dyn,
                threads, pairs, out_bits, cost_only, True,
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
def trellis_viterbi_forward_butterfly_nvidia_kernel(
    w0_pair_ptr, w1_pair_ptr, mb_cta_ptr, active_ctas_ptr, start_pair_ptr, out_ptr, bp_pair_ptr,
    ws_ptr, num_pairs, cta_offset, total_ctas, grid_size, length, constrained, write_bp_from,
    state_bits: gl.constexpr, step_bits: gl.constexpr, m_steps: gl.constexpr, threads: gl.constexpr,
    pairs: gl.constexpr, cost_only: gl.constexpr, has_warmup: gl.constexpr,
) -> None:  # fmt: skip
    """Persistent group-parallel SMEM butterfly forward when ``CAP * PAIRS`` exceeds 64 KiB."""
    out_bits: gl.constexpr = state_bits - step_bits
    cap: gl.constexpr = 1 << out_bits
    tile_bits: gl.constexpr = m_steps * step_bits
    tile_cap: gl.constexpr = 1 << tile_bits
    outer_bits: gl.constexpr = out_bits - tile_bits
    num_outer: gl.constexpr = 1 << outer_bits
    groups: gl.constexpr = _butterfly_groups(state_bits, step_bits, m_steps, pairs, threads)
    grp_threads: gl.constexpr = threads // groups
    grp_bits: gl.constexpr = _bit_length_minus_1(grp_threads)
    groups_bits: gl.constexpr = _bit_length_minus_1(groups)
    num_warps: gl.constexpr = threads // 32
    warp_local: gl.constexpr = grp_threads == 32
    coalesced_gather: gl.constexpr = m_steps > 1
    streaming: gl.constexpr = out_bits >= 15
    smem_phases: gl.constexpr = 1 if m_steps == 1 else 2
    bp_bytes: gl.constexpr = _bp_bytes(step_bits)
    bp_pack2: gl.constexpr = _bp_pack2(step_bits)
    g_iters: gl.constexpr = num_outer // groups
    gl.static_assert(tile_cap >= grp_threads)
    gl.static_assert((groups * smem_phases * tile_cap * pairs) >= (2 * num_warps))

    smem = gl.allocate_shared_memory(
        gl.uint32, [groups * smem_phases * tile_cap * pairs], _IDENTITY
    )
    smem_base = _shared_address(smem)

    pid = gl.program_id(0)
    ws_cta = ws_ptr + pid.to(gl.int64) * (2 * cap * pairs)
    active_ctas = gl.load(active_ctas_ptr)
    rem_ctas = active_ctas - cta_offset
    batch_active = gl.minimum(total_ctas, gl.where(rem_ctas > 0, rem_ctas, 0))

    zero_dyn = length & 0
    cta = pid
    while cta < batch_active:
        mb_u32 = gl.load(mb_cta_ptr + cta_offset + cta).to(gl.uint32)
        mb_x4 = mb_u32 | (mb_u32 << 8) | (mb_u32 << 16) | (mb_u32 << 24)

        _init_costs(
            ws_cta, cta, start_pair_ptr, constrained, zero_dyn, threads, pairs, out_bits, False
        )
        gl.barrier()

        g_phase = zero_dyn
        t_base = zero_dyn
        while t_base < length:
            m_run = gl.minimum(m_steps, length - t_base)
            in_g_ptr = ws_cta + g_phase * (cap * pairs)
            out_g_ptr = ws_cta + (g_phase ^ 1) * (cap * pairs)

            for gi in range(zero_dyn + g_iters):
                g_base = gi * groups
                tid_g = _thread_index(threads)
                grp_id = tid_g >> grp_bits
                w_addr = smem_base + grp_id * (smem_phases * tile_cap * pairs * 4)
                g_off = (tid_g & (groups - 1)) if coalesced_gather else grp_id
                idx_sub = (
                    (tid_g >> groups_bits) if coalesced_gather else (tid_g & (grp_threads - 1))
                )
                g_addr = smem_base + g_off * (smem_phases * tile_cap * pairs * 4)
                for e in range(tile_cap // grp_threads):
                    idx = e * grp_threads + idx_sub
                    g_in = (idx << outer_bits) | (g_base + g_off)
                    vals = _load_pairs(in_g_ptr, g_in, pairs, False, streaming)
                    _store_pairs(g_addr, idx, vals, pairs, True)
                if coalesced_gather or not warp_local:
                    gl.barrier()
                else:
                    _warp_sync()

                j_hi = g_base + grp_id
                if m_steps > 1:
                    for r in range(m_run - 1):
                        t = t_base + r
                        s_in = r & 1
                        in_addr = w_addr + s_in * (tile_cap * pairs * 4)
                        out_addr = w_addr + (s_in ^ 1) * (tile_cap * pairs * 4)
                        _dispatch_step(
                            t, in_addr, out_addr, out_g_ptr, j_hi, (r + 1) * step_bits, cta, mb_x4,
                            w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                            state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
                            cost_only, has_warmup, bp_bytes, bp_pack2, False, streaming,
                        )  # fmt: skip
                        if warp_local:
                            _warp_sync()
                        else:
                            gl.barrier()

                r_last = m_run - 1
                s_last = (r_last & 1) if m_steps > 1 else 0
                in_addr = w_addr + s_last * (tile_cap * pairs * 4)
                _dispatch_step(
                    t_base + r_last, in_addr, w_addr, out_g_ptr, j_hi, m_run * step_bits, cta,
                    mb_x4, w0_pair_ptr, w1_pair_ptr, bp_pair_ptr, num_pairs, write_bp_from,
                    state_bits, tile_bits, outer_bits, threads, groups, pairs, step_bits,
                    cost_only, has_warmup, bp_bytes, bp_pack2, True, streaming,
                )  # fmt: skip
                if coalesced_gather or not warp_local:
                    gl.barrier()
                else:
                    _warp_sync()

            if (not coalesced_gather) and warp_local:
                gl.barrier()
            g_phase = g_phase ^ 1
            t_base = t_base + m_steps

        if cost_only or (constrained == 0):
            ws_final = ws_cta + g_phase * (cap * pairs)
            _reduce_final_min(
                ws_final, smem_base, cta, out_ptr, zero_dyn,
                threads, pairs, out_bits, cost_only, False,
            )  # fmt: skip
        cta = cta + grid_size


@triton.jit(do_not_specialize=["n"])
def trellis_viterbi_bucket_hist_nvidia_kernel(
    scale_codes_ptr, counts_ptr, n, block: tl.constexpr
) -> None:
    """Accumulate 64-bin histogram of ``scale_codes & 63`` into ``counts_ptr``."""
    off = tl.program_id(0) * block + tl.arange(0, block)
    valid = off < n
    keys = (tl.load(scale_codes_ptr + off, mask=valid, other=0).to(tl.int32)) & _BLOCK_SCALE_MASK_TL
    hist = tl.histogram(keys, _MAX_MB_BINS_TL, mask=valid)
    bins = tl.arange(0, _MAX_MB_BINS_TL)
    tl.atomic_add(counts_ptr + bins, hist, mask=hist > 0)


@triton.jit
def trellis_viterbi_bucket_plan_nvidia_kernel(
    counts_ptr,
    bin_slot_base_ptr,
    bin_cursor_ptr,
    active_ctas_ptr,
    rows_per_cta: tl.constexpr,
) -> None:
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
def trellis_viterbi_bucket_scatter_nvidia_kernel(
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
) -> None:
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
def trellis_viterbi_pack_pairs_nvidia_kernel(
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
) -> None:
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


@triton.jit(
    do_not_specialize=[
        "batch",
        "num_pairs",
        "trace_steps",
        "write_bp_from",
        "slot_offset",
        "nb_slots",
    ]
)
def trellis_viterbi_traceback_nvidia_kernel(
    bp_pair_ptr,
    slot_to_row_ptr,
    row_to_slot_ptr,
    active_ctas_ptr,
    out_pair_ptr,
    overlap_ptr,
    states_ptr,
    batch,
    num_pairs,
    trace_steps,
    write_bp_from,
    slot_offset,
    nb_slots,
    rows_per_cta: tl.constexpr,
    state_bits: tl.constexpr,
    step_bits: tl.constexpr,
    m_steps: tl.constexpr,
    bp_width: tl.constexpr,
    bp_bytes: tl.constexpr,
    bp_pack2: tl.constexpr,
    block: tl.constexpr,
    has_overlap: tl.constexpr,
) -> None:
    """Trace canonical slots in ``[slot_offset, slot_offset + nb_slots)`` directly to output."""
    local_slot = (tl.program_id(0) * block + tl.arange(0, block)).to(tl.int64)
    global_slot = slot_offset + local_slot
    active_slots = tl.load(active_ctas_ptr).to(tl.int64) * rows_per_cta
    in_range = (local_slot < nb_slots) & (global_slot < active_slots)
    row = tl.load(slot_to_row_ptr + global_slot, mask=in_range, other=0).to(tl.int64)
    canon_slot = tl.load(row_to_slot_ptr + row, mask=in_range, other=-1).to(tl.int64)
    valid = in_range & (canon_slot == global_slot)
    pair = local_slot >> 1
    lane = (local_slot & 1).to(tl.int32)
    shift_bits = (lane << (2 if bp_bytes == 1 else (3 if bp_bytes == 2 else 4))).to(tl.int32)
    mask_a: tl.constexpr = 0xF if bp_bytes == 1 else (0xFF if bp_bytes == 2 else 0xFFFF)
    out_bits: tl.constexpr = state_bits - step_bits
    tile_bits: tl.constexpr = m_steps * step_bits
    outer_bits: tl.constexpr = out_bits - tile_bits
    outer_mask: tl.constexpr = (1 << outer_bits) - 1
    if has_overlap:
        j = tl.load(overlap_ptr + row, mask=valid, other=0).to(tl.int64)
    else:
        out_u32 = tl.load(out_pair_ptr + pair, mask=valid, other=0).to(tl.uint32)
        j = ((out_u32 >> (lane << 4)) & 0xFFFF).to(tl.int64)
    last_bp = trace_steps - 1
    for i in range(trace_steps):
        bp_t = last_bp - i
        if m_steps > 1:
            t_abs = write_bp_from + bp_t
            r = t_abs % m_steps
            c_bits = (r + 1) * step_bits
            low_mask = (1 << c_bits) - 1
            low_c = j & low_mask
            j_hi = (j >> c_bits) & outer_mask
            high_a = j >> (outer_bits + c_bits)
            bp_idx = (j_hi << tile_bits) | (high_a << c_bits) | low_c
        else:
            bp_idx = j
        if bp_pack2:
            packed = tl.load(
                bp_pair_ptr + (bp_t * num_pairs + pair) * bp_width + (bp_idx >> 1),
                mask=valid,
                other=0,
            ).to(tl.uint32)
            nibble = (packed >> ((bp_idx & 1).to(tl.int32) << 2)) & 0xF
            a = ((nibble >> (lane << 1)) & 0x3).to(tl.int64)
        else:
            packed = tl.load(
                bp_pair_ptr + (bp_t * num_pairs + pair) * bp_width + bp_idx,
                mask=valid,
                other=0,
            ).to(tl.uint32)
            a = ((packed >> shift_bits) & mask_a).to(tl.int64)
        state = (a << out_bits) | j
        tl.store(states_ptr + bp_t * batch + row, state, mask=valid)
        j = state >> step_bits


def _supports_properties(capability: tuple[int, int], shared_optin: int) -> bool:
    """Whether an NVIDIA GPU with these properties runs the persistent forward kernels."""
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
    if not (target.is_nvidia_cuda and target.is_supported):
        return False
    return _supports_index(_index(device))


type _Specialization = tuple[int, int, int, int, int, bool, bool]


def _compile_args(
    state_bits: int,
    step_bits: int,
    m_steps: int,
    threads: int,
    pairs: int,
    cost_only: bool,
    has_warmup: bool,
) -> dict[str, int | bool]:
    args: dict[str, int | bool] = {
        "state_bits": state_bits,
        "step_bits": step_bits,
        "threads": threads,
        "pairs": pairs,
        "cost_only": cost_only,
        "has_warmup": has_warmup,
        "num_warps": threads // WARP_SIZE,
    }
    if m_steps > 0:
        args["m_steps"] = m_steps
    return args


def _bp_dtype(bp_bytes: int) -> torch.dtype:
    return {1: torch.uint8, 2: torch.uint16, 4: torch.uint32}[bp_bytes]


@functools.cache
def _compiled_smem(specialization: _Specialization, index: int) -> CompiledKernel:
    state_bits, step_bits, m_steps, threads, pairs, cost_only, has_warmup = specialization
    u32, i32 = torch.uint32, torch.int32
    bp_dtype = _bp_dtype(_bp_bytes(step_bits))
    with torch.cuda.device(index):
        kernel = trellis_viterbi_forward_smem_nvidia_kernel.warmup(
            u32, u32, i32, i32, i32, u32, bp_dtype, 1, 0, 1, 0, 0, grid=(1,),
            **_compile_args(state_bits, step_bits, m_steps, threads, pairs, cost_only, has_warmup),
        )  # fmt: skip
        # Private: n_regs is populated only once the CUDA module handle is initialized.
        kernel._init_handles()
    return kernel


@functools.cache
def _wave_ctas_for_index(specialization: _Specialization, index: int) -> int:
    _, _, m_steps, threads, _, _, _ = specialization
    if m_steps > 0:
        return max(1, device_multiprocessor_count(index))
    kernel = _compiled_smem(specialization, index)
    props = torch.cuda.get_device_properties(index)
    granularity = NVIDIA_WARP_REG_ALLOC_GRANULARITY
    warp_registers = -(-kernel.n_regs * WARP_SIZE // granularity) * granularity
    by_threads = props.max_threads_per_multi_processor // threads
    by_registers = props.regs_per_multiprocessor // (warp_registers * (threads // WARP_SIZE))
    by_shared = props.shared_memory_per_multiprocessor // (
        kernel.metadata.shared + NVIDIA_CTA_RESERVED_SMEM_BYTES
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

        trellis_viterbi_bucket_hist_nvidia_kernel[(triton.cdiv(n, 1024),)](
            codes, counts, n, block=1024, num_warps=4
        )
        trellis_viterbi_bucket_plan_nvidia_kernel[(1,)](
            counts,
            bin_slot_base,
            bin_cursor,
            active_ctas,
            rows_per_cta=rows_per_cta,
            num_warps=2,
        )
        trellis_viterbi_bucket_scatter_nvidia_kernel[(triton.cdiv(n, _BUCKET_SCATTER_BLOCK),)](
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
    w_u32: torch.Tensor,
    slot_to_row: torch.Tensor,
    active_ctas: torch.Tensor,
    w0_packed: torch.Tensor,
    w1_packed: torch.Tensor,
    *,
    pairs_per_cta: int,
    batch_pairs: int,
    length: int,
    slot_offset: int,
) -> None:
    """Pack ``w_u32 [N, T]`` into pre-allocated ``[T, batch_pairs]`` uint32 (``half2``) grids."""
    grid = (length, triton.cdiv(batch_pairs, _PACK_W_BLOCK))
    with device_context(w_u32.device):
        trellis_viterbi_pack_pairs_nvidia_kernel[grid](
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
    m_steps: int,
    threads: int,
    pairs_per_cta: int,
    cost_only: bool,
    has_warmup: bool,
    num_sms: int,
) -> None:
    kwargs = _compile_args(
        state_bits, step_bits, m_steps, threads, pairs_per_cta, cost_only, has_warmup
    )
    with device_context(w0_packed.device):
        if m_steps > 0:
            assert ws is not None
            grid = min(nb_ctas, num_sms)
            if threads <= 512:
                kwargs["maxnreg"] = nvidia_single_cta_maxnreg(threads // WARP_SIZE)
            trellis_viterbi_forward_butterfly_nvidia_kernel[(grid,)](
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair, ws,
                nb_pairs, cta_offset, nb_ctas, grid, length, constrained, write_bp_from, **kwargs,
            )  # fmt: skip
        else:
            trellis_viterbi_forward_smem_nvidia_kernel[(nb_ctas,)](
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair,
                nb_pairs, cta_offset, length, constrained, write_bp_from, **kwargs,
            )  # fmt: skip


def _run_walk(
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None,
    state_bits: int,
    step_bits: int,
    threads: int,
    pairs_per_cta: int,
    m_steps: int,
    write_bp_from: int,
    *,
    cost_only: bool = False,
    max_backpointer_bytes: int = _BACKPOINTER_BYTES,
) -> torch.Tensor:
    device = w_norm_h.device
    n, length, _ = w_norm_h.shape
    trace_steps = length - write_bp_from
    rows_per_cta = 2 * pairs_per_cta
    cap = 1 << (state_bits - step_bits)
    bp_bytes_per_elem = _bp_bytes(step_bits)
    bp_pack2 = _bp_pack2(step_bits)
    bp_width = (cap >> 1) if bp_pack2 else cap
    bp_dtype = _bp_dtype(bp_bytes_per_elem)
    has_warmup = (not cost_only) and (write_bp_from > 0)
    num_sms = max(1, device_multiprocessor_count(device))
    slot_to_row, row_to_slot, mb_cta, active_ctas, total_ctas = _bucket_pack_rows(
        scale_codes, rows_per_cta
    )

    with device_context(device):
        w_contig = w_norm_h.contiguous()
        if w_contig.data_ptr() % 4 != 0:
            w_contig = w_contig.clone()
        w_u32 = w_contig.view(torch.uint32)

        if cost_only:
            batch_ctas = total_ctas
        else:
            wave_ctas = max(
                1,
                _wave_ctas_for_index(
                    (state_bits, step_bits, m_steps, threads, pairs_per_cta, False, has_warmup),
                    _index(device),
                ),
            )
            max_bp_ctas = max(
                1,
                max_backpointer_bytes
                // (pairs_per_cta * trace_steps * bp_width * bp_bytes_per_elem),
            )
            batch_ctas = min(total_ctas, max(1, max_bp_ctas // wave_ctas) * wave_ctas)

        batch_pairs = batch_ctas * pairs_per_cta
        w0_buf = torch.empty(length * batch_pairs, dtype=torch.uint32, device=device)
        w1_buf = torch.empty(length * batch_pairs, dtype=torch.uint32, device=device)
        out_buf = torch.empty(batch_pairs, dtype=torch.uint32, device=device)
        dummy_start = torch.empty(1, dtype=torch.int32, device=device)
        ws = (
            torch.empty(
                min(batch_ctas, num_sms) * 2 * cap * pairs_per_cta,
                dtype=torch.uint32,
                device=device,
            )
            if m_steps > 0
            else None
        )

        if cost_only:
            w0_packed = w0_buf.view(length, batch_pairs)
            w1_packed = w1_buf.view(length, batch_pairs)
            bp_pair = torch.empty(1, dtype=bp_dtype, device=device)
            _pack_w_pairs(
                w_u32, slot_to_row, active_ctas, w0_packed, w1_packed,
                pairs_per_cta=pairs_per_cta, batch_pairs=batch_pairs, length=length, slot_offset=0,
            )  # fmt: skip
            _launch_forward(
                w0_packed, w1_packed, mb_cta, active_ctas, dummy_start, out_buf, bp_pair, ws,
                total_ctas, batch_pairs, 0, length, 0, 0,
                state_bits=state_bits, step_bits=step_bits, m_steps=m_steps, threads=threads,
                pairs_per_cta=pairs_per_cta, cost_only=True, has_warmup=False, num_sms=num_sms,
            )  # fmt: skip
            return out_buf.view(torch.float16).view(-1)[row_to_slot]

        bp_storage = torch.empty(
            trace_steps * batch_pairs * bp_width, dtype=bp_dtype, device=device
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
            w0_packed = w0_buf[: length * nb_pairs].view(length, nb_pairs)
            w1_packed = w1_buf[: length * nb_pairs].view(length, nb_pairs)
            out_pair = out_buf[:nb_pairs]
            _pack_w_pairs(
                w_u32, slot_to_row, active_ctas, w0_packed, w1_packed,
                pairs_per_cta=pairs_per_cta, batch_pairs=nb_pairs, length=length,
                slot_offset=slot_offset,
            )  # fmt: skip
            if overlap_c is None:
                start_pair = dummy_start
                constrained = 0
            else:
                s_slice = slot_to_row[slot_offset : slot_offset + nb_slots]
                ov_b = overlap_c[s_slice].to(torch.int64).view(nb_pairs, 2)
                start_pair = (ov_b[:, 0] | (ov_b[:, 1] << 16)).to(torch.int32).contiguous()
                constrained = 1
            bp_pair = bp_storage[: trace_steps * nb_pairs * bp_width].view(
                trace_steps, nb_pairs, bp_width
            )
            _launch_forward(
                w0_packed, w1_packed, mb_cta, active_ctas, start_pair, out_pair, bp_pair,
                ws, nb_ctas, nb_pairs, c0, length, constrained, write_bp_from,
                state_bits=state_bits, step_bits=step_bits, m_steps=m_steps, threads=threads,
                pairs_per_cta=pairs_per_cta, cost_only=False, has_warmup=has_warmup,
                num_sms=num_sms,
            )  # fmt: skip
            trellis_viterbi_traceback_nvidia_kernel[(triton.cdiv(nb_slots, _TRACEBACK_SEQUENCES),)](
                bp_pair,
                slot_to_row,
                row_to_slot,
                active_ctas,
                out_pair,
                dummy_ov if overlap_c is None else overlap_c,
                states_t,
                n,
                nb_pairs,
                trace_steps,
                write_bp_from,
                slot_offset,
                nb_slots,
                rows_per_cta=rows_per_cta,
                state_bits=state_bits,
                step_bits=step_bits,
                m_steps=m_steps,
                bp_width=bp_width,
                bp_bytes=bp_bytes_per_elem,
                bp_pack2=bp_pack2,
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

    threads, pairs_per_cta, m_steps = _select_schedule(
        state_bits, step_bits, n, max(1, device_multiprocessor_count(device)), cost_only=cost_only
    )
    return _run_walk(
        w_norm_h, scale_codes, overlap, state_bits, step_bits, threads, pairs_per_cta,
        m_steps, write_bp_from, cost_only=cost_only,
    )  # fmt: skip


__all__ = [
    "FP16_SCALE",
    "SHARED_NEED",
    "run_viterbi",
    "supports_device",
    "trellis_viterbi_bucket_hist_nvidia_kernel",
    "trellis_viterbi_bucket_plan_nvidia_kernel",
    "trellis_viterbi_bucket_scatter_nvidia_kernel",
    "trellis_viterbi_forward_butterfly_nvidia_kernel",
    "trellis_viterbi_forward_smem_nvidia_kernel",
    "trellis_viterbi_pack_pairs_nvidia_kernel",
    "trellis_viterbi_traceback_nvidia_kernel",
]
