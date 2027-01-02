"""PTX inline-assembly and Gluon device primitives for NVIDIA Trellis v4 Viterbi forward."""

# Gluon's frontend has no starred unpacking, so per-pair tuples grow by concatenation.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...._constants import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    HASH_MULTIPLIER_0,
    HASH_MULTIPLIER_1,
    VECTOR_DIM,
)
from .._policy import SMEM_MAX_CAP_PAIRS

if (
    VECTOR_DIM != 2
    or HASH_MULTIPLIER_0 != 0x009E3779
    or HASH_MULTIPLIER_1 != 0x00DA9423
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
    or BLOCK_SCALE_SHIFT != 8
):
    raise AssertionError("NVIDIA persistent Viterbi hardcodes Trellis v4 V=2 Fix8+Rnd constants")

IDENTITY_SMEM_LAYOUT = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.constexpr_function
def butterfly_groups(
    state_bits: int, step_bits: int, m_steps: int, pairs: int, threads: int
) -> int:
    """Power-of-2 concurrent outer butterfly tiles processed per CTA inside 64 KiB SMEM."""
    if m_steps == 0:
        return 1
    out_bits = state_bits - step_bits
    tile_bits = m_steps * step_bits
    smem_phases = 1 if m_steps == 1 else 2
    max_smem_g = (2 * SMEM_MAX_CAP_PAIRS) // (smem_phases * (1 << tile_bits) * pairs)
    max_warps = threads // 32
    max_outer = 1 << (out_bits - tile_bits)
    limit = min(max_smem_g, max_warps, max_outer)
    return 1 << (limit.bit_length() - 1)


@gluon.constexpr_function
def smem_2level_chunk(state_bits: int, step_bits: int, pairs: int, min_only: bool) -> int:
    """Chunk size for bit-exact 2-level SMEM argmin (0 = direct 1-level update)."""
    if min_only or state_bits != 18 or step_bits < 9:
        return 0
    if step_bits == 9:
        return 4
    if step_bits == 10:
        return 8
    return 16 if pairs >= 8 else 8


@gluon.constexpr_function
def prev_reload_period(shift: int, chunk: int) -> int:
    """Consecutive ``i`` steps within ``chunk`` sharing one SMEM ``prevs`` load."""
    if shift <= 0:
        return 1
    period = 1 << shift
    return chunk if period >= chunk else period


@gluon.constexpr_function
def thread_layout(threads: int):
    return gl.BlockedLayout([1], [32], [threads // 32], [0])


@gluon.constexpr_function
def pingpong_parts(threads: int, tile_bits: int) -> int:
    """Smallest power-of-2 warp-local ``PARTS`` (1..32) so ``threads // PARTS <= 2^tile_bits``."""
    min_parts = threads >> tile_bits
    return min_parts if min_parts > 1 else 1


@gluon.constexpr_function
def bit_length_minus_1(x: int) -> int:
    return x.bit_length() - 1


@gluon.constexpr_function
def bp_bytes(step_bits: int) -> int:
    """Stored backpointer element width in bytes: 1 (2b/4b per row), 2 (8b), or 4 (16b)."""
    if step_bits <= 4:
        return 1
    if step_bits <= 8:
        return 2
    return 4


@gluon.constexpr_function
def bp_pack2(step_bits: int) -> bool:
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
def thread_index(threads: gl.constexpr):
    """Read ``%tid.x`` inside each step so LLVM keeps address registers local."""
    tid = gl.inline_asm(
        "mov.u32 $0, %tid.x;",
        ("=r",),
        [],
        gl.distributed_type(gl.int32, [threads], thread_layout(threads)),
        is_pure=False,
    )
    return tid & (threads - 1)


@gluon.jit
def shared_address(buffer):
    return gl.inline_asm("mov.u32 $0, $1;", ("=r", "r"), [buffer], gl.int32, is_pure=False)


@gluon.jit
def warp_sync():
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
def load_u32_vec(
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
def store_u32_vec(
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
def load_pairs(
    base, idx, pairs: gl.constexpr, shared: gl.constexpr, streaming: gl.constexpr = False
):
    ptr = (base + idx * (pairs * 4)) if shared else (base + idx.to(gl.int64) * pairs)
    if pairs < 4:
        return load_u32_vec(ptr, pairs, 0, shared, streaming)
    else:
        vals = ()
        for g in gl.static_range(pairs // 4):
            vals = vals + load_u32_vec(ptr, 4, g * 16, shared, streaming)
        return vals


@gluon.jit
def store_pairs(
    base, idx, vals, pairs: gl.constexpr, shared: gl.constexpr,
    keep=0, predicated: gl.constexpr = False, streaming: gl.constexpr = False,
):  # fmt: skip
    ptr = (base + idx * (pairs * 4)) if shared else (base + idx.to(gl.int64) * pairs)
    if pairs < 4:
        store_u32_vec(ptr, vals, 0, pairs, 0, shared, keep, predicated, streaming)
    else:
        for g in gl.static_range(pairs // 4):
            store_u32_vec(ptr, vals, 4 * g, 4, g * 16, shared, keep, predicated, streaming)


@gluon.jit
def decode_v2_h2(state, mb_x4):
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
def merge_chunk_min(best, cb, win_a, a_base_h2):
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
def pack_bp(arg, bp_bytes_val: gl.constexpr):
    if bp_bytes_val == 1:
        return ((arg & 0xF) | ((arg >> 12) & 0xF0)).to(gl.uint8)
    elif bp_bytes_val == 2:
        return ((arg & 0xFF) | ((arg >> 8) & 0xFF00)).to(gl.uint16)
    else:
        return arg


@gluon.jit
def pack_bp_2states(arg):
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
def eval_v2_cost(w0, w1, q0, q1, prev):
    """Evaluate FP16x2 ``(w0 - q0)^2 + (w1 - q1)^2 + prev``."""
    return gl.inline_asm_elementwise(
        _h2_v2_asm("first"),
        "=r,r,r,r,r,r",
        [w0, w1, q0, q1, prev],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _v2_update_one(
    w0, w1, q0, q1, prev, best, arg, cand_a_h2, zero_u32,
    min_only: gl.constexpr, const_i: gl.constexpr,
):  # fmt: skip
    """Single-pair V=2 FMA update: ``CONST_I == 0`` first, ``> 0`` const argmin, ``< 0`` dyn."""
    if const_i == 0:
        return eval_v2_cost(w0, w1, q0, q1, prev), zero_u32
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
def update_v2_pairs(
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
def reduce_parts_bfly(best, arg, parts: gl.constexpr, min_only: gl.constexpr):
    """Warp-local butterfly reduction over ``PARTS`` contiguous lanes (``PARTS <= 32``)."""
    if min_only:
        for sh in gl.static_range(bit_length_minus_1(parts)):
            best = gl.inline_asm_elementwise(
                _merge_shfl_cost_asm(1 << sh),
                "=r,r",
                [best],
                dtype=gl.uint32,
                is_pure=False,
                pack=1,
            )
        return best, arg
    for sh in gl.static_range(bit_length_minus_1(parts)):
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
def merge_h2_candidates(b0, b1, a0, a1, cost_only: gl.constexpr):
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
def smem_prev_idx(a, j, shift: gl.constexpr, tile_bits: gl.constexpr, step_bits: gl.constexpr):
    a_i32 = a.to(gl.int32) if isinstance(a, gl.tensor) else a
    if shift >= 1:
        return a_i32 >> shift
    return (a_i32 << (tile_bits - step_bits)) | (j >> step_bits)


@gluon.jit
def refine_smem_chunk(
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
        idx_l = smem_prev_idx(lo_base + (grp * reload_p), j, shift, out_bits, step_bits)
        idx_h = smem_prev_idx(hi_base + (grp * reload_p), j, shift, out_bits, step_bits)
        pl = load_u32_vec(p_base_addr + idx_l * p_stride, 1, 0, True)[0]
        ph = load_u32_vec(p_base_addr + idx_h * p_stride, 1, 0, True)[0]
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


__all__ = [
    "IDENTITY_SMEM_LAYOUT",
    "bit_length_minus_1",
    "bp_bytes",
    "bp_pack2",
    "butterfly_groups",
    "decode_v2_h2",
    "eval_v2_cost",
    "load_pairs",
    "load_u32_vec",
    "merge_chunk_min",
    "merge_h2_candidates",
    "pack_bp",
    "pack_bp_2states",
    "pingpong_parts",
    "prev_reload_period",
    "reduce_parts_bfly",
    "refine_smem_chunk",
    "shared_address",
    "smem_2level_chunk",
    "smem_prev_idx",
    "store_pairs",
    "store_u32_vec",
    "thread_index",
    "thread_layout",
    "update_v2_pairs",
    "warp_sync",
]
