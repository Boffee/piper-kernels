"""RDNA4 Gluon V=1 L=11 (2-6 bpw) uncentered paged & 4-token sparse attention kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma
from piper_kernels.attention._piper._kv_overlap import _SymInt

from .._pool import TRELLIS_KV_SPARSE_BLOCK_TOKENS, TRELLIS_KV_STATE_BITS
from ..triton import (
    _live_tail_attn_kernel,
    _prep_query_int8_kernel,
    _split_kv_reduce_unrotate_kernel,
)

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))
_LLVM_FN_ATTRS = lds_only_fence_options(True)["llvm_fn_attrs"]

# Register-safe in-place 8-lane biased PV accumulator update:
# updates acc[i] <- acc[i] * alpha + (pv_biased[i] * 2^26 - 10680707.0) * pv_scale.
# Tying outputs $0..$7 in-place to c[0..7] ("0..7") with 4 scratch temps ($8..$11)
# prevents LLVM from duplicating the 128-VGPR D=256 accumulator live range or spilling.
_ACC8_UPD_ASM = gl.constexpr(
    "v_fma_f32 $8,  $30, $20, -10680707.0;\n\t"
    "v_fma_f32 $9,  $30, $21, -10680707.0;\n\t"
    "v_fma_f32 $10, $30, $22, -10680707.0;\n\t"
    "v_fma_f32 $11, $30, $23, -10680707.0;\n\t"
    "v_mul_f32 $8,  $8,  $29;\n\t"
    "v_mul_f32 $9,  $9,  $29;\n\t"
    "v_mul_f32 $10, $10, $29;\n\t"
    "v_mul_f32 $11, $11, $29;\n\t"
    "v_fma_f32 $0,  $0,  $28, $8;\n\t"
    "v_fma_f32 $1,  $1,  $28, $9;\n\t"
    "v_fma_f32 $2,  $2,  $28, $10;\n\t"
    "v_fma_f32 $3,  $3,  $28, $11;\n\t"
    "v_fma_f32 $8,  $30, $24, -10680707.0;\n\t"
    "v_fma_f32 $9,  $30, $25, -10680707.0;\n\t"
    "v_fma_f32 $10, $30, $26, -10680707.0;\n\t"
    "v_fma_f32 $11, $30, $27, -10680707.0;\n\t"
    "v_mul_f32 $8,  $8,  $29;\n\t"
    "v_mul_f32 $9,  $9,  $29;\n\t"
    "v_mul_f32 $10, $10, $29;\n\t"
    "v_mul_f32 $11, $11, $29;\n\t"
    "v_fma_f32 $4,  $4,  $28, $8;\n\t"
    "v_fma_f32 $5,  $5,  $28, $9;\n\t"
    "v_fma_f32 $6,  $6,  $28, $10;\n\t"
    "v_fma_f32 $7,  $7,  $28, $11;"
)


# ---------------------------------------------------------------------------
# Pure-Gluon Bit-Packing / Layout Helpers
# ---------------------------------------------------------------------------
@gluon.jit
def _alignbit(hi, lo, shift):
    """Extract low 32 bits of ``(hi:lo) >> shift`` (lowers to v_alignbit_b32)."""
    return (((hi.to(gl.uint64) << 32) | lo.to(gl.uint64)) >> shift).to(gl.uint32)


@gluon.jit
def _f32_lo(u64):
    return u64.to(gl.uint32).to(gl.float32, bitcast=True)


@gluon.jit
def _f32_hi(u64):
    return (u64 >> 32).to(gl.uint32).to(gl.float32, bitcast=True)


@gluon.jit
def _pack_u32x2(lo, hi):
    return lo.to(gl.uint64) | (hi.to(gl.uint64) << 32)


@gluon.jit
def _pack_f32x2(lo, hi):
    return _pack_u32x2(lo.to(gl.uint32, bitcast=True), hi.to(gl.uint32, bitcast=True))


@gluon.jit
def _unpack8(t, L1: gl.constexpr):
    """Unpack [THREADS, 8] float32 into an 8-tuple of [THREADS] L1 vectors."""
    a, b = gl.split(t.reshape([t.shape[0], 4, 2]))
    c, d = gl.split(a.reshape([a.shape[0], 2, 2]))
    e, f = gl.split(b.reshape([b.shape[0], 2, 2]))
    x0, x4 = gl.split(c)
    x2, x6 = gl.split(d)
    x1, x5 = gl.split(e)
    x3, x7 = gl.split(f)
    return (
        gl.convert_layout(x0, L1),
        gl.convert_layout(x1, L1),
        gl.convert_layout(x2, L1),
        gl.convert_layout(x3, L1),
        gl.convert_layout(x4, L1),
        gl.convert_layout(x5, L1),
        gl.convert_layout(x6, L1),
        gl.convert_layout(x7, L1),
    )


@gluon.jit
def _pack8(v0, v1, v2, v3, v4, v5, v6, v7, L8: gl.constexpr):
    """Inverse of _unpack8: pack 8 [THREADS] vectors into [THREADS, 8] with layout L8."""
    N: gl.constexpr = v0.shape[0]
    p01 = gl.join(v0, v1)
    p23 = gl.join(v2, v3)
    p45 = gl.join(v4, v5)
    p67 = gl.join(v6, v7)
    q0 = gl.join(p01, p23).permute([0, 2, 1]).reshape([N, 4])
    q1 = gl.join(p45, p67).permute([0, 2, 1]).reshape([N, 4])
    return gl.convert_layout(gl.join(q0, q1).permute([0, 2, 1]).reshape([N, 8]), L8)


# ---------------------------------------------------------------------------
# Minimal RDNA4 ISA Primitives (Codebook Decode, Swizzle, LDS Pipelining, Acc)
# ---------------------------------------------------------------------------
@gluon.jit
def _sched_barrier():
    """Compiler scheduling fence preventing LLVM SLP / live-range bloat across stages."""
    gl.inline_asm("", (), [], (), is_pure=False)


@gluon.jit
def _wait_dscnt0():
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)


@gluon.jit
def _wait_dscnt_4u64(a, b, c, d):
    """Data-dependent s_wait_dscnt 0x0 barrier so consumers never reorder before LDS loads."""
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0;",
        "=v,=v,=v,=v,0,1,2,3",
        [a, b, c, d],
        dtype=(gl.uint64,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds_load_4u64(
    base_addr,
    o0: gl.constexpr,
    o1: gl.constexpr,
    o2: gl.constexpr,
    o3: gl.constexpr,
    WAIT: gl.constexpr,
):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if WAIT else ""
    return gl.inline_asm_elementwise(
        f"ds_load_b64 $0, $4 offset:{o0};\n\t"
        f"ds_load_b64 $1, $4 offset:{o1};\n\t"
        f"ds_load_b64 $2, $4 offset:{o2};\n\t"
        f"ds_load_b64 $3, $4 offset:{o3};{tail}",
        "=&v,=&v,=&v,=&v,v",
        [base_addr],
        dtype=(gl.uint64,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds_load_quad_256(base_addr, off0: gl.constexpr):
    return _lds_load_4u64(base_addr, off0, off0 + 256, off0 + 512, off0 + 768, False)


@gluon.jit
def _lds_load_4u32(
    base_addr, o0: gl.constexpr, o1: gl.constexpr, o2: gl.constexpr, o3: gl.constexpr
):
    return gl.inline_asm_elementwise(
        f"ds_load_b32 $0, $4 offset:{o0};\n\t"
        f"ds_load_b32 $1, $4 offset:{o1};\n\t"
        f"ds_load_b32 $2, $4 offset:{o2};\n\t"
        f"ds_load_b32 $3, $4 offset:{o3};\n\t"
        "s_wait_dscnt 0x0;",
        "=&v,=&v,=&v,=&v,v",
        [base_addr],
        dtype=(gl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds_store_b32_nowait(addr, val, off: gl.constexpr = 0):
    gl.inline_asm(
        f"ds_store_b32 $0, $1 offset:{off};",
        ("v", "v"),
        [addr, val],
        (),
        is_pure=False,
    )


@gluon.jit
def _lds_store_4u64(
    base_addr,
    v0,
    v1,
    v2,
    v3,
    o0: gl.constexpr,
    o1: gl.constexpr,
    o2: gl.constexpr,
    o3: gl.constexpr,
    WAIT: gl.constexpr,
):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if WAIT else ""
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{o0};\n\t"
        f"ds_store_b64 $0, $2 offset:{o1};\n\t"
        f"ds_store_b64 $0, $3 offset:{o2};\n\t"
        f"ds_store_b64 $0, $4 offset:{o3};{tail}",
        ("v", "v", "v", "v", "v"),
        [base_addr, v0, v1, v2, v3],
        (),
        is_pure=False,
    )


@gluon.jit
def _store_v16x32_to_lds_nowait(st_base_addr, p0, p1, p2, p3, byte_off: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b32 $0, $1 offset:{byte_off};\n\t"
        f"ds_store_b32 $0, $2 offset:{byte_off + 128};\n\t"
        f"ds_store_b32 $0, $3 offset:{byte_off + 64};\n\t"
        f"ds_store_b32 $0, $4 offset:{byte_off + 192};",
        ("v", "v", "v", "v", "v"),
        [st_base_addr, p0, p1, p2, p3],
        (),
        is_pure=False,
    )


@gluon.jit
def _lds_store_pair_256_nowait(base_addr, v0, v1, off0: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{off0};\n\tds_store_b64 $0, $2 offset:{off0 + 256};",
        ("v", "v", "v"),
        [base_addr, v0, v1],
        (),
        is_pure=False,
    )


@gluon.jit
def _swizzle_xor_f32(x, mask_hex: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ds_swizzle_b32 $0, $1 offset:{mask_hex};\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [x],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _swizzle_xor16_f32(x):
    return _swizzle_xor_f32(x, "0x401f")


@gluon.jit
def _warp16_max_f32(v):
    """Reduce max across lane16 = 0..15 within each half-wave (4 ds_swizzle instructions)."""
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x041f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x081f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x101f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x201f"))
    return v


@gluon.jit
def _scalar_fma(a, b, c):
    """Opaque scalar v_fma_f32 to avoid Triton 3.9 LLVM SLP vectorization VGPR bloat."""
    return gl.inline_asm_elementwise(
        "v_fma_f32 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=(a, b, c),
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _decode_4w_from_win(win, K: gl.constexpr, L: gl.constexpr, SHIFT0: gl.constexpr = 0):
    """Decode 4 consecutive Fix8+Rnd V=1 int8 weights starting at bit SHIFT0 into 1 u32."""
    L_MASK: gl.constexpr = (1 << L) - 1
    first_op: gl.constexpr = (
        f"v_and_b32 $0, {L_MASK}, $4;" if SHIFT0 == 0 else f"v_bfe_u32 $0, $4, {SHIFT0}, {L};"
    )
    p0, p1, p2, p3 = gl.inline_asm_elementwise(
        asm=(
            f"{first_op}\n\t"
            f"v_bfe_u32 $1, $4, {SHIFT0 + K}, {L};\n\t"
            f"v_bfe_u32 $2, $4, {SHIFT0 + 2 * K}, {L};\n\t"
            f"v_bfe_u32 $3, $4, {SHIFT0 + 3 * K}, {L};\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, -510;\n\t"
            "v_sad_u8 $1, $1, 0, -510;\n\t"
            "v_sad_u8 $2, $2, 0, -510;\n\t"
            "v_sad_u8 $3, $3, 0, -510;\n\t"
            "v_mad_i32_i24 $0, $0, 63, 128;\n\t"
            "v_mad_i32_i24 $1, $1, 63, 128;\n\t"
            "v_mad_i32_i24 $2, $2, 63, 128;\n\t"
            "v_mad_i32_i24 $3, $3, 63, 128;"
        ),
        constraints="=&v,=&v,=&v,=&v,v",
        args=[win],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    packed, _ = gl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000501;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[p0, p1, p2, p3],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _decode_8w_from_win(win, K: gl.constexpr, L: gl.constexpr):
    return _decode_4w_from_win(win, K, L, 0), _decode_4w_from_win(win, K, L, 4 * K)


@gluon.jit
def _load_decode_16elems_tokmajor(
    tok_bs_ptr,
    half,
    half_u,
    seed_u32,
    k_pair,
    IS_LAST: gl.constexpr,
    K: gl.constexpr,
    L: gl.constexpr,
    LAST_LANE_MASK=None,
):
    """Load & decode 16 consecutive int8 weights from token-major [page, h_kv, tok, WPB]."""
    if K == 2:
        wb = k_pair * 2 + half
        r0 = gl.load(tok_bs_ptr + wb)
        if IS_LAST:
            use_seed = (half == 1) if LAST_LANE_MASK is None else ((half == 1) & LAST_LANE_MASK)
            r1 = gl.where(use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 1, mask=~use_seed, other=0))
        else:
            r1 = gl.load(tok_bs_ptr + wb + 1)
        p0, p1 = _decode_8w_from_win(r0, 2, L)
        p2, p3 = _decode_8w_from_win(_alignbit(r1, r0, 16), 2, L)
        return p0, p1, p2, p3
    elif K == 3:
        wb = k_pair * 3 + half
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        if IS_LAST:
            if LAST_LANE_MASK is None:
                r2 = gl.where(half == 1, seed_u32, 0)
            else:
                use_seed = (half == 1) & LAST_LANE_MASK
                need_ld = (half == 1) & (~LAST_LANE_MASK)
                r2 = gl.where(
                    use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 2, mask=need_ld, other=0)
                )
        else:
            r2 = gl.load(tok_bs_ptr + wb + 2, mask=half == 1, other=0)
        sh0 = half_u << 4
        win0 = _alignbit(r1, r0, sh0)
        win1 = _alignbit(gl.where(half == 0, r1, r2), gl.where(half == 0, r0, r1), 24 - sh0)
        p0, p1 = _decode_8w_from_win(win0, 3, L)
        p2, p3 = _decode_8w_from_win(win1, 3, L)
        return p0, p1, p2, p3
    elif K == 4:
        wb = k_pair * 4 + half * 2
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        if IS_LAST:
            use_seed = (half == 1) if LAST_LANE_MASK is None else ((half == 1) & LAST_LANE_MASK)
            r2 = gl.where(use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 2, mask=~use_seed, other=0))
        else:
            r2 = gl.load(tok_bs_ptr + wb + 2)
        return (
            _decode_4w_from_win(r0, 4, L),
            _decode_4w_from_win(_alignbit(r1, r0, 16), 4, L),
            _decode_4w_from_win(r1, 4, L),
            _decode_4w_from_win(_alignbit(r2, r1, 16), 4, L),
        )
    elif K == 5:
        wb = k_pair * 5 + half * 2
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = gl.load(tok_bs_ptr + wb + 2)
        if IS_LAST:
            if LAST_LANE_MASK is None:
                r3 = gl.where(half == 1, seed_u32, 0)
            else:
                use_seed = (half == 1) & LAST_LANE_MASK
                need_ld = (half == 1) & (~LAST_LANE_MASK)
                r3 = gl.where(
                    use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 3, mask=need_ld, other=0)
                )
        else:
            r3 = gl.load(tok_bs_ptr + wb + 3, mask=half == 1, other=0)
        sh0 = half_u << 4
        return (
            _decode_4w_from_win(_alignbit(r1, r0, sh0), 5, L),
            _decode_4w_from_win(
                _alignbit(gl.where(half == 0, r1, r2), gl.where(half == 0, r0, r1), 20 - sh0), 5, L
            ),
            _decode_4w_from_win(_alignbit(r2, r1, 8 + sh0), 5, L),
            _decode_4w_from_win(
                _alignbit(gl.where(half == 0, r2, r3), gl.where(half == 0, r1, r2), 28 - sh0), 5, L
            ),
        )
    else:
        wb = k_pair * 6 + half * 3
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = gl.load(tok_bs_ptr + wb + 2)
        if IS_LAST:
            use_seed = (half == 1) if LAST_LANE_MASK is None else ((half == 1) & LAST_LANE_MASK)
            r3 = gl.where(use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 3, mask=~use_seed, other=0))
        else:
            r3 = gl.load(tok_bs_ptr + wb + 3)
        return (
            _decode_4w_from_win(r0, 6, L),
            _decode_4w_from_win(_alignbit(r1, r0, 24), 6, L),
            _decode_4w_from_win(_alignbit(r2, r1, 16), 6, L),
            _decode_4w_from_win(_alignbit(r3, r2, 8), 6, L),
        )


@gluon.jit
def _perm_transpose_4u64(q0, q1, q2, q3, sel01):
    """Extract lane's byte from 8 u32s packed across 4 u64s into (lo_u32, hi_u32)."""
    v_lo, v_hi, _, _ = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $5, $4, $12;\n\t"
        "v_perm_b32 $2, $7, $6, $12;\n\t"
        "v_perm_b32 $0, $2, $0, 0x05040100;\n\t"
        "v_perm_b32 $1, $9, $8, $12;\n\t"
        "v_perm_b32 $3, $11, $10, $12;\n\t"
        "v_perm_b32 $1, $3, $1, 0x05040100;",
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v",
        [
            q0.to(gl.uint32),
            (q0 >> 32).to(gl.uint32),
            q1.to(gl.uint32),
            (q1 >> 32).to(gl.uint32),
            q2.to(gl.uint32),
            (q2 >> 32).to(gl.uint32),
            q3.to(gl.uint32),
            (q3 >> 32).to(gl.uint32),
            sel01,
        ],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    return _pack_u32x2(v_lo, v_hi)


@gluon.jit
def _transpose_read_v16x32_pair_off(ld_base_addr, sel01, byte_off: gl.constexpr):
    """Read transposed V16x32 (lo 16 dims, hi 16 dims) from LDS into WMMA uint64 pair."""
    q0, q1, q2, q3 = _lds_load_4u64(
        ld_base_addr, byte_off, byte_off + 8, byte_off + 16, byte_off + 24, True
    )
    vt0 = _perm_transpose_4u64(q0, q1, q2, q3, sel01)
    q4, q5, q6, q7 = _lds_load_4u64(
        ld_base_addr,
        byte_off + 256,
        byte_off + 264,
        byte_off + 272,
        byte_off + 280,
        True,
    )
    vt1 = _perm_transpose_4u64(q4, q5, q6, q7, sel01)
    return vt0, vt1


@gluon.jit
def _scale_8_scores_lds(
    qk,
    q_scale,
    q_s_mul,
    q_s_off,
    ks_lds_addr,
    vb_lds_addr,
    off_base: gl.constexpr,
    BIASED: gl.constexpr,
):
    """Uncentered scores = fma(dot * q_scale, k_scale, valid_bias) loaded from LDS."""
    w01, w23, w45, w67 = _lds_load_4u64(
        ks_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, False
    )
    b01, b23, b45, b67 = _lds_load_4u64(
        vb_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, True
    )
    if BIASED:
        dq0 = gl.fma(qk[0].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq1 = gl.fma(qk[1].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq2 = gl.fma(qk[2].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq3 = gl.fma(qk[3].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq4 = gl.fma(qk[4].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq5 = gl.fma(qk[5].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq6 = gl.fma(qk[6].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
        dq7 = gl.fma(qk[7].to(gl.float32, bitcast=True), q_s_mul, q_s_off)
    else:
        dq0 = qk[0].to(gl.float32) * q_scale
        dq1 = qk[1].to(gl.float32) * q_scale
        dq2 = qk[2].to(gl.float32) * q_scale
        dq3 = qk[3].to(gl.float32) * q_scale
        dq4 = qk[4].to(gl.float32) * q_scale
        dq5 = qk[5].to(gl.float32) * q_scale
        dq6 = qk[6].to(gl.float32) * q_scale
        dq7 = qk[7].to(gl.float32) * q_scale
    s0 = _scalar_fma(dq0, _f32_lo(w01), _f32_lo(b01))
    s1 = _scalar_fma(dq1, _f32_hi(w01), _f32_hi(b01))
    s2 = _scalar_fma(dq2, _f32_lo(w23), _f32_lo(b23))
    s3 = _scalar_fma(dq3, _f32_hi(w23), _f32_hi(b23))
    s4 = _scalar_fma(dq4, _f32_lo(w45), _f32_lo(b45))
    s5 = _scalar_fma(dq5, _f32_hi(w45), _f32_hi(b45))
    s6 = _scalar_fma(dq6, _f32_lo(w67), _f32_lo(b67))
    s7 = _scalar_fma(dq7, _f32_hi(w67), _f32_hi(b67))
    m = gl.maximum(
        gl.maximum(gl.maximum(s0, s1), gl.maximum(s2, s3)),
        gl.maximum(gl.maximum(s4, s5), gl.maximum(s6, s7)),
    )
    _sched_barrier()
    return (s0, s1, s2, s3, s4, s5, s6, s7), m


@gluon.jit
def _mask_8_scores(
    scores, tok_base, rel_lo, rel_hi, HAS_LEFT: gl.constexpr, HAS_RIGHT: gl.constexpr
):
    """Apply inclusive [rel_lo, rel_hi] tile-relative window mask to an 8-score tuple."""
    neg_inf = -float("inf")
    s0, s1, s2, s3, s4, s5, s6, s7 = scores
    if HAS_LEFT and HAS_RIGHT:
        s0 = gl.where((tok_base + 0 >= rel_lo) & (tok_base + 0 <= rel_hi), s0, neg_inf)
        s1 = gl.where((tok_base + 1 >= rel_lo) & (tok_base + 1 <= rel_hi), s1, neg_inf)
        s2 = gl.where((tok_base + 2 >= rel_lo) & (tok_base + 2 <= rel_hi), s2, neg_inf)
        s3 = gl.where((tok_base + 3 >= rel_lo) & (tok_base + 3 <= rel_hi), s3, neg_inf)
        s4 = gl.where((tok_base + 4 >= rel_lo) & (tok_base + 4 <= rel_hi), s4, neg_inf)
        s5 = gl.where((tok_base + 5 >= rel_lo) & (tok_base + 5 <= rel_hi), s5, neg_inf)
        s6 = gl.where((tok_base + 6 >= rel_lo) & (tok_base + 6 <= rel_hi), s6, neg_inf)
        s7 = gl.where((tok_base + 7 >= rel_lo) & (tok_base + 7 <= rel_hi), s7, neg_inf)
    elif HAS_LEFT:
        s0 = gl.where(tok_base + 0 >= rel_lo, s0, neg_inf)
        s1 = gl.where(tok_base + 1 >= rel_lo, s1, neg_inf)
        s2 = gl.where(tok_base + 2 >= rel_lo, s2, neg_inf)
        s3 = gl.where(tok_base + 3 >= rel_lo, s3, neg_inf)
        s4 = gl.where(tok_base + 4 >= rel_lo, s4, neg_inf)
        s5 = gl.where(tok_base + 5 >= rel_lo, s5, neg_inf)
        s6 = gl.where(tok_base + 6 >= rel_lo, s6, neg_inf)
        s7 = gl.where(tok_base + 7 >= rel_lo, s7, neg_inf)
    elif HAS_RIGHT:
        s0 = gl.where(tok_base + 0 <= rel_hi, s0, neg_inf)
        s1 = gl.where(tok_base + 1 <= rel_hi, s1, neg_inf)
        s2 = gl.where(tok_base + 2 <= rel_hi, s2, neg_inf)
        s3 = gl.where(tok_base + 3 <= rel_hi, s3, neg_inf)
        s4 = gl.where(tok_base + 4 <= rel_hi, s4, neg_inf)
        s5 = gl.where(tok_base + 5 <= rel_hi, s5, neg_inf)
        s6 = gl.where(tok_base + 6 <= rel_hi, s6, neg_inf)
        s7 = gl.where(tok_base + 7 <= rel_hi, s7, neg_inf)
    m = gl.maximum(
        gl.maximum(gl.maximum(s0, s1), gl.maximum(s2, s3)),
        gl.maximum(gl.maximum(s4, s5), gl.maximum(s6, s7)),
    )
    return (s0, s1, s2, s3, s4, s5, s6, s7), m


@gluon.jit
def _online_softmax_update(running_max, m_loc):
    """NaN-safe online softmax update supporting empty/all-masked tiles cleanly."""
    tile_max = gl.maximum(m_loc, _swizzle_xor16_f32(m_loc))
    tile_has_valid = tile_max > -float("inf")
    m_new = gl.maximum(running_max, tile_max)
    has_m = m_new > -float("inf")
    safe_m_new = gl.where(has_m, m_new, 0.0)
    old_w = gl.where(has_m & (running_max > -float("inf")), gl.exp2(running_max - safe_m_new), 0.0)
    cur_w = gl.where(tile_has_valid, gl.exp2(tile_max - safe_m_new), 0.0)
    safe_tile_max = gl.where(tile_has_valid, tile_max, 0.0)
    return m_new, old_w, cur_w, safe_tile_max


@gluon.jit
def _exp_sum_pack_8_lds(
    scores,
    tile_max,
    vs_lds_addr,
    off_base: gl.constexpr,
    inv_v_max,
    ORDERED: gl.constexpr = False,
):
    """Fused exp2(s - tile_max) + partial sum + dynamic value_scale UINT8 packing from LDS."""
    MAGIC: gl.constexpr = 8388608.0
    CAP: gl.constexpr = 8388863.0
    p0 = gl.exp2(scores[0] - tile_max)
    p1 = gl.exp2(scores[1] - tile_max)
    p2 = gl.exp2(scores[2] - tile_max)
    p3 = gl.exp2(scores[3] - tile_max)
    p4 = gl.exp2(scores[4] - tile_max)
    p5 = gl.exp2(scores[5] - tile_max)
    p6 = gl.exp2(scores[6] - tile_max)
    p7 = gl.exp2(scores[7] - tile_max)
    s_loc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
    w01, w23, w45, w67 = _lds_load_4u64(
        vs_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, True
    )
    r0 = gl.minimum(gl.fma(p0 * inv_v_max, _f32_lo(w01), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r1 = gl.minimum(gl.fma(p1 * inv_v_max, _f32_hi(w01), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r2 = gl.minimum(gl.fma(p2 * inv_v_max, _f32_lo(w23), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r3 = gl.minimum(gl.fma(p3 * inv_v_max, _f32_hi(w23), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r4 = gl.minimum(gl.fma(p4 * inv_v_max, _f32_lo(w45), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r5 = gl.minimum(gl.fma(p5 * inv_v_max, _f32_hi(w45), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r6 = gl.minimum(gl.fma(p6 * inv_v_max, _f32_lo(w67), MAGIC), CAP).to(gl.uint32, bitcast=True)
    r7 = gl.minimum(gl.fma(p7 * inv_v_max, _f32_hi(w67), MAGIC), CAP).to(gl.uint32, bitcast=True)
    IS_PURE: gl.constexpr = not ORDERED
    lo, hi, _, _ = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $5, $4, 0x00000400;\n\t"
        "v_perm_b32 $2, $7, $6, 0x00000400;\n\t"
        "v_perm_b32 $1, $9, $8, 0x00000400;\n\t"
        "v_perm_b32 $3, $11, $10, 0x00000400;\n\t"
        "v_perm_b32 $0, $2, $0, 0x05040100;\n\t"
        "v_perm_b32 $1, $3, $1, 0x05040100;",
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v",
        [r0, r1, r2, r3, r4, r5, r6, r7],
        dtype=(gl.uint32,) * 4,
        is_pure=IS_PURE,
        pack=1,
    )
    if IS_PURE:
        _sched_barrier()
    return _pack_u32x2(lo, hi), s_loc


@gluon.jit
def _acc8_update_biased(half_acc, pv, alpha, pv_scale, L1: gl.constexpr, L8: gl.constexpr):
    c = _unpack8(half_acc, L1)
    out = gl.inline_asm_elementwise(
        _ACC8_UPD_ASM,
        "=v,=v,=v,=v,=v,=v,=v,=v,=&v,=&v,=&v,=&v,0,1,2,3,4,5,6,7,v,v,v,v,v,v,v,v,v,v,v",
        [
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
            pv[0].to(gl.float32, bitcast=True),
            pv[1].to(gl.float32, bitcast=True),
            pv[2].to(gl.float32, bitcast=True),
            pv[3].to(gl.float32, bitcast=True),
            pv[4].to(gl.float32, bitcast=True),
            pv[5].to(gl.float32, bitcast=True),
            pv[6].to(gl.float32, bitcast=True),
            pv[7].to(gl.float32, bitcast=True),
            alpha,
            pv_scale,
            67108864.0,
        ],
        dtype=(gl.float32,) * 12,
        is_pure=True,
        pack=1,
    )
    return _pack8(out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], L8)


@gluon.jit
def _acc16_update_biased(acc_kp, pv0, pv1, alpha, pv_scale, L16: gl.constexpr):
    """Update [THREADS, 16] accumulator with two biased-init WMMA outputs."""
    NW: gl.constexpr = L16.warps_per_cta[0]
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    L8: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [NW, 1], [1, 0])
    lo, hi = gl.split(acc_kp.reshape([acc_kp.shape[0], 2, 8]).permute([0, 2, 1]))
    n_lo = _acc8_update_biased(lo, pv0, alpha, pv_scale, L1, L8)
    n_hi = _acc8_update_biased(hi, pv1, alpha, pv_scale, L1, L8)
    _sched_barrier()
    return gl.convert_layout(
        gl.join(n_lo, n_hi).permute([0, 2, 1]).reshape([acc_kp.shape[0], 16]), L16
    )


@gluon.jit
def _qk_wmma_d128_pass(
    kv_ld_lane_base,
    q0a,
    q0b,
    q1a,
    q1b,
    q2a,
    q2b,
    q3a,
    q3b,
    lds_off: gl.constexpr,
    BIASED_QK: gl.constexpr,
):
    """One 2-bank QK WMMA pass over D=128 (pins acc in v[0:7]/v[8:15] with zero bank copies)."""
    ka0, kb0, kc0, kd0 = _lds_load_quad_256(kv_ld_lane_base, lds_off)
    ka1, kb1, kc1, kd1 = _lds_load_quad_256(kv_ld_lane_base, lds_off + 2048)
    ka0, kb0, kc0, kd0 = _wait_dscnt_4u64(ka0, kb0, kc0, kd0)
    a0 = int8_wmma(q0a, ka0, None, 0, BIASED_QK, True)
    a0 = int8_wmma(q0b, kb0, a0, 0, BIASED_QK, True)
    a1 = int8_wmma(q0a, kc0, None, 1, BIASED_QK, True)
    a1 = int8_wmma(q0b, kd0, a1, 1, BIASED_QK, True)
    ka2, kb2, kc2, kd2 = _lds_load_quad_256(kv_ld_lane_base, lds_off + 4096)
    ka1, kb1, kc1, kd1 = _wait_dscnt_4u64(ka1, kb1, kc1, kd1)
    a0 = int8_wmma(q1a, ka1, a0, 0, BIASED_QK, True)
    a0 = int8_wmma(q1b, kb1, a0, 0, BIASED_QK, True)
    a1 = int8_wmma(q1a, kc1, a1, 1, BIASED_QK, True)
    a1 = int8_wmma(q1b, kd1, a1, 1, BIASED_QK, True)
    ka3, kb3, kc3, kd3 = _lds_load_quad_256(kv_ld_lane_base, lds_off + 6144)
    ka2, kb2, kc2, kd2 = _wait_dscnt_4u64(ka2, kb2, kc2, kd2)
    a0 = int8_wmma(q2a, ka2, a0, 0, BIASED_QK, True)
    a0 = int8_wmma(q2b, kb2, a0, 0, BIASED_QK, True)
    a1 = int8_wmma(q2a, kc2, a1, 1, BIASED_QK, True)
    a1 = int8_wmma(q2b, kd2, a1, 1, BIASED_QK, True)
    ka3, kb3, kc3, kd3 = _wait_dscnt_4u64(ka3, kb3, kc3, kd3)
    a0 = int8_wmma(q3a, ka3, a0, 0, BIASED_QK, True)
    a0 = int8_wmma(q3b, kb3, a0, 0, BIASED_QK, True)
    a1 = int8_wmma(q3a, kc3, a1, 1, BIASED_QK, True)
    a1 = int8_wmma(q3b, kd3, a1, 1, BIASED_QK, True)
    return a0, a1


@gluon.jit
def _merge_store_4warp_kp(
    smem_addr,
    acc_kp,
    my_scale16,
    out_rot_ptr,
    out_row_base,
    warp_id,
    lane,
    half,
    kp: gl.constexpr,
):
    """Merge 4 warps' scaled [128, 16] acc_kp in 8 KB LDS and write out_rot."""
    L1_4W: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    scaled = acc_kp * my_scale16
    lo, hi = gl.split(scaled.reshape([128, 2, 8]).permute([0, 2, 1]))
    a = _unpack8(lo, L1_4W)
    b = _unpack8(hi, L1_4W)

    st_base = smem_addr + (warp_id * 512 + lane * 16) * 4
    _lds_store_4u64(
        st_base,
        _pack_f32x2(a[0], a[1]),
        _pack_f32x2(a[2], a[3]),
        _pack_f32x2(a[4], a[5]),
        _pack_f32x2(a[6], a[7]),
        0,
        8,
        16,
        24,
        False,
    )
    _lds_store_4u64(
        st_base,
        _pack_f32x2(b[0], b[1]),
        _pack_f32x2(b[2], b[3]),
        _pack_f32x2(b[4], b[5]),
        _pack_f32x2(b[6], b[7]),
        32,
        40,
        48,
        56,
        True,
    )
    gl.barrier()

    base_g = smem_addr + (lane * 16 + warp_id * 4) * 4
    w0a, w0b, w1a, w1b = _lds_load_4u64(base_g, 0, 8, 2048, 2056, True)
    w2a, w2b, w3a, w3b = _lds_load_4u64(base_g, 4096, 4104, 6144, 6152, True)
    gl.barrier()
    d0 = kp * 32 + (warp_id >> 1) * 16 + half * 8 + (warp_id & 1) * 4
    gl.store(
        out_rot_ptr + out_row_base + d0 + 0,
        _f32_lo(w0a) + _f32_lo(w1a) + _f32_lo(w2a) + _f32_lo(w3a),
    )
    gl.store(
        out_rot_ptr + out_row_base + d0 + 1,
        _f32_hi(w0a) + _f32_hi(w1a) + _f32_hi(w2a) + _f32_hi(w3a),
    )
    gl.store(
        out_rot_ptr + out_row_base + d0 + 2,
        _f32_lo(w0b) + _f32_lo(w1b) + _f32_lo(w2b) + _f32_lo(w3b),
    )
    gl.store(
        out_rot_ptr + out_row_base + d0 + 3,
        _f32_hi(w0b) + _f32_hi(w1b) + _f32_hi(w2b) + _f32_hi(w3b),
    )


@gluon.jit
def _store_acc16_out(
    out_rot_ptr, out_row_base, acc_kp, inv_den, half, kp: gl.constexpr, L16: gl.constexpr
):
    """Store normalized acc_kp via one u64 base pointer."""
    NW: gl.constexpr = L16.warps_per_cta[0]
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    lo, hi = gl.split(acc_kp.reshape([acc_kp.shape[0], 2, 8]).permute([0, 2, 1]))
    c = _unpack8(lo, L1)
    out_u64 = out_rot_ptr.to(gl.pointer_type(gl.uint64)) + (out_row_base >> 1) + kp * 16 + half * 4
    gl.store(out_u64 + 0, _pack_f32x2(c[0] * inv_den, c[1] * inv_den))
    gl.store(out_u64 + 1, _pack_f32x2(c[2] * inv_den, c[3] * inv_den))
    gl.store(out_u64 + 2, _pack_f32x2(c[4] * inv_den, c[5] * inv_den))
    gl.store(out_u64 + 3, _pack_f32x2(c[6] * inv_den, c[7] * inv_den))
    d = _unpack8(hi, L1)
    gl.store(out_u64 + 8, _pack_f32x2(d[0] * inv_den, d[1] * inv_den))
    gl.store(out_u64 + 9, _pack_f32x2(d[2] * inv_den, d[3] * inv_den))
    gl.store(out_u64 + 10, _pack_f32x2(d[4] * inv_den, d[5] * inv_den))
    gl.store(out_u64 + 11, _pack_f32x2(d[6] * inv_den, d[7] * inv_den))
    _sched_barrier()


# ---------------------------------------------------------------------------
# Fused RDNA4 V=1 L=11 Uncentered Paged & 4-Token Sparse Attention Kernel
# ---------------------------------------------------------------------------
@gluon.jit
def _trellis_paged_attn_rdna4_kernel(
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
    v_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    page_table_ptr,  # [B, max_pages] int32 (dummy when not HAS_PAGE_TABLE)
    num_pages_ptr,  # [B] int32
    blk_table_ptr,  # [B, (Hkv,) max_blocks] int32 (dummy when not IS_SPARSE_BLK4)
    num_blocks_ptr,  # [B] int32 (dummy when not IS_SPARSE_BLK4)
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    out_rot_ptr,  # [B, H_eff, split_k, M_pad, D] fp32
    lse_ptr,  # [B, H_eff, split_k, M_pad] fp32 (base-2 log)
    k_bs_s0,
    k_sd_s0,
    k_sc_s0,
    v_bs_s0,
    v_sd_s0,
    v_sc_s0,
    pt_sb,
    pt_sp,
    bt_s0,
    bt_s1,
    seq_q,
    M_pad,
    num_pool_pages,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    split_k,
    H_eff,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_HEAD: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    MODE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    L_BITS: gl.constexpr,
):
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    NUM_WARPS: gl.constexpr = 4 if MODE == 0 else (BLOCK_M // 16)
    THREADS: gl.constexpr = NUM_WARPS * 32
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    N_KPAIRS: gl.constexpr = HEAD_DIM // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    L16: gl.constexpr = gl.BlockedLayout([1, 16], [32, 1], [NUM_WARPS, 1], [1, 0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    half_u = half.to(gl.uint32)
    b_byte = (lane16 & 3).to(gl.uint32)
    sel01 = ((b_byte + 4) << 8) | b_byte

    if MODE == 0:
        q_row_base = m_block * 16 + lane16.to(gl.int64)
    else:
        q_row_base = m_block * BLOCK_M + warp_id.to(gl.int64) * 16 + lane16.to(gl.int64)

    if IS_SPARSE_BLK4:
        active_items = gl.maximum(
            0, gl.minimum(gl.load(num_blocks_ptr + b).to(gl.int32), max_blocks)
        )
        total_tiles = (active_items + 15) // 16
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * PAGE_TOK
        total_tiles = (active_items + 63) // 64

    if HAS_WINDOW:
        active_tail = (
            gl.maximum(0, gl.minimum(gl.load(tail_len_ptr + b).to(gl.int32), tail_cap)).to(gl.int64)
            if HAS_TAIL_LEN
            else gl.zeros((), dtype=gl.int64)
        )
        zero64 = gl.zeros((), dtype=gl.int64)
        frozen_tokens = active_items.to(gl.int64)
        total_kv = frozen_tokens + active_tail
        seq_q64 = zero64 + seq_q
        eff_wl = gl.minimum(zero64 + window_left, total_kv)
        eff_wr = gl.minimum(zero64 + window_right, total_kv + seq_q64)
        global_query_start = total_kv - seq_q64

        if PACK_GQA:
            q_tile_first = m_block * BLOCK_M
            q_tile_last = gl.minimum(q_tile_first + BLOCK_M, GQA * seq_q64) - 1
            same_head = (q_tile_first // seq_q64) == (q_tile_last // seq_q64)
            q_idx_min = gl.where(same_head, q_tile_first % seq_q64, 0)
            q_idx_max = gl.where(same_head, q_tile_last % seq_q64, seq_q64 - 1)
            q_idx_row = q_row_base % seq_q64
        else:
            q_idx_min = m_block * BLOCK_M
            q_idx_max = gl.minimum(q_idx_min + BLOCK_M, seq_q64) - 1
            q_idx_row = q_row_base

        k_min = gl.maximum(0, global_query_start + q_idx_min - eff_wl) if HAS_WIN_LEFT else zero64
        k_max_excl = (
            gl.minimum(frozen_tokens, gl.maximum(0, global_query_start + q_idx_max + eff_wr + 1))
            if HAS_WIN_RIGHT
            else frozen_tokens
        )
        vis_t_start = gl.minimum(total_tiles.to(gl.int64), k_min // 64).to(gl.int32)
        vis_t_end = gl.maximum(
            vis_t_start,
            gl.minimum(total_tiles.to(gl.int64), (k_max_excl + 63) // 64).to(gl.int32),
        )
        vis_tiles = vis_t_end - vis_t_start
        tiles_per_split = (vis_tiles + split_k - 1) // split_k
        t_start = gl.minimum(vis_t_end, vis_t_start + split_id.to(gl.int32) * tiles_per_split)
        t_end = gl.minimum(vis_t_end, t_start + tiles_per_split)

        q_pos_row = global_query_start + q_idx_row
        k_lo_clamped = (
            gl.maximum(0, gl.minimum(frozen_tokens, q_pos_row - eff_wl)).to(gl.int32)
            if HAS_WIN_LEFT
            else gl.zeros([THREADS], gl.int32, layout)
        )
        k_hi_clamped = (
            gl.maximum(-1, gl.minimum(frozen_tokens, q_pos_row + eff_wr)).to(gl.int32)
            if HAS_WIN_RIGHT
            else gl.zeros([THREADS], gl.int32, layout)
        )
    else:
        tiles_per_split = (total_tiles + split_k - 1) // split_k
        t_start = split_id.to(gl.int32) * tiles_per_split
        t_end = gl.minimum(t_start + tiles_per_split, total_tiles)

    bh_row_base = bh_eff * M_pad + q_row_base
    q_scale = gl.load(q_scale_ptr + bh_row_base)
    BIASED_QK: gl.constexpr = HEAD_DIM == 128
    q_s_mul = q_scale * 67108864.0
    q_s_off = q_scale * -10680707.0

    Q_IN_REG: gl.constexpr = HEAD_DIM == 128
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64))
    q_row_u64 = bh_row_base * (HEAD_DIM // 8) + half.to(gl.int64) * 2
    if Q_IN_REG:
        q0a = gl.load(q_u64_ptr + q_row_u64 + 0)
        q0b = gl.load(q_u64_ptr + q_row_u64 + 1)
        q1a = gl.load(q_u64_ptr + q_row_u64 + 4)
        q1b = gl.load(q_u64_ptr + q_row_u64 + 5)
        q2a = gl.load(q_u64_ptr + q_row_u64 + 8)
        q2b = gl.load(q_u64_ptr + q_row_u64 + 9)
        q3a = gl.load(q_u64_ptr + q_row_u64 + 12)
        q3b = gl.load(q_u64_ptr + q_row_u64 + 13)

    # Single shared-memory allocation:
    # - MODE 0: 8 KB; warp-local [k_scale (0..63), v_scale (64..127), valid_bias (128..191),
    #           scratch (192..255)] live at warp_lds_base before V transpose.
    # - MODE 1: 32 KB; [k_scale (0..255), v_scale (256..511), valid_bias (512..767),
    #           vmax (768..1023)] live at smem_addr + 16384 (disjoint from K & V halves).
    SMEM_WORDS: gl.constexpr = 2048 if MODE == 0 else 8192
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    META_BASE_OFF: gl.constexpr = 0 if MODE == 0 else 16384
    VS_LDS_OFF: gl.constexpr = 64 if MODE == 0 else 256
    VB_LDS_OFF: gl.constexpr = 128 if MODE == 0 else 512
    AUX_LDS_OFF: gl.constexpr = 192 if MODE == 0 else 768

    acc0 = gl.zeros([THREADS, 16], gl.float32, L16)
    acc1 = gl.zeros([THREADS, 16], gl.float32, L16)
    acc2 = gl.zeros([THREADS, 16], gl.float32, L16)
    acc3 = gl.zeros([THREADS, 16], gl.float32, L16)
    if HEAD_DIM == 256:
        acc4 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc5 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc6 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc7 = gl.zeros([THREADS, 16], gl.float32, L16)

    running_max = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([THREADS], gl.float32, layout)

    w_tok = warp_id & 3
    w_kp = warp_id >> 2
    col_tr = lane16 >> 2
    slot_tr = (col_tr & 1) * 2 + (col_tr >> 1)
    KP_SHARDED: gl.constexpr = (MODE == 1) and (NUM_WARPS == 8)
    warp_lds_base = smem_addr + (
        warp_id * 2048 if MODE == 0 else ((w_kp * 4096 if KP_SHARDED else 0) + w_tok * 512)
    )
    v_st_raw_base = warp_lds_base + (half * 64 + lane16) * 4
    v_ld_tr_base = warp_lds_base + (slot_tr * 16 + half * 8) * 4
    kv_st_lane_base = warp_lds_base + lane * 8
    kv_ld_lane_base = smem_addr + lane * 8

    h_k_bs_off = h_kv * (PAGE_TOK * K_WPB)
    h_v_bs_off = h_kv * (PAGE_TOK * V_WPB)
    h_meta_off = h_kv * PAGE_TOK
    pt_row = page_table_ptr + b * pt_sb
    bt_row = (
        blk_table_ptr + b * bt_s0 + (h_kv * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
    )

    for tile_idx in range(t_start, t_end):
        # Resolve compact int32 (page_id, tok_in_page) and tok_valid once per 64-token tile.
        if IS_SPARSE_BLK4:
            blk4_slot = tile_idx * 16 + w_tok * 4 + (lane16 >> 2)
            in_blks = blk4_slot < active_items
            raw_blk4 = gl.load(
                bt_row + gl.where(in_blks, blk4_slot, 0).to(gl.int64), mask=in_blks, other=-1
            ).to(gl.int32)
            if HAS_PAGE_TABLE:
                logical_p = raw_blk4 // BLKS4_PER_PAGE
                lp_ok = in_blks & (raw_blk4 >= 0) & (logical_p < max_pages)
                raw_page = gl.load(
                    pt_row + gl.where(lp_ok, logical_p, 0).to(gl.int64) * pt_sp,
                    mask=lp_ok,
                    other=-1,
                ).to(gl.int32)
                tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            else:
                raw_page = raw_blk4 // BLKS4_PER_PAGE
                tok_valid = in_blks & (raw_blk4 >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(tok_valid, (raw_blk4 % BLKS4_PER_PAGE) * 4 + (lane16 & 3), 0)
        else:
            tok_abs = tile_idx * 64 + w_tok * 16 + lane16
            in_seq = tok_abs < active_items
            logical_p = gl.where(in_seq, tok_abs // PAGE_TOK, 0)
            if HAS_PAGE_TABLE:
                raw_page = gl.load(
                    pt_row + logical_p.to(gl.int64) * pt_sp, mask=in_seq, other=-1
                ).to(gl.int32)
                tok_valid = in_seq & (raw_page >= 0) & (raw_page < num_pool_pages)
                page_id = gl.where(tok_valid, raw_page, 0)
            else:
                tok_valid = in_seq & (logical_p < num_pool_pages)
                page_id = gl.where(tok_valid, logical_p, 0)
            tok_in_page = gl.where(tok_valid, tok_abs % PAGE_TOK, 0)

        page_id64 = page_id.to(gl.int64)
        tok_in_p64 = tok_in_page.to(gl.int64)
        k_sc_tok = gl.load(
            k_scale_ptr + page_id64 * k_sc_s0 + h_meta_off + tok_in_p64, mask=tok_valid, other=0.0
        )
        v_sc_tok = gl.load(
            v_scale_ptr + page_id64 * v_sc_s0 + h_meta_off + tok_in_p64, mask=tok_valid, other=0.0
        )
        valid_bias = gl.where(tok_valid, 0.0, -float("inf"))
        v_wmax = _warp16_max_f32(v_sc_tok)

        if HAS_WINDOW:
            tile_k_base = tile_idx * 64
            rel_lo = (
                k_lo_clamped - tile_k_base
                if HAS_WIN_LEFT
                else gl.zeros([THREADS], gl.int32, layout)
            )
            rel_hi = (
                k_hi_clamped - tile_k_base
                if HAS_WIN_RIGHT
                else gl.zeros([THREADS], gl.int32, layout)
            )

        if MODE == 0:
            # Stage warp-local k_scale (0..63), v_scale (64..127), valid_bias (128..191).
            st_m0 = warp_lds_base + lane16 * 4
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m0, st_m0 + VS_LDS_OFF),
                gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
            )
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m0 + VB_LDS_OFF, st_m0 + AUX_LDS_OFF),
                valid_bias.to(gl.uint32, bitcast=True),
            )
            inv_v_max = gl.where(v_wmax > 0.0, 255.0 / gl.maximum(v_wmax, 1e-30), 0.0)
            v_ts = v_wmax * (1.0 / 255.0)

            k_seed_u32 = gl.load(k_seed_ptr + page_id64 * k_sd_s0 + h_meta_off + tok_in_p64).to(
                gl.uint32
            )
            k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * K_WPB
            qk_acc = None
            for kp in gl.static_range(N_KPAIRS):
                kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
                    k_tok_bs, half, half_u, k_seed_u32, kp, kp == N_KPAIRS - 1, K_BPW, L_BITS
                )
                if Q_IN_REG:
                    if kp == 0:
                        qa, qb = q0a, q0b
                    elif kp == 1:
                        qa, qb = q1a, q1b
                    elif kp == 2:
                        qa, qb = q2a, q2b
                    else:
                        qa, qb = q3a, q3b
                else:
                    qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
                    qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
                qk_acc = int8_wmma(qa, _pack_u32x2(kp0, kp1), qk_acc, 0, BIASED_QK, False)
                qk_acc = int8_wmma(qb, _pack_u32x2(kp2, kp3), qk_acc, 0, BIASED_QK, False)

            _wait_dscnt0()
            ld_m0 = warp_lds_base + (half * 8) * 4
            scores, m_loc = _scale_8_scores_lds(
                qk_acc, q_scale, q_s_mul, q_s_off, ld_m0, ld_m0 + VB_LDS_OFF, 0, BIASED_QK
            )
            if HAS_WINDOW:
                scores, m_loc = _mask_8_scores(
                    scores,
                    warp_id * 16 + half * 8,
                    rel_lo,
                    rel_hi,
                    HAS_WIN_LEFT,
                    HAS_WIN_RIGHT,
                )
            running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)
            p_u64, sum_loc = _exp_sum_pack_8_lds(
                scores, safe_tile_max, ld_m0 + VS_LDS_OFF, 0, inv_v_max
            )
            row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
            running_denom = gl.fma(running_denom, old_w, row_sum)
            pv_scale = cur_w * v_ts

            vp_id64 = page_id.to(gl.int64)
            vt_in64 = tok_in_page.to(gl.int64)
            v_seed_u32 = gl.load(v_seed_ptr + vp_id64 * v_sd_s0 + h_meta_off + vt_in64).to(
                gl.uint32
            )
            v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * V_WPB
            N_VHALVES_M0: gl.constexpr = 1 if HEAD_DIM == 128 else 2
            for vh in gl.static_range(N_VHALVES_M0):
                for kl in gl.static_range(4):
                    vp0, vp1, vp2, vp3 = _load_decode_16elems_tokmajor(
                        v_tok_bs,
                        half,
                        half_u,
                        v_seed_u32,
                        vh * 4 + kl,
                        (vh * 4 + kl) == N_KPAIRS - 1,
                        V_BPW,
                        L_BITS,
                    )
                    _store_v16x32_to_lds_nowait(v_st_raw_base, vp0, vp1, vp2, vp3, kl * 512)
                _wait_dscnt0()
                for kl in gl.static_range(4):
                    vt0, vt1 = _transpose_read_v16x32_pair_off(v_ld_tr_base, sel01, kl * 512)
                    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
                    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
                    if vh * 4 + kl == 0:
                        acc0 = _acc16_update_biased(acc0, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 1:
                        acc1 = _acc16_update_biased(acc1, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 2:
                        acc2 = _acc16_update_biased(acc2, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 3:
                        acc3 = _acc16_update_biased(acc3, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 4:
                        acc4 = _acc16_update_biased(acc4, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 5:
                        acc5 = _acc16_update_biased(acc5, pv0, pv1, old_w, pv_scale, L16)
                    elif vh * 4 + kl == 6:
                        acc6 = _acc16_update_biased(acc6, pv0, pv1, old_w, pv_scale, L16)
                    else:
                        acc7 = _acc16_update_biased(acc7, pv0, pv1, old_w, pv_scale, L16)
        else:
            N_HALVES: gl.constexpr = 1 if HEAD_DIM == 128 else 2
            N_LOC: gl.constexpr = 2 if KP_SHARDED else 4

            # Stage k_scale, v_scale, valid_bias, and warp v_max into disjoint META_BASE_OFF
            # (zero duplicate-address writes, zero extra barriers before K barrier!).
            st_m1 = smem_addr + META_BASE_OFF + (w_tok * 16 + lane16) * 4
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m1, st_m1 + VS_LDS_OFF),
                gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
            )
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m1 + VB_LDS_OFF, st_m1 + AUX_LDS_OFF),
                gl.where(half == 0, valid_bias, v_wmax).to(gl.uint32, bitcast=True),
            )

            k_seed_w = gl.load(k_seed_ptr + page_id64 * k_sd_s0 + h_meta_off + tok_in_p64).to(
                gl.uint32
            )
            k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * K_WPB
            qk0 = None
            qk1 = None
            qk2 = None
            qk3 = None
            ld_m1 = smem_addr + META_BASE_OFF + (half * 8) * 4

            for d_half in gl.static_range(N_HALVES):
                for loc in gl.static_range(N_LOC):
                    kp_t = d_half * 4 + (w_kp * 2 if KP_SHARDED else 0) + loc
                    kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
                        k_tok_bs,
                        half,
                        half_u,
                        k_seed_w,
                        kp_t,
                        (d_half == N_HALVES - 1) and (loc == N_LOC - 1),
                        K_BPW,
                        L_BITS,
                        LAST_LANE_MASK=(
                            (w_kp == 1)
                            if (KP_SHARDED and (d_half == N_HALVES - 1) and (loc == N_LOC - 1))
                            else None
                        ),
                    )
                    _lds_store_pair_256_nowait(
                        kv_st_lane_base,
                        _pack_u32x2(kp0, kp1),
                        _pack_u32x2(kp2, kp3),
                        d_half * 8192 + loc * 2048,
                    )
                _wait_dscnt0()
                gl.barrier()

                if N_HALVES == 1:
                    qk0, qk1 = _qk_wmma_d128_pass(
                        kv_ld_lane_base, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, 0, BIASED_QK
                    )
                    sa, m0 = _scale_8_scores_lds(
                        qk0, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 0, BIASED_QK
                    )
                    sb, m1 = _scale_8_scores_lds(
                        qk1, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 64, BIASED_QK
                    )
                    if HAS_WINDOW:
                        sa, m0 = _mask_8_scores(
                            sa, half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                        )
                        sb, m1 = _mask_8_scores(
                            sb, 16 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                        )
                    qk2, qk3 = _qk_wmma_d128_pass(
                        kv_ld_lane_base, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, 1024, BIASED_QK
                    )
                else:
                    k0a, k0b, k1a, k1b = _lds_load_quad_256(kv_ld_lane_base, d_half * 8192)
                    for kp_loc in gl.static_range(4):
                        qa = gl.load(q_u64_ptr + q_row_u64 + (d_half * 4 + kp_loc) * 4 + 0)
                        qb = gl.load(q_u64_ptr + q_row_u64 + (d_half * 4 + kp_loc) * 4 + 1)
                        k0a, k0b, k1a, k1b = _wait_dscnt_4u64(k0a, k0b, k1a, k1b)
                        k2a, k2b, k3a, k3b = _lds_load_quad_256(
                            kv_ld_lane_base, d_half * 8192 + kp_loc * 2048 + 1024
                        )
                        qk0 = int8_wmma(qa, k0a, qk0, 0, BIASED_QK, False)
                        qk0 = int8_wmma(qb, k0b, qk0, 0, BIASED_QK, False)
                        qk1 = int8_wmma(qa, k1a, qk1, 1, BIASED_QK, False)
                        qk1 = int8_wmma(qb, k1b, qk1, 1, BIASED_QK, False)
                        k2a, k2b, k3a, k3b = _wait_dscnt_4u64(k2a, k2b, k3a, k3b)
                        if kp_loc < 3:
                            k0a, k0b, k1a, k1b = _lds_load_quad_256(
                                kv_ld_lane_base, d_half * 8192 + (kp_loc + 1) * 2048
                            )
                        qk2 = int8_wmma(qa, k2a, qk2, 0, BIASED_QK, False)
                        qk2 = int8_wmma(qb, k2b, qk2, 0, BIASED_QK, False)
                        qk3 = int8_wmma(qa, k3a, qk3, 1, BIASED_QK, False)
                        qk3 = int8_wmma(qb, k3b, qk3, 1, BIASED_QK, False)

            if N_HALVES > 1:
                sa, m0 = _scale_8_scores_lds(
                    qk0, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 0, BIASED_QK
                )
                sb, m1 = _scale_8_scores_lds(
                    qk1, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 64, BIASED_QK
                )
                if HAS_WINDOW:
                    sa, m0 = _mask_8_scores(
                        sa, half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                    )
                    sb, m1 = _mask_8_scores(
                        sb, 16 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                    )
            sc, m2 = _scale_8_scores_lds(
                qk2, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 128, BIASED_QK
            )
            sd, m3 = _scale_8_scores_lds(
                qk3, q_scale, q_s_mul, q_s_off, ld_m1, ld_m1 + VB_LDS_OFF, 192, BIASED_QK
            )
            if HAS_WINDOW:
                sc, m2 = _mask_8_scores(
                    sc, 32 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                )
                sd, m3 = _mask_8_scores(
                    sd, 48 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
                )

            m_loc = gl.maximum(gl.maximum(m0, m1), gl.maximum(m2, m3))
            running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)

            vm0_u, vm1_u, vm2_u, vm3_u = _lds_load_4u32(
                smem_addr + META_BASE_OFF + AUX_LDS_OFF, 0, 64, 128, 192
            )
            v_tmax = gl.maximum(
                gl.maximum(vm0_u.to(gl.float32, bitcast=True), vm1_u.to(gl.float32, bitcast=True)),
                gl.maximum(vm2_u.to(gl.float32, bitcast=True), vm3_u.to(gl.float32, bitcast=True)),
            )
            inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
            v_ts = v_tmax * (1.0 / 255.0)

            vs_ld_m1 = ld_m1 + VS_LDS_OFF
            p_u64_0, sl0 = _exp_sum_pack_8_lds(sa, safe_tile_max, vs_ld_m1, 0, inv_v_max, BIASED_QK)
            p_u64_1, sl1 = _exp_sum_pack_8_lds(
                sb, safe_tile_max, vs_ld_m1, 64, inv_v_max, BIASED_QK
            )
            p_u64_2, sl2 = _exp_sum_pack_8_lds(
                sc, safe_tile_max, vs_ld_m1, 128, inv_v_max, BIASED_QK
            )
            p_u64_3, sl3 = _exp_sum_pack_8_lds(
                sd, safe_tile_max, vs_ld_m1, 192, inv_v_max, BIASED_QK
            )

            sum_loc = (sl0 + sl1) + (sl2 + sl3)
            row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
            running_denom = gl.fma(running_denom, old_w, row_sum)
            pv_scale = cur_w * v_ts

            vp_id64 = page_id.to(gl.int64)
            vt_in64 = tok_in_page.to(gl.int64)
            v_seed_w = gl.load(v_seed_ptr + vp_id64 * v_sd_s0 + h_meta_off + vt_in64).to(gl.uint32)
            v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * V_WPB
            for d_half in gl.static_range(N_HALVES):
                for loc in gl.static_range(N_LOC):
                    kp_t = d_half * 4 + (w_kp * 2 if KP_SHARDED else 0) + loc
                    vp0, vp1, vp2, vp3 = _load_decode_16elems_tokmajor(
                        v_tok_bs,
                        half,
                        half_u,
                        v_seed_w,
                        kp_t,
                        (d_half == N_HALVES - 1) and (loc == N_LOC - 1),
                        V_BPW,
                        L_BITS,
                        LAST_LANE_MASK=(
                            (w_kp == 1)
                            if (KP_SHARDED and (d_half == N_HALVES - 1) and (loc == N_LOC - 1))
                            else None
                        ),
                    )
                    _store_v16x32_to_lds_nowait(
                        v_st_raw_base,
                        vp0,
                        vp1,
                        vp2,
                        vp3,
                        (8192 if N_HALVES == 1 else d_half * 8192) + loc * 2048,
                    )
                _wait_dscnt0()
                for loc in gl.static_range(N_LOC):
                    vt0, vt1 = _transpose_read_v16x32_pair_off(
                        v_ld_tr_base,
                        sel01,
                        (8192 if N_HALVES == 1 else d_half * 8192) + loc * 2048,
                    )
                    _lds_store_pair_256_nowait(
                        kv_st_lane_base,
                        vt0,
                        vt1,
                        (8192 if N_HALVES == 1 else d_half * 8192) + loc * 2048,
                    )
                _wait_dscnt0()
                gl.barrier()

                v0a, v0b, v1a, v1b = _lds_load_quad_256(
                    kv_ld_lane_base, 8192 if N_HALVES == 1 else d_half * 8192
                )
                for kp_loc in gl.static_range(4):
                    v0a, v0b, v1a, v1b = _wait_dscnt_4u64(v0a, v0b, v1a, v1b)
                    v2a, v2b, v3a, v3b = _lds_load_quad_256(
                        kv_ld_lane_base,
                        (8192 if N_HALVES == 1 else d_half * 8192) + kp_loc * 2048 + 1024,
                    )
                    pv0 = uint8_int8_wmma(p_u64_0, v0a, None, 0, biased_init=True)
                    pv1 = uint8_int8_wmma(p_u64_0, v0b, None, 1, biased_init=True)
                    pv0 = uint8_int8_wmma(p_u64_1, v1a, pv0, 0, biased_init=False)
                    pv1 = uint8_int8_wmma(p_u64_1, v1b, pv1, 1, biased_init=False)
                    v2a, v2b, v3a, v3b = _wait_dscnt_4u64(v2a, v2b, v3a, v3b)
                    if kp_loc < 3:
                        v0a, v0b, v1a, v1b = _lds_load_quad_256(
                            kv_ld_lane_base,
                            (8192 if N_HALVES == 1 else d_half * 8192) + (kp_loc + 1) * 2048,
                        )
                    pv0 = uint8_int8_wmma(p_u64_2, v2a, pv0, 0, biased_init=False)
                    pv1 = uint8_int8_wmma(p_u64_2, v2b, pv1, 1, biased_init=False)
                    pv0 = uint8_int8_wmma(p_u64_3, v3a, pv0, 0, biased_init=False)
                    pv1 = uint8_int8_wmma(p_u64_3, v3b, pv1, 1, biased_init=False)
                    if d_half * 4 + kp_loc == 0:
                        acc0 = _acc16_update_biased(acc0, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 1:
                        acc1 = _acc16_update_biased(acc1, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 2:
                        acc2 = _acc16_update_biased(acc2, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 3:
                        acc3 = _acc16_update_biased(acc3, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 4:
                        acc4 = _acc16_update_biased(acc4, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 5:
                        acc5 = _acc16_update_biased(acc5, pv0, pv1, old_w, pv_scale, L16)
                    elif d_half * 4 + kp_loc == 6:
                        acc6 = _acc16_update_biased(acc6, pv0, pv1, old_w, pv_scale, L16)
                    else:
                        acc7 = _acc16_update_biased(acc7, pv0, pv1, old_w, pv_scale, L16)
            gl.barrier()

    out_row_base = ((bh_eff * split_k + split_id) * M_pad + q_row_base) * HEAD_DIM
    lse_split_base = (bh_eff * split_k + split_id) * M_pad + q_row_base

    if MODE == 0:
        gl.barrier()
        md_val = gl.where(half == 0, running_max, running_denom).to(gl.uint32, bitcast=True)
        md_st_addr = smem_addr + (half * 64 + warp_id * 16 + lane16) * 4
        gl.inline_asm(
            "ds_store_b32 $0, $1 offset:0;\n\ts_wait_dscnt 0x0;",
            ("v", "v"),
            [md_st_addr, md_val],
            (),
            is_pure=False,
        )
        gl.barrier()

        row_md_addr = smem_addr + lane16 * 4
        m0_u, m1_u, m2_u, m3_u = _lds_load_4u32(row_md_addr, 0, 64, 128, 192)
        d0_u, d1_u, d2_u, d3_u = _lds_load_4u32(row_md_addr, 256, 320, 384, 448)
        m0, m1 = m0_u.to(gl.float32, bitcast=True), m1_u.to(gl.float32, bitcast=True)
        m2, m3 = m2_u.to(gl.float32, bitcast=True), m3_u.to(gl.float32, bitcast=True)
        d0, d1 = d0_u.to(gl.float32, bitcast=True), d1_u.to(gl.float32, bitcast=True)
        d2, d3 = d2_u.to(gl.float32, bitcast=True), d3_u.to(gl.float32, bitcast=True)
        has0, has1, has2, has3 = d0 > 0.0, d1 > 0.0, d2 > 0.0, d3 > 0.0
        m_glob = gl.maximum(
            gl.maximum(gl.where(has0, m0, -float("inf")), gl.where(has1, m1, -float("inf"))),
            gl.maximum(gl.where(has2, m2, -float("inf")), gl.where(has3, m3, -float("inf"))),
        )
        safe_m_glob = gl.where(m_glob > -float("inf"), m_glob, 0.0)
        w0 = gl.where(has0, gl.exp2(m0 - safe_m_glob), 0.0)
        w1 = gl.where(has1, gl.exp2(m1 - safe_m_glob), 0.0)
        w2 = gl.where(has2, gl.exp2(m2 - safe_m_glob), 0.0)
        w3 = gl.where(has3, gl.exp2(m3 - safe_m_glob), 0.0)
        den_glob = d0 * w0 + d1 * w1 + d2 * w2 + d3 * w3
        has_any = den_glob > 0.0
        inv_den_glob = gl.where(has_any, 1.0 / gl.maximum(den_glob, 1e-30), 0.0)
        lse_val = gl.where(has_any, m_glob + gl.log2(gl.maximum(den_glob, 1e-30)), -float("inf"))
        my_w = gl.where(
            warp_id == 0, w0, gl.where(warp_id == 1, w1, gl.where(warp_id == 2, w2, w3))
        )
        my_scale16 = gl.convert_layout(my_w * inv_den_glob, gl.SliceLayout(1, L16))[
            :, None
        ].broadcast_to([THREADS, 16])
        gl.barrier()

        _merge_store_4warp_kp(
            smem_addr, acc0, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 0
        )
        _merge_store_4warp_kp(
            smem_addr, acc1, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 1
        )
        _merge_store_4warp_kp(
            smem_addr, acc2, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 2
        )
        _merge_store_4warp_kp(
            smem_addr, acc3, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 3
        )
        if HEAD_DIM == 256:
            _merge_store_4warp_kp(
                smem_addr, acc4, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 4
            )
            _merge_store_4warp_kp(
                smem_addr, acc5, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 5
            )
            _merge_store_4warp_kp(
                smem_addr, acc6, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 6
            )
            _merge_store_4warp_kp(
                smem_addr, acc7, my_scale16, out_rot_ptr, out_row_base, warp_id, lane, half, 7
            )
        gl.store(lse_ptr + lse_split_base, lse_val, mask=(warp_id == 0) & (half == 0))
    else:
        has_work = running_denom > 0.0
        inv_den = gl.where(has_work, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
        lse_val = gl.where(
            has_work, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
        )
        _store_acc16_out(out_rot_ptr, out_row_base, acc0, inv_den, half, 0, L16)
        _store_acc16_out(out_rot_ptr, out_row_base, acc1, inv_den, half, 1, L16)
        _store_acc16_out(out_rot_ptr, out_row_base, acc2, inv_den, half, 2, L16)
        _store_acc16_out(out_rot_ptr, out_row_base, acc3, inv_den, half, 3, L16)
        if HEAD_DIM == 256:
            _store_acc16_out(out_rot_ptr, out_row_base, acc4, inv_den, half, 4, L16)
            _store_acc16_out(out_rot_ptr, out_row_base, acc5, inv_den, half, 5, L16)
            _store_acc16_out(out_rot_ptr, out_row_base, acc6, inv_den, half, 6, L16)
            _store_acc16_out(out_rot_ptr, out_row_base, acc7, inv_den, half, 7, L16)
        gl.store(lse_ptr + lse_split_base, lse_val, mask=half == 0)


# ---------------------------------------------------------------------------
# Host Dispatch & Split-KV Orchestration
# ---------------------------------------------------------------------------
def _select_mode_and_block_m(m_real: int) -> tuple[int, int]:
    """Select RDNA4 Split-N (MODE=0) vs Cooperative (MODE=1) schedule."""
    if m_real <= 16:
        return 0, 16
    if m_real <= 64:
        return 1, 64
    return 1, 128


def _resolve_decode_windows(
    *,
    has_tail: bool,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
) -> tuple[int, int, int, int]:
    """Return ``(frozen_left, frozen_right, tail_left, tail_right)`` (``-1`` = unbounded)."""
    wl = int(window_left)
    wr = int(window_right)
    if wl >= 0 or wr >= 0:
        eff_wr = 0 if is_causal else wr
        return wl, eff_wr, wl, eff_wr
    if is_causal and has_tail:
        return -1, -1, -1, 0
    return -1, -1, -1, -1


def run_trellis_kv_attention_rdna4(
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    *,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    scale: float,
    is_causal: bool,
    active_pages_hint: _SymInt,
    window_left: _SymInt,
    window_right: _SymInt,
    key_bpw: int,
    value_bpw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute RDNA4 Trellis V=1 L=11 uncentered paged / 4-token sparse decode + live tail."""
    batch, q_heads, seq_q, head_dim = query.shape
    num_pool_pages, kv_heads, page_tokens, _ = key_bitstreams.shape
    dev = query.device

    final_out = torch.empty((batch, q_heads, seq_q, head_dim), dtype=query.dtype, device=dev)
    final_lse = torch.empty((batch, q_heads, seq_q), dtype=torch.float32, device=dev)
    if batch == 0:
        return final_out, final_lse

    is_sparse = block_indices is not None
    sparse_per_head = bool(is_sparse and block_indices is not None and block_indices.ndim == 3)
    max_pages = int(page_table.shape[1]) if page_table is not None else num_pool_pages
    max_blocks = int(block_indices.shape[-1]) if block_indices is not None else 0
    tail_cap = int(tail_key.shape[2]) if tail_key is not None else 0

    has_frozen = (num_pool_pages > 0) and (max_blocks > 0 if is_sparse else max_pages > 0)
    has_tail = (
        tail_key is not None and tail_value is not None and tail_len is not None and tail_cap > 0
    )
    has_sinks = sinks is not None

    if not has_frozen and not has_tail:
        final_out.zero_()
        if sinks is not None:
            final_lse.copy_(
                sinks.to(torch.float32).view(1, q_heads, 1).expand(batch, q_heads, seq_q)
            )
        else:
            final_lse.fill_(-float("inf"))
        return final_out, final_lse

    frozen_left, frozen_right, tail_left, tail_right = _resolve_decode_windows(
        has_tail=has_tail,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
    )
    gqa = q_heads // kv_heads
    pack_gqa = seq_q < 64
    h_eff = kv_heads if pack_gqa else q_heads
    m_real = (gqa * seq_q) if pack_gqa else seq_q

    m_pad = 1
    eff_split_k = 1
    out_rot = final_out
    lse = final_lse

    with device_context(dev):
        if has_frozen:
            mode, block_m = _select_mode_and_block_m(m_real)
            num_warps = 4 if mode == 0 else (block_m // 16)
            m_pad = triton.cdiv(m_real, block_m) * block_m
            m_blocks = m_pad // block_m

            if is_sparse:
                hint_blks = (
                    max_blocks
                    if active_pages_hint <= 0
                    else min(
                        max_blocks,
                        int(active_pages_hint) * (page_tokens // TRELLIS_KV_SPARSE_BLOCK_TOKENS),
                    )
                )
                total_tiles = max(1, triton.cdiv(hint_blks, 16))
            else:
                hint_pages = (
                    max_pages if active_pages_hint <= 0 else min(max_pages, int(active_pages_hint))
                )
                if frozen_left >= 0:
                    hint_pages = min(
                        hint_pages,
                        triton.cdiv(seq_q + frozen_left, page_tokens),
                    )
                total_tiles = max(1, triton.cdiv(max(1, hint_pages) * page_tokens, 64))

            base_ctas = batch * h_eff * m_blocks
            target_ctas = 128
            bytes_per_split = batch * h_eff * m_pad * head_dim * 4
            mem_cap_splits = max(1, (64 * 1024 * 1024) // max(1, bytes_per_split))
            if base_ctas >= target_ctas // 2:
                eff_split_k = 1
            else:
                max_splits = min(total_tiles, 32, mem_cap_splits)
                eff_split_k = min(max(1, max_splits), max(1, triton.cdiv(target_ctas, base_ctas)))

            q_int8 = torch.empty((batch, h_eff, m_pad, head_dim), dtype=torch.int8, device=dev)
            q_scale = torch.empty((batch, h_eff, m_pad), dtype=torch.float32, device=dev)
            out_rot = torch.empty(
                (batch, h_eff, eff_split_k, m_pad, head_dim), dtype=torch.float32, device=dev
            )
            lse = torch.empty((batch, h_eff, eff_split_k, m_pad), dtype=torch.float32, device=dev)

            _prep_query_int8_kernel[(batch * h_eff * m_pad,)](
                query,
                q_int8,
                q_scale,
                0 if batch <= 1 else query.stride(0),
                0 if q_heads <= 1 else query.stride(1),
                0 if seq_q <= 1 else query.stride(2),
                q_heads,
                kv_heads,
                seq_q,
                m_pad,
                scale,
                GQA=gqa,
                PACK_GQA=pack_gqa,
                D=head_dim,
                num_warps=1,
            )

            dummy_i32 = num_blocks if is_sparse else num_pages
            assert dummy_i32 is not None
            has_page_table = page_table is not None
            pt_arg = page_table if page_table is not None else dummy_i32
            np_arg = num_pages if num_pages is not None else dummy_i32
            pt_sb = 0 if (page_table is None or batch <= 1) else page_table.stride(0)
            pt_sp = 0 if (page_table is None or max_pages <= 1) else page_table.stride(1)
            bt_arg = block_indices if block_indices is not None else dummy_i32
            nb_arg = num_blocks if num_blocks is not None else dummy_i32
            bt_s0 = 0 if (block_indices is None or batch <= 1) else block_indices.stride(0)
            bt_s1 = (
                0
                if (block_indices is None or not sparse_per_head or kv_heads <= 1)
                else block_indices.stride(1)
            )
            tail_len_arg = tail_len if tail_len is not None else dummy_i32
            has_tail_len = tail_len is not None and tail_cap > 0

            _trellis_paged_attn_rdna4_kernel[(m_blocks, batch * h_eff, eff_split_k)](
                q_int8,
                q_scale,
                key_bitstreams,
                key_seeds,
                key_scale,
                value_bitstreams,
                value_seeds,
                value_scale,
                pt_arg,
                np_arg,
                bt_arg,
                nb_arg,
                tail_len_arg,
                out_rot,
                lse,
                0 if num_pool_pages <= 1 else key_bitstreams.stride(0),
                0 if num_pool_pages <= 1 else key_seeds.stride(0),
                0 if num_pool_pages <= 1 else key_scale.stride(0),
                0 if num_pool_pages <= 1 else value_bitstreams.stride(0),
                0 if num_pool_pages <= 1 else value_seeds.stride(0),
                0 if num_pool_pages <= 1 else value_scale.stride(0),
                pt_sb,
                pt_sp,
                bt_s0,
                bt_s1,
                seq_q,
                m_pad,
                num_pool_pages,
                max_pages,
                max_blocks,
                tail_cap,
                frozen_left,
                frozen_right,
                eff_split_k,
                h_eff,
                GQA=gqa,
                PACK_GQA=pack_gqa,
                HAS_PAGE_TABLE=has_page_table,
                IS_SPARSE_BLK4=is_sparse,
                SPARSE_PER_HEAD=sparse_per_head,
                HAS_WIN_LEFT=(not is_sparse) and (frozen_left >= 0),
                HAS_WIN_RIGHT=(not is_sparse) and (frozen_right >= 0),
                HAS_TAIL_LEN=has_tail_len,
                MODE=mode,
                BLOCK_M=block_m,
                HEAD_DIM=head_dim,
                PAGE_TOK=page_tokens,
                K_BPW=key_bpw,
                V_BPW=value_bpw,
                L_BITS=TRELLIS_KV_STATE_BITS,
                num_warps=num_warps,
                llvm_fn_attrs=_LLVM_FN_ATTRS,
            )

        m_pad_tail = 1
        tail_split_k = 1
        tail_out = final_out
        tail_lse = final_lse

        if has_tail:
            assert tail_key is not None
            assert tail_value is not None
            assert tail_len is not None
            block_m_t = 16 if m_real <= 16 else (32 if m_real <= 32 else 64)
            block_n_t = 32 if head_dim == 256 else 64
            m_pad_tail = triton.cdiv(m_real, block_m_t) * block_m_t
            m_blocks_t = m_pad_tail // block_m_t
            tail_tiles = triton.cdiv(tail_cap, block_n_t)
            base_ctas_t = batch * h_eff * m_blocks_t
            tail_split_k = min(
                max(1, tail_tiles),
                16,
                max(1, triton.cdiv(128, max(1, base_ctas_t))),
            )
            tail_out = torch.empty(
                (batch, h_eff, tail_split_k, m_pad_tail, head_dim), dtype=torch.float32, device=dev
            )
            tail_lse = torch.empty(
                (batch, h_eff, tail_split_k, m_pad_tail), dtype=torch.float32, device=dev
            )
            _live_tail_attn_kernel[(m_blocks_t, batch * h_eff, tail_split_k)](
                query,
                tail_key,
                tail_value,
                tail_len,
                tail_out,
                tail_lse,
                0 if batch <= 1 else query.stride(0),
                0 if q_heads <= 1 else query.stride(1),
                0 if seq_q <= 1 else query.stride(2),
                0 if batch <= 1 else tail_key.stride(0),
                0 if kv_heads <= 1 else tail_key.stride(1),
                0 if tail_cap <= 1 else tail_key.stride(2),
                0 if batch <= 1 else tail_value.stride(0),
                0 if kv_heads <= 1 else tail_value.stride(1),
                0 if tail_cap <= 1 else tail_value.stride(2),
                seq_q,
                tail_cap,
                m_pad_tail,
                tail_split_k,
                h_eff,
                scale,
                tail_left,
                tail_right,
                GQA=gqa,
                PACK_GQA=pack_gqa,
                HAS_LEFT=tail_left >= 0,
                HAS_RIGHT=tail_right >= 0,
                BLOCK_M=block_m_t,
                BLOCK_N=block_n_t,
                D=head_dim,
                num_warps=4,
            )

        sinks_arg = sinks if sinks is not None else final_lse
        sinks_stride = 0 if (sinks is None or q_heads <= 1) else sinks.stride(0)
        _split_kv_reduce_unrotate_kernel[(batch * q_heads * seq_q,)](
            out_rot,
            lse,
            tail_out,
            tail_lse,
            sinks_arg,
            final_out,
            final_lse,
            sinks_stride,
            q_heads,
            kv_heads,
            seq_q,
            m_pad,
            eff_split_k,
            m_pad_tail,
            tail_split_k,
            GQA=gqa,
            PACK_GQA=pack_gqa,
            D=head_dim,
            HAS_FROZEN=has_frozen,
            HAS_TAIL=has_tail,
            HAS_SINKS=has_sinks,
            num_warps=1,
        )

    return final_out, final_lse
