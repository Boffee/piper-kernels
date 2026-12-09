"""Shared RDNA4 Gluon ISA primitives for Trellis V=1 L=11 decode and prefill kernels."""

# Gluon JIT helpers use uppercase constexpr conventions and untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


# Pinned even/odd VOPD accumulator tables (v[16:143] for D=256, v[16:79] for D=128).
# Scaling acc FIRST hides uint8_int8_wmma writeback latency on v[0:7]/v[8:15], and subtracting
# the WMMA bias (0xbe22f983 = -0x3e22f983) before scaling eliminates FP32 cancellation error
# in 12 VOPD cycles with zero scratch VGPRs.
def _make_vopd_acc_asm(base: int, pv_base: int) -> str:
    p = pv_base
    a = base
    return "\n\t".join(
        [
            f"v_dual_mul_f32 v{a + 0}, $24, v{a + 0} :: v_dual_mul_f32 v{a + 1}, $24, v{a + 1};",
            f"v_dual_mul_f32 v{a + 2}, $24, v{a + 2} :: v_dual_mul_f32 v{a + 3}, $24, v{a + 3};",
            f"v_dual_mul_f32 v{a + 4}, $24, v{a + 4} :: v_dual_mul_f32 v{a + 5}, $24, v{a + 5};",
            f"v_dual_mul_f32 v{a + 6}, $24, v{a + 6} :: v_dual_mul_f32 v{a + 7}, $24, v{a + 7};",
            f"v_dual_add_f32 v{p + 0}, $26, v{p + 0} :: v_dual_add_f32 v{p + 1}, $26, v{p + 1};",
            f"v_dual_add_f32 v{p + 2}, $26, v{p + 2} :: v_dual_add_f32 v{p + 3}, $26, v{p + 3};",
            f"v_dual_add_f32 v{p + 4}, $26, v{p + 4} :: v_dual_add_f32 v{p + 5}, $26, v{p + 5};",
            f"v_dual_add_f32 v{p + 6}, $26, v{p + 6} :: v_dual_add_f32 v{p + 7}, $26, v{p + 7};",
            f"v_dual_fmac_f32 v{a + 0}, $25, v{p + 0} :: v_dual_fmac_f32 v{a + 1}, $25, v{p + 1};",
            f"v_dual_fmac_f32 v{a + 2}, $25, v{p + 2} :: v_dual_fmac_f32 v{a + 3}, $25, v{p + 3};",
            f"v_dual_fmac_f32 v{a + 4}, $25, v{p + 4} :: v_dual_fmac_f32 v{a + 5}, $25, v{p + 5};",
            f"v_dual_fmac_f32 v{a + 6}, $25, v{p + 6} :: v_dual_fmac_f32 v{a + 7}, $25, v{p + 7};",
        ]
    )


def _make_vopd_acc_con(base: int, pv_base: int) -> str:
    outs = ",".join(f"={{v{base + i}}}" for i in range(8))
    tied = ",".join(str(i) for i in range(8))
    pvs = ",".join(f"{{v{pv_base + i}}}" for i in range(8))
    return f"{outs},{tied},{pvs},v,v,s"


_INIT_ACC8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_dual_mov_b32 v{16 + idx * 8 + j}, 0 :: v_dual_mov_b32 v{16 + idx * 8 + j + 1}, 0;"
            for j in (0, 2, 4, 6)
        )
        for idx in range(16)
    )
)
_INIT_ACC8_CON = gl.constexpr(
    tuple(",".join(f"={{v{16 + idx * 8 + i}}}" for i in range(8)) + ",v" for idx in range(16))
)
_UPD_ACC8_VOPD_ASM = gl.constexpr(
    tuple(_make_vopd_acc_asm(16 + idx * 8, (idx & 1) * 8) for idx in range(16))
)
_UPD_ACC8_VOPD_CON = gl.constexpr(
    tuple(_make_vopd_acc_con(16 + idx * 8, (idx & 1) * 8) for idx in range(16))
)

# Pinned v[0:7] / v[8:15] int32->f32 + q_scale dual-issue VOPD multiply (hides scale/mask LDS).
_CVT_SCALE_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [*(f"v_cvt_f32_i32 ${i}, v{b + i};" for i in range(8))]
            + [
                f"v_dual_mul_f32 v{b + j}, $16, v{b + j} :: "
                f"v_dual_mul_f32 v{b + j + 1}, $16, v{b + j + 1};"
                for j in (0, 2, 4, 6)
            ]
        )
        for b in (0, 8)
    )
)
_CVT_SCALE_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7,v" for b in (0, 8))
)

# In-place int32 add into pinned v[0:7] / v[8:15] for 2-warp Split-D QK partial merge.
_ADD_QK8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(f"v_add_nc_u32 v{b + i}, v{b + i}, ${16 + i};" for i in range(8))
        for b in (0, 8)
    )
)
_ADD_QK8_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7,v,v,v,v,v,v,v,v"
        for b in (0, 8)
    )
)


# ---------------------------------------------------------------------------
# Bit-Packing, Barriers, and LDS Load/Store Primitives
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
def _gload_b128_u32x4(base_ptr, word_off):
    """Load 4 aligned uint32 words via two contiguous u64 loads (merges to global_load_b128)."""
    p64 = base_ptr.to(gl.pointer_type(gl.uint64)) + (word_off >> 1).to(gl.int64)
    lo = gl.load(p64)
    hi = gl.load(p64 + 1)
    return lo.to(gl.uint32), (lo >> 32).to(gl.uint32), hi.to(gl.uint32), (hi >> 32).to(gl.uint32)


@gluon.jit
def _sched_barrier():
    """Compiler scheduling fence preventing LLVM SLP / live-range bloat across stages."""
    gl.inline_asm("", (), [], (), is_pure=False)


@gluon.jit
def _wait_dscnt0():
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)


@gluon.jit
def _barrier_signal():
    """Split-phase RDNA4 workgroup barrier signal (overlaps compute before _barrier_wait)."""
    gl.inline_asm("s_barrier_signal -1;", (), [], (), is_pure=False)


@gluon.jit
def _barrier_wait():
    """Split-phase RDNA4 workgroup barrier wait."""
    gl.inline_asm("s_barrier_wait -1;", (), [], (), is_pure=False)


@gluon.jit
def _wait_dscnt_2u64(a, b, CNT: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{CNT:x};",
        "=v,=v,0,1",
        [a, b],
        dtype=(gl.uint64, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_dscnt_4u64(a, b, c, d, CNT: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{CNT:x};",
        "=v,=v,=v,=v,0,1,2,3",
        [a, b, c, d],
        dtype=(gl.uint64,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_dscnt_6u64(a, b, c, d, e, f):
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0;",
        "=v,=v,=v,=v,=v,=v,0,1,2,3,4,5",
        [a, b, c, d, e, f],
        dtype=(gl.uint64,) * 6,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_dscnt_8u64(a, b, c, d, e, f, g, h):
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0;",
        "=v,=v,=v,=v,=v,=v,=v,=v,0,1,2,3,4,5,6,7",
        [a, b, c, d, e, f, g, h],
        dtype=(gl.uint64,) * 8,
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
def _lds_load_2u64(base_addr, o0: gl.constexpr, o1: gl.constexpr, WAIT: gl.constexpr = False):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if WAIT else ""
    return gl.inline_asm_elementwise(
        f"ds_load_b64 $0, $2 offset:{o0};\n\tds_load_b64 $1, $2 offset:{o1};{tail}",
        "=&v,=&v,v",
        [base_addr],
        dtype=(gl.uint64, gl.uint64),
        is_pure=False,
        pack=1,
    )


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
def _lds_store_pair_256_nowait(base_addr, v0, v1, off0: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{off0};\n\tds_store_b64 $0, $2 offset:{off0 + 256};",
        ("v", "v", "v"),
        [base_addr, v0, v1],
        (),
        is_pure=False,
    )


@gluon.jit
def _lds_store_pair_32_nowait(base_addr, v0, v1, off0: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{off0};\n\tds_store_b64 $0, $2 offset:{off0 + 32};",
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
def _swizzle_xor16_u32(x):
    return gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $1 offset:0x401f;\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [x],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _warp16_max_f32(v):
    """Reduce max across lane16 = 0..15 within each half-wave (4 ds_swizzle instructions)."""
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x041f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x081f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x101f"))
    v = gl.maximum(v, _swizzle_xor_f32(v, "0x201f"))
    return v


# ---------------------------------------------------------------------------
# Codebook Decode (v_dot4_u32_u8, 2-6 bpw) & Bank-Free In-Register V-Transpose
# ---------------------------------------------------------------------------
@gluon.jit
def _hoist_rdna4_consts(L_BITS: gl.constexpr):
    """Hoist decode, perm, masking, and de-bias constants into SGPRs once per CTA."""
    L_MASK_VAL: gl.constexpr = (1 << L_BITS) - 1
    s_mask = gl.inline_asm(f"s_mov_b32 $0, {L_MASK_VAL};", ("=s",), [], gl.uint32, is_pure=True)
    s_mul = gl.inline_asm("s_mov_b32 $0, 0x9e3779;", ("=s",), [], gl.uint32, is_pure=True)
    s_3f = gl.inline_asm("s_mov_b32 $0, 0x3f3f3f3f;", ("=s",), [], gl.uint32, is_pure=True)
    s_m32002 = gl.inline_asm("s_mov_b32 $0, -32002;", ("=s",), [], gl.uint32, is_pure=True)
    s_p0 = gl.inline_asm("s_mov_b32 $0, 0x00000501;", ("=s",), [], gl.uint32, is_pure=True)
    s_p1 = gl.inline_asm("s_mov_b32 $0, 0x05040100;", ("=s",), [], gl.uint32, is_pure=True)
    s_p400 = gl.inline_asm("s_mov_b32 $0, 0x00000400;", ("=s",), [], gl.uint32, is_pure=True)
    s_neginf = gl.inline_asm("s_mov_b32 $0, 0xff800000;", ("=s",), [], gl.uint32, is_pure=True)
    s_neg_bias = gl.inline_asm("s_mov_b32 $0, 0xbe22f983;", ("=s",), [], gl.float32, is_pure=True)
    return s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias


@gluon.jit
def _decode_4w_from_win(
    win,
    K: gl.constexpr,
    L: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
    SHIFT0: gl.constexpr = 0,
):
    """Decode 4 consecutive Fix8+Rnd V=1 int8 weights via v_dot4_u32_u8 (15 zero-literal ops)."""
    first_op: gl.constexpr = (
        "v_and_b32 $0, $5, $4;" if SHIFT0 == 0 else f"v_bfe_u32 $0, $4, {SHIFT0}, {L};"
    )
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=(
            f"{first_op}\n\t"
            f"v_bfe_u32 $1, $4, {SHIFT0 + K}, {L};\n\t"
            f"v_bfe_u32 $2, $4, {SHIFT0 + 2 * K}, {L};\n\t"
            f"v_bfe_u32 $3, $4, {SHIFT0 + 3 * K}, {L};\n\t"
            "v_mul_u32_u24 $0, $6, $0;\n\t"
            "v_mul_u32_u24 $1, $6, $1;\n\t"
            "v_mul_u32_u24 $2, $6, $2;\n\t"
            "v_mul_u32_u24 $3, $6, $3;\n\t"
            "v_dot4_u32_u8 $0, $0, $7, $8;\n\t"
            "v_dot4_u32_u8 $1, $1, $7, $8;\n\t"
            "v_dot4_u32_u8 $2, $2, $7, $8;\n\t"
            "v_dot4_u32_u8 $3, $3, $7, $8;\n\t"
            "v_perm_b32 $0, $1, $0, $9;\n\t"
            "v_perm_b32 $2, $3, $2, $9;\n\t"
            "v_perm_b32 $0, $2, $0, $10;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,s,s,s,s,s,s",
        args=[win, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def _decode_8w_from_win(
    win, K: gl.constexpr, L: gl.constexpr, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
):
    return (
        _decode_4w_from_win(win, K, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 0),
        _decode_4w_from_win(win, K, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 4 * K),
    )


@gluon.jit
def _decode_k4_16_dot4(r0, r1, r2, L: gl.constexpr, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1):
    w1 = _alignbit(r1, r0, 16)
    w3 = _alignbit(r2, r1, 16)
    return (
        _decode_4w_from_win(r0, 4, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 0),
        _decode_4w_from_win(w1, 4, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 0),
        _decode_4w_from_win(r1, 4, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 0),
        _decode_4w_from_win(w3, 4, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, 0),
    )


@gluon.jit
def _load_overlap_circular(
    tok_bs_ptr,
    word_off,
    half,
    IS_LAST: gl.constexpr,
    LAST_LANE_MASK=None,
):
    """Load the trailing overlap bitstream word, wrapping to word 0 on the final slice."""
    if not IS_LAST:
        return gl.load(tok_bs_ptr + word_off)
    wrap_cond = (half == 1) if LAST_LANE_MASK is None else ((half == 1) & LAST_LANE_MASK)
    return gl.load(tok_bs_ptr + gl.where(wrap_cond, 0, word_off))


@gluon.jit
def _load_raw_16elems_tokmajor(
    tok_bs_ptr,
    half,
    k_pair,
    IS_LAST: gl.constexpr,
    K: gl.constexpr,
    LAST_LANE_MASK=None,
):
    """Issue raw bitstream loads for 16 elements without decoding (enables batched MLP)."""
    if K == 2:
        wb = k_pair * 2 + half
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = _load_overlap_circular(tok_bs_ptr, wb + 1, half, IS_LAST, LAST_LANE_MASK)
        return r0, r1, r0, r0
    elif K == 3:
        wb = k_pair * 3 + half
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = _load_overlap_circular(tok_bs_ptr, wb + 2, half, IS_LAST, LAST_LANE_MASK)
        return r0, r1, r2, r0
    elif K == 4:
        wb = k_pair * 4 + half * 2
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = _load_overlap_circular(tok_bs_ptr, wb + 2, half, IS_LAST, LAST_LANE_MASK)
        return r0, r1, r2, r0
    elif K == 5:
        wb = k_pair * 5 + half * 2
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = gl.load(tok_bs_ptr + wb + 2)
        r3 = _load_overlap_circular(tok_bs_ptr, wb + 3, half, IS_LAST, LAST_LANE_MASK)
        return r0, r1, r2, r3
    else:
        wb = k_pair * 6 + half * 3
        r0 = gl.load(tok_bs_ptr + wb)
        r1 = gl.load(tok_bs_ptr + wb + 1)
        r2 = gl.load(tok_bs_ptr + wb + 2)
        r3 = _load_overlap_circular(tok_bs_ptr, wb + 3, half, IS_LAST, LAST_LANE_MASK)
        return r0, r1, r2, r3


@gluon.jit
def _decode_raw_16elems_tokmajor(
    raw,
    half,
    half_u,
    K: gl.constexpr,
    L: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Decode pre-loaded raw bitstream words into 4 packed int8x4 uint32 words."""
    r0, r1, r2, r3 = raw
    if K == 2:
        p0, p1 = _decode_8w_from_win(r0, 2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
        p2, p3 = _decode_8w_from_win(
            _alignbit(r1, r0, 16), 2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
        )
        return p0, p1, p2, p3
    elif K == 3:
        sh0 = half_u << 4
        win0 = _alignbit(r1, r0, sh0)
        win1 = _alignbit(gl.where(half == 0, r1, r2), gl.where(half == 0, r0, r1), 24 - sh0)
        p0, p1 = _decode_8w_from_win(win0, 3, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
        p2, p3 = _decode_8w_from_win(win1, 3, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
        return p0, p1, p2, p3
    elif K == 4:
        return _decode_k4_16_dot4(r0, r1, r2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
    elif K == 5:
        sh0 = half_u << 4
        return (
            _decode_4w_from_win(
                _alignbit(r1, r0, sh0), 5, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
            ),
            _decode_4w_from_win(
                _alignbit(gl.where(half == 0, r1, r2), gl.where(half == 0, r0, r1), 20 - sh0),
                5,
                L,
                s_mask,
                s_mul,
                s_3f,
                s_m32002,
                s_p0,
                s_p1,
            ),
            _decode_4w_from_win(
                _alignbit(r2, r1, 8 + sh0), 5, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
            ),
            _decode_4w_from_win(
                _alignbit(gl.where(half == 0, r2, r3), gl.where(half == 0, r1, r2), 28 - sh0),
                5,
                L,
                s_mask,
                s_mul,
                s_3f,
                s_m32002,
                s_p0,
                s_p1,
            ),
        )
    else:
        return (
            _decode_4w_from_win(r0, 6, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1),
            _decode_4w_from_win(
                _alignbit(r1, r0, 24), 6, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
            ),
            _decode_4w_from_win(
                _alignbit(r2, r1, 16), 6, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
            ),
            _decode_4w_from_win(
                _alignbit(r3, r2, 8), 6, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
            ),
        )


@gluon.jit
def _load_decode_16elems_tokmajor(
    tok_bs_ptr,
    half,
    half_u,
    k_pair,
    IS_LAST: gl.constexpr,
    K: gl.constexpr,
    L: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
    LAST_LANE_MASK=None,
):
    """Load & decode 16 consecutive int8 weights from token-major [page, h_kv, tok, WPB]."""
    raw = _load_raw_16elems_tokmajor(tok_bs_ptr, half, k_pair, IS_LAST, K, LAST_LANE_MASK)
    return _decode_raw_16elems_tokmajor(
        raw, half, half_u, K, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )


@gluon.jit
def _v_transpose_coords(t4, g4, half, warp_v_base):
    """Compute bank-free 4x4 V-transpose perm selectors and split/pair LDS base addresses."""
    t_word = g4 & 1
    d_in4 = ((t4 & 1) << 1) | (t4 >> 1)
    sel_tr1 = gl.where((t4 & 1) == 0, 0x05010400, 0x03070206).to(gl.uint32)
    sel_tr2 = gl.where((t4 >> 1) == 0, 0x05040100, 0x03020706).to(gl.uint32)
    common = warp_v_base + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
    return t_word, sel_tr1, sel_tr2, common + half * 2048, common + half * 256


@gluon.jit
def _swizzle4_nowait(p0, p1, p2, p3, mask_hex: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ds_swizzle_b32 $0, $4 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $1, $5 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $2, $6 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $3, $7 offset:{mask_hex};",
        "=&v,=&v,=&v,=&v,v,v,v,v",
        [p0, p1, p2, p3],
        dtype=(gl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_perm4(t0, t1, t2, t3, p0, p1, p2, p3, sel, WAIT_CNT: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{WAIT_CNT:x};\n\t"
        "v_perm_b32 $0, $0, $8, $12;\n\t"
        "v_perm_b32 $1, $1, $9, $12;\n\t"
        "v_perm_b32 $2, $2, $10, $12;\n\t"
        "v_perm_b32 $3, $3, $11, $12;",
        "=v,=v,=v,=v,0,1,2,3,v,v,v,v,v",
        [t0, t1, t2, t3, p0, p1, p2, p3, sel],
        dtype=(gl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _transpose_4x4_inreg_single(p0, p1, p2, p3, sel_tr1, sel_tr2):
    t0, t1, t2, t3 = _swizzle4_nowait(p0, p1, p2, p3, "0x041f")
    o0, o1, o2, o3 = _wait_perm4(t0, t1, t2, t3, p0, p1, p2, p3, sel_tr1, 0)
    t0, t1, t2, t3 = _swizzle4_nowait(o0, o1, o2, o3, "0x081f")
    return _wait_perm4(t0, t1, t2, t3, o0, o1, o2, o3, sel_tr2, 0)


@gluon.jit
def _transpose_4x4_inreg_pair(va0, va1, va2, va3, vb0, vb1, vb2, vb3, sel_tr1, sel_tr2):
    """Interleaved 4x4 in-register transpose of two 16-dim V slices (halves ds_swizzle waits)."""
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x041f")
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x041f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr1, 4)
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x081f")
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr1, 4)
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x081f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr2, 4)
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr2, 0)
    return va0, va1, va2, va3, vb0, vb1, vb2, vb3


@gluon.jit
def _add_qk8_pinned(qk, o01, o23, o45, o67, bank: gl.constexpr):
    """Add 8 int32 QK partials unpacked from 4 u64s in-place into pinned v[0:7] or v[8:15]."""
    return gl.inline_asm_elementwise(
        _ADD_QK8_ASM[bank],
        _ADD_QK8_CON[bank],
        [
            qk[0],
            qk[1],
            qk[2],
            qk[3],
            qk[4],
            qk[5],
            qk[6],
            qk[7],
            o01.to(gl.uint32),
            (o01 >> 32).to(gl.uint32),
            o23.to(gl.uint32),
            (o23 >> 32).to(gl.uint32),
            o45.to(gl.uint32),
            (o45 >> 32).to(gl.uint32),
            o67.to(gl.uint32),
            (o67 >> 32).to(gl.uint32),
        ],
        dtype=(gl.int32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _xor4_pack_store_single(a0, a1, a2, a3, t_word, base, off_a: gl.constexpr):
    """Bank-conflict-free XOR-4 swap + 2x ds_store_b64 for one 16-dim V slice."""
    sa0 = gl.where(t_word == 0, a2, a0)
    sa1 = gl.where(t_word == 0, a3, a1)
    ra0, ra1 = gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $2 offset:0x101f;\n\t"
        "ds_swizzle_b32 $1, $3 offset:0x101f;\n\t"
        "s_wait_dscnt 0x0;",
        "=&v,=&v,v,v",
        [sa0, sa1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    qa0 = _pack_u32x2(gl.where(t_word == 0, a0, ra0), gl.where(t_word == 0, ra0, a2))
    qa1 = _pack_u32x2(gl.where(t_word == 0, a1, ra1), gl.where(t_word == 0, ra1, a3))
    _lds_store_pair_32_nowait(base, qa0, qa1, off_a)


@gluon.jit
def _xor4_pack_store_pair(
    a0, a1, a2, a3, b0, b1, b2, b3, t_word, base, off_a: gl.constexpr, off_b: gl.constexpr
):
    """Batch two 16-dim V slices' XOR-4 swizzles (1 wait) + 4x bank-free ds_store_b64."""
    sa0 = gl.where(t_word == 0, a2, a0)
    sa1 = gl.where(t_word == 0, a3, a1)
    sb0 = gl.where(t_word == 0, b2, b0)
    sb1 = gl.where(t_word == 0, b3, b1)
    ra0, ra1, rb0, rb1 = gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $4 offset:0x101f;\n\t"
        "ds_swizzle_b32 $1, $5 offset:0x101f;\n\t"
        "ds_swizzle_b32 $2, $6 offset:0x101f;\n\t"
        "ds_swizzle_b32 $3, $7 offset:0x101f;\n\t"
        "s_wait_dscnt 0x0;",
        "=&v,=&v,=&v,=&v,v,v,v,v",
        [sa0, sa1, sb0, sb1],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    qa0 = _pack_u32x2(gl.where(t_word == 0, a0, ra0), gl.where(t_word == 0, ra0, a2))
    qa1 = _pack_u32x2(gl.where(t_word == 0, a1, ra1), gl.where(t_word == 0, ra1, a3))
    qb0 = _pack_u32x2(gl.where(t_word == 0, b0, rb0), gl.where(t_word == 0, rb0, b2))
    qb1 = _pack_u32x2(gl.where(t_word == 0, b1, rb1), gl.where(t_word == 0, rb1, b3))
    _lds_store_pair_32_nowait(base, qa0, qa1, off_a)
    _lds_store_pair_32_nowait(base, qb0, qb1, off_b)


# ---------------------------------------------------------------------------
# Score Scaling, Masking, Softmax, and Pinned VOPD Accumulators
# ---------------------------------------------------------------------------
@gluon.jit
def _bfe_neginf_pair(mw, q_sh_lo, q_sh_hi, s_neginf):
    """Extract 2 mask bits from one packed uint16x2 union mask (0 -> +0.0f, 1 -> -inf)."""
    b0, b1 = gl.inline_asm_elementwise(
        "v_bfe_i32 $0, $2, $3, 1;\n\t"
        "v_bfe_i32 $1, $2, $4, 1;\n\t"
        "v_and_b32 $0, $5, $0;\n\t"
        "v_and_b32 $1, $5, $1;",
        "=&v,=&v,v,v,v,s",
        [mw, q_sh_lo, q_sh_hi, s_neginf],
        dtype=(gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )
    return b0, b1


@gluon.jit
def _bfe_neginf_pair_u32(mw0, mw1, q_sh, s_neginf):
    """Extract 2 mask bits from two 32-bit token union masks (0 -> +0.0f, 1 -> -inf)."""
    b0, b1 = gl.inline_asm_elementwise(
        "v_bfe_i32 $0, $2, $4, 1;\n\t"
        "v_bfe_i32 $1, $3, $4, 1;\n\t"
        "v_and_b32 $0, $5, $0;\n\t"
        "v_and_b32 $1, $5, $1;",
        "=&v,=&v,v,v,v,s",
        [mw0, mw1, q_sh, s_neginf],
        dtype=(gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )
    return b0, b1


@gluon.jit
def _scale_mask_8_vopd(
    qk,
    q_scale,
    ks_lds_addr,
    um_lds_addr,
    off_base: gl.constexpr,
    sp_off_base: gl.constexpr,
    q_sh_lo,
    q_sh_hi,
    s_neginf,
    bank: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
):
    """Hidden-LDS VOPD score scale + fused union or validity masking (shared MODE 0 & MODE 1)."""
    w01, w23, w45, w67 = _lds_load_4u64(
        ks_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, False
    )
    if HAS_UNION_MASK and MASK_WORDS == 2:
        u0, u1 = _lds_load_2u64(um_lds_addr, sp_off_base, sp_off_base + 8, False)
    else:
        u0, u1, u2, u3 = _lds_load_4u64(
            um_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, False
        )
    d0, d1, d2, d3, d4, d5, d6, d7 = gl.inline_asm_elementwise(
        _CVT_SCALE_ASM[bank],
        _CVT_SCALE_CON[bank],
        [qk[0], qk[1], qk[2], qk[3], qk[4], qk[5], qk[6], qk[7], q_scale],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )
    if HAS_UNION_MASK and MASK_WORDS == 2:
        w01, w23, w45, w67, u0, u1 = _wait_dscnt_6u64(w01, w23, w45, w67, u0, u1)
        b0, b1 = _bfe_neginf_pair(u0.to(gl.uint32), q_sh_lo, q_sh_hi, s_neginf)
        b2, b3 = _bfe_neginf_pair((u0 >> 32).to(gl.uint32), q_sh_lo, q_sh_hi, s_neginf)
        b4, b5 = _bfe_neginf_pair(u1.to(gl.uint32), q_sh_lo, q_sh_hi, s_neginf)
        b6, b7 = _bfe_neginf_pair((u1 >> 32).to(gl.uint32), q_sh_lo, q_sh_hi, s_neginf)
    elif HAS_UNION_MASK:
        w01, w23, w45, w67, u0, u1, u2, u3 = _wait_dscnt_8u64(w01, w23, w45, w67, u0, u1, u2, u3)
        b0, b1 = _bfe_neginf_pair_u32(u0.to(gl.uint32), (u0 >> 32).to(gl.uint32), q_sh_lo, s_neginf)
        b2, b3 = _bfe_neginf_pair_u32(u1.to(gl.uint32), (u1 >> 32).to(gl.uint32), q_sh_lo, s_neginf)
        b4, b5 = _bfe_neginf_pair_u32(u2.to(gl.uint32), (u2 >> 32).to(gl.uint32), q_sh_lo, s_neginf)
        b6, b7 = _bfe_neginf_pair_u32(u3.to(gl.uint32), (u3 >> 32).to(gl.uint32), q_sh_lo, s_neginf)
    else:
        w01, w23, w45, w67, u0, u1, u2, u3 = _wait_dscnt_8u64(w01, w23, w45, w67, u0, u1, u2, u3)
        b0, b1 = _f32_lo(u0), _f32_hi(u0)
        b2, b3 = _f32_lo(u1), _f32_hi(u1)
        b4, b5 = _f32_lo(u2), _f32_hi(u2)
        b6, b7 = _f32_lo(u3), _f32_hi(u3)

    s0 = gl.fma(d0, _f32_lo(w01), b0)
    s1 = gl.fma(d1, _f32_hi(w01), b1)
    s2 = gl.fma(d2, _f32_lo(w23), b2)
    s3 = gl.fma(d3, _f32_hi(w23), b3)
    s4 = gl.fma(d4, _f32_lo(w45), b4)
    s5 = gl.fma(d5, _f32_hi(w45), b5)
    s6 = gl.fma(d6, _f32_lo(w67), b6)
    s7 = gl.fma(d7, _f32_hi(w67), b7)

    m = gl.maximum(
        gl.maximum(gl.maximum(s0, s1), gl.maximum(s2, s3)),
        gl.maximum(gl.maximum(s4, s5), gl.maximum(s6, s7)),
    )
    _sched_barrier()
    return (s0, s1, s2, s3, s4, s5, s6, s7), m


@gluon.jit
def _mask_1_score(s, pos, rel_lo, rel_hi, HAS_LEFT: gl.constexpr, HAS_RIGHT: gl.constexpr):
    neg_inf = -float("inf")
    if HAS_LEFT and HAS_RIGHT:
        out = gl.where((pos >= rel_lo) & (pos <= rel_hi), s, neg_inf)
    elif HAS_LEFT:
        out = gl.where(pos >= rel_lo, s, neg_inf)
    elif HAS_RIGHT:
        out = gl.where(pos <= rel_hi, s, neg_inf)
    else:
        out = s
    return out


@gluon.jit
def _mask_8_scores(
    scores, tok_base, rel_lo, rel_hi, HAS_LEFT: gl.constexpr, HAS_RIGHT: gl.constexpr
):
    """Apply inclusive [rel_lo, rel_hi] tile-relative window mask to an 8-score tuple."""
    s0 = _mask_1_score(scores[0], tok_base + 0, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s1 = _mask_1_score(scores[1], tok_base + 1, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s2 = _mask_1_score(scores[2], tok_base + 2, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s3 = _mask_1_score(scores[3], tok_base + 3, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s4 = _mask_1_score(scores[4], tok_base + 4, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s5 = _mask_1_score(scores[5], tok_base + 5, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s6 = _mask_1_score(scores[6], tok_base + 6, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
    s7 = _mask_1_score(scores[7], tok_base + 7, rel_lo, rel_hi, HAS_LEFT, HAS_RIGHT)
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
    neg_tile_max,
    vs_lds_addr,
    off_base: gl.constexpr,
    inv_v_max,
    s_p400,
    s_p5410,
):
    """Pre-issued LDS v_scale + exp2 + sum + dynamic value_scale UINT8 packing."""
    MAGIC: gl.constexpr = 8388608.0
    w01, w23, w45, w67 = _lds_load_4u64(
        vs_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, False
    )
    p0 = gl.exp2(scores[0] + neg_tile_max)
    p1 = gl.exp2(scores[1] + neg_tile_max)
    p2 = gl.exp2(scores[2] + neg_tile_max)
    p3 = gl.exp2(scores[3] + neg_tile_max)
    p4 = gl.exp2(scores[4] + neg_tile_max)
    p5 = gl.exp2(scores[5] + neg_tile_max)
    p6 = gl.exp2(scores[6] + neg_tile_max)
    p7 = gl.exp2(scores[7] + neg_tile_max)
    s_loc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
    w01, w23, w45, w67 = _wait_dscnt_4u64(w01, w23, w45, w67)
    r0 = gl.fma(p0 * inv_v_max, _f32_lo(w01), MAGIC).to(gl.uint32, bitcast=True)
    r1 = gl.fma(p1 * inv_v_max, _f32_hi(w01), MAGIC).to(gl.uint32, bitcast=True)
    r2 = gl.fma(p2 * inv_v_max, _f32_lo(w23), MAGIC).to(gl.uint32, bitcast=True)
    r3 = gl.fma(p3 * inv_v_max, _f32_hi(w23), MAGIC).to(gl.uint32, bitcast=True)
    r4 = gl.fma(p4 * inv_v_max, _f32_lo(w45), MAGIC).to(gl.uint32, bitcast=True)
    r5 = gl.fma(p5 * inv_v_max, _f32_hi(w45), MAGIC).to(gl.uint32, bitcast=True)
    r6 = gl.fma(p6 * inv_v_max, _f32_lo(w67), MAGIC).to(gl.uint32, bitcast=True)
    r7 = gl.fma(p7 * inv_v_max, _f32_hi(w67), MAGIC).to(gl.uint32, bitcast=True)
    lo, hi, _, _ = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $5, $4, $12;\n\t"
        "v_perm_b32 $2, $7, $6, $12;\n\t"
        "v_perm_b32 $1, $9, $8, $12;\n\t"
        "v_perm_b32 $3, $11, $10, $12;\n\t"
        "v_perm_b32 $0, $2, $0, $13;\n\t"
        "v_perm_b32 $1, $3, $1, $13;",
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,s,s",
        [r0, r1, r2, r3, r4, r5, r6, r7, s_p400, s_p5410],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    _sched_barrier()
    return _pack_u32x2(lo, hi), s_loc


@gluon.jit
def _init_acc8_pinned(idx: gl.constexpr, dummy_vec):
    return gl.inline_asm_elementwise(
        _INIT_ACC8_ASM[idx],
        _INIT_ACC8_CON[idx],
        [dummy_vec],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _upd_acc8_vopd(acc8, pv, alpha, pv_s_mul, s_neg_bias, idx: gl.constexpr):
    return gl.inline_asm_elementwise(
        _UPD_ACC8_VOPD_ASM[idx],
        _UPD_ACC8_VOPD_CON[idx],
        [
            acc8[0],
            acc8[1],
            acc8[2],
            acc8[3],
            acc8[4],
            acc8[5],
            acc8[6],
            acc8[7],
            pv[0].to(gl.float32, bitcast=True),
            pv[1].to(gl.float32, bitcast=True),
            pv[2].to(gl.float32, bitcast=True),
            pv[3].to(gl.float32, bitcast=True),
            pv[4].to(gl.float32, bitcast=True),
            pv[5].to(gl.float32, bitcast=True),
            pv[6].to(gl.float32, bitcast=True),
            pv[7].to(gl.float32, bitcast=True),
            alpha,
            pv_s_mul,
            s_neg_bias,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


# ---------------------------------------------------------------------------
# Window Bounds & Tile Token Resolution Helpers
# ---------------------------------------------------------------------------
@gluon.jit
def _compute_sparse_window_bounds_rdna4(
    b,
    q_idx,
    q_offsets_ptr,
    q_offset_scalar,
    window_left,
    window_right,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Compute ``(blk_lo, rem_lo, blk_hi, rem_hi)`` int32 bounds for MODE 0 sparse windows."""
    zero32 = gl.zeros((), dtype=gl.int32)
    if not HAS_SPARSE_WINDOW:
        return zero32, zero32, zero32, zero32

    zero64 = gl.zeros((), dtype=gl.int64)
    q_off64 = (
        gl.load(q_offsets_ptr + b).to(gl.int64) if HAS_Q_OFFSETS else (zero64 + q_offset_scalar)
    )
    q_pos64 = q_off64 + q_idx.to(gl.int64)
    max_blk64 = zero64 + 0x7FFFFFFF
    max_tok64 = (max_blk64 << 2) | 3

    if HAS_WIN_LEFT:
        wl64 = zero64 + window_left
        lo_all = q_pos64 <= 0
        k_lo64 = gl.where(lo_all, zero64, q_pos64 - wl64)
        lo_clamped = gl.maximum(zero64, k_lo64)
        lo_oob = k_lo64 > max_tok64
        sp_blk_lo = gl.where(lo_oob, max_blk64, lo_clamped >> 2).to(gl.int32)
        sp_rem_lo = gl.where(lo_oob, zero64 + 4, lo_clamped & 3).to(gl.int32)
    else:
        sp_blk_lo = zero32
        sp_rem_lo = zero32

    if HAS_WIN_RIGHT:
        wr64 = zero64 + window_right
        hi_above_max = q_pos64 > max_tok64
        headroom = gl.where(hi_above_max, zero64, max_tok64 - q_pos64)
        hi_all = hi_above_max | (wr64 >= headroom)
        k_hi64 = gl.where(hi_all, max_tok64, q_pos64 + wr64)
        hi_neg = k_hi64 < 0
        hi_clamped = gl.maximum(zero64, k_hi64)
        sp_blk_hi = gl.where(hi_neg, zero64 - 1, hi_clamped >> 2).to(gl.int32)
        sp_rem_hi = gl.where(hi_neg, zero64 - 1, hi_clamped & 3).to(gl.int32)
    else:
        sp_blk_hi = zero32
        sp_rem_hi = zero32

    return sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi


@gluon.jit
def _compute_dense_window_tile_bounds(
    b,
    m_block,
    split_id,
    split_k,
    seq_q,
    active_items,
    total_tiles,
    tail_len_ptr,
    tail_cap,
    window_left,
    window_right,
    q_row_base,
    layout: gl.constexpr,
    THREADS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    TILE_TOK: gl.constexpr = 64,
):
    """Compute ``(t_start, t_end, k_lo_clamped, k_hi_clamped)`` for dense window clipping."""
    if not HAS_WINDOW:
        tiles_per_split = (total_tiles + split_k - 1) // split_k
        t_start = split_id.to(gl.int32) * tiles_per_split
        t_end = gl.minimum(t_start + tiles_per_split, total_tiles)
        z = gl.zeros([THREADS], gl.int32, layout)
        return t_start, t_end, z, z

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
    vis_t_start = gl.minimum(total_tiles.to(gl.int64), k_min // TILE_TOK).to(gl.int32)
    vis_t_end = gl.maximum(
        vis_t_start,
        gl.minimum(total_tiles.to(gl.int64), (k_max_excl + TILE_TOK - 1) // TILE_TOK).to(gl.int32),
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
    return t_start, t_end, k_lo_clamped, k_hi_clamped


@gluon.jit
def _resolve_tile_tokens_rdna4(
    tile_idx,
    w_tok,
    lane16,
    active_items,
    max_pages,
    num_pool_pages,
    bt_row,
    pt_row,
    pt_sp,
    um_row,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    LOG2_PT: gl.constexpr,
    LOG2_B4: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    TILE_TOK: gl.constexpr = 64,
):
    """Resolve compact int32 ``(tok_valid, page_id, tok_in_page, raw_um)`` for one tile."""
    TILE_BLKS4: gl.constexpr = TILE_TOK // 4
    raw_um = gl.zeros(lane16.shape, gl.uint32, lane16.type.layout)
    if IS_SPARSE_BLK4:
        blk4_slot = tile_idx * TILE_BLKS4 + w_tok * 4 + (lane16 >> 2)
        in_blks = blk4_slot < active_items
        raw_blk4 = gl.load(bt_row + gl.where(in_blks, blk4_slot, 0).to(gl.int64)).to(gl.int32)
        blk_ok = in_blks & (raw_blk4 >= 0)
        blk_nn = gl.where(blk_ok, raw_blk4, 0)
        tok_in_blk4 = lane16 & 3
        if HAS_SPARSE_WINDOW:
            if HAS_WIN_LEFT:
                blk_ok = blk_ok & (
                    (blk_nn > sp_blk_lo) | ((blk_nn == sp_blk_lo) & (tok_in_blk4 >= sp_rem_lo))
                )
            if HAS_WIN_RIGHT:
                blk_ok = blk_ok & (
                    (blk_nn < sp_blk_hi) | ((blk_nn == sp_blk_hi) & (tok_in_blk4 <= sp_rem_hi))
                )
        if HAS_UNION_MASK:
            um_word_idx = (
                (blk4_slot * 2 + (tok_in_blk4 >> 1))
                if MASK_WORDS == 2
                else (blk4_slot * 4 + tok_in_blk4)
            )
            raw_um = gl.where(
                in_blks,
                gl.load(um_row + gl.where(in_blks, um_word_idx, 0).to(gl.int64)).to(gl.uint32),
                0,
            )
        logical_p = blk_nn if LOG2_B4 == 0 else (blk_nn >> LOG2_B4)
        if HAS_PAGE_TABLE:
            lp_ok = blk_ok & (logical_p < max_pages)
            raw_page = gl.load(pt_row + gl.where(lp_ok, logical_p, 0).to(gl.int64) * pt_sp).to(
                gl.int32
            )
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
        else:
            raw_page = logical_p
            tok_valid = blk_ok & (raw_page < max_pages)
        page_id = gl.where(tok_valid, raw_page, 0)
        tok_in_page = gl.where(
            tok_valid,
            tok_in_blk4
            if BLKS4_PER_PAGE == 1
            else (((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | tok_in_blk4),
            0,
        )
    else:
        tok_abs = tile_idx * TILE_TOK + w_tok * 16 + lane16
        in_seq = tok_abs < active_items
        logical_p = gl.where(in_seq, tok_abs >> LOG2_PT, 0)
        if HAS_PAGE_TABLE:
            raw_page = gl.load(pt_row + logical_p.to(gl.int64) * pt_sp).to(gl.int32)
            tok_valid = in_seq & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
        else:
            tok_valid = in_seq & (logical_p < num_pool_pages)
            page_id = gl.where(tok_valid, logical_p, 0)
        tok_in_page = gl.where(tok_valid, tok_abs & (PAGE_TOK - 1), 0)
    return tok_valid, page_id, tok_in_page, raw_um


@gluon.jit
def _resolve_eff_max_pages(
    num_pages_ptr,
    b,
    max_pages,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_FROZEN_PAGE_CAP: gl.constexpr,
):
    """Clamp frozen logical page limit to ``num_pages[b]`` in sparse mode when capped."""
    return (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b.to(gl.int64)).to(gl.int32), max_pages))
        if (IS_SPARSE_BLK4 and HAS_FROZEN_PAGE_CAP)
        else max_pages
    )
