"""RDNA4 Gluon V=1 L=11 (2-6 bpw) uncentered paged & 4-token sparse attention kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma

from .._pool import TRELLIS_KV_STATE_BITS
from ..driver import AttentionPlan
from .policy import select_decode_schedule, select_reduce_config, select_split_k
from .sparse_union import (
    RDNA4_SPARSE_UNION_HASH_CAP,
    RDNA4_SPARSE_UNION_HASH_MAX_DUPS,
    RDNA4_SPARSE_UNION_HASH_MAX_UCAP,
    RDNA4_SPARSE_UNION_HASH_WARPS,
    _build_sparse_union_hash_rdna4_kernel,
)

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

# MODE 0 in-place 8-lane biased PV accumulator update:
# updates acc[i] <- acc[i] * alpha + fma(pv_biased[i], pv_s_mul, pv_s_off).
_ACC8_UPD_ASM = gl.constexpr(
    "v_fma_f32 $8,  $29, $20, $30;\n\t"
    "v_fma_f32 $9,  $29, $21, $30;\n\t"
    "v_fma_f32 $10, $29, $22, $30;\n\t"
    "v_fma_f32 $11, $29, $23, $30;\n\t"
    "v_fma_f32 $0,  $0,  $28, $8;\n\t"
    "v_fma_f32 $1,  $1,  $28, $9;\n\t"
    "v_fma_f32 $2,  $2,  $28, $10;\n\t"
    "v_fma_f32 $3,  $3,  $28, $11;\n\t"
    "v_fma_f32 $8,  $29, $24, $30;\n\t"
    "v_fma_f32 $9,  $29, $25, $30;\n\t"
    "v_fma_f32 $10, $29, $26, $30;\n\t"
    "v_fma_f32 $11, $29, $27, $30;\n\t"
    "v_fma_f32 $4,  $4,  $28, $8;\n\t"
    "v_fma_f32 $5,  $5,  $28, $9;\n\t"
    "v_fma_f32 $6,  $6,  $28, $10;\n\t"
    "v_fma_f32 $7,  $7,  $28, $11;"
)


# MODE 1 pinned even/odd VOPD accumulator tables (v[16:143] for D=256, v[16:79] for D=128).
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
    (
        "v_cvt_f32_i32 $0, v0;\n\tv_cvt_f32_i32 $1, v1;\n\t"
        "v_cvt_f32_i32 $2, v2;\n\tv_cvt_f32_i32 $3, v3;\n\t"
        "v_cvt_f32_i32 $4, v4;\n\tv_cvt_f32_i32 $5, v5;\n\t"
        "v_cvt_f32_i32 $6, v6;\n\tv_cvt_f32_i32 $7, v7;\n\t"
        "v_dual_mul_f32 v0, $16, v0 :: v_dual_mul_f32 v1, $16, v1;\n\t"
        "v_dual_mul_f32 v2, $16, v2 :: v_dual_mul_f32 v3, $16, v3;\n\t"
        "v_dual_mul_f32 v4, $16, v4 :: v_dual_mul_f32 v5, $16, v5;\n\t"
        "v_dual_mul_f32 v6, $16, v6 :: v_dual_mul_f32 v7, $16, v7;",
        "v_cvt_f32_i32 $0, v8;\n\tv_cvt_f32_i32 $1, v9;\n\t"
        "v_cvt_f32_i32 $2, v10;\n\tv_cvt_f32_i32 $3, v11;\n\t"
        "v_cvt_f32_i32 $4, v12;\n\tv_cvt_f32_i32 $5, v13;\n\t"
        "v_cvt_f32_i32 $6, v14;\n\tv_cvt_f32_i32 $7, v15;\n\t"
        "v_dual_mul_f32 v8,  $16, v8  :: v_dual_mul_f32 v9,  $16, v9;\n\t"
        "v_dual_mul_f32 v10, $16, v10 :: v_dual_mul_f32 v11, $16, v11;\n\t"
        "v_dual_mul_f32 v12, $16, v12 :: v_dual_mul_f32 v13, $16, v13;\n\t"
        "v_dual_mul_f32 v14, $16, v14 :: v_dual_mul_f32 v15, $16, v15;",
    )
)
_CVT_SCALE_CON = gl.constexpr(
    (
        "={v0},={v1},={v2},={v3},={v4},={v5},={v6},={v7},0,1,2,3,4,5,6,7,v",
        "={v8},={v9},={v10},={v11},={v12},={v13},={v14},={v15},0,1,2,3,4,5,6,7,v",
    )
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
def _gload_b128_u32x4(base_ptr, word_off):
    """Load 4 aligned uint32 words via two contiguous u64 loads (merges to global_load_b128)."""
    p64 = base_ptr.to(gl.pointer_type(gl.uint64)) + (word_off >> 1).to(gl.int64)
    lo = gl.load(p64)
    hi = gl.load(p64 + 1)
    return lo.to(gl.uint32), (lo >> 32).to(gl.uint32), hi.to(gl.uint32), (hi >> 32).to(gl.uint32)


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
# RDNA4 ISA Primitives (Codebook Decode, Bank-Free V-Transpose, LDS, Barriers)
# ---------------------------------------------------------------------------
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
def _wait_dscnt4_4u64(a, b, c, d):
    """Data-dependent s_wait_dscnt 0x4 (allows 4 prefetched ds_load_b64s to remain in flight)."""
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x4;",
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
def _lds_load_2u64_nowait(base_addr, o0: gl.constexpr, o1: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ds_load_b64 $0, $2 offset:{o0};\n\tds_load_b64 $1, $2 offset:{o1};",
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
def _load_decode_16elems_tokmajor(
    tok_bs_ptr,
    half,
    half_u,
    seed_u32,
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
    if K == 2:
        wb = k_pair * 2 + half
        r0 = gl.load(tok_bs_ptr + wb)
        if IS_LAST:
            use_seed = (half == 1) if LAST_LANE_MASK is None else ((half == 1) & LAST_LANE_MASK)
            r1 = gl.where(use_seed, seed_u32, gl.load(tok_bs_ptr + wb + 1, mask=~use_seed, other=0))
        else:
            r1 = gl.load(tok_bs_ptr + wb + 1)
        p0, p1 = _decode_8w_from_win(r0, 2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
        p2, p3 = _decode_8w_from_win(
            _alignbit(r1, r0, 16), 2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
        )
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
        p0, p1 = _decode_8w_from_win(win0, 3, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
        p2, p3 = _decode_8w_from_win(win1, 3, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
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
        return _decode_k4_16_dot4(r0, r1, r2, L, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1)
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


# ---------------------------------------------------------------------------
# Bank-Conflict-Free In-Register 4x4 V-Transpose (MODE 1) + Legacy MODE 0 Helper
# ---------------------------------------------------------------------------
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


@gluon.jit
def _perm_transpose_4u64(q0, q1, q2, q3, sel01):
    """Extract lane's byte from 8 u32s packed across 4 u64s into (lo_u32, hi_u32) (MODE 0)."""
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
    """Read transposed V16x32 (lo 16 dims, hi 16 dims) from LDS into WMMA uint64 pair (MODE 0)."""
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


# ---------------------------------------------------------------------------
# Score Scaling, Masking, Softmax, and Accumulator Helpers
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
    """MODE 0 uncentered scores = fma(dot * q_scale, k_scale, valid_bias) loaded from LDS."""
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
    """MODE 1 hidden-LDS VOPD score scale + fused union/validity masking."""
    w01, w23, w45, w67 = _lds_load_4u64(
        ks_lds_addr, off_base + 0, off_base + 8, off_base + 16, off_base + 24, False
    )
    if HAS_UNION_MASK and MASK_WORDS == 2:
        u0, u1 = _lds_load_2u64_nowait(um_lds_addr, sp_off_base, sp_off_base + 8)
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


@gluon.jit
def _store_acc8_tuple_out(
    out_rot_ptr, out_row_base, acc_lo, acc_hi, inv_den, half, kp: gl.constexpr
):
    """Store 2x8 pinned acc tuples via packed 64-bit global stores."""
    out_u64 = (
        out_rot_ptr.to(gl.pointer_type(gl.uint64))
        + (out_row_base >> 1)
        + kp * 16
        + half.to(gl.int64) * 4
    )
    gl.store(out_u64 + 0, _pack_f32x2(acc_lo[0] * inv_den, acc_lo[1] * inv_den))
    gl.store(out_u64 + 1, _pack_f32x2(acc_lo[2] * inv_den, acc_lo[3] * inv_den))
    gl.store(out_u64 + 2, _pack_f32x2(acc_lo[4] * inv_den, acc_lo[5] * inv_den))
    gl.store(out_u64 + 3, _pack_f32x2(acc_lo[6] * inv_den, acc_lo[7] * inv_den))
    gl.store(out_u64 + 8, _pack_f32x2(acc_hi[0] * inv_den, acc_hi[1] * inv_den))
    gl.store(out_u64 + 9, _pack_f32x2(acc_hi[2] * inv_den, acc_hi[3] * inv_den))
    gl.store(out_u64 + 10, _pack_f32x2(acc_hi[4] * inv_den, acc_hi[5] * inv_den))
    gl.store(out_u64 + 11, _pack_f32x2(acc_hi[6] * inv_den, acc_hi[7] * inv_den))
    _sched_barrier()


@gluon.jit
def _acc8_update_biased(
    half_acc, pv, alpha, pv_s_mul, pv_s_off, L1: gl.constexpr, L8: gl.constexpr
):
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
            pv_s_mul,
            pv_s_off,
        ],
        dtype=(gl.float32,) * 12,
        is_pure=False,
        pack=1,
    )
    return _pack8(out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], L8)


@gluon.jit
def _acc16_update_biased(acc_kp, pv0, pv1, alpha, pv_s_mul, pv_s_off, L16: gl.constexpr):
    """Update [THREADS, 16] accumulator with two biased-init WMMA outputs (MODE 0)."""
    NW: gl.constexpr = L16.warps_per_cta[0]
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    L8: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [NW, 1], [1, 0])
    lo, hi = gl.split(acc_kp.reshape([acc_kp.shape[0], 2, 8]).permute([0, 2, 1]))
    n_lo = _acc8_update_biased(lo, pv0, alpha, pv_s_mul, pv_s_off, L1, L8)
    n_hi = _acc8_update_biased(hi, pv1, alpha, pv_s_mul, pv_s_off, L1, L8)
    return gl.convert_layout(
        gl.join(n_lo, n_hi).permute([0, 2, 1]).reshape([acc_kp.shape[0], 16]), L16
    )


@gluon.jit
def _qk_pass_m1(
    k_ld_lane_base,
    q_u64_ptr,
    q_row_u64,
    lds_off: gl.constexpr,
    SIGNAL_AFTER_LOAD: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    Q_IN_REG: gl.constexpr,
    qa0,
    qb0,
    qa1,
    qb1,
    qa2,
    qb2,
    qa3,
    qb3,
    qa4,
    qb4,
    qa5,
    qb5,
    qa6,
    qb6,
    qa7,
    qb7,
):
    """Zero-copy 2-bank QK WMMA pass over D=128 or D=256 with double-buffered LDS pipelining."""
    ka0, kb0, kc0, kd0 = _lds_load_quad_256(k_ld_lane_base, lds_off + 0 * 2048)
    if not Q_IN_REG:
        qa0 = gl.load(q_u64_ptr + q_row_u64 + 0)
        qb0 = gl.load(q_u64_ptr + q_row_u64 + 1)
    ka1, kb1, kc1, kd1 = _lds_load_quad_256(k_ld_lane_base, lds_off + 1 * 2048)
    if not Q_IN_REG:
        qa1 = gl.load(q_u64_ptr + q_row_u64 + 4)
        qb1 = gl.load(q_u64_ptr + q_row_u64 + 5)

    ka0, kb0, kc0, kd0 = _wait_dscnt4_4u64(ka0, kb0, kc0, kd0)
    a0 = int8_wmma(qa0, ka0, None, 0, False, True)
    a0 = int8_wmma(qb0, kb0, a0, 0, False, True)
    a1 = int8_wmma(qa0, kc0, None, 1, False, True)
    a1 = int8_wmma(qb0, kd0, a1, 1, False, True)

    ka2, kb2, kc2, kd2 = _lds_load_quad_256(k_ld_lane_base, lds_off + 2 * 2048)
    if not Q_IN_REG:
        qa2 = gl.load(q_u64_ptr + q_row_u64 + 8)
        qb2 = gl.load(q_u64_ptr + q_row_u64 + 9)
    ka1, kb1, kc1, kd1 = _wait_dscnt4_4u64(ka1, kb1, kc1, kd1)
    a0 = int8_wmma(qa1, ka1, a0, 0, False, True)
    a0 = int8_wmma(qb1, kb1, a0, 0, False, True)
    a1 = int8_wmma(qa1, kc1, a1, 1, False, True)
    a1 = int8_wmma(qb1, kd1, a1, 1, False, True)

    ka3, kb3, kc3, kd3 = _lds_load_quad_256(k_ld_lane_base, lds_off + 3 * 2048)
    if not Q_IN_REG:
        qa3 = gl.load(q_u64_ptr + q_row_u64 + 12)
        qb3 = gl.load(q_u64_ptr + q_row_u64 + 13)
    ka2, kb2, kc2, kd2 = _wait_dscnt4_4u64(ka2, kb2, kc2, kd2)
    a0 = int8_wmma(qa2, ka2, a0, 0, False, True)
    a0 = int8_wmma(qb2, kb2, a0, 0, False, True)
    a1 = int8_wmma(qa2, kc2, a1, 1, False, True)
    a1 = int8_wmma(qb2, kd2, a1, 1, False, True)

    if HEAD_DIM == 128:
        ka3, kb3, kc3, kd3 = _wait_dscnt_4u64(ka3, kb3, kc3, kd3)
        if SIGNAL_AFTER_LOAD:
            _barrier_signal()
        a0 = int8_wmma(qa3, ka3, a0, 0, False, True)
        a0 = int8_wmma(qb3, kb3, a0, 0, False, True)
        a1 = int8_wmma(qa3, kc3, a1, 1, False, True)
        a1 = int8_wmma(qb3, kd3, a1, 1, False, True)
        return a0, a1

    ka4, kb4, kc4, kd4 = _lds_load_quad_256(k_ld_lane_base, lds_off + 4 * 2048)
    if not Q_IN_REG:
        qa4 = gl.load(q_u64_ptr + q_row_u64 + 16)
        qb4 = gl.load(q_u64_ptr + q_row_u64 + 17)
    ka3, kb3, kc3, kd3 = _wait_dscnt4_4u64(ka3, kb3, kc3, kd3)
    a0 = int8_wmma(qa3, ka3, a0, 0, False, True)
    a0 = int8_wmma(qb3, kb3, a0, 0, False, True)
    a1 = int8_wmma(qa3, kc3, a1, 1, False, True)
    a1 = int8_wmma(qb3, kd3, a1, 1, False, True)

    ka5, kb5, kc5, kd5 = _lds_load_quad_256(k_ld_lane_base, lds_off + 5 * 2048)
    if not Q_IN_REG:
        qa5 = gl.load(q_u64_ptr + q_row_u64 + 20)
        qb5 = gl.load(q_u64_ptr + q_row_u64 + 21)
    ka4, kb4, kc4, kd4 = _wait_dscnt4_4u64(ka4, kb4, kc4, kd4)
    a0 = int8_wmma(qa4, ka4, a0, 0, False, True)
    a0 = int8_wmma(qb4, kb4, a0, 0, False, True)
    a1 = int8_wmma(qa4, kc4, a1, 1, False, True)
    a1 = int8_wmma(qb4, kd4, a1, 1, False, True)

    ka6, kb6, kc6, kd6 = _lds_load_quad_256(k_ld_lane_base, lds_off + 6 * 2048)
    if not Q_IN_REG:
        qa6 = gl.load(q_u64_ptr + q_row_u64 + 24)
        qb6 = gl.load(q_u64_ptr + q_row_u64 + 25)
    ka5, kb5, kc5, kd5 = _wait_dscnt4_4u64(ka5, kb5, kc5, kd5)
    a0 = int8_wmma(qa5, ka5, a0, 0, False, True)
    a0 = int8_wmma(qb5, kb5, a0, 0, False, True)
    a1 = int8_wmma(qa5, kc5, a1, 1, False, True)
    a1 = int8_wmma(qb5, kd5, a1, 1, False, True)

    ka7, kb7, kc7, kd7 = _lds_load_quad_256(k_ld_lane_base, lds_off + 7 * 2048)
    if not Q_IN_REG:
        qa7 = gl.load(q_u64_ptr + q_row_u64 + 28)
        qb7 = gl.load(q_u64_ptr + q_row_u64 + 29)
    ka6, kb6, kc6, kd6 = _wait_dscnt4_4u64(ka6, kb6, kc6, kd6)
    a0 = int8_wmma(qa6, ka6, a0, 0, False, True)
    a0 = int8_wmma(qb6, kb6, a0, 0, False, True)
    a1 = int8_wmma(qa6, kc6, a1, 1, False, True)
    a1 = int8_wmma(qb6, kd6, a1, 1, False, True)

    ka7, kb7, kc7, kd7 = _wait_dscnt_4u64(ka7, kb7, kc7, kd7)
    if SIGNAL_AFTER_LOAD:
        _barrier_signal()
    a0 = int8_wmma(qa7, ka7, a0, 0, False, True)
    a0 = int8_wmma(qb7, kb7, a0, 0, False, True)
    a1 = int8_wmma(qa7, kc7, a1, 1, False, True)
    a1 = int8_wmma(qb7, kd7, a1, 1, False, True)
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
    MASK_GQA: gl.constexpr = False,
    GQA: gl.constexpr = 1,
):
    """Merge 4 warps' scaled [128, 16] acc_kp in 8 KB LDS and write out_rot (MODE 0)."""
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
    if MASK_GQA:
        g_ok = (lane & 15) < GQA
        gl.store(
            out_rot_ptr + out_row_base + d0 + 0,
            _f32_lo(w0a) + _f32_lo(w1a) + _f32_lo(w2a) + _f32_lo(w3a),
            mask=g_ok,
        )
        gl.store(
            out_rot_ptr + out_row_base + d0 + 1,
            _f32_hi(w0a) + _f32_hi(w1a) + _f32_hi(w2a) + _f32_hi(w3a),
            mask=g_ok,
        )
        gl.store(
            out_rot_ptr + out_row_base + d0 + 2,
            _f32_lo(w0b) + _f32_lo(w1b) + _f32_lo(w2b) + _f32_lo(w3b),
            mask=g_ok,
        )
        gl.store(
            out_rot_ptr + out_row_base + d0 + 3,
            _f32_hi(w0b) + _f32_hi(w1b) + _f32_hi(w2b) + _f32_hi(w3b),
            mask=g_ok,
        )
    else:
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


# ---------------------------------------------------------------------------
# Sparse Window Bounds & Tile Token Resolution Helpers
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
):
    """Resolve compact int32 ``(tok_valid, page_id, tok_in_page, raw_um)`` for one 64-tok tile."""
    raw_um = gl.zeros(lane16.shape, gl.uint32, lane16.type.layout)
    if IS_SPARSE_BLK4:
        blk4_slot = tile_idx * 16 + w_tok * 4 + (lane16 >> 2)
        in_blks = blk4_slot < active_items
        raw_blk4 = gl.load(
            bt_row + gl.where(in_blks, blk4_slot, 0).to(gl.int64), mask=in_blks, other=-1
        ).to(gl.int32)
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
            raw_um = gl.load(
                um_row + gl.where(in_blks, um_word_idx, 0).to(gl.int64), mask=in_blks, other=0
            ).to(gl.uint32)
        logical_p = blk_nn >> LOG2_B4
        if HAS_PAGE_TABLE:
            lp_ok = blk_ok & (logical_p < max_pages)
            raw_page = gl.load(
                pt_row + gl.where(lp_ok, logical_p, 0).to(gl.int64) * pt_sp,
                mask=lp_ok,
                other=-1,
            ).to(gl.int32)
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
        else:
            raw_page = logical_p
            tok_valid = blk_ok & (raw_page < num_pool_pages)
        page_id = gl.where(tok_valid, raw_page, 0)
        tok_in_page = gl.where(tok_valid, ((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | tok_in_blk4, 0)
    else:
        tok_abs = tile_idx * 64 + w_tok * 16 + lane16
        in_seq = tok_abs < active_items
        logical_p = gl.where(in_seq, tok_abs >> LOG2_PT, 0)
        if HAS_PAGE_TABLE:
            raw_page = gl.load(pt_row + logical_p.to(gl.int64) * pt_sp, mask=in_seq, other=-1).to(
                gl.int32
            )
            tok_valid = in_seq & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
        else:
            tok_valid = in_seq & (logical_p < num_pool_pages)
            page_id = gl.where(tok_valid, logical_p, 0)
        tok_in_page = gl.where(tok_valid, tok_abs & (PAGE_TOK - 1), 0)
    return tok_valid, page_id, tok_in_page, raw_um


# ---------------------------------------------------------------------------
# Cooperative MODE 1 K4/V4 b128 Pair Load & Decode Helpers
# ---------------------------------------------------------------------------
@gluon.jit
def _load_b128_pair_k4(
    tok_bs,
    seed_addr,
    w_kp,
    half,
    pair_i: gl.constexpr,
    N_W_KP: gl.constexpr,
    N_KP_PER_WARP: gl.constexpr,
):
    """Load 2 kps of 4-bpw bitstream via ONE global_load_b128 + 1 masked overlap/seed load."""
    kp0_w = (w_kp * N_KP_PER_WARP + pair_i * 2) * 4
    wkp_word0 = kp0_w + half * 4
    r0, r1, r2, r3 = _gload_b128_u32x4(tok_bs, wkp_word0)
    if pair_i == (N_KP_PER_WARP // 2) - 1:
        is_last_half = (w_kp == (N_W_KP - 1)) & (half == 1)
        need_next = (half == 1) & (~is_last_half)
        wn = gl.where(
            is_last_half,
            gl.load(seed_addr, mask=is_last_half, other=0).to(gl.uint32),
            gl.load(tok_bs + kp0_w + 8, mask=need_next, other=0),
        )
    else:
        wn = gl.load(tok_bs + kp0_w + 8, mask=half == 1, other=0)
    return r0, r1, r2, r3, wn


@gluon.jit
def _decode_transpose_v_pair_k4(
    vr0,
    vr1,
    vr2,
    vr3,
    v_wn,
    half,
    sel_tr1,
    sel_tr2,
    L_BITS: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Decode & interleaved 4x4 in-register transpose for a 2-kp 4-bpw V slice."""
    vr4 = gl.where(half == 0, _swizzle_xor16_u32(vr0), v_wn)
    va0, va1, va2, va3 = _decode_k4_16_dot4(
        vr0, vr1, vr2, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x041f")
    vb0, vb1, vb2, vb3 = _decode_k4_16_dot4(
        vr2, vr3, vr4, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x041f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr1, 4)
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x081f")
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr1, 4)
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x081f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr2, 4)
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr2, 0)
    return va0, va1, va2, va3, vb0, vb1, vb2, vb3


@gluon.jit
def _decode_transpose_v_pair_generic(
    v_tok_bs,
    half,
    half_u,
    v_seed_w,
    w_kp,
    pair_i: gl.constexpr,
    N_W_KP: gl.constexpr,
    N_KP_PER_WARP: gl.constexpr,
    V_BPW: gl.constexpr,
    L_BITS: gl.constexpr,
    sel_tr1,
    sel_tr2,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Decode & interleaved 4x4 in-register transpose for 2 generic-bpw V kps."""
    kp_a = w_kp * N_KP_PER_WARP + pair_i * 2
    kp_b = kp_a + 1
    is_last_pair: gl.constexpr = pair_i == (N_KP_PER_WARP // 2) - 1
    last_mask = (w_kp == (N_W_KP - 1)) if (is_last_pair and N_W_KP > 1) else None
    va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
        v_tok_bs, half, half_u, v_seed_w, kp_a, False, V_BPW, L_BITS,
        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
    )  # fmt: skip
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x041f")
    vb0, vb1, vb2, vb3 = _load_decode_16elems_tokmajor(
        v_tok_bs, half, half_u, v_seed_w, kp_b, is_last_pair, V_BPW, L_BITS,
        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, LAST_LANE_MASK=last_mask,
    )  # fmt: skip
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x041f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr1, 4)
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x081f")
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr1, 4)
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x081f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr2, 4)
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr2, 0)
    return va0, va1, va2, va3, vb0, vb1, vb2, vb3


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
    blk_table_ptr,  # [B, (Hkv,) (Q,) max_blocks] int32 (dummy when not IS_SPARSE_BLK4)
    num_blocks_ptr,  # [B] or [B, Q] int32 (dummy when not IS_SPARSE_BLK4)
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, MASK_WORDS] int32
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (dummy when not IS_FALLBACK_M0)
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
    bt_sq,
    nb_sb,
    nb_sh,
    nb_sq,
    seq_q,
    M_pad,
    num_pool_pages,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    q_offset_scalar,
    split_k,
    H_eff,
    n_union_groups,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_HEAD: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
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
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
):
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    NUM_WARPS: gl.constexpr = 4 if MODE == 0 else (BLOCK_M // 16)
    THREADS: gl.constexpr = NUM_WARPS * 32
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    N_KPAIRS: gl.constexpr = HEAD_DIM // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    LOG2_PT: gl.constexpr = 4 if PAGE_TOK == 16 else (5 if PAGE_TOK == 32 else 6)
    LOG2_B4: gl.constexpr = LOG2_PT - 2

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)

    if IS_FALLBACK_M0:
        grp_fb = m_block // SPARSE_GROUP_Q
        q_loc_fb = m_block % SPARSE_GROUP_Q
        uc_off = (bh_eff if SPARSE_PER_HEAD else b) * n_union_groups + grp_fb
        if gl.load(union_cnt_ptr + uc_off).to(gl.int32) >= 0:
            return

    q_idx = (
        (m_block if (IS_FALLBACK_M0 or M_BLOCKS_PER_Q == 1) else (m_block // M_BLOCKS_PER_Q))
        if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY)
        else gl.zeros((), dtype=gl.int64)
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    half_u = half.to(gl.uint32)

    if MODE == 0:
        if IS_FALLBACK_M0:
            q_row_base = grp_fb * FALLBACK_M_PAD + q_loc_fb * GQA + lane16.to(gl.int64)
        else:
            q_row_base = m_block * 16 + lane16.to(gl.int64)
    else:
        q_row_base = m_block * BLOCK_M + warp_id.to(gl.int64) * 16 + lane16.to(gl.int64)

    if IS_SPARSE_BLK4:
        nb_off = (
            b * nb_sb
            + (h_kv * nb_sh if (SPARSE_PER_HEAD and HAS_UNION_MASK) else 0)
            + (q_idx * nb_sq if SPARSE_PER_QUERY else 0)
        )
        raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
        if HAS_UNION_MASK:  # noqa: SIM102
            if raw_nb < 0:
                return
        active_items = gl.maximum(0, gl.minimum(raw_nb, max_blocks))
        total_tiles = (active_items + 15) // 16
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * PAGE_TOK
        total_tiles = (active_items + 63) // 64

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds_rdna4(
        b,
        q_idx,
        q_offsets_ptr,
        q_offset_scalar,
        window_left,
        window_right,
        HAS_SPARSE_WINDOW,
        HAS_Q_OFFSETS,
        HAS_WIN_LEFT,
        HAS_WIN_RIGHT,
    )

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

    # Hoist all decode, perm, and masking constants into SGPRs once per CTA.
    L_MASK_VAL: gl.constexpr = (1 << L_BITS) - 1
    s_mask = gl.inline_asm(f"s_mov_b32 $0, {L_MASK_VAL};", ("=s",), [], gl.uint32, is_pure=True)
    s_mul = gl.inline_asm("s_mov_b32 $0, 0x9e3779;", ("=s",), [], gl.uint32, is_pure=True)
    s_3f = gl.inline_asm("s_mov_b32 $0, 0x3f3f3f3f;", ("=s",), [], gl.uint32, is_pure=True)
    s_m32002 = gl.inline_asm("s_mov_b32 $0, -32002;", ("=s",), [], gl.uint32, is_pure=True)
    s_p0 = gl.inline_asm("s_mov_b32 $0, 0x00000501;", ("=s",), [], gl.uint32, is_pure=True)
    s_p1 = gl.inline_asm("s_mov_b32 $0, 0x05040100;", ("=s",), [], gl.uint32, is_pure=True)
    s_p400 = gl.inline_asm("s_mov_b32 $0, 0x00000400;", ("=s",), [], gl.uint32, is_pure=True)

    bh_row_base = bh_eff * M_pad + q_row_base
    q_scale = gl.load(q_scale_ptr + bh_row_base)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64))
    q_row_u64 = bh_row_base * (HEAD_DIM // 8) + half.to(gl.int64) * 2

    h_k_bs_off = h_kv * (PAGE_TOK * K_WPB)
    h_v_bs_off = h_kv * (PAGE_TOK * V_WPB)
    h_meta_off = h_kv * PAGE_TOK
    pt_row = page_table_ptr + b * pt_sb
    bt_row = (
        blk_table_ptr
        + b * bt_s0
        + (h_kv * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )
    um_row = (
        union_mask_ptr
        + (
            b * bt_s0
            + (h_kv * bt_s1 if (HAS_UNION_MASK and SPARSE_PER_HEAD) else 0)
            + (q_idx * bt_sq if HAS_UNION_MASK else 0)
        )
        * MASK_WORDS
    )
    w_tok = warp_id & 3

    running_max = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([THREADS], gl.float32, layout)

    if MODE == 0:
        # -------------------------------------------------------------------
        # MODE 0: Split-N 4-warp decode/MTP (BLOCK_M=16, 8 KB LDS, <=192 VGPRs)
        # -------------------------------------------------------------------
        L16: gl.constexpr = gl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        BIASED_QK: gl.constexpr = HEAD_DIM == 128
        Q_IN_REG_M0: gl.constexpr = HEAD_DIM == 128
        q_s_mul = q_scale * 67108864.0
        q_s_off = q_scale * -10680707.0
        if Q_IN_REG_M0:
            q0a = gl.load(q_u64_ptr + q_row_u64 + 0)
            q0b = gl.load(q_u64_ptr + q_row_u64 + 1)
            q1a = gl.load(q_u64_ptr + q_row_u64 + 4)
            q1b = gl.load(q_u64_ptr + q_row_u64 + 5)
            q2a = gl.load(q_u64_ptr + q_row_u64 + 8)
            q2b = gl.load(q_u64_ptr + q_row_u64 + 9)
            q3a = gl.load(q_u64_ptr + q_row_u64 + 12)
            q3b = gl.load(q_u64_ptr + q_row_u64 + 13)

        smem = gl.allocate_shared_memory(gl.uint32, [2048], _ID_SHARED)
        smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
        warp_lds_base = smem_addr + warp_id * 2048
        b_byte = (lane16 & 3).to(gl.uint32)
        sel01 = ((b_byte + 4) << 8) | b_byte
        col_tr = lane16 >> 2
        slot_tr = (col_tr & 1) * 2 + (col_tr >> 1)
        v_st_raw_base = warp_lds_base + (half * 64 + lane16) * 4
        v_ld_tr_base = warp_lds_base + (slot_tr * 16 + half * 8) * 4

        acc0 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc1 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc2 = gl.zeros([THREADS, 16], gl.float32, L16)
        acc3 = gl.zeros([THREADS, 16], gl.float32, L16)
        if HEAD_DIM == 256:
            acc4 = gl.zeros([THREADS, 16], gl.float32, L16)
            acc5 = gl.zeros([THREADS, 16], gl.float32, L16)
            acc6 = gl.zeros([THREADS, 16], gl.float32, L16)
            acc7 = gl.zeros([THREADS, 16], gl.float32, L16)

        for tile_idx in range(t_start, t_end):
            tok_valid, page_id, tok_in_page, _ = _resolve_tile_tokens_rdna4(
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
                IS_SPARSE_BLK4,
                HAS_PAGE_TABLE,
                HAS_SPARSE_WINDOW,
                HAS_WIN_LEFT,
                HAS_WIN_RIGHT,
                False,
                2,
                PAGE_TOK,
                LOG2_PT,
                LOG2_B4,
                BLKS4_PER_PAGE,
            )
            page_id64 = page_id.to(gl.int64)
            tok_in_p64 = tok_in_page.to(gl.int64)
            k_sc_tok = gl.load(
                k_scale_ptr + page_id64 * k_sc_s0 + h_meta_off + tok_in_p64,
                mask=tok_valid,
                other=0.0,
            )
            v_sc_tok = gl.load(
                v_scale_ptr + page_id64 * v_sc_s0 + h_meta_off + tok_in_p64,
                mask=tok_valid,
                other=0.0,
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

            st_m0 = warp_lds_base + lane16 * 4
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m0, st_m0 + 64),
                gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
            )
            _lds_store_b32_nowait(
                gl.where(half == 0, st_m0 + 128, st_m0 + 192),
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
                    k_tok_bs, half, half_u, k_seed_u32, kp, kp == N_KPAIRS - 1, K_BPW, L_BITS,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                if Q_IN_REG_M0:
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
                qk_acc = int8_wmma(
                    qb,
                    _pack_u32x2(kp2, kp3),
                    qk_acc,
                    0,
                    BIASED_QK,
                    (HEAD_DIM == 256) and ((kp & 1) == 1),
                )

            _wait_dscnt0()
            ld_m0 = warp_lds_base + (half * 8) * 4
            scores, m_loc = _scale_8_scores_lds(
                qk_acc, q_scale, q_s_mul, q_s_off, ld_m0, ld_m0 + 128, 0, BIASED_QK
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
                scores, -safe_tile_max, ld_m0 + 64, 0, inv_v_max, s_p400, s_p1
            )
            row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
            running_denom = gl.fma(running_denom, old_w, row_sum)
            pv_scale = cur_w * v_ts
            pv_s_mul = pv_scale * 67108864.0
            pv_s_off = pv_scale * -10680707.0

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
                        v_tok_bs, half, half_u, v_seed_u32, vh * 4 + kl,
                        (vh * 4 + kl) == N_KPAIRS - 1, V_BPW, L_BITS,
                        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    _store_v16x32_to_lds_nowait(v_st_raw_base, vp0, vp1, vp2, vp3, kl * 512)
                _wait_dscnt0()
                for kl in gl.static_range(4):
                    vt0, vt1 = _transpose_read_v16x32_pair_off(v_ld_tr_base, sel01, kl * 512)
                    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
                    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
                    if vh * 4 + kl == 0:
                        acc0 = _acc16_update_biased(acc0, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 1:
                        acc1 = _acc16_update_biased(acc1, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 2:
                        acc2 = _acc16_update_biased(acc2, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 3:
                        acc3 = _acc16_update_biased(acc3, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 4:
                        acc4 = _acc16_update_biased(acc4, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 5:
                        acc5 = _acc16_update_biased(acc5, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    elif vh * 4 + kl == 6:
                        acc6 = _acc16_update_biased(acc6, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)
                    else:
                        acc7 = _acc16_update_biased(acc7, pv0, pv1, old_w, pv_s_mul, pv_s_off, L16)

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

        out_row_base = ((bh_eff * split_k + split_id) * M_pad + q_row_base) * HEAD_DIM
        lse_split_base = (bh_eff * split_k + split_id) * M_pad + q_row_base
        accs_lo = (acc0, acc1, acc2, acc3)
        for kp in gl.static_range(4):
            _merge_store_4warp_kp(
                smem_addr, accs_lo[kp], my_scale16, out_rot_ptr, out_row_base,
                warp_id, lane, half, kp, IS_FALLBACK_M0, GQA,
            )  # fmt: skip
        if HEAD_DIM == 256:
            accs_hi = (acc4, acc5, acc6, acc7)
            for kp in gl.static_range(4):
                _merge_store_4warp_kp(
                    smem_addr, accs_hi[kp], my_scale16, out_rot_ptr, out_row_base,
                    warp_id, lane, half, 4 + kp, IS_FALLBACK_M0, GQA,
                )  # fmt: skip
        lse_mask_m0 = (
            ((warp_id == 0) & (half == 0) & (lane16 < GQA))
            if IS_FALLBACK_M0
            else ((warp_id == 0) & (half == 0))
        )
        gl.store(lse_ptr + lse_split_base, lse_val, mask=lse_mask_m0)
        return

    # -----------------------------------------------------------------------
    # MODE 1: Cooperative multi-warp prefill (BLOCK_M = 64 / 128 / 256)
    # -----------------------------------------------------------------------
    N_W_KP: gl.constexpr = NUM_WARPS // 4
    N_KP_PER_WARP: gl.constexpr = N_KPAIRS // N_W_KP
    N_KP_PAIRS: gl.constexpr = N_KP_PER_WARP // 2
    DISJOINT_KV: gl.constexpr = (HEAD_DIM == 128) or (BLOCK_M == 256)
    KV_BYTES: gl.constexpr = 8192 if HEAD_DIM == 128 else 16384
    V_LDS_OFF: gl.constexpr = KV_BYTES if DISJOINT_KV else 0
    META_BASE_OFF: gl.constexpr = (KV_BYTES * 2) if DISJOINT_KV else KV_BYTES
    SMEM_WORDS: gl.constexpr = 16384 if (HEAD_DIM == 256 and DISJOINT_KV) else 8192
    Q_IN_REG: gl.constexpr = (HEAD_DIM == 128) or (BLOCK_M == 256)
    USE_B128_K4: gl.constexpr = (K_BPW == 4) and (N_KP_PER_WARP >= 2)
    USE_B128_V4: gl.constexpr = (V_BPW == 4) and (N_KP_PER_WARP >= 2)
    FAST_PREFETCH: gl.constexpr = IS_SPARSE_BLK4 and HAS_PAGE_TABLE and (not HAS_SPARSE_WINDOW)
    VS_LDS_OFF: gl.constexpr = 256
    AUX_LDS_OFF: gl.constexpr = 512
    UM_LDS_OFF: gl.constexpr = 768

    s_neginf = gl.inline_asm("s_mov_b32 $0, 0xff800000;", ("=s",), [], gl.uint32, is_pure=True)
    s_neg_bias = gl.inline_asm("s_mov_b32 $0, 0xbe22f983;", ("=s",), [], gl.float32, is_pure=True)

    if HAS_UNION_MASK:
        q_loc_row = (warp_id * 16 + lane16) // GQA
        q_sh_lo = gl.minimum(q_loc_row, 31 if MASK_WORDS == 4 else 15).to(gl.uint32)
    else:
        q_sh_lo = gl.zeros([THREADS], gl.uint32, layout)

    zu64 = gl.zeros([THREADS], gl.uint64, layout)
    if Q_IN_REG:
        qa0 = gl.load(q_u64_ptr + q_row_u64 + 0)
        qb0 = gl.load(q_u64_ptr + q_row_u64 + 1)
        qa1 = gl.load(q_u64_ptr + q_row_u64 + 4)
        qb1 = gl.load(q_u64_ptr + q_row_u64 + 5)
        qa2 = gl.load(q_u64_ptr + q_row_u64 + 8)
        qb2 = gl.load(q_u64_ptr + q_row_u64 + 9)
        qa3 = gl.load(q_u64_ptr + q_row_u64 + 12)
        qb3 = gl.load(q_u64_ptr + q_row_u64 + 13)
        if HEAD_DIM == 256:
            qa4 = gl.load(q_u64_ptr + q_row_u64 + 16)
            qb4 = gl.load(q_u64_ptr + q_row_u64 + 17)
            qa5 = gl.load(q_u64_ptr + q_row_u64 + 20)
            qb5 = gl.load(q_u64_ptr + q_row_u64 + 21)
            qa6 = gl.load(q_u64_ptr + q_row_u64 + 24)
            qb6 = gl.load(q_u64_ptr + q_row_u64 + 25)
            qa7 = gl.load(q_u64_ptr + q_row_u64 + 28)
            qb7 = gl.load(q_u64_ptr + q_row_u64 + 29)
        else:
            qa4, qb4, qa5, qb5, qa6, qb6, qa7, qb7 = zu64, zu64, zu64, zu64, zu64, zu64, zu64, zu64
    else:
        qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3 = zu64, zu64, zu64, zu64, zu64, zu64, zu64, zu64
        qa4, qb4, qa5, qb5, qa6, qb6, qa7, qb7 = zu64, zu64, zu64, zu64, zu64, zu64, zu64, zu64

    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)

    a00 = _init_acc8_pinned(0, tid)
    a01 = _init_acc8_pinned(1, tid)
    a10 = _init_acc8_pinned(2, tid)
    a11 = _init_acc8_pinned(3, tid)
    a20 = _init_acc8_pinned(4, tid)
    a21 = _init_acc8_pinned(5, tid)
    a30 = _init_acc8_pinned(6, tid)
    a31 = _init_acc8_pinned(7, tid)
    if HEAD_DIM == 256:
        a40 = _init_acc8_pinned(8, tid)
        a41 = _init_acc8_pinned(9, tid)
        a50 = _init_acc8_pinned(10, tid)
        a51 = _init_acc8_pinned(11, tid)
        a60 = _init_acc8_pinned(12, tid)
        a61 = _init_acc8_pinned(13, tid)
        a70 = _init_acc8_pinned(14, tid)
        a71 = _init_acc8_pinned(15, tid)

    w_kp = warp_id >> 2
    is_wkp0 = w_kp == 0
    t4 = lane16 & 3
    g4 = lane16 >> 2

    warp_k_base = smem_addr + w_kp * (N_KP_PER_WARP * 2048) + w_tok * 512
    k_st_pair = warp_k_base + half * 2048 + lane16 * 8
    k_st_split = warp_k_base + lane * 8
    k_ld_lane_base = smem_addr + lane * 8
    v_ld_lane_base = smem_addr + V_LDS_OFF + lane * 8

    ld_m1 = smem_addr + META_BASE_OFF + (half * 8) * 4
    ld_um = (
        smem_addr
        + META_BASE_OFF
        + UM_LDS_OFF
        + (half * 16 if (HAS_UNION_MASK and MASK_WORDS == 2) else half * 32)
    )
    st_m1 = smem_addr + META_BASE_OFF + w_kp * 1024 + (w_tok * 16 + lane16) * 4

    blk_lim = gl.maximum(active_items - 1, 0)
    pg_lim = gl.maximum(max_pages - 1, 0)
    if FAST_PREFETCH:
        if t_start < t_end:
            blk4_slot = t_start * 16 + w_tok * 4 + g4
            in_blks = blk4_slot < active_items
            raw_blk4 = gl.load(bt_row + gl.minimum(blk4_slot, blk_lim).to(gl.int64)).to(gl.int32)
            blk_ok = in_blks & (raw_blk4 >= 0)
            blk_nn = gl.where(blk_ok, raw_blk4, 0)
            if HAS_UNION_MASK:
                um_word_idx = (
                    (gl.minimum(blk4_slot, blk_lim) * 2 + (t4 >> 1))
                    if MASK_WORDS == 2
                    else (gl.minimum(blk4_slot, blk_lim) * 4 + t4)
                )
                raw_um = gl.load(um_row + um_word_idx.to(gl.int64)).to(gl.uint32)
            else:
                raw_um = gl.zeros([THREADS], gl.uint32, layout)
            logical_p = blk_nn >> LOG2_B4
            lp_ok = blk_ok & (logical_p < max_pages)
            raw_page = gl.load(pt_row + gl.minimum(logical_p, pg_lim).to(gl.int64) * pt_sp).to(
                gl.int32
            )
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(tok_valid, ((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | t4, 0)
        else:
            tok_valid = gl.zeros([THREADS], gl.int1, layout)
            page_id = gl.zeros([THREADS], gl.int32, layout)
            tok_in_page = gl.zeros([THREADS], gl.int32, layout)
            raw_um = gl.zeros([THREADS], gl.uint32, layout)

    for tile_idx in range(t_start, t_end):
        if not FAST_PREFETCH:
            tok_valid, page_id, tok_in_page, raw_um = _resolve_tile_tokens_rdna4(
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
                IS_SPARSE_BLK4,
                HAS_PAGE_TABLE,
                HAS_SPARSE_WINDOW,
                HAS_WIN_LEFT,
                HAS_WIN_RIGHT,
                HAS_UNION_MASK,
                MASK_WORDS,
                PAGE_TOK,
                LOG2_PT,
                LOG2_B4,
                BLKS4_PER_PAGE,
            )

        page_id64 = page_id.to(gl.int64)
        tok_in_p64 = tok_in_page.to(gl.int64)
        k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * K_WPB
        k_seed_addr = k_seed_ptr + page_id64 * k_sd_s0 + h_meta_off + tok_in_p64

        # Stage 1: Load scales/masks and K (+ V immediately when DISJOINT_KV & <=2 kps/warp).
        k_sc_tok = gl.load(
            k_scale_ptr + page_id64 * k_sc_s0 + h_meta_off + tok_in_p64,
            mask=tok_valid & is_wkp0 & (half == 0),
            other=0.0,
        )
        v_sc_tok = gl.load(
            v_scale_ptr + page_id64 * v_sc_s0 + h_meta_off + tok_in_p64,
            mask=tok_valid & is_wkp0 & (half == 1),
            other=0.0,
        )
        v_wmax = _warp16_max_f32(v_sc_tok)
        um_or_vb = (
            gl.where(tok_valid, raw_um ^ 0xFFFFFFFF, 0xFFFFFFFF)
            if HAS_UNION_MASK
            else gl.where(tok_valid, 0.0, -float("inf")).to(gl.uint32, bitcast=True)
        )
        st_um = (
            (smem_addr + META_BASE_OFF + w_kp * 1024 + UM_LDS_OFF + (w_tok * 8 + (lane16 >> 1)) * 4)
            if (HAS_UNION_MASK and MASK_WORDS == 2)
            else (st_m1 + UM_LDS_OFF)
        )

        if DISJOINT_KV and (N_KP_PER_WARP <= 2):
            t_word = g4 & 1
            d_in4 = ((t4 & 1) << 1) | (t4 >> 1)
            sel_tr1 = gl.where((t4 & 1) == 0, 0x05010400, 0x03070206).to(gl.uint32)
            sel_tr2 = gl.where((t4 >> 1) == 0, 0x05040100, 0x03020706).to(gl.uint32)
            warp_v_base = warp_k_base + V_LDS_OFF
            v_st_pair = warp_v_base + half * 2048 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
            v_st_split = warp_v_base + half * 256 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
            v_tok_bs = v_bs_ptr + page_id64 * v_bs_s0 + h_v_bs_off + tok_in_p64 * V_WPB
            v_seed_addr = v_seed_ptr + page_id64 * v_sd_s0 + h_meta_off + tok_in_p64
            if N_KP_PER_WARP == 1:
                last_h1 = (w_kp == (N_W_KP - 1)) & (half == 1)
                k_seed_w = gl.load(k_seed_addr, mask=last_h1, other=0).to(gl.uint32)
                v_seed_w = gl.load(v_seed_addr, mask=last_h1, other=0).to(gl.uint32)
                kp00, kp01, kp02, kp03 = _load_decode_16elems_tokmajor(
                    k_tok_bs, half, half_u, k_seed_w, w_kp, True, K_BPW, L_BITS,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    LAST_LANE_MASK=(w_kp == (N_W_KP - 1)),
                )  # fmt: skip
                va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
                    v_tok_bs, half, half_u, v_seed_w, w_kp, True, V_BPW, L_BITS,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    LAST_LANE_MASK=(w_kp == (N_W_KP - 1)),
                )  # fmt: skip
                va0, va1, va2, va3 = _transpose_4x4_inreg_single(
                    va0, va1, va2, va3, sel_tr1, sel_tr2
                )
                if tile_idx > t_start:
                    _barrier_wait()
                _lds_store_b32_nowait(
                    gl.where(half == 0, st_m1, st_m1 + VS_LDS_OFF),
                    gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
                )
                _lds_store_b32_nowait(
                    gl.where(half == 0, st_um, st_m1 + AUX_LDS_OFF),
                    gl.where(half == 0, um_or_vb, v_wmax.to(gl.uint32, bitcast=True)),
                )
                _lds_store_pair_256_nowait(
                    k_st_split, _pack_u32x2(kp00, kp01), _pack_u32x2(kp02, kp03), 0
                )
                _xor4_pack_store_single(va0, va1, va2, va3, t_word, v_st_split, 0)
            else:
                if USE_B128_K4:
                    kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                        k_tok_bs, k_seed_addr, w_kp, half, 0, N_W_KP, N_KP_PER_WARP
                    )
                else:
                    k_seed_w = gl.load(
                        k_seed_addr, mask=(w_kp == (N_W_KP - 1)) & (half == 1), other=0
                    ).to(gl.uint32)
                if USE_B128_V4:
                    vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                        v_tok_bs, v_seed_addr, w_kp, half, 0, N_W_KP, N_KP_PER_WARP
                    )
                else:
                    v_seed_w = gl.load(
                        v_seed_addr, mask=(w_kp == (N_W_KP - 1)) & (half == 1), other=0
                    ).to(gl.uint32)

                if USE_B128_K4:
                    kp00, kp01, kp02, kp03 = _decode_k4_16_dot4(
                        kr0, kr1, kr2, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
                    )
                    kr4 = gl.where(half == 0, _swizzle_xor16_u32(kr0), k_wn)
                    kp10, kp11, kp12, kp13 = _decode_k4_16_dot4(
                        kr2, kr3, kr4, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
                    )
                else:
                    kp00, kp01, kp02, kp03 = _load_decode_16elems_tokmajor(
                        k_tok_bs, half, half_u, k_seed_w, w_kp * 2, False, K_BPW, L_BITS,
                        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    kp10, kp11, kp12, kp13 = _load_decode_16elems_tokmajor(
                        k_tok_bs, half, half_u, k_seed_w, w_kp * 2 + 1, True, K_BPW, L_BITS,
                        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        LAST_LANE_MASK=(w_kp == (N_W_KP - 1)),
                    )  # fmt: skip

                if USE_B128_V4:
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                        vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                        L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                else:
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_generic(
                        v_tok_bs, half, half_u, v_seed_w, w_kp, 0, N_W_KP, N_KP_PER_WARP,
                        V_BPW, L_BITS, sel_tr1, sel_tr2,
                        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip

                if tile_idx > t_start:
                    _barrier_wait()
                _lds_store_b32_nowait(
                    gl.where(half == 0, st_m1, st_m1 + VS_LDS_OFF),
                    gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
                )
                _lds_store_b32_nowait(
                    gl.where(half == 0, st_um, st_m1 + AUX_LDS_OFF),
                    gl.where(half == 0, um_or_vb, v_wmax.to(gl.uint32, bitcast=True)),
                )
                if USE_B128_K4:
                    _lds_store_pair_256_nowait(
                        k_st_pair, _pack_u32x2(kp00, kp01), _pack_u32x2(kp02, kp03), 0
                    )
                    _lds_store_pair_256_nowait(
                        k_st_pair, _pack_u32x2(kp10, kp11), _pack_u32x2(kp12, kp13), 128
                    )
                else:
                    _lds_store_pair_256_nowait(
                        k_st_split, _pack_u32x2(kp00, kp01), _pack_u32x2(kp02, kp03), 0
                    )
                    _lds_store_pair_256_nowait(
                        k_st_split, _pack_u32x2(kp10, kp11), _pack_u32x2(kp12, kp13), 2048
                    )
                if USE_B128_V4:
                    _xor4_pack_store_pair(
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_pair, 0, 256
                    )
                else:
                    _xor4_pack_store_pair(
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_split, 0, 2048
                    )
        else:
            # General multi-pair K stage (N_KP_PER_WARP >= 4: D=128 bm=64, D=256 bm=64/128).
            if not USE_B128_K4:
                k_seed_w = gl.load(
                    k_seed_addr,
                    mask=(half == 1) if N_W_KP == 1 else ((w_kp == (N_W_KP - 1)) & (half == 1)),
                    other=0,
                ).to(gl.uint32)
            for pair_i in gl.static_range(N_KP_PAIRS):
                if USE_B128_K4:
                    kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                        k_tok_bs, k_seed_addr, w_kp, half, pair_i, N_W_KP, N_KP_PER_WARP
                    )
                    kp00, kp01, kp02, kp03 = _decode_k4_16_dot4(
                        kr0, kr1, kr2, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
                    )
                    kr4 = gl.where(half == 0, _swizzle_xor16_u32(kr0), k_wn)
                    kp10, kp11, kp12, kp13 = _decode_k4_16_dot4(
                        kr2, kr3, kr4, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
                    )
                else:
                    kp_a = w_kp * N_KP_PER_WARP + pair_i * 2
                    kp_b = kp_a + 1
                    last_m = (
                        (w_kp == (N_W_KP - 1))
                        if ((pair_i == N_KP_PAIRS - 1) and N_W_KP > 1)
                        else None
                    )
                    kp00, kp01, kp02, kp03 = _load_decode_16elems_tokmajor(
                        k_tok_bs, half, half_u, k_seed_w, kp_a, False, K_BPW, L_BITS,
                        s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    kp10, kp11, kp12, kp13 = _load_decode_16elems_tokmajor(
                        k_tok_bs, half, half_u, k_seed_w, kp_b, pair_i == N_KP_PAIRS - 1, K_BPW,
                        L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, LAST_LANE_MASK=last_m,
                    )  # fmt: skip
                if pair_i == 0:
                    if tile_idx > t_start:
                        _barrier_wait()
                    _lds_store_b32_nowait(
                        gl.where(half == 0, st_m1, st_m1 + VS_LDS_OFF),
                        gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
                    )
                    _lds_store_b32_nowait(
                        gl.where(half == 0, st_um, st_m1 + AUX_LDS_OFF),
                        gl.where(half == 0, um_or_vb, v_wmax.to(gl.uint32, bitcast=True)),
                    )
                if USE_B128_K4:
                    _lds_store_pair_256_nowait(
                        k_st_pair,
                        _pack_u32x2(kp00, kp01),
                        _pack_u32x2(kp02, kp03),
                        pair_i * 4096,
                    )
                    _lds_store_pair_256_nowait(
                        k_st_pair,
                        _pack_u32x2(kp10, kp11),
                        _pack_u32x2(kp12, kp13),
                        pair_i * 4096 + 128,
                    )
                else:
                    _lds_store_pair_256_nowait(
                        k_st_split,
                        _pack_u32x2(kp00, kp01),
                        _pack_u32x2(kp02, kp03),
                        pair_i * 4096,
                    )
                    _lds_store_pair_256_nowait(
                        k_st_split,
                        _pack_u32x2(kp10, kp11),
                        _pack_u32x2(kp12, kp13),
                        pair_i * 4096 + 2048,
                    )
                _sched_barrier()
            if DISJOINT_KV:
                # D=128 bm=64: also decode & transpose V before the single barrier!
                t_word = g4 & 1
                d_in4 = ((t4 & 1) << 1) | (t4 >> 1)
                sel_tr1 = gl.where((t4 & 1) == 0, 0x05010400, 0x03070206).to(gl.uint32)
                sel_tr2 = gl.where((t4 >> 1) == 0, 0x05040100, 0x03020706).to(gl.uint32)
                warp_v_base = warp_k_base + V_LDS_OFF
                v_st_pair = warp_v_base + half * 2048 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
                v_st_split = warp_v_base + half * 256 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
                v_tok_bs = v_bs_ptr + page_id64 * v_bs_s0 + h_v_bs_off + tok_in_p64 * V_WPB
                v_seed_addr = v_seed_ptr + page_id64 * v_sd_s0 + h_meta_off + tok_in_p64
                if not USE_B128_V4:
                    v_seed_w = gl.load(v_seed_addr, mask=half == 1, other=0).to(gl.uint32)
                for pair_i in gl.static_range(N_KP_PAIRS):
                    if USE_B128_V4:
                        vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                            v_tok_bs, v_seed_addr, w_kp, half, pair_i, N_W_KP, N_KP_PER_WARP
                        )
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                            vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                            L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        )  # fmt: skip
                        _xor4_pack_store_pair(
                            va0, va1, va2, va3, vb0, vb1, vb2, vb3,
                            t_word, v_st_pair, pair_i * 4096, pair_i * 4096 + 256,
                        )  # fmt: skip
                    else:
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_generic(
                            v_tok_bs, half, half_u, v_seed_w, w_kp, pair_i, N_W_KP, N_KP_PER_WARP,
                            V_BPW, L_BITS, sel_tr1, sel_tr2,
                            s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        )  # fmt: skip
                        _xor4_pack_store_pair(
                            va0, va1, va2, va3, vb0, vb1, vb2, vb3,
                            t_word, v_st_split, pair_i * 4096, pair_i * 4096 + 2048,
                        )  # fmt: skip

        _wait_dscnt0()
        gl.barrier()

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

        # Stage 2: 2-pass QK WMMA + hidden-LDS VOPD Scale & Mask.
        q_sh_hi = (q_sh_lo + 16) if (HAS_UNION_MASK and MASK_WORDS == 2) else q_sh_lo
        qk0, qk1 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_u64, 0, False, HEAD_DIM, Q_IN_REG,
            qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3, qa4, qb4, qa5, qb5, qa6, qb6, qa7, qb7,
        )  # fmt: skip
        sa, m0 = _scale_mask_8_vopd(
            qk0, q_scale, ld_m1, ld_um, 0, 0, q_sh_lo, q_sh_hi, s_neginf, 0,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        sb, m1 = _scale_mask_8_vopd(
            qk1, q_scale, ld_m1, ld_um, 64, 32, q_sh_lo, q_sh_hi, s_neginf, 1,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        if HAS_WINDOW:
            sa, m0 = _mask_8_scores(sa, half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
            sb, m1 = _mask_8_scores(sb, 16 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)

        qk2, qk3 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_u64, 1024, not DISJOINT_KV, HEAD_DIM, Q_IN_REG,
            qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3, qa4, qb4, qa5, qb5, qa6, qb6, qa7, qb7,
        )  # fmt: skip
        sc, m2 = _scale_mask_8_vopd(
            qk2, q_scale, ld_m1, ld_um, 128, 64, q_sh_lo, q_sh_hi, s_neginf, 0,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        sd, m3 = _scale_mask_8_vopd(
            qk3, q_scale, ld_m1, ld_um, 192, 96, q_sh_lo, q_sh_hi, s_neginf, 1,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        if HAS_WINDOW:
            sc, m2 = _mask_8_scores(sc, 32 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
            sd, m3 = _mask_8_scores(sd, 48 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)

        # Stage 3: Online softmax + pre-issued LDS v_scale + exp2 + UINT8 packing.
        m_loc = gl.maximum(gl.maximum(m0, m1), gl.maximum(m2, m3))
        running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)
        neg_tile_max = -safe_tile_max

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
        p_u64_0, sl0 = _exp_sum_pack_8_lds(sa, neg_tile_max, vs_ld_m1, 0, inv_v_max, s_p400, s_p1)
        p_u64_1, sl1 = _exp_sum_pack_8_lds(sb, neg_tile_max, vs_ld_m1, 64, inv_v_max, s_p400, s_p1)
        p_u64_2, sl2 = _exp_sum_pack_8_lds(sc, neg_tile_max, vs_ld_m1, 128, inv_v_max, s_p400, s_p1)
        p_u64_3, sl3 = _exp_sum_pack_8_lds(sd, neg_tile_max, vs_ld_m1, 192, inv_v_max, s_p400, s_p1)

        sum_loc = (sl0 + sl1) + (sl2 + sl3)
        row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
        running_denom = gl.fma(running_denom, old_w, row_sum)
        pv_scale = cur_w * v_ts
        pv_s_mul = pv_scale * 67108864.0

        # Stage 4 (only when K/V share 32 KB LDS): Decode + bank-free transpose V.
        if not DISJOINT_KV:
            _sched_barrier()
            t_word = g4 & 1
            d_in4 = ((t4 & 1) << 1) | (t4 >> 1)
            sel_tr1 = gl.where((t4 & 1) == 0, 0x05010400, 0x03070206).to(gl.uint32)
            sel_tr2 = gl.where((t4 >> 1) == 0, 0x05040100, 0x03020706).to(gl.uint32)
            v_st_pair = warp_k_base + half * 2048 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
            v_st_split = warp_k_base + half * 256 + (g4 >> 1) * 128 + t_word * 64 + d_in4 * 8
            vp_id64 = page_id.to(gl.int64)
            vt_in64 = tok_in_page.to(gl.int64)
            v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * V_WPB
            v_seed_addr = v_seed_ptr + vp_id64 * v_sd_s0 + h_meta_off + vt_in64
            if USE_B128_V4:
                for pair_i in gl.static_range(N_KP_PAIRS):
                    vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                        v_tok_bs, v_seed_addr, w_kp, half, pair_i, N_W_KP, N_KP_PER_WARP
                    )
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                        vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                        L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    if pair_i == 0:
                        _barrier_wait()
                    _xor4_pack_store_pair(
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3,
                        t_word, v_st_pair, pair_i * 4096, pair_i * 4096 + 256,
                    )  # fmt: skip
                    _sched_barrier()
            else:
                v_seed_w = gl.load(
                    v_seed_addr,
                    mask=(half == 1) if N_W_KP == 1 else ((w_kp == (N_W_KP - 1)) & (half == 1)),
                    other=0,
                ).to(gl.uint32)
                for loc in gl.static_range(N_KP_PER_WARP):
                    kp_v = w_kp * N_KP_PER_WARP + loc
                    last_m = (
                        (w_kp == (N_W_KP - 1))
                        if ((loc == N_KP_PER_WARP - 1) and N_W_KP > 1)
                        else None
                    )
                    va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
                        v_tok_bs, half, half_u, v_seed_w, kp_v, loc == N_KP_PER_WARP - 1,
                        V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        LAST_LANE_MASK=last_m,
                    )  # fmt: skip
                    va0, va1, va2, va3 = _transpose_4x4_inreg_single(
                        va0, va1, va2, va3, sel_tr1, sel_tr2
                    )
                    if loc == 0:
                        _barrier_wait()
                    _xor4_pack_store_single(va0, va1, va2, va3, t_word, v_st_split, loc * 2048)
                    _sched_barrier()
            _wait_dscnt0()
            gl.barrier()

        # Stage 5: PV WMMA + 12-cycle mul-first pinned-VOPD Acc + staggered next-tile prefetch.
        PREF_BT_KP: gl.constexpr = 1 if HEAD_DIM == 128 else 3
        PREF_PT_KP: gl.constexpr = 2 if HEAD_DIM == 128 else 6
        v0a, v0b, v1a, v1b = _lds_load_quad_256(v_ld_lane_base, 0)
        for kp in gl.static_range(N_KPAIRS):
            v2a, v2b, v3a, v3b = _lds_load_quad_256(v_ld_lane_base, kp * 2048 + 1024)
            v0a, v0b, v1a, v1b = _wait_dscnt4_4u64(v0a, v0b, v1a, v1b)
            if FAST_PREFETCH and (kp == PREF_BT_KP):
                nxt_tile = tile_idx + 1
                blk4_slot = nxt_tile * 16 + w_tok * 4 + g4
                in_blks = blk4_slot < active_items
                raw_blk4 = gl.load(bt_row + gl.minimum(blk4_slot, blk_lim).to(gl.int64)).to(
                    gl.int32
                )
                if HAS_UNION_MASK:
                    um_word_idx = (
                        (gl.minimum(blk4_slot, blk_lim) * 2 + (t4 >> 1))
                        if MASK_WORDS == 2
                        else (gl.minimum(blk4_slot, blk_lim) * 4 + t4)
                    )
                    raw_um = gl.load(um_row + um_word_idx.to(gl.int64)).to(gl.uint32)
            pv0 = uint8_int8_wmma(p_u64_0, v0a, None, 0, biased_init=True)
            pv1 = uint8_int8_wmma(p_u64_0, v0b, None, 1, biased_init=True)
            pv0 = uint8_int8_wmma(p_u64_1, v1a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_1, v1b, pv1, 1, biased_init=False)
            if kp < N_KPAIRS - 1:
                v0a, v0b, v1a, v1b = _lds_load_quad_256(v_ld_lane_base, (kp + 1) * 2048)
                v2a, v2b, v3a, v3b = _wait_dscnt4_4u64(v2a, v2b, v3a, v3b)
            else:
                v2a, v2b, v3a, v3b = _wait_dscnt_4u64(v2a, v2b, v3a, v3b)
                if tile_idx + 1 < t_end:
                    _barrier_signal()
            if FAST_PREFETCH and (kp == PREF_PT_KP):
                blk_ok = in_blks & (raw_blk4 >= 0)
                blk_nn = gl.where(blk_ok, raw_blk4, 0)
                logical_p = blk_nn >> LOG2_B4
                lp_ok = blk_ok & (logical_p < max_pages)
                raw_page = gl.load(pt_row + gl.minimum(logical_p, pg_lim).to(gl.int64) * pt_sp).to(
                    gl.int32
                )
            pv0 = uint8_int8_wmma(p_u64_2, v2a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_2, v2b, pv1, 1, biased_init=False)
            pv0 = uint8_int8_wmma(p_u64_3, v3a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_3, v3b, pv1, 1, biased_init=False)
            if kp == 0:
                a00 = _upd_acc8_vopd(a00, pv0, old_w, pv_s_mul, s_neg_bias, 0)
                a01 = _upd_acc8_vopd(a01, pv1, old_w, pv_s_mul, s_neg_bias, 1)
            elif kp == 1:
                a10 = _upd_acc8_vopd(a10, pv0, old_w, pv_s_mul, s_neg_bias, 2)
                a11 = _upd_acc8_vopd(a11, pv1, old_w, pv_s_mul, s_neg_bias, 3)
            elif kp == 2:
                a20 = _upd_acc8_vopd(a20, pv0, old_w, pv_s_mul, s_neg_bias, 4)
                a21 = _upd_acc8_vopd(a21, pv1, old_w, pv_s_mul, s_neg_bias, 5)
            elif kp == 3:
                a30 = _upd_acc8_vopd(a30, pv0, old_w, pv_s_mul, s_neg_bias, 6)
                a31 = _upd_acc8_vopd(a31, pv1, old_w, pv_s_mul, s_neg_bias, 7)
            elif kp == 4:
                a40 = _upd_acc8_vopd(a40, pv0, old_w, pv_s_mul, s_neg_bias, 8)
                a41 = _upd_acc8_vopd(a41, pv1, old_w, pv_s_mul, s_neg_bias, 9)
            elif kp == 5:
                a50 = _upd_acc8_vopd(a50, pv0, old_w, pv_s_mul, s_neg_bias, 10)
                a51 = _upd_acc8_vopd(a51, pv1, old_w, pv_s_mul, s_neg_bias, 11)
            elif kp == 6:
                a60 = _upd_acc8_vopd(a60, pv0, old_w, pv_s_mul, s_neg_bias, 12)
                a61 = _upd_acc8_vopd(a61, pv1, old_w, pv_s_mul, s_neg_bias, 13)
            else:
                a70 = _upd_acc8_vopd(a70, pv0, old_w, pv_s_mul, s_neg_bias, 14)
                a71 = _upd_acc8_vopd(a71, pv1, old_w, pv_s_mul, s_neg_bias, 15)
        if FAST_PREFETCH:
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(tok_valid, ((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | t4, 0)

    has_work = running_denom > 0.0
    inv_den = gl.where(has_work, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
    lse_val = gl.where(
        has_work, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
    )
    q_row_ep = m_block * BLOCK_M + warp_id.to(gl.int64) * 16 + lane16.to(gl.int64)
    out_row_base = ((bh_eff * split_k + split_id) * M_pad + q_row_ep) * HEAD_DIM
    lse_split_base = (bh_eff * split_k + split_id) * M_pad + q_row_ep
    _store_acc8_tuple_out(out_rot_ptr, out_row_base, a00, a01, inv_den, half, 0)
    _store_acc8_tuple_out(out_rot_ptr, out_row_base, a10, a11, inv_den, half, 1)
    _store_acc8_tuple_out(out_rot_ptr, out_row_base, a20, a21, inv_den, half, 2)
    _store_acc8_tuple_out(out_rot_ptr, out_row_base, a30, a31, inv_den, half, 3)
    if HEAD_DIM == 256:
        _store_acc8_tuple_out(out_rot_ptr, out_row_base, a40, a41, inv_den, half, 4)
        _store_acc8_tuple_out(out_rot_ptr, out_row_base, a50, a51, inv_den, half, 5)
        _store_acc8_tuple_out(out_rot_ptr, out_row_base, a60, a61, inv_den, half, 6)
        _store_acc8_tuple_out(out_rot_ptr, out_row_base, a70, a71, inv_den, half, 7)
    gl.store(lse_ptr + lse_split_base, lse_val, mask=half == 0)


# ---------------------------------------------------------------------------
# Host Dispatch & Split-KV Orchestration
# ---------------------------------------------------------------------------
def plan_attention_rdna4(
    device: torch.device,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> AttentionPlan:
    """Build the RDNA4 attention plan for ``driver.run_trellis_kv_attention_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_decode_schedule(
        target, head_dim=head_dim, m_real=m_real, tail_m_real=tail_m_real
    )
    num_wgps = device_sm_count(device)

    def _split_k(base_ctas: int, total_tiles: int, bytes_per_split: int) -> int:
        return select_split_k(
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_wgps=num_wgps,
            bytes_per_split=bytes_per_split,
            schedule=schedule,
        )

    def _reduce_cfg(has_frozen: bool, eff_split_k: int) -> tuple[int, int]:
        return select_reduce_config(has_frozen, eff_split_k, schedule=schedule)

    return AttentionPlan(
        block_m=schedule.block_m,
        tile_tokens=schedule.tile_tokens,
        select_split_k=_split_k,
        tail_block_m=schedule.tail_block_m,
        tail_block_n=schedule.tail_block_n,
        tail_target_ctas=max(1, num_wgps * 4),
        tail_num_warps=schedule.tail_num_warps,
        tail_num_stages=None,
        reduce_config=_reduce_cfg,
        frozen_kernel=_trellis_paged_attn_rdna4_kernel,
        frozen_kwargs={
            "MODE": schedule.mode,
            "L_BITS": TRELLIS_KV_STATE_BITS,
            "num_warps": schedule.num_warps,
            "num_stages": 1,
            **lds_only_fence_options(True),
        },
        sparse_union_hash_kernel=_build_sparse_union_hash_rdna4_kernel,
        sparse_union_hash_max_ucap=RDNA4_SPARSE_UNION_HASH_MAX_UCAP,
        sparse_union_hash_max_dups=RDNA4_SPARSE_UNION_HASH_MAX_DUPS,
        sparse_union_hash_kwargs={
            "HASH_CAP": RDNA4_SPARSE_UNION_HASH_CAP,
            "NUM_WARPS": RDNA4_SPARSE_UNION_HASH_WARPS,
            "num_warps": RDNA4_SPARSE_UNION_HASH_WARPS,
            "num_stages": 1,
            **lds_only_fence_options(True),
        },
    )


__all__ = ["_trellis_paged_attn_rdna4_kernel", "plan_attention_rdna4"]
