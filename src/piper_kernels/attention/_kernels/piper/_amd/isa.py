"""Shared AMD RDNA4 (gfx1200/gfx1201) pinned-VOPD, LDS, and swizzle ISA primitives."""

# Gluon JIT helpers use inline-GCN signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


# Pinned even/odd VOPD accumulator tables:
# v[16:47] for D=64 (4 groups), v[16:79] for D=128 (8 groups), v[16:143] for D=256 (16 groups).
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

# Pinned v[0:7] / v[8:15] int32->f32 + q_scale dual-issue VOPD multiply.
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

# Pinned v[0:7] / v[8:15] de-bias only (0xbe22f983) for D64/D128 fused-FMA softmax path.
_DEBIAS_ONLY_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_dual_add_f32 v{b + j}, $16, v{b + j} :: "
            f"v_dual_add_f32 v{b + j + 1}, $16, v{b + j + 1};"
            for j in (0, 2, 4, 6)
        )
        for b in (0, 8)
    )
)
_DEBIAS_ONLY_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7,s" for b in (0, 8))
)

# Pinned v[0:7] / v[8:15] int32->f32 only for D256 fused-FMA softmax path.
_CVT_ONLY_ASM = gl.constexpr(
    tuple("\n\t".join(f"v_cvt_f32_i32 ${i}, v{b + i};" for i in range(8)) for b in (0, 8))
)
_CVT_ONLY_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7" for b in (0, 8))
)

# Pinned v[0:7] / v[8:15] de-bias (0xbe22f983) + q_scale*2^26 dual-issue VOPD multiply
# for D64/D128 biased-init QK without an i32->f32 conversion.
_DEBIAS_SCALE_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                f"v_dual_add_f32 v{b + j}, $17, v{b + j} :: "
                f"v_dual_add_f32 v{b + j + 1}, $17, v{b + j + 1};"
                for j in (0, 2, 4, 6)
            ]
            + [
                f"v_dual_mul_f32 v{b + j}, $16, v{b + j} :: "
                f"v_dual_mul_f32 v{b + j + 1}, $16, v{b + j + 1};"
                for j in (0, 2, 4, 6)
            ]
        )
        for b in (0, 8)
    )
)
_DEBIAS_SCALE_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7,v,s" for b in (0, 8))
)

# Pinned 2x ds_load_b128 into 8-aligned VGPR banks (v[0:7], v[48:55], v[80:87], v[144:151]).
# Bank indices: 0 -> v[0:7], 1 -> v[48:55] (D=64), 2 -> v[80:87] (D=128), 3 -> v[144:151] (D=256).
_LDS_B128_BASES = (0, 48, 80, 144)
_LDS_B128_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",v" for b in _LDS_B128_BASES)
)
_LDS_B128_DEP_CON = gl.constexpr(
    tuple(",".join(f"={{v{b + i}}}" for i in range(8)) + ",=v,v,8" for b in _LDS_B128_BASES)
)
_WAIT_DSCNT_PINNED_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{b + i}}}" for i in range(8)) + ",0,1,2,3,4,5,6,7" for b in _LDS_B128_BASES
    )
)
_WAIT_DSCNT_PINNED_DEP_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{b + i}}}" for i in range(8)) + ",=v,0,1,2,3,4,5,6,7,8"
        for b in _LDS_B128_BASES
    )
)
_VOPD_MUL_PINNED_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_dual_mul_f32 v{dst + j}, v{src + j}, v{dst + j} :: "
            f"v_dual_mul_f32 v{dst + j + 1}, v{src + j + 1}, v{dst + j + 1};"
            for j in (0, 2, 4, 6)
        )
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)
_VOPD_MUL_PINNED_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{dst + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,"
        + ",".join(f"{{v{src + i}}}" for i in range(8))
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)
_VOPD_FMAC_MAX_PINNED_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                f"v_dual_fmac_f32 v{src + j}, $24, v{dst + j} :: "
                f"v_dual_fmac_f32 v{src + j + 1}, $24, v{dst + j + 1};"
                for j in (0, 2, 4, 6)
            ]
            + [
                f"v_max3_num_f32 v{src + 0}, v{src + 0}, v{src + 1}, v{src + 2};",
                f"v_max3_num_f32 v{src + 3}, v{src + 3}, v{src + 4}, v{src + 5};",
                f"v_max3_num_f32 v{src + 0}, v{src + 0}, v{src + 3}, v{src + 6};",
                f"v_max_num_f32 v{src + 0}, v{src + 0}, v{src + 7};",
            ]
        )
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)
_VOPD_FMAC_PINNED_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{src + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,"
        + ",".join(f"{{v{dst + i}}}" for i in range(8))
        + ",v"
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)

# Pinned in-place FP32 FMA into v[16:143] for per-chunk value_mean folding (zero VGPR moves).
_FMAC_ACC8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_fma_f32 v{16 + idx * 8 + i}, $24, ${16 + i}, v{16 + idx * 8 + i};" for i in range(8)
        )
        for idx in range(16)
    )
)
_FMAC_ACC8_CON = gl.constexpr(
    tuple(
        ",".join(f"={{v{16 + idx * 8 + i}}}" for i in range(8))
        + ",0,1,2,3,4,5,6,7,v,v,v,v,v,v,v,v,v"
        for idx in range(16)
    )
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


@gluon.jit
def f32_lo(u64):
    return u64.to(gl.uint32).to(gl.float32, bitcast=True)


@gluon.jit
def f32_hi(u64):
    return (u64 >> 32).to(gl.uint32).to(gl.float32, bitcast=True)


@gluon.jit
def pack_u32x2(lo, hi):
    return lo.to(gl.uint64) | (hi.to(gl.uint64) << 32)


@gluon.jit
def pack_f32x2(lo, hi):
    return pack_u32x2(lo.to(gl.uint32, bitcast=True), hi.to(gl.uint32, bitcast=True))


@gluon.jit
def sched_barrier():
    """Compiler scheduling fence preventing LLVM SLP / live-range bloat across stages."""
    gl.inline_asm("", (), [], (), is_pure=False)


@gluon.jit
def wait_dscnt0():
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)


@gluon.jit
def barrier_signal():
    """Split-phase AMD gfx1200/gfx1201 workgroup barrier signal (overlaps compute before wait)."""
    gl.inline_asm("s_barrier_signal -1;", (), [], (), is_pure=False)


@gluon.jit
def barrier_wait():
    """Split-phase AMD gfx1200/gfx1201 workgroup barrier wait."""
    gl.inline_asm("s_barrier_wait -1;", (), [], (), is_pure=False)


@gluon.jit
def wait_dscnt_2u64(a, b, cnt: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{cnt:x};",
        "=v,=v,0,1",
        [a, b],
        dtype=(gl.uint64, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def wait_dscnt_4u64(a, b, c, d, cnt: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{cnt:x};",
        "=v,=v,=v,=v,0,1,2,3",
        [a, b, c, d],
        dtype=(gl.uint64,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def wait_dscnt_6u64(a, b, c, d, e, f):
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0;",
        "=v,=v,=v,=v,=v,=v,0,1,2,3,4,5",
        [a, b, c, d, e, f],
        dtype=(gl.uint64,) * 6,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def wait_dscnt_8u64(a, b, c, d, e, f, g, h):
    return gl.inline_asm_elementwise(
        "s_wait_dscnt 0x0;",
        "=v,=v,=v,=v,=v,=v,=v,=v,0,1,2,3,4,5,6,7",
        [a, b, c, d, e, f, g, h],
        dtype=(gl.uint64,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_4u64(
    base_addr,
    o0: gl.constexpr,
    o1: gl.constexpr,
    o2: gl.constexpr,
    o3: gl.constexpr,
    wait: gl.constexpr,
):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if wait else ""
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
def lds_load_quad_256(base_addr, off0: gl.constexpr):
    return lds_load_4u64(base_addr, off0, off0 + 256, off0 + 512, off0 + 768, False)


@gluon.jit
def lds_load_2u64(base_addr, o0: gl.constexpr, o1: gl.constexpr, wait: gl.constexpr = False):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if wait else ""
    return gl.inline_asm_elementwise(
        f"ds_load_b64 $0, $2 offset:{o0};\n\tds_load_b64 $1, $2 offset:{o1};{tail}",
        "=&v,=&v,v",
        [base_addr],
        dtype=(gl.uint64, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_4u32(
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
def lds_store_b32_nowait(addr, val, off: gl.constexpr = 0):
    gl.inline_asm(
        f"ds_store_b32 $0, $1 offset:{off};",
        ("v", "v"),
        [addr, val],
        (),
        is_pure=False,
    )


@gluon.jit
def lds_store_4u64(
    base_addr,
    v0,
    v1,
    v2,
    v3,
    o0: gl.constexpr,
    o1: gl.constexpr,
    o2: gl.constexpr,
    o3: gl.constexpr,
    wait: gl.constexpr,
):
    tail: gl.constexpr = "\n\ts_wait_dscnt 0x0;" if wait else ""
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
def lds_store_pair_256_nowait(base_addr, v0, v1, off0: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{off0};\n\tds_store_b64 $0, $2 offset:{off0 + 256};",
        ("v", "v", "v"),
        [base_addr, v0, v1],
        (),
        is_pure=False,
    )


@gluon.jit
def lds_store_pair_32_nowait(base_addr, v0, v1, off0: gl.constexpr):
    gl.inline_asm(
        f"ds_store_b64 $0, $1 offset:{off0};\n\tds_store_b64 $0, $2 offset:{off0 + 32};",
        ("v", "v", "v"),
        [base_addr, v0, v1],
        (),
        is_pure=False,
    )


@gluon.jit
def swizzle_xor_f32(x, mask_hex: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ds_swizzle_b32 $0, $1 offset:{mask_hex};\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [x],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def swizzle_xor16_f32(x):
    return swizzle_xor_f32(x, "0x401f")


@gluon.jit
def swizzle_xor16_u32(x):
    return gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $1 offset:0x401f;\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [x],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def warp16_max_f32(v):
    """Reduce max across lane16 = 0..15 within each half-wave (4 ds_swizzle instructions)."""
    v = gl.maximum(v, swizzle_xor_f32(v, "0x041f"))
    v = gl.maximum(v, swizzle_xor_f32(v, "0x081f"))
    v = gl.maximum(v, swizzle_xor_f32(v, "0x101f"))
    v = gl.maximum(v, swizzle_xor_f32(v, "0x201f"))
    return v


@gluon.jit
def init_acc8_pinned(idx: gl.constexpr, dummy_vec):
    """Zero-initialize pinned FP32 accumulator bank ``v[16 + idx*8 : +8]``."""
    return gl.inline_asm_elementwise(
        _INIT_ACC8_ASM[idx],
        _INIT_ACC8_CON[idx],
        [dummy_vec],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def upd_acc8_vopd(acc8, pv, alpha, pv_s_mul, s_neg_bias, idx: gl.constexpr):
    """Rescale pinned ``acc8`` and fuse biased-init PV ``v[0:7]``/``v[8:15]`` in 12 VOPD cycles."""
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
def cvt_acc8_vopd(acc, bank: gl.constexpr):
    """Convert pinned INT32 QK bank ``v[0:7]``/``v[8:15]`` to FP32 in-place."""
    return gl.inline_asm_elementwise(
        _CVT_ONLY_ASM[bank],
        _CVT_ONLY_CON[bank],
        [acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def debias_acc8_vopd(acc, s_neg_bias, bank: gl.constexpr):
    """De-bias pinned ``0x3e22f983`` QK bank ``v[0:7]``/``v[8:15]`` in 4 VOPD cycles."""
    return gl.inline_asm_elementwise(
        _DEBIAS_ONLY_ASM[bank],
        _DEBIAS_ONLY_CON[bank],
        [
            acc[0].to(gl.float32, bitcast=True),
            acc[1].to(gl.float32, bitcast=True),
            acc[2].to(gl.float32, bitcast=True),
            acc[3].to(gl.float32, bitcast=True),
            acc[4].to(gl.float32, bitcast=True),
            acc[5].to(gl.float32, bitcast=True),
            acc[6].to(gl.float32, bitcast=True),
            acc[7].to(gl.float32, bitcast=True),
            s_neg_bias,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def cvt_scale_acc8_vopd(acc, q_scale, bank: gl.constexpr):
    """Convert pinned INT32 QK bank ``v[0:7]``/``v[8:15]`` to FP32 and scale by ``q_scale``."""
    return gl.inline_asm_elementwise(
        _CVT_SCALE_ASM[bank],
        _CVT_SCALE_CON[bank],
        [acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], q_scale],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def debias_scale_acc8_vopd(acc, q_scale_2p26, s_neg_bias, bank: gl.constexpr):
    """De-bias pinned ``0x3e22f983`` QK bank ``v[0:7]``/``v[8:15]`` and scale by ``q_scale``."""
    return gl.inline_asm_elementwise(
        _DEBIAS_SCALE_ASM[bank],
        _DEBIAS_SCALE_CON[bank],
        [
            acc[0].to(gl.float32, bitcast=True),
            acc[1].to(gl.float32, bitcast=True),
            acc[2].to(gl.float32, bitcast=True),
            acc[3].to(gl.float32, bitcast=True),
            acc[4].to(gl.float32, bitcast=True),
            acc[5].to(gl.float32, bitcast=True),
            acc[6].to(gl.float32, bitcast=True),
            acc[7].to(gl.float32, bitcast=True),
            q_scale_2p26,
            s_neg_bias,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_2b128_pinned(base_addr, o0: gl.constexpr, o1: gl.constexpr, slot: gl.constexpr):
    """Issue two ``ds_load_b128`` loads into pinned 8-aligned VGPR slot (0/48/80/144)."""
    base: gl.constexpr = 0 if slot == 0 else (48 if slot == 1 else (80 if slot == 2 else 144))
    return gl.inline_asm_elementwise(
        f"ds_load_b128 v[{base}:{base + 3}], $8 offset:{o0};\n\t"
        f"ds_load_b128 v[{base + 4}:{base + 7}], $8 offset:{o1};",
        _LDS_B128_CON[slot],
        [base_addr],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_2b128_pinned_dep(
    base_addr, o0: gl.constexpr, o1: gl.constexpr, slot: gl.constexpr, dep
):
    """Issue two ``ds_load_b128`` loads into pinned ``slot`` and thread ``dep``."""
    base: gl.constexpr = 0 if slot == 0 else (48 if slot == 1 else (80 if slot == 2 else 144))
    res = gl.inline_asm_elementwise(
        f"ds_load_b128 v[{base}:{base + 3}], $9 offset:{o0};\n\t"
        f"ds_load_b128 v[{base + 4}:{base + 7}], $9 offset:{o1};",
        _LDS_B128_DEP_CON[slot],
        [base_addr, dep],
        dtype=(gl.float32,) * 9,
        is_pure=False,
        pack=1,
    )
    return (res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]), res[8]


@gluon.jit
def wait_dscnt_pinned8(v8, slot: gl.constexpr, cnt: gl.constexpr = 0):
    """Wait for ``s_wait_dscnt`` on a pinned 8-FP32 LDS load bank."""
    return gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{cnt:x};",
        _WAIT_DSCNT_PINNED_CON[slot],
        [v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], v8[6], v8[7]],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def wait_dscnt_pinned8_dep(v8, slot: gl.constexpr, dep, cnt: gl.constexpr = 0):
    """Wait for ``s_wait_dscnt`` strictly after ``dep`` is computed (guarantees LDS hiding)."""
    res = gl.inline_asm_elementwise(
        f"s_wait_dscnt 0x{cnt:x};",
        _WAIT_DSCNT_PINNED_DEP_CON[slot],
        [v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], v8[6], v8[7], dep],
        dtype=(gl.float32,) * 9,
        is_pure=False,
        pack=1,
    )
    return (res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]), res[8]


@gluon.jit
def vopd_mul_pinned8(dst8, src8, dst_bank: gl.constexpr, src_slot: gl.constexpr):
    """In-place 4-cycle VOPD ``dst8 *= src8`` on pinned banks (zero bank conflicts)."""
    idx: gl.constexpr = dst_bank * 4 + src_slot
    return gl.inline_asm_elementwise(
        _VOPD_MUL_PINNED_ASM[idx],
        _VOPD_MUL_PINNED_CON[idx],
        [
            dst8[0],
            dst8[1],
            dst8[2],
            dst8[3],
            dst8[4],
            dst8[5],
            dst8[6],
            dst8[7],
            src8[0],
            src8[1],
            src8[2],
            src8[3],
            src8[4],
            src8[5],
            src8[6],
            src8[7],
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def vopd_fmac_max8_pinned(src8, dst8, scale, dst_bank: gl.constexpr, src_slot: gl.constexpr):
    """Compute ``max(fma(dst8, scale, src8))`` in-place in ``src_slot`` with zero VGPR copies."""
    idx: gl.constexpr = dst_bank * 4 + src_slot
    res = gl.inline_asm_elementwise(
        _VOPD_FMAC_MAX_PINNED_ASM[idx],
        _VOPD_FMAC_PINNED_CON[idx],
        [
            src8[0],
            src8[1],
            src8[2],
            src8[3],
            src8[4],
            src8[5],
            src8[6],
            src8[7],
            dst8[0],
            dst8[1],
            dst8[2],
            dst8[3],
            dst8[4],
            dst8[5],
            dst8[6],
            dst8[7],
            scale,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )
    return res[0]


@gluon.jit
def fmac_acc8_pinned(acc8, vm0, vm1, vm2, vm3, vm4, vm5, vm6, vm7, weight, idx: gl.constexpr):
    """Add ``weight * vm[0..7]`` in-place into pinned accumulator bank ``v[16 + idx*8 : +8]``."""
    return gl.inline_asm_elementwise(
        _FMAC_ACC8_ASM[idx],
        _FMAC_ACC8_CON[idx],
        [
            acc8[0],
            acc8[1],
            acc8[2],
            acc8[3],
            acc8[4],
            acc8[5],
            acc8[6],
            acc8[7],
            vm0,
            vm1,
            vm2,
            vm3,
            vm4,
            vm5,
            vm6,
            vm7,
            weight,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def add_qk8_pinned(acc, peer, bank: gl.constexpr):
    """In-place INT32 add into pinned ``v[0:7]``/``v[8:15]`` for 2-warp Split-D merge."""
    return gl.inline_asm_elementwise(
        _ADD_QK8_ASM[bank],
        _ADD_QK8_CON[bank],
        [
            acc[0],
            acc[1],
            acc[2],
            acc[3],
            acc[4],
            acc[5],
            acc[6],
            acc[7],
            peer[0],
            peer[1],
            peer[2],
            peer[3],
            peer[4],
            peer[5],
            peer[6],
            peer[7],
        ],
        dtype=(gl.int32,) * 8,
        is_pure=False,
        pack=1,
    )


__all__ = [
    "_ADD_QK8_ASM",
    "_ADD_QK8_CON",
    "_CVT_SCALE_ASM",
    "_CVT_SCALE_CON",
    "_INIT_ACC8_ASM",
    "_INIT_ACC8_CON",
    "_UPD_ACC8_VOPD_ASM",
    "_UPD_ACC8_VOPD_CON",
    "add_qk8_pinned",
    "barrier_signal",
    "barrier_wait",
    "cvt_acc8_vopd",
    "cvt_scale_acc8_vopd",
    "debias_acc8_vopd",
    "debias_scale_acc8_vopd",
    "f32_hi",
    "f32_lo",
    "fmac_acc8_pinned",
    "init_acc8_pinned",
    "lds_load_2b128_pinned",
    "lds_load_2b128_pinned_dep",
    "lds_load_2u64",
    "lds_load_4u32",
    "lds_load_4u64",
    "lds_load_quad_256",
    "lds_store_4u64",
    "lds_store_b32_nowait",
    "lds_store_pair_32_nowait",
    "lds_store_pair_256_nowait",
    "pack_f32x2",
    "pack_u32x2",
    "sched_barrier",
    "swizzle_xor16_f32",
    "swizzle_xor16_u32",
    "swizzle_xor_f32",
    "upd_acc8_vopd",
    "vopd_fmac_max8_pinned",
    "vopd_mul_pinned8",
    "wait_dscnt0",
    "wait_dscnt_2u64",
    "wait_dscnt_4u64",
    "wait_dscnt_6u64",
    "wait_dscnt_8u64",
    "wait_dscnt_pinned8",
    "wait_dscnt_pinned8_dep",
    "warp16_max_f32",
]
