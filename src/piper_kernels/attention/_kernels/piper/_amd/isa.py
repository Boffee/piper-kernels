"""Shared AMD RDNA4 (gfx1200/gfx1201) pinned-VOPD, LDS, and swizzle ISA primitives."""

# Gluon JIT helpers use inline-GCN signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


def _pinned_outs(base: int) -> str:
    return ",".join(f"={{v{base + i}}}" for i in range(8))


def _pinned_bank_con(base: int, extra: str = "") -> str:
    return f"{_pinned_outs(base)},0,1,2,3,4,5,6,7{extra}"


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
            *(
                f"v_dual_mul_f32 v{a + j}, $24, v{a + j} :: "
                f"v_dual_mul_f32 v{a + j + 1}, $24, v{a + j + 1};"
                for j in (0, 2, 4, 6)
            ),
            *(
                f"v_dual_add_f32 v{p + j}, $26, v{p + j} :: "
                f"v_dual_add_f32 v{p + j + 1}, $26, v{p + j + 1};"
                for j in (0, 2, 4, 6)
            ),
            *(
                f"v_dual_fmac_f32 v{a + j}, $25, v{p + j} :: "
                f"v_dual_fmac_f32 v{a + j + 1}, $25, v{p + j + 1};"
                for j in (0, 2, 4, 6)
            ),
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

# Pinned v[0:7] / v[8:15] de-bias / int32->f32 + optional q_scale VOPD tables.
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
_CVT_SCALE_CON = gl.constexpr(tuple(_pinned_bank_con(b, ",v") for b in (0, 8)))

_CVT_ONLY_ASM = gl.constexpr(
    tuple("\n\t".join(f"v_cvt_f32_i32 ${i}, v{b + i};" for i in range(8)) for b in (0, 8))
)
_CVT_ONLY_CON = gl.constexpr(tuple(_pinned_bank_con(b) for b in (0, 8)))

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
_DEBIAS_ONLY_CON = gl.constexpr(tuple(_pinned_bank_con(b, ",s") for b in (0, 8)))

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
_DEBIAS_SCALE_CON = gl.constexpr(tuple(_pinned_bank_con(b, ",v,s") for b in (0, 8)))

# Pinned 2x ds_load_b128 banks: 0->v[0:7], 1->v[48:55], 2->v[80:87], 3->v[144:151].
_LDS_B128_BASES = (0, 48, 80, 144)
_LDS_B128_CON = gl.constexpr(tuple(f"{_pinned_outs(b)},v" for b in _LDS_B128_BASES))
_LDS_B128_DEP_CON = gl.constexpr(tuple(f"{_pinned_outs(b)},=v,v,8" for b in _LDS_B128_BASES))
_WAIT_DSCNT_CON = gl.constexpr(tuple(_pinned_bank_con(b) for b in _LDS_B128_BASES))
_WAIT_DSCNT_DEP_CON = gl.constexpr(
    tuple(f"{_pinned_outs(b)},=v,0,1,2,3,4,5,6,7,8" for b in _LDS_B128_BASES)
)

_VOPD_MUL_ASM = gl.constexpr(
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
_VOPD_MUL_CON = gl.constexpr(
    tuple(
        _pinned_bank_con(dst, "," + ",".join(f"{{v{src + i}}}" for i in range(8)))
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)

_VOPD_FMAC_MAX_ASM = gl.constexpr(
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
_VOPD_FMAC_CON = gl.constexpr(
    tuple(
        _pinned_bank_con(src, "," + ",".join(f"{{v{dst + i}}}" for i in range(8)) + ",v")
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)

# Pinned in-place FP32 FMA into v[16:143] for value_mean folding (zero VGPR moves).
_FMAC_ACC8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_fma_f32 v{16 + idx * 8 + i}, $24, ${16 + i}, v{16 + idx * 8 + i};" for i in range(8)
        )
        for idx in range(16)
    )
)
_FMAC_ACC8_CON = gl.constexpr(
    tuple(_pinned_bank_con(16 + idx * 8, ",v,v,v,v,v,v,v,v,v") for idx in range(16))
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
def sched_barrier():
    """Compiler scheduling fence preventing LLVM SLP / live-range bloat across stages."""
    gl.inline_asm("", (), [], (), is_pure=False)


@gluon.jit
def wait_dscnt0():
    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)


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
def lds_load_b32(addr, off: gl.constexpr = 0):
    """Load one 32-bit float from LDS and wait for completion."""
    return gl.inline_asm_elementwise(
        f"ds_load_b32 $0, $1 offset:{off};\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [addr],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_i32(addr, off: gl.constexpr = 0):
    """Load one 32-bit signed integer from LDS and wait for completion."""
    return gl.inline_asm_elementwise(
        f"ds_load_b32 $0, $1 offset:{off};\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [addr],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def swizzle_xor16_f32(x):
    return gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $1 offset:0x401f;\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [x],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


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
def prepare_qk_bank_vopd(
    acc,
    q_scale,
    s_neg_bias,
    bank: gl.constexpr,
    qk_biased: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """De-bias or convert pinned QK bank ``v[0:7]``/``v[8:15]`` with optional ``q_scale``."""
    v0 = acc[0].to(gl.float32, bitcast=True) if qk_biased else acc[0]
    v1 = acc[1].to(gl.float32, bitcast=True) if qk_biased else acc[1]
    v2 = acc[2].to(gl.float32, bitcast=True) if qk_biased else acc[2]
    v3 = acc[3].to(gl.float32, bitcast=True) if qk_biased else acc[3]
    v4 = acc[4].to(gl.float32, bitcast=True) if qk_biased else acc[4]
    v5 = acc[5].to(gl.float32, bitcast=True) if qk_biased else acc[5]
    v6 = acc[6].to(gl.float32, bitcast=True) if qk_biased else acc[6]
    v7 = acc[7].to(gl.float32, bitcast=True) if qk_biased else acc[7]
    if fused_q_scale:
        if qk_biased:
            return gl.inline_asm_elementwise(
                _DEBIAS_ONLY_ASM[bank],
                _DEBIAS_ONLY_CON[bank],
                [v0, v1, v2, v3, v4, v5, v6, v7, s_neg_bias],
                dtype=(gl.float32,) * 8,
                is_pure=False,
                pack=1,
            )
        return gl.inline_asm_elementwise(
            _CVT_ONLY_ASM[bank],
            _CVT_ONLY_CON[bank],
            [v0, v1, v2, v3, v4, v5, v6, v7],
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    if qk_biased:
        return gl.inline_asm_elementwise(
            _DEBIAS_SCALE_ASM[bank],
            _DEBIAS_SCALE_CON[bank],
            [v0, v1, v2, v3, v4, v5, v6, v7, q_scale, s_neg_bias],
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    return gl.inline_asm_elementwise(
        _CVT_SCALE_ASM[bank],
        _CVT_SCALE_CON[bank],
        [v0, v1, v2, v3, v4, v5, v6, v7, q_scale],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_load_2b128_pinned(
    base_addr, o0: gl.constexpr, o1: gl.constexpr, slot: gl.constexpr, dep=None
):
    """Issue two ``ds_load_b128`` loads into pinned VGPR ``slot`` (optionally threading ``dep``)."""
    base: gl.constexpr = 0 if slot == 0 else (48 if slot == 1 else (80 if slot == 2 else 144))
    if dep is None:
        return gl.inline_asm_elementwise(
            f"ds_load_b128 v[{base}:{base + 3}], $8 offset:{o0};\n\t"
            f"ds_load_b128 v[{base + 4}:{base + 7}], $8 offset:{o1};",
            _LDS_B128_CON[slot],
            [base_addr],
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    else:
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
def wait_dscnt_pinned8(v8, slot: gl.constexpr, cnt: gl.constexpr = 0, dep=None):
    """Wait for ``s_wait_dscnt`` on a pinned 8-FP32 LDS bank (optionally after ``dep``)."""
    if dep is None:
        return gl.inline_asm_elementwise(
            f"s_wait_dscnt 0x{cnt:x};",
            _WAIT_DSCNT_CON[slot],
            [v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], v8[6], v8[7]],
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    else:
        res = gl.inline_asm_elementwise(
            f"s_wait_dscnt 0x{cnt:x};",
            _WAIT_DSCNT_DEP_CON[slot],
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
        _VOPD_MUL_ASM[idx],
        _VOPD_MUL_CON[idx],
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
        _VOPD_FMAC_MAX_ASM[idx],
        _VOPD_FMAC_CON[idx],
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
def fmac_acc8_pinned(acc8, vm8, weight, idx: gl.constexpr):
    """Add ``weight * vm8[0..7]`` in-place into pinned accumulator bank ``v[16 + idx*8 : +8]``."""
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
            vm8[0],
            vm8[1],
            vm8[2],
            vm8[3],
            vm8[4],
            vm8[5],
            vm8[6],
            vm8[7],
            weight,
        ],
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


__all__ = [
    "_CVT_SCALE_ASM",
    "_CVT_SCALE_CON",
    "_INIT_ACC8_ASM",
    "_INIT_ACC8_CON",
    "_UPD_ACC8_VOPD_ASM",
    "_UPD_ACC8_VOPD_CON",
    "f32_hi",
    "f32_lo",
    "fmac_acc8_pinned",
    "init_acc8_pinned",
    "lds_load_2b128_pinned",
    "lds_load_b32",
    "lds_load_i32",
    "lds_store_b32_nowait",
    "pack_u32x2",
    "prepare_qk_bank_vopd",
    "sched_barrier",
    "swizzle_xor16_f32",
    "upd_acc8_vopd",
    "vopd_fmac_max8_pinned",
    "vopd_mul_pinned8",
    "wait_dscnt0",
    "wait_dscnt_pinned8",
]
