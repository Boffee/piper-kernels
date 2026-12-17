"""Shared AMD RDNA4 (gfx1200/gfx1201) pinned-VOPD, LDS, and swizzle ISA primitives."""

# Gluon JIT helpers use inline-GCN signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


def _pinned_outs(base: int, count: int = 8) -> str:
    return ",".join(f"={{v{base + i}}}" for i in range(count))


def _pinned_regs(base: int, count: int = 8) -> str:
    return ",".join(f"{{v{base + i}}}" for i in range(count))


def _pinned_bank_con(base: int, extra: str = "") -> str:
    return f"{_pinned_outs(base)},0,1,2,3,4,5,6,7{extra}"


def _dual_ops(op: str, dst: int, src0: str | int, src1: int, count: int = 8) -> list[str]:
    return [
        f"v_dual_{op}_f32 v{dst + j}, "
        f"{f'v{src0 + j}' if isinstance(src0, int) else src0}, v{src1 + j} :: "
        f"v_dual_{op}_f32 v{dst + j + 1}, "
        f"{f'v{src0 + j + 1}' if isinstance(src0, int) else src0}, v{src1 + j + 1};"
        for j in range(0, count, 2)
    ]


# Pinned even/odd VOPD accumulator tables:
# v[16:47] for D=64 (4 groups), v[16:79] for D=128 (8 groups), v[16:143] for D=256 (16 groups).
_INIT_ACC8_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            f"v_dual_mov_b32 v{16 + idx * 8 + j}, 0 :: v_dual_mov_b32 v{16 + idx * 8 + j + 1}, 0;"
            for j in (0, 2, 4, 6)
        )
        for idx in range(16)
    )
)
_INIT_ACC8_CON = gl.constexpr(tuple(f"{_pinned_outs(16 + idx * 8)},v" for idx in range(16)))

_UPD_ACC8_DEBIAS_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            _dual_ops("add", (idx & 1) * 8, "$25", (idx & 1) * 8)
            + _dual_ops("fmac", 16 + idx * 8, "$24", (idx & 1) * 8)
        )
        for idx in range(16)
    )
)
_UPD_ACC8_DEBIAS_CON = gl.constexpr(
    tuple(
        _pinned_bank_con(16 + idx * 8, f",{_pinned_regs((idx & 1) * 8)},v,s") for idx in range(16)
    )
)

_UPD_ACC8_CVT_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                *(f"v_cvt_f32_i32 v{(idx & 1) * 8 + i}, v{(idx & 1) * 8 + i};" for i in range(8)),
                *_dual_ops("fmac", 16 + idx * 8, "$24", (idx & 1) * 8),
            ]
        )
        for idx in range(16)
    )
)
_UPD_ACC8_CVT_CON = gl.constexpr(
    tuple(_pinned_bank_con(16 + idx * 8, f",{_pinned_regs((idx & 1) * 8)},v") for idx in range(16))
)

_RESCALE32_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                "v_cmp_neq_f32_e64 vcc_lo, 1.0, $64;",
                "s_cbranch_vccz 1f;",
                *_dual_ops("mul", 16 + blk * 32, "$64", 16 + blk * 32, count=32),
                "1:",
            ]
        )
        for blk in range(4)
    )
)
_RESCALE32_CON = gl.constexpr(
    tuple(
        f"{_pinned_outs(16 + blk * 32, 32)},{','.join(str(i) for i in range(32))},v,~{{vcc}}"
        for blk in range(4)
    )
)

# Pinned v[0:7] / v[8:15] de-bias / int32->f32 + optional q_scale VOPD tables.
_CVT_ONLY_ASM = gl.constexpr(
    tuple("\n\t".join(f"v_cvt_f32_i32 ${i}, v{b + i};" for i in range(8)) for b in (0, 8))
)
_CVT_ONLY_CON = gl.constexpr(tuple(_pinned_bank_con(b) for b in (0, 8)))

_CVT_SCALE_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                *(f"v_cvt_f32_i32 ${i}, v{b + i};" for i in range(8)),
                *_dual_ops("mul", b, "$16", b),
            ]
        )
        for b in (0, 8)
    )
)
_CVT_SCALE_CON = gl.constexpr(tuple(_pinned_bank_con(b, ",v") for b in (0, 8)))

_DEBIAS_ONLY_ASM = gl.constexpr(tuple("\n\t".join(_dual_ops("add", b, "$16", b)) for b in (0, 8)))
_DEBIAS_ONLY_CON = gl.constexpr(tuple(_pinned_bank_con(b, ",s") for b in (0, 8)))

_DEBIAS_SCALE_ASM = gl.constexpr(
    tuple(
        "\n\t".join(_dual_ops("add", b, "$17", b) + _dual_ops("mul", b, "$16", b)) for b in (0, 8)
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
    tuple("\n\t".join(_dual_ops("mul", dst, src, dst)) for dst in (0, 8) for src in _LDS_B128_BASES)
)
_VOPD_MUL_CON = gl.constexpr(
    tuple(
        _pinned_bank_con(dst, f",{_pinned_regs(src)}") for dst in (0, 8) for src in _LDS_B128_BASES
    )
)

_VOPD_FMAC_KEEP_MAX_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [
                *_dual_ops("fmac", src, "$26", dst),
                f"v_max3_num_f32 $8, v{src + 0}, v{src + 1}, v{src + 2};",
                f"v_max3_num_f32 $9, v{src + 3}, v{src + 4}, v{src + 5};",
                f"v_max3_num_f32 $8, $8, $9, v{src + 6};",
                f"v_max_num_f32 $8, $8, v{src + 7};",
            ]
        )
        for dst in (0, 8)
        for src in _LDS_B128_BASES
    )
)
_VOPD_FMAC_KEEP_MAX_CON = gl.constexpr(
    tuple(
        f"{_pinned_outs(src)},=&v,=&v,0,1,2,3,4,5,6,7,{_pinned_regs(dst)},v"
        for dst in (0, 8)
        for src in _LDS_B128_BASES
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
def lds_load_2f32(addr, off: gl.constexpr = 0):
    """Load an 8-byte aligned FP32 pair from LDS in one ``ds_load_b64``."""
    u64 = gl.inline_asm_elementwise(
        f"ds_load_b64 $0, $1 offset:{off};\n\ts_wait_dscnt 0x0;",
        "=v,v",
        [addr],
        dtype=gl.uint64,
        is_pure=False,
        pack=1,
    )
    return f32_lo(u64), f32_hi(u64)


@gluon.jit
def lds_store_2f32_nowait(addr, v0, v1, off: gl.constexpr = 0):
    """Store two 32-bit floats at consecutive 4-byte LDS offsets without waiting."""
    gl.inline_asm(
        f"ds_store_b32 $0, $1 offset:{off};\n\tds_store_b32 $0, $2 offset:{off + 4};",
        ("v", "v", "v"),
        [addr, v0, v1],
        (),
        is_pure=False,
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
def lds_load_uniform_i32(addr, off: gl.constexpr = 0):
    """Load a wave-uniform int32 from LDS into an SGPR via ``v_readfirstlane_b32``."""
    val, _ = gl.inline_asm_elementwise(
        f"ds_load_b32 $1, $2 offset:{off};\n\ts_wait_dscnt 0x0;\n\tv_readfirstlane_b32 $0, $1;",
        "=&s,=&v,v",
        [addr],
        dtype=(gl.int32, gl.int32),
        is_pure=False,
        pack=1,
    )
    return val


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
def swizzle_xor16_2f32(x0, x1):
    """Issue two ``ds_swizzle_b32`` XOR-16 exchanges with a single ``s_wait_dscnt 0x0``."""
    return gl.inline_asm_elementwise(
        "ds_swizzle_b32 $0, $2 offset:0x401f;\n\t"
        "ds_swizzle_b32 $1, $3 offset:0x401f;\n\t"
        "s_wait_dscnt 0x0;",
        "=&v,=&v,v,v",
        [x0, x1],
        dtype=(gl.float32, gl.float32),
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
def prepare_qk_bank_vopd(
    acc,
    q_scale,
    s_neg_bias,
    bank: gl.constexpr,
    qk_biased: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """De-bias or convert pinned QK bank ``v[0:7]``/``v[8:15]`` with optional ``q_scale``."""
    if qk_biased:
        vals = ()
        for i in gl.static_range(8):
            vals += (acc[i].to(gl.float32, bitcast=True),)
    else:
        vals = acc
    if fused_q_scale:
        if qk_biased:
            return gl.inline_asm_elementwise(
                _DEBIAS_ONLY_ASM[bank],
                _DEBIAS_ONLY_CON[bank],
                vals + (s_neg_bias,),  # noqa: RUF005
                dtype=(gl.float32,) * 8,
                is_pure=False,
                pack=1,
            )
        else:
            return gl.inline_asm_elementwise(
                _CVT_ONLY_ASM[bank],
                _CVT_ONLY_CON[bank],
                vals,
                dtype=(gl.float32,) * 8,
                is_pure=False,
                pack=1,
            )
    elif qk_biased:
        return gl.inline_asm_elementwise(
            _DEBIAS_SCALE_ASM[bank],
            _DEBIAS_SCALE_CON[bank],
            vals + (q_scale, s_neg_bias),  # noqa: RUF005
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    else:
        return gl.inline_asm_elementwise(
            _CVT_SCALE_ASM[bank],
            _CVT_SCALE_CON[bank],
            vals + (q_scale,),  # noqa: RUF005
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
        return res[:8], res[8]


@gluon.jit
def cvt_pk_u8_8(vals):
    """Round (RNE), saturate [0, 255], and pack 8 FP32 probabilities into one ``uint64``."""
    lo, hi = gl.inline_asm_elementwise(
        "v_cvt_pk_u8_f32 $0, $2, 0, 0;\n\t"
        "v_cvt_pk_u8_f32 $1, $6, 0, 0;\n\t"
        "v_cvt_pk_u8_f32 $0, $3, 1, $0;\n\t"
        "v_cvt_pk_u8_f32 $1, $7, 1, $1;\n\t"
        "v_cvt_pk_u8_f32 $0, $4, 2, $0;\n\t"
        "v_cvt_pk_u8_f32 $1, $8, 2, $1;\n\t"
        "v_cvt_pk_u8_f32 $0, $5, 3, $0;\n\t"
        "v_cvt_pk_u8_f32 $1, $9, 3, $1;",
        "=&v,=&v,v,v,v,v,v,v,v,v",
        vals,
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return pack_u32x2(lo, hi)


@gluon.jit
def wait_dscnt_pinned8(v8, slot: gl.constexpr, cnt: gl.constexpr = 0, dep=None):
    """Wait for ``s_wait_dscnt`` on a pinned 8-FP32 LDS bank (optionally after ``dep``)."""
    if dep is None:
        return gl.inline_asm_elementwise(
            f"s_wait_dscnt 0x{cnt:x};",
            _WAIT_DSCNT_CON[slot],
            v8,
            dtype=(gl.float32,) * 8,
            is_pure=False,
            pack=1,
        )
    else:
        res = gl.inline_asm_elementwise(
            f"s_wait_dscnt 0x{cnt:x};",
            _WAIT_DSCNT_DEP_CON[slot],
            v8 + (dep,),  # noqa: RUF005
            dtype=(gl.float32,) * 9,
            is_pure=False,
            pack=1,
        )
        return res[:8], res[8]


@gluon.jit
def vopd_mul_pinned8(dst8, src8, dst_bank: gl.constexpr, src_slot: gl.constexpr):
    """In-place 4-cycle VOPD ``dst8 *= src8`` on pinned banks (zero bank conflicts)."""
    idx: gl.constexpr = dst_bank * 4 + src_slot
    return gl.inline_asm_elementwise(
        _VOPD_MUL_ASM[idx],
        _VOPD_MUL_CON[idx],
        dst8 + src8,
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def vopd_fmac_keep_max8_pinned(src8, dst8, scale, dst_bank: gl.constexpr, src_slot: gl.constexpr):
    """Compute ``y = fma(dst8, scale, src8)`` in ``src_slot`` and return ``(y, max(y))``."""
    idx: gl.constexpr = dst_bank * 4 + src_slot
    res = gl.inline_asm_elementwise(
        _VOPD_FMAC_KEEP_MAX_ASM[idx],
        _VOPD_FMAC_KEEP_MAX_CON[idx],
        src8 + dst8 + (scale,),
        dtype=(gl.float32,) * 10,
        is_pure=False,
        pack=1,
    )
    return res[:8], res[8]


@gluon.jit
def hoist_neg_bias():
    """Hoist the WMMA de-bias constant ``-0x3e22f983`` into an SGPR once per CTA."""
    return gl.inline_asm("s_mov_b32 $0, 0xbe22f983;", ("=s",), [], gl.float32, is_pure=True)


@gluon.jit
def upd_acc8_debias_vopd(acc8, pv, pv_s_mul, s_neg_bias, idx: gl.constexpr):
    """De-bias and accumulate biased-init PV into pre-rescaled pinned ``acc8`` in 8 VOPD cycles."""
    pv_f32 = ()
    for i in gl.static_range(8):
        pv_f32 += (pv[i].to(gl.float32, bitcast=True),)
    return gl.inline_asm_elementwise(
        _UPD_ACC8_DEBIAS_ASM[idx],
        _UPD_ACC8_DEBIAS_CON[idx],
        acc8 + pv_f32 + (pv_s_mul, s_neg_bias),
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def upd_acc8_cvt_vopd(acc8, pv, current_weight, idx: gl.constexpr):
    """Convert zero-init int32 PV and accumulate into pre-rescaled pinned ``acc8`` in 12 cycles."""
    return gl.inline_asm_elementwise(
        _UPD_ACC8_CVT_ASM[idx],
        _UPD_ACC8_CVT_CON[idx],
        acc8 + pv + (current_weight,),
        dtype=(gl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def rescale_acc32_vopd(a0, a1, a2, a3, alpha, blk: gl.constexpr):
    """Rescale 32 pinned FP32 accumulators in place, skipping when wave-uniform ``alpha == 1``."""
    res = gl.inline_asm_elementwise(
        _RESCALE32_ASM[blk],
        _RESCALE32_CON[blk],
        a0 + a1 + a2 + a3 + (alpha,),
        dtype=(gl.float32,) * 32,
        is_pure=False,
        pack=1,
    )
    return res[:8], res[8:16], res[16:24], res[24:32]


__all__ = [
    "cvt_pk_u8_8",
    "f32_hi",
    "f32_lo",
    "hoist_neg_bias",
    "init_acc8_pinned",
    "lds_load_2b128_pinned",
    "lds_load_2f32",
    "lds_load_b32",
    "lds_load_i32",
    "lds_load_uniform_i32",
    "lds_store_2f32_nowait",
    "lds_store_b32_nowait",
    "pack_u32x2",
    "prepare_qk_bank_vopd",
    "rescale_acc32_vopd",
    "sched_barrier",
    "swizzle_xor16_2f32",
    "swizzle_xor16_f32",
    "upd_acc8_cvt_vopd",
    "upd_acc8_debias_vopd",
    "vopd_fmac_keep_max8_pinned",
    "vopd_mul_pinned8",
    "wait_dscnt0",
    "wait_dscnt_pinned8",
]
