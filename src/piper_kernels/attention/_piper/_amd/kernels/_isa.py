"""Dense AMD RDNA4 pinned-VGPR VOPD and LDS-hiding inline-GCN helpers."""

# Gluon JIT helpers use inline-GCN signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd.isa import _CVT_SCALE_ASM, _CVT_SCALE_CON


def _pinned_outs(base: int) -> str:
    return ",".join(f"={{v{base + i}}}" for i in range(8))


def _pinned_bank_con(base: int, extra: str = "") -> str:
    return f"{_pinned_outs(base)},0,1,2,3,4,5,6,7{extra}"


# Pinned v[0:7] / v[8:15] de-bias / int32->f32 + optional q_scale VOPD tables.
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
    tuple(_pinned_bank_con(16 + idx * 8, ",v,v,v,v,v,v,v,v,v") for idx in range(16))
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
    "fmac_acc8_pinned",
    "lds_load_2b128_pinned",
    "prepare_qk_bank_vopd",
    "vopd_fmac_max8_pinned",
    "vopd_mul_pinned8",
    "wait_dscnt_pinned8",
]
