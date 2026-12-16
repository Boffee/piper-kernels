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


__all__ = [
    "_CVT_SCALE_ASM",
    "_CVT_SCALE_CON",
    "_INIT_ACC8_ASM",
    "_INIT_ACC8_CON",
    "_UPD_ACC8_VOPD_ASM",
    "_UPD_ACC8_VOPD_CON",
    "f32_hi",
    "f32_lo",
    "init_acc8_pinned",
    "lds_store_b32_nowait",
    "pack_u32x2",
    "sched_barrier",
    "swizzle_xor16_f32",
    "upd_acc8_vopd",
    "wait_dscnt0",
]
