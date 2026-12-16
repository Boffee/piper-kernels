"""Shared NVIDIA SM80+ PTX ISA primitives for Piper and Trellis KV attention kernels."""

# Gluon device helpers use inline PTX signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def shared_address(buffer):
    """Return the 32-bit shared-memory base address of a Gluon shared allocation."""
    return gl.inline_asm("mov.u32 $0, $1;", ("=r", "r"), [buffer], gl.int32, is_pure=False)


@gluon.jit
def warp_sync():
    """Warp-level memory and execution barrier (zero CTA synchronization overhead)."""
    gl.inline_asm("bar.warp.sync 0xffffffff;", (), [], (), is_pure=False)


@gluon.jit
def sched_barrier():
    """Zero-instruction compiler barrier preventing cross-stage load hoisting / reg bloat."""
    gl.inline_asm("", (), [], (), is_pure=False)


@gluon.jit
def ctaid_i32(axis: gl.constexpr):
    """Read ``%ctaid.{x,y,z}`` without CSE so epilogue coords stay dead across the tile loop."""
    reg: gl.constexpr = "x" if axis == 0 else ("y" if axis == 1 else "z")
    return gl.inline_asm(f"mov.u32 $0, %ctaid.{reg};", ("=r",), [], gl.int32, is_pure=False)


@gluon.jit
def tid_i32(anchor):
    """Read ``%tid.x`` without CSE so epilogue thread coords stay dead across the tile loop."""
    return gl.inline_asm_elementwise(
        asm="mov.u32 $0, %tid.x;",
        constraints="=r,r",
        args=[anchor],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def acc4_update_inplace(a0, a1, a2, a3, pv0, pv1, pv2, pv3, old_w0, old_w1, pv_sc0, pv_sc1):
    """In-place tied FP32 accumulator rescale + INT32->FP32 FMA (prevents register cloning)."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .f32 p0, p1, p2, p3;\n\t"
            "cvt.rn.f32.s32 p0, $8;\n\t"
            "cvt.rn.f32.s32 p1, $9;\n\t"
            "cvt.rn.f32.s32 p2, $10;\n\t"
            "cvt.rn.f32.s32 p3, $11;\n\t"
            "mul.rn.f32 $0, $4, $12;\n\t"
            "mul.rn.f32 $1, $5, $12;\n\t"
            "mul.rn.f32 $2, $6, $13;\n\t"
            "mul.rn.f32 $3, $7, $13;\n\t"
            "fma.rn.f32 $0, p0, $14, $0;\n\t"
            "fma.rn.f32 $1, p1, $14, $1;\n\t"
            "fma.rn.f32 $2, p2, $15, $2;\n\t"
            "fma.rn.f32 $3, p3, $15, $3;\n\t"
            "}"
        ),
        constraints="=f,=f,=f,=f,0,1,2,3,r,r,r,r,f,f,f,f",
        args=[a0, a1, a2, a3, pv0, pv1, pv2, pv3, old_w0, old_w1, pv_sc0, pv_sc1],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def shfl_bfly_f32(val, mask_imm: gl.constexpr):
    """Warp butterfly float32 shuffle across ``mask_imm``."""
    return gl.inline_asm_elementwise(
        asm=f"shfl.sync.bfly.b32 $0, $1, {mask_imm}, 31, 0xffffffff;",
        constraints="=f,f",
        args=[val.to(gl.float32)],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def quad_max_f32(v):
    """Reduce max across the 4 lanes ``tid4 = 0..3`` sharing one query row."""
    v = gl.maximum(v, shfl_bfly_f32(v, 1))
    v = gl.maximum(v, shfl_bfly_f32(v, 2))
    return v


@gluon.jit
def quad_sum_f32(v):
    """Reduce sum across the 4 lanes ``tid4 = 0..3`` sharing one query row."""
    v = v + shfl_bfly_f32(v, 1)
    v = v + shfl_bfly_f32(v, 2)
    return v


@gluon.jit
def lds_v2_f32(addr, offset: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"ld.shared.v2.f32 {{$0, $1}}, [$2+{offset}];",
        "=f,=f,r",
        [addr],
        dtype=(gl.float32, gl.float32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def ldmatrix_x4_shared(addr, offset: gl.constexpr = 0):
    """Load four 8x16-byte SMEM matrices into four ``u32`` MMA operand fragments."""
    return gl.inline_asm_elementwise(
        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, [$4+{offset}];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def sts_u32(addr, val, offset: gl.constexpr = 0):
    gl.inline_asm(
        f"st.shared.u32 [$0+{offset}], $1;",
        ("r", "r"),
        [addr, val],
        (),
        is_pure=False,
    )


@gluon.jit
def sts_u32_if(addr, val, pred):
    """Predicated 32-bit shared-memory store."""
    gl.inline_asm(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.u32 [$0], $1; }",
        ("r", "r", "r"),
        [addr, val.to(gl.uint32), pred.to(gl.int32)],
        (),
        is_pure=False,
    )


@gluon.jit
def ldg_ca_u32(ptr, offset: gl.constexpr = 0):
    """Cache-all (L1+L2) 32-bit global load with constant byte displacement."""
    return gl.inline_asm_elementwise(
        asm=f"ld.global.ca.u32 $0, [$1+{offset}];",
        constraints="=r,l",
        args=[ptr],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _mma_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, a_type: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(
            f"mma.sync.aligned.m16n8k32.row.col.satfinite.s32.{a_type}.s8.s32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};"
        ),
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,0,1,2,3",
        args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        dtype=(gl.int32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def mma_m16n8k32_s8s8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """Exact ``mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32``."""
    return _mma_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, "s8")


@gluon.jit
def mma_m16n8k32_u8s8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """Exact ``mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32``."""
    return _mma_m16n8k32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, "u8")


@gluon.jit
def pack_4f32_to_u8x4_rni(v0, v1, v2, v3):
    """Round-to-nearest-even and saturate four FP32 probability values into 1 packed ``u32``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .s32 a, b, c, d;\n\t"
            ".reg .b32 lo;\n\t"
            "cvt.rni.s32.f32 a, $1;\n\t"
            "cvt.rni.s32.f32 b, $2;\n\t"
            "cvt.rni.s32.f32 c, $3;\n\t"
            "cvt.rni.s32.f32 d, $4;\n\t"
            "cvt.pack.sat.u8.s32.b32 lo, d, c, 0;\n\t"
            "cvt.pack.sat.u8.s32.b32 $0, b, a, lo;\n\t"
            "}"
        ),
        constraints="=&r,f,f,f,f",
        args=[v0, v1, v2, v3],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "acc4_update_inplace",
    "ctaid_i32",
    "ldg_ca_u32",
    "ldmatrix_x4_shared",
    "lds_v2_f32",
    "mma_m16n8k32_s8s8",
    "mma_m16n8k32_u8s8",
    "pack_4f32_to_u8x4_rni",
    "quad_max_f32",
    "quad_sum_f32",
    "sched_barrier",
    "shared_address",
    "shfl_bfly_f32",
    "sts_u32",
    "sts_u32_if",
    "tid_i32",
    "warp_sync",
]
