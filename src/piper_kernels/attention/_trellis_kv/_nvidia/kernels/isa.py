"""NVIDIA SM80+ PTX ISA primitives for Trellis V=1 L=11 KV encoding and paged decode."""

# Gluon device helpers use inline PTX signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...contracts import (
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_STATE_BITS,
)

if (
    TRELLIS_KV_STATE_BITS != 11
    or TRELLIS_KV_CODE_HASH_MULTIPLIER != 0x009E3779
    or TRELLIS_KV_CODE_OFFSET != 510
    or TRELLIS_KV_MB_FIXED != 63
):
    raise AssertionError(
        "NVIDIA PTX Trellis KV ISA hardcodes L=11, M=0x009E3779, offset=510, m_b=63"
    )

# Fused Fix8+Rnd dp4a constants: dp4a.s32.u32(0x3f3f3f3f, h0, -32002) == (bsum - 510) * 63 + 128.
# Byte 1 of the signed int32 result is exact ((bsum - 510) * 63 + 128) >> 8 in [-126, 126].
_MB_X4_HEX = gl.constexpr("0x3f3f3f3f")
_BIAS_I32 = gl.constexpr(128 - TRELLIS_KV_CODE_OFFSET * TRELLIS_KV_MB_FIXED)  # -32002

# PTX shfl.sync.idx c-parameter for 4-lane quad segments: ((32 - 4) << 8) | 3 = 0x1c03.
_SHFL_QUAD_C = gl.constexpr(0x1C03)


@gluon.jit
def shared_address(buffer):
    """Return the 32-bit shared-memory base address of a Gluon shared allocation."""
    return gl.inline_asm("mov.u32 $0, $1;", ("=r", "r"), [buffer], gl.int32, is_pure=False)


@gluon.jit
def warp_sync():
    """Warp-level memory and execution barrier (zero CTA synchronization overhead)."""
    gl.inline_asm("bar.warp.sync 0xffffffff;", (), [], (), is_pure=False)


@gluon.jit
def redux_min_u32(val):
    """Warp-wide unsigned 32-bit minimum via SM80+ ``redux.sync.min.u32``."""
    return gl.inline_asm_elementwise(
        asm="redux.sync.min.u32 $0, $1, 0xffffffff;",
        constraints="=r,r",
        args=[val.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def dp4a_fix8_rnd(h0):
    """Compute ``(bsum(h0) - 510) * 63 + 128`` via one ``dp4a.s32.u32`` (>> 8 for ``q_int``)."""
    return gl.inline_asm_elementwise(
        asm=f"dp4a.s32.u32 $0, {_MB_X4_HEX}, $1, {_BIAS_I32};",
        constraints="=r,r",
        args=[h0.to(gl.uint32)],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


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
    """In-place tied FP32 accumulator rescale + INT32->FP32 FMA (prevents 128-reg cloning)."""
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
def _shf_r_clamp(lo, hi, shift):
    """Return ``((hi << 32) | lo) >> (shift & 31)`` via ``shf.r.clamp.b32``."""
    return gl.inline_asm_elementwise(
        asm="shf.r.clamp.b32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[lo.to(gl.uint32), hi.to(gl.uint32), shift.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def shfl_idx_u32(val, src_lane, c_imm: gl.constexpr = 31):
    """Warp-indexed shuffle (``c_imm=31`` full warp; ``0x1c03`` 4-lane quad)."""
    return gl.inline_asm_elementwise(
        asm=f"shfl.sync.idx.b32 $0, $1, $2, {c_imm}, 0xffffffff;",
        constraints="=r,r,r",
        args=[val.to(gl.uint32), src_lane.to(gl.int32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def shfl_idx_imm_u32(val, src_imm: gl.constexpr, c_imm: gl.constexpr = 31):
    """Warp-indexed shuffle from constant lane ``src_imm``."""
    return gl.inline_asm_elementwise(
        asm=f"shfl.sync.idx.b32 $0, $1, {src_imm}, {c_imm}, 0xffffffff;",
        constraints="=r,r",
        args=[val.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _shfl_bfly_f32(val, mask_imm: gl.constexpr):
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
def shfl_bfly_u32(val, mask_imm: gl.constexpr):
    """Warp butterfly uint32 shuffle across ``mask_imm``."""
    return gl.inline_asm_elementwise(
        asm=f"shfl.sync.bfly.b32 $0, $1, {mask_imm}, 31, 0xffffffff;",
        constraints="=r,r",
        args=[val.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def quad_max_f32(v):
    """Reduce max across the 4 lanes ``tid4 = 0..3`` sharing one query row."""
    v = gl.maximum(v, _shfl_bfly_f32(v, 1))
    v = gl.maximum(v, _shfl_bfly_f32(v, 2))
    return v


@gluon.jit
def quad_sum_f32(v):
    """Reduce sum across the 4 lanes ``tid4 = 0..3`` sharing one query row."""
    v = v + _shfl_bfly_f32(v, 1)
    v = v + _shfl_bfly_f32(v, 2)
    return v


@gluon.jit
def gid8_max_f32(v):
    """Reduce max across all 8 ``gid = 0..7`` token groups within a warp (lanes 0,4,8,...,28)."""
    v = gl.maximum(v, _shfl_bfly_f32(v, 4))
    v = gl.maximum(v, _shfl_bfly_f32(v, 8))
    v = gl.maximum(v, _shfl_bfly_f32(v, 16))
    return v


@gluon.jit
def warp_max_f32(v):
    """Reduce max across all 32 lanes of a warp."""
    return gid8_max_f32(quad_max_f32(v))


@gluon.jit
def lds_u32(addr, offset: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"ld.shared.u32 $0, [$1+{offset}];",
        "=r,r",
        [addr],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_f32(addr, offset: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"ld.shared.f32 $0, [$1+{offset}];",
        "=f,r",
        [addr],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_v2_u32(addr, offset: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"ld.shared.v2.u32 {{$0, $1}}, [$2+{offset}];",
        "=r,=r,r",
        [addr],
        dtype=(gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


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
def lds_v4_u32(addr, offset: gl.constexpr = 0):
    return gl.inline_asm_elementwise(
        f"ld.shared.v4.u32 {{$0, $1, $2, $3}}, [$4+{offset}];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_u8_if(addr, pred):
    """Predicated 8-bit shared-memory load returning 0 on inactive lanes."""
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; mov.u32 $0, 0; setp.ne.u32 p, $2, 0; @p ld.shared.u8 $0, [$1]; }",
        "=r,r,r",
        [addr, pred.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_u16_if(addr, pred):
    """Predicated 16-bit shared-memory load returning 0 on inactive lanes."""
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; mov.u32 $0, 0; setp.ne.u32 p, $2, 0; @p ld.shared.u16 $0, [$1]; }",
        "=r,r,r",
        [addr, pred.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def lds_f16_to_f32_if(addr, pred):
    """Predicated FP16 shared-memory load converted to FP32 (0.0 on inactive lanes)."""
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .b16 h; mov.f32 $0, 0f00000000; "
        "setp.ne.u32 p, $2, 0; @p ld.shared.b16 h, [$1]; @p cvt.f32.f16 $0, h; }",
        "=f,r,r",
        [addr, pred.to(gl.uint32)],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def ldmatrix_x4_shared(addr, offset: gl.constexpr = 0):
    """Load four 8x16-byte SMEM matrices into four ``u32`` MMA B-operand fragments."""
    return gl.inline_asm_elementwise(
        f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$0, $1, $2, $3}}, [$4+{offset}];",
        "=r,=r,=r,=r,r",
        [addr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def transpose_4x4_bytes_gid(x, sel1, sel2):
    """Transpose 4x4 int8 bytes across 4 ``gid`` lanes ``(g_lo = 0..3)`` via butterfly + prmt."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 t, p, u;\n\t"
            "shfl.sync.bfly.b32 t, $1, 4, 31, 0xffffffff;\n\t"
            "prmt.b32 p, $1, t, $2;\n\t"
            "shfl.sync.bfly.b32 u, p, 8, 31, 0xffffffff;\n\t"
            "prmt.b32 $0, p, u, $3;\n\t"
            "}"
        ),
        constraints="=&r,r,r,r",
        args=[x.to(gl.uint32), sel1.to(gl.uint32), sel2.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def swizzle_p_u8x4_tid4(x, sel):
    """Pack ``[t0,t1,t8,t9]``/``[t2,t3,t10,t11]`` pairs across ``tid4`` bit 0 into 4-token quads."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 t;\n\t"
            "shfl.sync.bfly.b32 t, $1, 1, 31, 0xffffffff;\n\t"
            "prmt.b32 $0, $1, t, $2;\n\t"
            "}"
        ),
        constraints="=&r,r,r",
        args=[x.to(gl.uint32), sel.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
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
def sts_f32_if(addr, val, keep, offset: gl.constexpr = 0):
    gl.inline_asm(
        f"{{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.f32 [$0+{offset}], $1; }}",
        ("r", "f", "r"),
        [addr, val, keep],
        (),
        is_pure=False,
    )


@gluon.jit
def sts_v2_u32(addr, v0, v1, offset: gl.constexpr = 0):
    gl.inline_asm(
        f"st.shared.v2.u32 [$0+{offset}], {{$1, $2}};",
        ("r", "r", "r"),
        [addr, v0.to(gl.uint32), v1.to(gl.uint32)],
        (),
        is_pure=False,
    )


@gluon.jit
def sts_v2_f32(addr, v0, v1, offset: gl.constexpr = 0):
    gl.inline_asm(
        f"st.shared.v2.f32 [$0+{offset}], {{$1, $2}};",
        ("r", "f", "f"),
        [addr, v0, v1],
        (),
        is_pure=False,
    )


@gluon.jit
def sts_v4_u32(addr, v0, v1, v2, v3, offset: gl.constexpr = 0):
    gl.inline_asm(
        f"st.shared.v4.u32 [$0+{offset}], {{$1, $2, $3, $4}};",
        ("r", "r", "r", "r", "r"),
        [addr, v0, v1, v2, v3],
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
def stg_u32(ptr, v0):
    """Coalesced 32-bit global store."""
    gl.inline_asm(
        "st.global.u32 [$0], $1;",
        ("l", "r"),
        [ptr, v0.to(gl.uint32)],
        (),
        is_pure=False,
    )


@gluon.jit
def stg_v2_u32(ptr, v0, v1):
    """Coalesced 64-bit (2 x u32) global store."""
    gl.inline_asm(
        "st.global.v2.u32 [$0], {$1, $2};",
        ("l", "r", "r"),
        [ptr, v0.to(gl.uint32), v1.to(gl.uint32)],
        (),
        is_pure=False,
    )


@gluon.jit
def stg_v4_u32(ptr, v0, v1, v2, v3):
    """Coalesced 128-bit (4 x u32) global store."""
    gl.inline_asm(
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        ("l", "r", "r", "r", "r"),
        [ptr, v0.to(gl.uint32), v1.to(gl.uint32), v2.to(gl.uint32), v3.to(gl.uint32)],
        (),
        is_pure=False,
    )


@gluon.jit
def _decode_v1_4w_from_win(win, step_bits: gl.constexpr):
    """Decode 4 consecutive V=1 L=11 Fix8+Rnd int8 weights starting at bit 0 into 1 ``u32``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .u32 s0, s1, s2, s3;\n\t"
            "and.b32 s0, $1, 0x7ff;\n\t"
            f"bfe.u32 s1, $1, {step_bits}, 11;\n\t"
            f"bfe.u32 s2, $1, {2 * step_bits}, 11;\n\t"
            f"bfe.u32 s3, $1, {3 * step_bits}, 11;\n\t"
            "mul.lo.u32 s0, s0, 0x009e3779;\n\t"
            "mul.lo.u32 s1, s1, 0x009e3779;\n\t"
            "mul.lo.u32 s2, s2, 0x009e3779;\n\t"
            "mul.lo.u32 s3, s3, 0x009e3779;\n\t"
            f"dp4a.s32.u32 s0, {_MB_X4_HEX}, s0, {_BIAS_I32};\n\t"
            f"dp4a.s32.u32 s1, {_MB_X4_HEX}, s1, {_BIAS_I32};\n\t"
            f"dp4a.s32.u32 s2, {_MB_X4_HEX}, s2, {_BIAS_I32};\n\t"
            f"dp4a.s32.u32 s3, {_MB_X4_HEX}, s3, {_BIAS_I32};\n\t"
            "prmt.b32 s0, s0, s1, 0x0051;\n\t"
            "prmt.b32 s2, s2, s3, 0x0051;\n\t"
            "prmt.b32 $0, s0, s2, 0x5410;\n\t"
            "}"
        ),
        constraints="=&r,r",
        args=[win.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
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
def _ldg_u32(ptr, offset: gl.constexpr = 0):
    """Cache-streaming (evict-first) 32-bit global load (``LDG.E.EF``)."""
    return gl.inline_asm_elementwise(
        asm=f"ld.global.cs.u32 $0, [$1+{offset}];",
        constraints="=r,l",
        args=[ptr],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _ldg_u32_pm_offset(ptr, is_neg, abs_off: gl.constexpr):
    """Stream-load uint32 at ``ptr - abs_off`` if ``is_neg`` else ``ptr + abs_off``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, $2, 0;\n\t"
            f"@p ld.global.cs.u32 $0, [$1+-{abs_off}];\n\t"
            f"@!p ld.global.cs.u32 $0, [$1+{abs_off}];\n\t"
            "}"
        ),
        constraints="=&r,l,r",
        args=[ptr, is_neg.to(gl.int32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _ldg_v2_u32(ptr, offset: gl.constexpr = 0):
    """Cache-streaming (evict-first) 64-bit global load (``LDG.E.EF.64``)."""
    return gl.inline_asm_elementwise(
        asm=f"ld.global.cs.v2.u32 {{$0, $1}}, [$2+{offset}];",
        constraints="=r,=r,l",
        args=[ptr],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _ldg_v4_u32(ptr):
    """Cache-streaming (evict-first) 128-bit global load (``LDG.E.EF.128``)."""
    return gl.inline_asm_elementwise(
        asm="ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        constraints="=r,=r,=r,=r,l",
        args=[ptr],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def load_128d_quad_burst(
    tok_bs_half_ptr,
    tid4,
    is_last_d,
    split_d: gl.constexpr,
    step_bits: gl.constexpr,
):
    """Issue coalesced vectorized loads (``LDG.E.128`` / ``LDG.E.64``) for 128 dims (``4*K`` u32).

    Every ``TrellisKVPagePool`` token and ``D=256`` half-dim base pointer is 16-byte aligned across
    ``K in {2..6}``, so ``tid4`` loads full contiguous 32B/64B sectors per token with zero masked
    loads and circular wrap-around to word 0 at the end of the token.
    """
    tid4_64 = tid4.to(gl.int64)
    if step_bits == 2:
        w0, w1 = _ldg_v2_u32(tok_bs_half_ptr + tid4_64 * 2, 0)
        w2, w3, w4, w5 = w0, w0, w0, w0
    elif step_bits == 3:
        w0, w1 = _ldg_v2_u32(tok_bs_half_ptr + tid4_64 * 2, 0)
        w2 = _ldg_u32(tok_bs_half_ptr + tid4_64, 32)
        w3, w4, w5 = w0, w0, w0
    elif step_bits == 4:
        w0, w1, w2, w3 = _ldg_v4_u32(tok_bs_half_ptr + tid4_64 * 4)
        w4, w5 = w0, w0
    elif step_bits == 5:
        w0, w1, w2, w3 = _ldg_v4_u32(tok_bs_half_ptr + tid4_64 * 4)
        w4 = _ldg_u32(tok_bs_half_ptr + tid4_64, 64)
        w5 = w0
    else:
        p6 = tok_bs_half_ptr + tid4_64 * 2
        w0, w1 = _ldg_v2_u32(p6, 0)
        w2, w3 = _ldg_v2_u32(p6, 32)
        w4, w5 = _ldg_v2_u32(p6, 64)
    w_end = _ldg_u32_pm_offset(tok_bs_half_ptr, is_last_d, 16 * step_bits) if split_d else w0
    return w0, w1, w2, w3, w4, w5, w_end


@gluon.jit
def _burst_word(burst, idx: gl.constexpr, step_bits: gl.constexpr, split_d: gl.constexpr = True):
    """Gather logical uint32 word ``idx`` from a ``load_128d_quad_burst`` via compile-time shfl."""
    w0, w1, w2, w3, w4, w5, w_end = burst
    if idx == 4 * step_bits:
        return w_end if split_d else shfl_idx_imm_u32(w0, 0, _SHFL_QUAD_C)
    if step_bits == 2 or (step_bits == 3 and idx < 8):
        reg = w0 if (idx & 1) == 0 else w1
        return shfl_idx_imm_u32(reg, idx >> 1, _SHFL_QUAD_C)
    if step_bits == 3:
        return shfl_idx_imm_u32(w2, idx - 8, _SHFL_QUAD_C)
    if step_bits == 5 and idx < 16:
        r: gl.constexpr = idx & 3
        reg = w0 if r == 0 else (w1 if r == 1 else (w2 if r == 2 else w3))
        return shfl_idx_imm_u32(reg, idx >> 2, _SHFL_QUAD_C)
    if step_bits == 5:
        return shfl_idx_imm_u32(w4, idx - 16, _SHFL_QUAD_C)
    r6: gl.constexpr = (idx >> 3) * 2 + (idx & 1)
    reg6 = (
        w0
        if r6 == 0
        else (w1 if r6 == 1 else (w2 if r6 == 2 else (w3 if r6 == 3 else (w4 if r6 == 4 else w5))))
    )
    return shfl_idx_imm_u32(reg6, (idx & 7) >> 1, _SHFL_QUAD_C)


@gluon.jit
def load_128d_local_burst(
    tok_bs_half_ptr,
    tid4,
    is_last_d,
    split_d: gl.constexpr,
    step_bits: gl.constexpr,
):
    """Load each ``tid4`` lane's ``K`` contiguous ``u32`` words (32 dims) for local decode.

    Across all ``K in {2..6}``, a 128-dim half spans ``4*K`` words so ``tid4 in {0..3}``
    owns ``K`` contiguous words at ``tok_bs_half_ptr + tid4 * K``, enabling zero-shuffle
    lane-local decoding (with a single circular overlap shuffle) and ``STS.128`` K stores.
    """
    tid4_64 = tid4.to(gl.int64)
    if step_bits == 2:
        w0, w1 = _ldg_v2_u32(tok_bs_half_ptr + tid4_64 * 2, 0)
        w2, w3, w4, w5 = w0, w0, w0, w0
    elif step_bits == 3:
        p3 = tok_bs_half_ptr + tid4_64 * 3
        w0 = _ldg_u32(p3, 0)
        w1 = _ldg_u32(p3, 4)
        w2 = _ldg_u32(p3, 8)
        w3, w4, w5 = w0, w0, w0
    elif step_bits == 4:
        w0, w1, w2, w3 = _ldg_v4_u32(tok_bs_half_ptr + tid4_64 * 4)
        w4, w5 = w0, w0
    elif step_bits == 5:
        p5 = tok_bs_half_ptr + tid4_64 * 5
        w0 = _ldg_u32(p5, 0)
        w1 = _ldg_u32(p5, 4)
        w2 = _ldg_u32(p5, 8)
        w3 = _ldg_u32(p5, 12)
        w4 = _ldg_u32(p5, 16)
        w5 = w0
    else:
        p6 = tok_bs_half_ptr + tid4_64 * 6
        w0, w1 = _ldg_v2_u32(p6, 0)
        w2, w3 = _ldg_v2_u32(p6, 8)
        w4, w5 = _ldg_v2_u32(p6, 16)
    w_end = _ldg_u32_pm_offset(tok_bs_half_ptr, is_last_d, 16 * step_bits) if split_d else w0
    return w0, w1, w2, w3, w4, w5, w_end


@gluon.jit
def _local_word(burst, w_ov, idx: gl.constexpr, step_bits: gl.constexpr):
    """Select compile-time word ``idx`` from lane-local burst words or ``w_ov``."""
    w0, w1, w2, w3, w4, w5, _w_end = burst
    if idx == step_bits:
        out = w_ov
    elif idx == 0:
        out = w0
    elif idx == 1:
        out = w1
    elif idx == 2:
        out = w2
    elif idx == 3:
        out = w3
    elif idx == 4:
        out = w4
    else:
        out = w5
    return out


@gluon.jit
def _extract_local_win(burst, w_ov, bit_off: gl.constexpr, step_bits: gl.constexpr):
    """Extract a 32-bit window starting at compile-time ``bit_off`` from lane-local words."""
    wi: gl.constexpr = bit_off // 32
    sh: gl.constexpr = bit_off & 31
    lo = _local_word(burst, w_ov, wi, step_bits)
    if sh == 0:
        return lo
    hi = _local_word(burst, w_ov, wi + 1, step_bits)
    if (sh & 7) == 0:
        sel: gl.constexpr = "0x4321" if sh == 8 else ("0x5432" if sh == 16 else "0x6543")
        return gl.inline_asm_elementwise(
            asm=f"prmt.b32 $0, $1, $2, {sel};",
            constraints="=r,r,r",
            args=[lo.to(gl.uint32), hi.to(gl.uint32)],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
    return gl.inline_asm_elementwise(
        asm=f"shf.r.clamp.b32 $0, $1, $2, {sh};",
        constraints="=r,r,r",
        args=[lo.to(gl.uint32), hi.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def decode_local_overlap_word(w0, w_end, tid4, split_d: gl.constexpr = True):
    """Fetch each ``tid4``'s overlap word for lane-local ``K in {2..6}`` decode (1 quad shfl)."""
    w_shfl = shfl_idx_u32(w0, (tid4 + 1) & 3, _SHFL_QUAD_C)
    return gl.where(tid4 < 3, w_shfl, w_end) if split_d else w_shfl


@gluon.jit
def decode_local_pair(burst, w_ov, pair_idx: gl.constexpr, step_bits: gl.constexpr):
    """Decode two adjacent 4-weight packs (8 int8s) for ``pair_idx in {0..3}`` at any ``K``."""
    b0: gl.constexpr = (pair_idx * 2) * (4 * step_bits)
    b1: gl.constexpr = (pair_idx * 2 + 1) * (4 * step_bits)
    return (
        _decode_v1_4w_from_win(_extract_local_win(burst, w_ov, b0, step_bits), step_bits),
        _decode_v1_4w_from_win(_extract_local_win(burst, w_ov, b1, step_bits), step_bits),
    )


@gluon.jit
def decode_kpair_from_128d(
    burst,
    tid4,
    kp: gl.constexpr,
    step_bits: gl.constexpr,
    split_d: gl.constexpr = True,
):
    """Decode chunk ``kp in {0, 1, 2, 3}`` (32 int8 weights) from a vectorized 128-dim quad burst.

    Returns ``(b0, b1)`` matching ``mma.sync.m16n8k32`` B layout: ``b0`` holds elements
    ``tid4*4 .. +3`` and ``b1`` holds ``16 + tid4*4 .. +3``.
    """
    w0, w1, w2, w3, _w4, _w5, w_end = burst
    base: gl.constexpr = kp * step_bits
    if step_bits == 2:
        u0 = _burst_word(burst, base + 0, 2, split_d)
        u1 = _burst_word(burst, base + 1, 2, split_d)
        u2 = _burst_word(burst, base + 2, 2, split_d)
        rel = (tid4 << 3).to(gl.uint32)
        return (
            _decode_v1_4w_from_win(_shf_r_clamp(u0, u1, rel), 2),
            _decode_v1_4w_from_win(_shf_r_clamp(u1, u2, rel), 2),
        )
    if step_bits == 3:
        c0 = _burst_word(burst, base + 0, 3, split_d)
        c1 = _burst_word(burst, base + 1, 3, split_d)
        c2 = _burst_word(burst, base + 2, 3, split_d)
        c3 = _burst_word(burst, base + 3, 3, split_d)
        bit0 = tid4 * 12
        bit1 = 48 + bit0
        lo0 = gl.where(tid4 < 3, c0, c1)
        hi0 = gl.where(tid4 < 3, c1, c2)
        lo1 = gl.where(tid4 < 2, c1, c2)
        hi1 = gl.where(tid4 < 2, c2, c3)
        return (
            _decode_v1_4w_from_win(_shf_r_clamp(lo0, hi0, bit0 & 31), 3),
            _decode_v1_4w_from_win(_shf_r_clamp(lo1, hi1, bit1 & 31), 3),
        )
    if step_bits == 4:
        u1 = shfl_idx_imm_u32(w1, kp, _SHFL_QUAD_C)
        u2 = shfl_idx_imm_u32(w2, kp, _SHFL_QUAD_C)
        u3 = shfl_idx_imm_u32(w3, kp, _SHFL_QUAD_C)
        if not split_d:
            u04 = shfl_idx_u32(w0, (kp + (tid4 >> 1)) & 3, _SHFL_QUAD_C)
        elif kp < 3:
            u04 = shfl_idx_u32(w0, kp + (tid4 >> 1), _SHFL_QUAD_C)
        else:
            u04 = gl.where(tid4 < 2, shfl_idx_imm_u32(w0, 3, _SHFL_QUAD_C), w_end)
        lo0 = gl.where(tid4 < 2, u04, u1)
        hi0 = gl.where(tid4 < 2, u1, u2)
        lo1 = gl.where(tid4 < 2, u2, u3)
        hi1 = gl.where(tid4 < 2, u3, u04)
        rel = ((tid4 & 1) << 4).to(gl.uint32)
        return (
            _decode_v1_4w_from_win(_shf_r_clamp(lo0, hi0, rel), 4),
            _decode_v1_4w_from_win(_shf_r_clamp(lo1, hi1, rel), 4),
        )
    if step_bits == 5:
        bit0 = tid4 * 20
        bit1 = 80 + bit0
        c0 = _burst_word(burst, base + 0, 5, split_d)
        c1 = _burst_word(burst, base + 1, 5, split_d)
        c2 = _burst_word(burst, base + 2, 5, split_d)
        lo0 = gl.where(tid4 < 2, c0, c1)
        hi0 = gl.where(tid4 < 2, c1, c2)
        b0 = _decode_v1_4w_from_win(_shf_r_clamp(lo0, hi0, bit0 & 31), 5)
        c3 = _burst_word(burst, base + 3, 5, split_d)
        c4 = _burst_word(burst, base + 4, 5, split_d)
        c5 = _burst_word(burst, base + 5, 5, split_d)
        lo1 = gl.where(tid4 == 0, c2, gl.where(tid4 == 3, c4, c3))
        hi1 = gl.where(tid4 == 0, c3, gl.where(tid4 == 3, c5, c4))
        b1 = _decode_v1_4w_from_win(_shf_r_clamp(lo1, hi1, bit1 & 31), 5)
        return b0, b1
    # 6-bpw bitstream layout (24 uint32 words per 128 dims).
    rel = ((tid4 * 24) & 31).to(gl.uint32)
    c0 = _burst_word(burst, base + 0, 6, split_d)
    c1 = _burst_word(burst, base + 1, 6, split_d)
    c2 = _burst_word(burst, base + 2, 6, split_d)
    c3 = _burst_word(burst, base + 3, 6, split_d)
    lo0 = gl.where(tid4 < 2, c0, gl.where(tid4 == 2, c1, c2))
    hi0 = gl.where(tid4 < 2, c1, gl.where(tid4 == 2, c2, c3))
    b0 = _decode_v1_4w_from_win(_shf_r_clamp(lo0, hi0, rel), 6)
    c4 = _burst_word(burst, base + 4, 6, split_d)
    c5 = _burst_word(burst, base + 5, 6, split_d)
    c6 = _burst_word(burst, base + 6, 6, split_d)
    lo1 = gl.where(tid4 < 2, c3, gl.where(tid4 == 2, c4, c5))
    hi1 = gl.where(tid4 < 2, c4, gl.where(tid4 == 2, c5, c6))
    b1 = _decode_v1_4w_from_win(_shf_r_clamp(lo1, hi1, rel), 6)
    return b0, b1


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


@gluon.jit
def prmt_pack_4bytes(x0, x1, x2, x3, sel_pair):
    """Extract lane's byte from ``(x0, x1, x2, x3)`` via ``sel_pair = ((b+4)<<4)|b``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 t01, t23;\n\t"
            "prmt.b32 t01, $1, $2, $5;\n\t"
            "prmt.b32 t23, $3, $4, $5;\n\t"
            "prmt.b32 $0, t01, t23, 0x5410;\n\t"
            "}"
        ),
        constraints="=&r,r,r,r,r,r",
        args=[x0, x1, x2, x3, sel_pair],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def viterbi_h2_first_1pair(w0, q_h2, p0):
    """Evaluate candidate ``a = 0`` cost ``fma(w - q, w - q, prev)`` for 1 ``half2`` pair."""
    return gl.inline_asm_elementwise(
        asm="{\n\t.reg .b32 d0;\n\tsub.f16x2 d0, $1, $2;\n\tfma.rn.f16x2 $0, d0, d0, $3;\n\t}",
        constraints="=&r,r,r,r",
        args=[w0, q_h2, p0],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def viterbi_h2_step_1pair(w0, q_h2, p0, b0, a0, c_imm: gl.constexpr):
    """Fused ``half2`` Viterbi min+argmin for 1 pair (2 tokens) and candidate ``c_imm``."""
    cc: gl.constexpr = (c_imm << 16) | c_imm
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 d0, t0, m0;\n\t"
            "sub.f16x2 d0, $2, $3;\n\t"
            "fma.rn.f16x2 t0, d0, d0, $4;\n\t"
            "set.lt.u32.f16x2 m0, t0, $5;\n\t"
            "min.f16x2 $0, $5, t0;\n\t"
            f"lop3.b32 $1, m0, {cc}, $6, 0xCA;\n\t"
            "}"
        ),
        constraints="=r,=r,r,r,r,0,1",
        args=[w0, q_h2, p0, b0, a0],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def viterbi_h2_first_4pairs(w0, w1, w2, w3, q_h2, p0, p1, p2, p3):
    """Evaluate candidate ``a = 0`` cost ``fma(w - q, w - q, prev)`` for 4 ``half2`` pairs."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 d0, d1, d2, d3;\n\t"
            "sub.f16x2 d0, $4, $8;\n\t"
            "sub.f16x2 d1, $5, $8;\n\t"
            "sub.f16x2 d2, $6, $8;\n\t"
            "sub.f16x2 d3, $7, $8;\n\t"
            "fma.rn.f16x2 $0, d0, d0, $9;\n\t"
            "fma.rn.f16x2 $1, d1, d1, $10;\n\t"
            "fma.rn.f16x2 $2, d2, d2, $11;\n\t"
            "fma.rn.f16x2 $3, d3, d3, $12;\n\t"
            "}"
        ),
        constraints="=&r,=&r,=&r,=&r,r,r,r,r,r,r,r,r,r",
        args=[w0, w1, w2, w3, q_h2, p0, p1, p2, p3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def viterbi_h2_step_4pairs(
    w0, w1, w2, w3, q_h2, p0, p1, p2, p3, b0, b1, b2, b3, a0, a1, a2, a3, c_imm: gl.constexpr
):
    """Fused ``half2`` Viterbi min+argmin across 4 pairs (8 tokens) for ``c_imm``."""
    cc: gl.constexpr = (c_imm << 16) | c_imm
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 d0, d1, d2, d3, t0, t1, t2, t3, m0, m1, m2, m3;\n\t"
            "sub.f16x2 d0, $8, $12;\n\t"
            "sub.f16x2 d1, $9, $12;\n\t"
            "sub.f16x2 d2, $10, $12;\n\t"
            "sub.f16x2 d3, $11, $12;\n\t"
            "fma.rn.f16x2 t0, d0, d0, $13;\n\t"
            "fma.rn.f16x2 t1, d1, d1, $14;\n\t"
            "fma.rn.f16x2 t2, d2, d2, $15;\n\t"
            "fma.rn.f16x2 t3, d3, d3, $16;\n\t"
            "set.lt.u32.f16x2 m0, t0, $17;\n\t"
            "set.lt.u32.f16x2 m1, t1, $18;\n\t"
            "set.lt.u32.f16x2 m2, t2, $19;\n\t"
            "set.lt.u32.f16x2 m3, t3, $20;\n\t"
            "min.f16x2 $0, $17, t0;\n\t"
            "min.f16x2 $1, $18, t1;\n\t"
            "min.f16x2 $2, $19, t2;\n\t"
            "min.f16x2 $3, $20, t3;\n\t"
            f"lop3.b32 $4, m0, {cc}, $21, 0xCA;\n\t"
            f"lop3.b32 $5, m1, {cc}, $22, 0xCA;\n\t"
            f"lop3.b32 $6, m2, {cc}, $23, 0xCA;\n\t"
            f"lop3.b32 $7, m3, {cc}, $24, 0xCA;\n\t"
            "}"
        ),
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,0,1,2,3,4,5,6,7",
        args=[w0, w1, w2, w3, q_h2, p0, p1, p2, p3, b0, b1, b2, b3, a0, a1, a2, a3],
        dtype=(gl.uint32,) * 8,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def pack_4pair_bytes(a0, a1, a2, a3):
    """Pack low/high uint16 backpointers from 4 pairs into ``(lo_u32, hi_u32)`` (8 bytes)."""
    return gl.inline_asm_elementwise(
        asm="prmt.b32 $0, $2, $3, 0x6420;\n\tprmt.b32 $1, $4, $5, 0x6420;",
        constraints="=&r,=&r,r,r,r,r",
        args=[a0, a1, a2, a3],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
