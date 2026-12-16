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
def acc4_fma_inplace(a0, a1, a2, a3, vm_e, vm_o, w0, w1):
    """In-place tied FP32 FMA ``a += w * vm`` for 4 accumulator lanes (prevents reg cloning)."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            "fma.rn.f32 $0, $10, $8, $4;\n\t"
            "fma.rn.f32 $1, $10, $9, $5;\n\t"
            "fma.rn.f32 $2, $11, $8, $6;\n\t"
            "fma.rn.f32 $3, $11, $9, $7;\n\t"
            "}"
        ),
        constraints="=f,=f,=f,=f,0,1,2,3,f,f,f,f",
        args=[a0, a1, a2, a3, vm_e, vm_o, w0, w1],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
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
    v = gl.maximum(v, shfl_bfly_f32(v, 1))
    v = gl.maximum(v, shfl_bfly_f32(v, 2))
    return v


@gluon.jit
def quad_max_propagate_nan_f32(v):
    """Reduce max across ``tid4 = 0..3`` while propagating NaN deterministically."""
    peer1 = shfl_bfly_f32(v, 1)
    v = gl.where((v != v) | (peer1 != peer1), float("nan"), gl.maximum(v, peer1))  # noqa: PLR0124
    peer2 = shfl_bfly_f32(v, 2)
    return gl.where((v != v) | (peer2 != peer2), float("nan"), gl.maximum(v, peer2))  # noqa: PLR0124


@gluon.jit
def quad_sum_f32(v):
    """Reduce sum across the 4 lanes ``tid4 = 0..3`` sharing one query row."""
    v = v + shfl_bfly_f32(v, 1)
    v = v + shfl_bfly_f32(v, 2)
    return v


@gluon.jit
def gid8_max_f32(v):
    """Reduce max across all 8 ``gid = 0..7`` token groups within a warp."""
    v = gl.maximum(v, shfl_bfly_f32(v, 4))
    v = gl.maximum(v, shfl_bfly_f32(v, 8))
    v = gl.maximum(v, shfl_bfly_f32(v, 16))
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
def cp_async_cg_16(smem_addr, gmem_ptr):
    """Issue a 16-byte L2-cached asynchronous global->shared copy (``cp.async.cg``)."""
    gl.inline_asm(
        "cp.async.cg.shared.global [$0], [$1], 16;",
        ("r", "l"),
        [smem_addr, gmem_ptr],
        (),
        is_pure=False,
    )


@gluon.jit
def cp_async_ca_16_pred(smem_addr, gmem_ptr, pred):
    """Issue a 16-byte predicated ``cp.async.ca`` copy that zero-fills when ``pred == 0``."""
    src_size = gl.where(pred, 16, 0).to(gl.int32)
    gl.inline_asm(
        "cp.async.ca.shared.global [$0], [$1], 16, $2;",
        ("r", "l", "r"),
        [smem_addr, gmem_ptr, src_size],
        (),
        is_pure=False,
    )


@gluon.jit
def cp_async_ca_4_pred(smem_addr, gmem_ptr, pred):
    """Issue a 4-byte predicated ``cp.async.ca`` copy that zero-fills when ``pred == 0``."""
    src_size = gl.where(pred, 4, 0).to(gl.int32)
    gl.inline_asm(
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        ("r", "l", "r"),
        [smem_addr, gmem_ptr, src_size],
        (),
        is_pure=False,
    )


@gluon.jit
def cp_async_commit():
    """Commit prior ``cp.async`` instructions into one wait group."""
    gl.inline_asm("cp.async.commit_group;", (), [], (), is_pure=False)


@gluon.jit
def cp_async_wait(pending: gl.constexpr):
    """Wait until at most ``pending`` ``cp.async`` commit groups remain in flight."""
    gl.inline_asm(f"cp.async.wait_group {pending};", (), [], (), is_pure=False)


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
def swizzle_p_u8x4_linear(x, sel, quad_src):
    """Repack ``m16n8k32`` QK byte quads into linear 4-token MMA-A order across ``tid4 = 0..3``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 t, y;\n\t"
            "shfl.sync.bfly.b32 t, $1, 1, 31, 0xffffffff;\n\t"
            "prmt.b32 y, $1, t, $2;\n\t"
            "shfl.sync.idx.b32 $0, y, $3, 0x1c03, 0xffffffff;\n\t"
            "}"
        ),
        constraints="=&r,r,r,r",
        args=[x.to(gl.uint32), sel.to(gl.uint32), quad_src.to(gl.int32)],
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
def stg_f32_if(ptr, val, pred):
    """Predicated 32-bit float global store."""
    gl.inline_asm(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.f32 [$0], $1; }",
        ("l", "f", "r"),
        [ptr, val, pred.to(gl.int32)],
        (),
        is_pure=False,
    )


@gluon.jit
def stg_b32_if(ptr, val, pred):
    """Predicated 32-bit packed (e.g. f16x2/bf16x2) global store."""
    gl.inline_asm(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.b32 [$0], $1; }",
        ("l", "r", "r"),
        [ptr, val.to(gl.uint32), pred.to(gl.int32)],
        (),
        is_pure=False,
    )


@gluon.jit
def pack_2f32_to_f16x2(v0, v1):
    """Convert two FP32 values to one packed ``f16x2`` ``u32``."""
    return gl.inline_asm_elementwise(
        asm="cvt.rn.f16x2.f32 $0, $2, $1;",
        constraints="=r,f,f",
        args=[v0, v1],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def pack_2f32_to_bf16x2(v0, v1):
    """Convert two FP32 values to one packed ``bf16x2`` ``u32``."""
    return gl.inline_asm_elementwise(
        asm="cvt.rn.bf16x2.f32 $0, $2, $1;",
        constraints="=r,f,f",
        args=[v0, v1],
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
    "acc4_fma_inplace",
    "acc4_update_inplace",
    "cp_async_ca_4_pred",
    "cp_async_ca_16_pred",
    "cp_async_cg_16",
    "cp_async_commit",
    "cp_async_wait",
    "ctaid_i32",
    "gid8_max_f32",
    "ldg_ca_u32",
    "ldmatrix_x4_shared",
    "lds_f16_to_f32_if",
    "lds_f32",
    "lds_u8_if",
    "lds_u16_if",
    "lds_u32",
    "lds_v2_f32",
    "lds_v2_u32",
    "lds_v4_u32",
    "mma_m16n8k32_s8s8",
    "mma_m16n8k32_u8s8",
    "pack_2f32_to_bf16x2",
    "pack_2f32_to_f16x2",
    "pack_4f32_to_u8x4_rni",
    "quad_max_f32",
    "quad_max_propagate_nan_f32",
    "quad_sum_f32",
    "redux_min_u32",
    "sched_barrier",
    "shared_address",
    "shfl_bfly_f32",
    "shfl_bfly_u32",
    "shfl_idx_imm_u32",
    "shfl_idx_u32",
    "stg_b32_if",
    "stg_f32_if",
    "stg_u32",
    "stg_v2_u32",
    "stg_v4_u32",
    "sts_f32_if",
    "sts_u32",
    "sts_u32_if",
    "sts_v2_f32",
    "sts_v2_u32",
    "sts_v4_u32",
    "swizzle_p_u8x4_linear",
    "swizzle_p_u8x4_tid4",
    "tid_i32",
    "transpose_4x4_bytes_gid",
    "warp_max_f32",
    "warp_sync",
]
