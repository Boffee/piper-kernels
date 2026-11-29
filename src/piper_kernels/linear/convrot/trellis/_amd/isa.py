"""AMD RDNA4 inline-GCN Trellis decode and INT8 byte-packing primitives for Gluon."""

# Gluon inline assembly helpers are typed dynamically by Triton's JIT compiler.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.trellis._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"AMD Gluon u24/sad_u8 WMMA kernel hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )


@gluon.jit
def decode_4_and_pack_u32_fast(w0, w1, rel0, d1, d2, d3, b_sc):
    """Extract 4 LE states from ``(w0, w1)``, decode, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_alignbit_b32 $0, $5, $4, $6;
        v_bfe_u32 $1, $0, $7, 16;
        v_bfe_u32 $2, $0, $8, 16;
        v_bfe_u32 $3, $0, $9, 16;
        v_and_b32 $0, 0xffff, $0;
        v_mul_u32_u24 $0, 0x9e3779, $0;
        v_mul_u32_u24 $1, 0x9e3779, $1;
        v_mul_u32_u24 $2, 0x9e3779, $2;
        v_mul_u32_u24 $3, 0x9e3779, $3;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $10;
        v_mul_f32 $1, $1, $10;
        v_mul_f32 $2, $2, $10;
        v_mul_f32 $3, $3, $10;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0, w1, rel0, d1, d2, d3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def decode_4_and_pack_u32_wide(st0, st1, st2, st3, b_sc):
    """Decode 4 already-extracted 16-bit states, round/clamp INT8, and pack into u32."""
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm="""
        v_mul_u32_u24 $0, 0x9e3779, $4;
        v_mul_u32_u24 $1, 0x9e3779, $5;
        v_mul_u32_u24 $2, 0x9e3779, $6;
        v_mul_u32_u24 $3, 0x9e3779, $7;
        v_sad_u8 $0, $0, 0, -510;
        v_sad_u8 $1, $1, 0, -510;
        v_sad_u8 $2, $2, 0, -510;
        v_sad_u8 $3, $3, 0, -510;
        v_cvt_f32_i32 $0, $0;
        v_cvt_f32_i32 $1, $1;
        v_cvt_f32_i32 $2, $2;
        v_cvt_f32_i32 $3, $3;
        v_mul_f32 $0, $0, $8;
        v_mul_f32 $1, $1, $8;
        v_mul_f32 $2, $2, $8;
        v_mul_f32 $3, $3, $8;
        v_rndne_f32 $0, $0;
        v_rndne_f32 $1, $1;
        v_rndne_f32 $2, $2;
        v_rndne_f32 $3, $3;
        v_max_f32 $0, 0xc2fe0000, $0;
        v_max_f32 $1, 0xc2fe0000, $1;
        v_max_f32 $2, 0xc2fe0000, $2;
        v_max_f32 $3, 0xc2fe0000, $3;
        v_min_f32 $0, 0x42fe0000, $0;
        v_min_f32 $1, 0x42fe0000, $1;
        v_min_f32 $2, 0x42fe0000, $2;
        v_min_f32 $3, 0x42fe0000, $3;
        v_cvt_i32_f32 $0, $0;
        v_cvt_i32_f32 $1, $1;
        v_cvt_i32_f32 $2, $2;
        v_cvt_i32_f32 $3, $3;
        v_perm_b32 $0, $1, $0, 0x00000400;
        v_perm_b32 $2, $3, $2, 0x00000400;
        v_perm_b32 $0, $2, $0, 0x05040100;
        """,
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[st0, st1, st2, st3, b_sc],
        dtype=(gl.uint32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def align16_u32(hi, lo, sh):
    """Extract low 16 bits starting at bit ``sh`` across little-endian ``(hi, lo)``."""
    return gl.inline_asm_elementwise(
        asm="v_alignbit_b32 $0, $1, $2, $3;\n\tv_and_b32 $0, 0xffff, $0;",
        constraints="=&v,v,v,v",
        args=[hi, lo, sh],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "align16_u32",
    "decode_4_and_pack_u32_fast",
    "decode_4_and_pack_u32_wide",
]
