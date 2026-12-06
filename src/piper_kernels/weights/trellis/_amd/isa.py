"""AMD RDNA4 inline-GCN Trellis v4 decode, INT8 dot4, and wave32 bpermute primitives."""

# Triton/Gluon inline assembly helpers are typed dynamically by Triton's JIT compiler.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    HASH_MULTIPLIER_0,
    HASH_MULTIPLIER_1,
    STATE_BITS,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or STATE_BITS != 18
    or HASH_MULTIPLIER_0 != 0x009E3779
    or HASH_MULTIPLIER_1 != 0x00DA9423
    or BLOCK_SCALE_MASK != 63
    or BLOCK_SCALE_ROUND != 128
):
    raise AssertionError(
        "AMD RDNA4 Trellis v4 ISA hardcodes V=2, L=18, M0=0x009E3779, M1=0x00DA9423, "
        "scale_mask=63, round=128"
    )

_ROUND_GL = gl.constexpr(BLOCK_SCALE_ROUND)


@triton.jit
def packed32_u24_dot4_2states_4w_int8(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    mb_x4: tl.tensor,
) -> tl.tensor:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and pack 4 Fix8+Rnd INT8 weights.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    rates (2..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    mb_x4_b = mb_x4.to(tl.uint32) + zero_u
    packed, _, _, _ = tl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $2, $0, $7, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_mul_u32_u24 $1, 0xda9423, $0;\n\t"
            "v_mul_u32_u24 $3, 0xda9423, $2;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_dot4_i32_i8 $0, $8, $0, 128;\n\t"
            "v_dot4_i32_i8 $1, $8, $1, 128;\n\t"
            "v_dot4_i32_i8 $2, $8, $2, 128;\n\t"
            "v_dot4_i32_i8 $3, $8, $3, 128;\n\t"
            "v_perm_b32 $0, $1, $0, 0x00000501;\n\t"
            "v_perm_b32 $2, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $0, $2, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, mb_x4_b],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def gluon_unpack4_states_18_w128(we, w1):
    """Unpack 4 consecutive 18-bit states at fixed 8-bit stride (``width_bytes == 128``)."""
    return gl.inline_asm_elementwise(
        asm=(
            "v_bfe_u32 $1, $4, 8, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $4;\n\t"
            "v_alignbit_b32 $2, $5, $4, 16;\n\t"
            "v_bfe_u32 $3, $2, 8, 18;\n\t"
            "v_and_b32 $2, 0x3ffff, $2;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v",
        args=[we.to(gl.uint32), w1.to(gl.uint32)],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_unpack4_states_18_win64(w0, w1, rel0, d1, d2, d3):
    """Unpack 4 consecutive 18-bit states from 64-bit ``(w1:w0)`` (``d2 <= 14, rel0+d3 <= 46``)."""
    return gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_lshrrev_b32 $3, $6, $5;\n\t"
            "v_bfe_u32 $1, $0, $7, 18;\n\t"
            "v_bfe_u32 $2, $0, $8, 18;\n\t"
            "v_alignbit_b32 $3, $3, $0, $9;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_and_b32 $3, 0x3ffff, $3;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), rel0, d1, d2, d3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_unpack2_states_18(w0, w1, rel0, d1):
    """Unpack 2 consecutive 18-bit states from ``(w0, w1)`` (valid across 2..6 bpw)."""
    return gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $3, $2, $4;\n\t"
            "v_bfe_u32 $1, $0, $5, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[w0.to(gl.uint32), w1.to(gl.uint32), rel0, d1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_mb_x4_vec(sc_u8):
    """Map per-element block-scale byte (low 6 bits = ``m_b``) to replicated ``mb_x4``."""
    return gl.inline_asm_elementwise(
        asm=("v_and_b32 $0, 63, $1;\n\tv_perm_b32 $0, 0, $0, 0;"),
        constraints="=&v,v",
        args=[sc_u8.to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_decode_v2_4w_int8(s0, s1, mb_x4):
    """Decode 2 18-bit V=2 states into one packed 4xINT8 ``uint32`` via Fix8+Rnd."""
    c128 = gl.full((), _ROUND_GL, gl.int32)
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $0, 0x9e3779, $4;\n\t"
            "v_mul_u32_u24 $1, 0xda9423, $4;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $5;\n\t"
            "v_mul_u32_u24 $3, 0xda9423, $5;\n\t"
            "v_dot4_i32_i8 $0, $6, $0, $7;\n\t"
            "v_dot4_i32_i8 $1, $6, $1, $7;\n\t"
            "v_dot4_i32_i8 $2, $6, $2, $7;\n\t"
            "v_dot4_i32_i8 $3, $6, $3, $7;\n\t"
            "v_perm_b32 $0, $1, $0, 0x00000501;\n\t"
            "v_perm_b32 $2, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $0, $2, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,s,s",
        args=[s0, s1, mb_x4, c128],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def gluon_decode_v2_8w_int8(s0, s1, s2, s3, mb_x4):
    """Decode 4 18-bit V=2 states (parallel h0/h1) into two packed 4xINT8 ``uint32`` words."""
    c128 = gl.full((), _ROUND_GL, gl.int32)
    h0a, h0b, h0c, h0d, h1a, h1b, h1c, h1d = gl.inline_asm_elementwise(
        asm=(
            "v_mul_u32_u24 $4, 0xda9423, $8;\n\t"
            "v_mul_u32_u24 $5, 0xda9423, $9;\n\t"
            "v_mul_u32_u24 $6, 0xda9423, $10;\n\t"
            "v_mul_u32_u24 $7, 0xda9423, $11;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $8;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $9;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $10;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $11;"
        ),
        constraints="=v,=v,=v,=v,=&v,=&v,=&v,=&v,0,1,2,3",
        args=[s0, s1, s2, s3],
        dtype=(
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
        ),
        is_pure=True,
        pack=1,
    )
    pa, pb, _, _, _, _, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_dot4_i32_i8 $0, $16, $0, $17;\n\t"
            "v_dot4_i32_i8 $1, $16, $1, $17;\n\t"
            "v_dot4_i32_i8 $2, $16, $2, $17;\n\t"
            "v_dot4_i32_i8 $3, $16, $3, $17;\n\t"
            "v_dot4_i32_i8 $4, $16, $4, $17;\n\t"
            "v_dot4_i32_i8 $5, $16, $5, $17;\n\t"
            "v_dot4_i32_i8 $6, $16, $6, $17;\n\t"
            "v_dot4_i32_i8 $7, $16, $7, $17;\n\t"
            "v_perm_b32 $0, $1, $0, 0x00000501;\n\t"
            "v_perm_b32 $2, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $4, $5, $4, 0x00000501;\n\t"
            "v_perm_b32 $6, $7, $6, 0x00000501;\n\t"
            "v_perm_b32 $0, $2, $0, 0x05040100;\n\t"
            "v_perm_b32 $1, $6, $4, 0x05040100;"
        ),
        constraints="=v,=v,=v,=v,=v,=v,=v,=v,0,1,2,3,4,5,6,7,s,s",
        args=[h0a, h1a, h0b, h1b, h0c, h1c, h0d, h1d, mb_x4, c128],
        dtype=(
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
        ),
        is_pure=True,
        pack=1,
    )
    return pa, pb


@gluon.jit
def gluon_unpack_decode_v2_8w_vec_mb(w0_a, w1_a, w0_b, w1_b, rel_a, rel_b, d1, mb_x4):
    """Unpack 4 consecutive 18-bit V=2 states and decode 8 Fix8+Rnd INT8 weights in one asm."""
    c128 = gl.full((), _ROUND_GL, gl.int32)
    pa, pb, _, _, _, _, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $9, $8, $12;\n\t"
            "v_alignbit_b32 $2, $11, $10, $13;\n\t"
            "v_bfe_u32 $1, $0, $14, 18;\n\t"
            "v_bfe_u32 $3, $2, $14, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_and_b32 $2, 0x3ffff, $2;\n\t"
            "v_mul_u32_u24 $4, 0xda9423, $0;\n\t"
            "v_mul_u32_u24 $5, 0xda9423, $1;\n\t"
            "v_mul_u32_u24 $6, 0xda9423, $2;\n\t"
            "v_mul_u32_u24 $7, 0xda9423, $3;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_dot4_i32_i8 $4, $15, $4, $16;\n\t"
            "v_dot4_i32_i8 $5, $15, $5, $16;\n\t"
            "v_dot4_i32_i8 $6, $15, $6, $16;\n\t"
            "v_dot4_i32_i8 $7, $15, $7, $16;\n\t"
            "v_dot4_i32_i8 $0, $15, $0, $16;\n\t"
            "v_dot4_i32_i8 $1, $15, $1, $16;\n\t"
            "v_dot4_i32_i8 $2, $15, $2, $16;\n\t"
            "v_dot4_i32_i8 $3, $15, $3, $16;\n\t"
            "v_perm_b32 $0, $4, $0, 0x00000501;\n\t"
            "v_perm_b32 $1, $5, $1, 0x00000501;\n\t"
            "v_perm_b32 $2, $6, $2, 0x00000501;\n\t"
            "v_perm_b32 $3, $7, $3, 0x00000501;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;\n\t"
            "v_perm_b32 $1, $3, $2, 0x05040100;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,s",
        args=[w0_a, w1_a, w0_b, w1_b, rel_a, rel_b, d1, mb_x4, c128],
        dtype=(
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
            gl.uint32,
        ),
        is_pure=True,
        pack=1,
    )
    return pa, pb


@gluon.jit
def gluon_decode_v2_4w_packed_meta(w0, w1, rel_d1, mb_x4_v32):
    """Extract 2 18-bit V=2 states from ``(w0, w1)`` using packed ``(rel0 | d1<<8)``."""
    c128 = gl.full((), _ROUND_GL, gl.int32)
    packed, _, _, _ = gl.inline_asm_elementwise(
        asm=(
            "v_bfe_u32 $1, $6, 8, 8;\n\t"
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $2, $0, $1, 18;\n\t"
            "v_and_b32 $0, 0x3ffff, $0;\n\t"
            "v_mul_u32_u24 $1, 0xda9423, $0;\n\t"
            "v_mul_u32_u24 $3, 0xda9423, $2;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_dot4_i32_i8 $0, $7, $0, $8;\n\t"
            "v_dot4_i32_i8 $1, $7, $1, $8;\n\t"
            "v_dot4_i32_i8 $2, $7, $2, $8;\n\t"
            "v_dot4_i32_i8 $3, $7, $3, $8;\n\t"
            "v_perm_b32 $0, $1, $0, 0x00000501;\n\t"
            "v_perm_b32 $2, $3, $2, 0x00000501;\n\t"
            "v_perm_b32 $0, $2, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,s",
        args=[w0, w1, rel_d1, mb_x4_v32, c128],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@gluon.jit
def gluon_bpermute1_1src(src, a0):
    """Execute one wave32 cross-lane register read with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm="ds_bpermute_b32 $0, $2, $1;\n\ts_wait_dscnt 0x0;",
        constraints="=&v,v,v",
        args=[src.to(gl.uint32), a0],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute2_1src(src, a0, a1):
    """Batch 2 wave32 cross-lane register reads from 1 source with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=("ds_bpermute_b32 $0, $3, $2;\n\tds_bpermute_b32 $1, $4, $2;\n\ts_wait_dscnt 0x0;"),
        constraints="=&v,=&v,v,v,v",
        args=[src.to(gl.uint32), a0, a1],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute4_2src(we, wo, ae_a, ao_a, ae_b, ao_b):
    """Batch 4 wave32 cross-lane register reads from ``(we, wo)`` with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $6, $4;\n\t"
            "ds_bpermute_b32 $1, $7, $5;\n\t"
            "ds_bpermute_b32 $2, $8, $4;\n\t"
            "ds_bpermute_b32 $3, $9, $5;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[we.to(gl.uint32), wo.to(gl.uint32), ae_a, ao_a, ae_b, ao_b],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_bpermute4_2src_pack2(we, wo, ae_a, ao_a, ae_b, ao_b):
    """Batch 8 wave32 cross-lane reads across 2 elements per lane with a single DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $12, $8;\n\t"
            "ds_bpermute_b32 $1, $13, $9;\n\t"
            "ds_bpermute_b32 $2, $14, $10;\n\t"
            "ds_bpermute_b32 $3, $15, $11;\n\t"
            "ds_bpermute_b32 $4, $16, $8;\n\t"
            "ds_bpermute_b32 $5, $17, $9;\n\t"
            "ds_bpermute_b32 $6, $18, $10;\n\t"
            "ds_bpermute_b32 $7, $19, $11;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v,v,v,v",
        args=[we, wo, ae_a, ao_a, ae_b, ao_b],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=True,
        pack=2,
    )


@gluon.jit
def gluon_bpermute_offset4_pack2(w_src, addr0):
    """Batch 4 adjacent ``offset:4`` cross-lane reads across 2 elements with one DS wait."""
    return gl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $6, $4;\n\t"
            "ds_bpermute_b32 $1, $7, $5;\n\t"
            "ds_bpermute_b32 $2, $6, $4 offset:4;\n\t"
            "ds_bpermute_b32 $3, $7, $5 offset:4;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v",
        args=[w_src, addr0],
        dtype=(gl.uint32, gl.uint32),
        is_pure=True,
        pack=2,
    )


@gluon.jit
def gluon_dot4_i32_i8(a, b, acc):
    """Accumulate packed 4xINT8 dot product into an INT32 accumulator via ``v_dot4_i32_i8``."""
    return gl.inline_asm_elementwise(
        asm="v_dot4_i32_i8 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[a, b, acc],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "gluon_bpermute1_1src",
    "gluon_bpermute2_1src",
    "gluon_bpermute4_2src",
    "gluon_bpermute4_2src_pack2",
    "gluon_bpermute_offset4_pack2",
    "gluon_decode_v2_4w_int8",
    "gluon_decode_v2_4w_packed_meta",
    "gluon_decode_v2_8w_int8",
    "gluon_dot4_i32_i8",
    "gluon_mb_x4_vec",
    "gluon_unpack2_states_18",
    "gluon_unpack4_states_18_w128",
    "gluon_unpack4_states_18_win64",
    "gluon_unpack_decode_v2_8w_vec_mb",
    "packed32_u24_dot4_2states_4w_int8",
]
