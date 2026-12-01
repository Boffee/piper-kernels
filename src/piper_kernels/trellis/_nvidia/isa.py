"""NVIDIA PTX byte-sum and bitfield ISA primitives for Trellis v4 decoding."""

# Triton/Gluon's JIT decorator and inline PTX intrinsic signatures are not fully typed.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .._layout import (
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    LCG_MULTIPLIER_2,
    STATE_BITS,
    VECTOR_DIM,
)

if (
    VECTOR_DIM != 2
    or STATE_BITS != 18
    or LCG_INCREMENT != 0
    or LCG_MULTIPLIER != 0x009E3779
    or LCG_MULTIPLIER_2 != 0x006B43A9
    or CODE_OFFSET != 510
):
    raise AssertionError(
        "NVIDIA PTX Trellis v4 ISA hardcodes V=2, L=18, A=0x009E3779, A2=0x006B43A9, "
        f"B=0, offset=510; got V={VECTOR_DIM}, L={STATE_BITS}, A={LCG_MULTIPLIER:#x}, "
        f"A2={LCG_MULTIPLIER_2:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )


@triton.jit
def dp4a_lcg_numerator_i32(x: tl.tensor) -> tl.tensor:
    """Sum the four unsigned bytes of ``x`` minus 510 via NVIDIA ``dp4a.s32.u32``."""
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.u32 $0, 0x01010101, $1, -510;",
        constraints="=r,r",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_dp4a_2states_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 2 consecutive 18-bit V=2 states from ``(w0, w1)`` and decode 4 dp4a numerators.

    Since ``d1 <= 12`` and ``STATE_BITS == 18``, ``d1 + 18 <= 30 <= 32`` holds across all
    supported rates (2..6 bpw) without a third word.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm=(
            "shf.r.clamp.b32 $0, $4, $5, $6;\n\t"
            "bfe.u32 $2, $0, $7, 18;\n\t"
            "and.b32 $0, $0, 0x3ffff;\n\t"
            "mul.lo.u32 $0, $0, 0x009e3779;\n\t"
            "mul.lo.u32 $2, $2, 0x009e3779;\n\t"
            "and.b32 $1, $0, 0xffffff;\n\t"
            "and.b32 $3, $2, 0xffffff;\n\t"
            "mul.lo.u32 $1, $1, 0x006b43a9;\n\t"
            "mul.lo.u32 $3, $3, 0x006b43a9;\n\t"
            "dp4a.s32.u32 $0, 0x01010101, $0, -510;\n\t"
            "dp4a.s32.u32 $1, 0x01010101, $1, -510;\n\t"
            "dp4a.s32.u32 $2, 0x01010101, $2, -510;\n\t"
            "dp4a.s32.u32 $3, 0x01010101, $3, -510;"
        ),
        constraints="=&r,=&r,=&r,=&r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def gluon_load_tail_word(bs_u8_ptr, full_words, bitstreams_bytes):
    """Assemble the partial trailing ``uint32`` word (1..3 bytes) at the end of a bitstream."""
    tail_base = full_words << 2
    tb0 = gl.load(bs_u8_ptr + tail_base, mask=tail_base < bitstreams_bytes, other=0).to(gl.uint32)
    tb1 = gl.load(bs_u8_ptr + tail_base + 1, mask=(tail_base + 1) < bitstreams_bytes, other=0).to(
        gl.uint32
    )
    tb2 = gl.load(bs_u8_ptr + tail_base + 2, mask=(tail_base + 2) < bitstreams_bytes, other=0).to(
        gl.uint32
    )
    return tb0 | (tb1 << 8) | (tb2 << 16)


@gluon.jit
def ptx_dp4a_s32(a_u32, b_u32, c_i32):
    """Accumulate signed 4-way ``int8`` dot product into ``c_i32`` via ``dp4a.s32.s32``."""
    return gl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a_u32, b_u32, c_i32],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "dp4a_lcg_numerator_i32",
    "gluon_load_tail_word",
    "packed32_dp4a_2states_4_numerators_i32",
    "ptx_dp4a_s32",
]
