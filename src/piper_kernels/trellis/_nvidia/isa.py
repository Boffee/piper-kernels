"""NVIDIA PTX byte-sum and bitfield ISA primitives for little-endian Trellis decoding."""

# Triton's JIT decorator and inline PTX intrinsic signatures are not fully typed.
# pyright: reportArgumentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from .._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"NVIDIA PTX dp4a ISA hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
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
def packed32_dp4a_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    d2: tl.tensor,
    d3: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 4 consecutive 16-bit states from ``w0, w1`` and decode dp4a numerators.

    Requires ``d3 = sb3 - sb0 <= 16``, which holds whenever ``block_bits <= 5 * block_size``.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    d2_b = d2.to(tl.uint32) + zero_u
    d3_b = d3.to(tl.uint32) + zero_u
    return tl.inline_asm_elementwise(
        asm=(
            "shf.r.clamp.b32 $0, $4, $5, $6;\n\t"
            "bfe.u32 $1, $0, $7, 16;\n\t"
            "bfe.u32 $2, $0, $8, 16;\n\t"
            "bfe.u32 $3, $0, $9, 16;\n\t"
            "and.b32 $0, $0, 0xffff;\n\t"
            "mul.lo.u32 $0, $0, 0x009e3779;\n\t"
            "mul.lo.u32 $1, $1, 0x009e3779;\n\t"
            "mul.lo.u32 $2, $2, 0x009e3779;\n\t"
            "mul.lo.u32 $3, $3, 0x009e3779;\n\t"
            "dp4a.s32.u32 $0, 0x01010101, $0, -510;\n\t"
            "dp4a.s32.u32 $1, 0x01010101, $1, -510;\n\t"
            "dp4a.s32.u32 $2, 0x01010101, $2, -510;\n\t"
            "dp4a.s32.u32 $3, 0x01010101, $3, -510;"
        ),
        constraints="=&r,=&r,=&r,=&r,r,r,r,r,r,r",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, d2_b, d3_b],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )
