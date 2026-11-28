"""AMD GCN byte-sum and bitfield ISA primitives for little-endian Trellis decoding."""

# Triton's JIT decorator and inline GCN intrinsic signatures are not fully typed.
# pyright: reportArgumentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from .._layout import CODE_OFFSET, LCG_INCREMENT, LCG_MULTIPLIER

if LCG_INCREMENT != 0 or LCG_MULTIPLIER != 0x009E3779 or CODE_OFFSET != 510:
    raise AssertionError(
        f"AMD u24/sad_u8 ISA hardcodes A=0x009E3779, B=0, offset=510; "
        f"got A={LCG_MULTIPLIER:#x}, B={LCG_INCREMENT}, offset={CODE_OFFSET}"
    )

_NEG_CODE_OFFSET = tl.constexpr(-CODE_OFFSET)


@triton.jit
def u24_sad_lcg_numerator_i32(state: tl.tensor) -> tl.tensor:
    """Compute signed u24 LCG byte-sum numerator via ``v_mul_u32_u24`` + ``v_sad_u8``."""
    offset = tl.full(state.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm="v_mul_u32_u24 $0, 0x9e3779, $1;\n\tv_sad_u8 $0, $0, 0, $2;",
        constraints="=&v,v,v",
        args=[state.to(tl.uint32), offset],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def packed32_u24_sad_4_numerators_i32(
    w0: tl.tensor,
    w1: tl.tensor,
    rel0: tl.tensor,
    d1: tl.tensor,
    d2: tl.tensor,
    d3: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Extract 4 consecutive 16-bit states from ``w0, w1`` and decode u24 numerators.

    Requires ``d3 = sb3 - sb0 <= 16``, which holds whenever ``block_bits <= 5 * block_size``.
    """
    zero_u = tl.zeros(w0.shape, dtype=tl.uint32)
    rel0_b = rel0.to(tl.uint32) + zero_u
    d1_b = d1.to(tl.uint32) + zero_u
    d2_b = d2.to(tl.uint32) + zero_u
    d3_b = d3.to(tl.uint32) + zero_u
    offset = tl.full(w0.shape, _NEG_CODE_OFFSET, tl.int32)
    return tl.inline_asm_elementwise(
        asm=(
            "v_alignbit_b32 $0, $5, $4, $6;\n\t"
            "v_bfe_u32 $1, $0, $7, 16;\n\t"
            "v_bfe_u32 $2, $0, $8, 16;\n\t"
            "v_bfe_u32 $3, $0, $9, 16;\n\t"
            "v_and_b32 $0, 0xffff, $0;\n\t"
            "v_mul_u32_u24 $0, 0x9e3779, $0;\n\t"
            "v_mul_u32_u24 $1, 0x9e3779, $1;\n\t"
            "v_mul_u32_u24 $2, 0x9e3779, $2;\n\t"
            "v_mul_u32_u24 $3, 0x9e3779, $3;\n\t"
            "v_sad_u8 $0, $0, 0, $10;\n\t"
            "v_sad_u8 $1, $1, 0, $10;\n\t"
            "v_sad_u8 $2, $2, 0, $10;\n\t"
            "v_sad_u8 $3, $3, 0, $10;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v",
        args=[w0.to(tl.uint32), w1.to(tl.uint32), rel0_b, d1_b, d2_b, d3_b, offset],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )
