"""Pure-Triton UINT8-by-INT8 dot device primitives lowered by :mod:`mixed_int8`."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _mark_uint8_int8_dot(value):
    # This deliberately invalid PTX mnemonic makes a missing compiler hook fail during
    # assembly instead of silently executing a signed dot. The LLVM-stage rewrite removes it.
    return tl.inline_asm_elementwise(
        asm="piper_attention_u8s8_dot_marker $0, $1;",
        constraints="=r,r",
        args=[value],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def uint8_int8_dot(lhs, rhs):
    """Emit a marked UINT8-by-INT8 dot with INT32 accumulation.

    External accumulators are intentionally unsupported: the LLVM marker traces
    Triton's tied MMA accumulator chain backward, so accepting an independent dot
    result could incorrectly rewrite that producer as mixed-sign arithmetic.
    """
    tl.static_assert(lhs.dtype == tl.uint8, "uint8_int8_dot requires a UINT8 lhs")
    tl.static_assert(rhs.dtype == tl.int8, "uint8_int8_dot requires an INT8 rhs")
    lhs_bits = lhs.to(tl.int8)
    result = tl.dot(lhs_bits, rhs, out_dtype=tl.int32)
    return _mark_uint8_int8_dot(result)


__all__ = ["uint8_int8_dot"]
