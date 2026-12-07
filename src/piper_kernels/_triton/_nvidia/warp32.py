"""NVIDIA SM80+ warp32 ``shfl.sync.bfly.b32`` ISA primitive."""

# Triton's inline-asm helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def shfl_bfly4_f32(v0, v1, v2, v3, xor_mask: tl.constexpr):
    """Butterfly-shuffle 4 FP32 registers across ``lane ^ xor_mask`` within a 32-lane warp."""
    return tl.inline_asm_elementwise(
        asm=(
            f"shfl.sync.bfly.b32 $0, $4, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $1, $5, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $2, $6, {xor_mask}, 0x1f, 0xffffffff;\n\t"
            f"shfl.sync.bfly.b32 $3, $7, {xor_mask}, 0x1f, 0xffffffff;"
        ),
        constraints="=f,=f,=f,=f,f,f,f,f",
        args=[v0, v1, v2, v3],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


__all__ = ["shfl_bfly4_f32"]
