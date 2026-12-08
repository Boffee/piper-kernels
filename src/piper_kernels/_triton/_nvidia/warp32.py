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


@triton.jit
def pack4_i8_u32_nvidia(v0, v1, v2, v3, inv_scale):
    """Scale, saturate to ``[-128, 127]``, round-to-nearest-even, and pack 4 INT8s into u32."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .f32 f0, f1, f2, f3;
            .reg .s32 i0, i1, i2, i3;
            .reg .u32 lo, hi;
            mul.f32 f0, $1, $5; mul.f32 f1, $2, $5; mul.f32 f2, $3, $5; mul.f32 f3, $4, $5;
            max.f32 f0, f0, -128.0; min.f32 f0, f0, 127.0;
            max.f32 f1, f1, -128.0; min.f32 f1, f1, 127.0;
            max.f32 f2, f2, -128.0; min.f32 f2, f2, 127.0;
            max.f32 f3, f3, -128.0; min.f32 f3, f3, 127.0;
            cvt.rni.s32.f32 i0, f0; cvt.rni.s32.f32 i1, f1;
            cvt.rni.s32.f32 i2, f2; cvt.rni.s32.f32 i3, f3;
            prmt.b32 lo, i0, i1, 0x0040; prmt.b32 hi, i2, i3, 0x0040;
            prmt.b32 $0, lo, hi, 0x5410;
        }
        """,
        "=r,f,f,f,f,f",
        [v0, v1, v2, v3, inv_scale],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def dp4a_s32_nvidia(a_u32, b_u32, acc_i32):
    """Accumulate signed 4xINT8 dot product via NVIDIA ``dp4a.s32.s32``."""
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a_u32, b_u32, acc_i32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = ["dp4a_s32_nvidia", "pack4_i8_u32_nvidia", "shfl_bfly4_f32"]
