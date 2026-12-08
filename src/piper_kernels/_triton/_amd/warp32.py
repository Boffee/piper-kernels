"""AMD RDNA4 wave32 ``ds_bpermute_b32`` ISA primitive and grid helper."""

# Triton's inline-asm helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def bperm_bfly4_f32(v0, v1, v2, v3, lane, xor_mask: tl.constexpr):
    """Butterfly-permute 4 FP32 registers across ``lane ^ xor_mask`` within a wave32."""
    addr = (lane ^ xor_mask) << 2
    return tl.inline_asm_elementwise(
        asm=(
            "ds_bpermute_b32 $0, $8, $4;\n\t"
            "ds_bpermute_b32 $1, $8, $5;\n\t"
            "ds_bpermute_b32 $2, $8, $6;\n\t"
            "ds_bpermute_b32 $3, $8, $7;\n\t"
            "s_wait_dscnt 0x0;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[v0, v1, v2, v3, addr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


def rdna4_wave32_grid_x(rows: int | torch.SymInt, num_warps: int) -> int | torch.SymInt:
    """Dodge gfx1201 exact multiples of 2048 waves with a branchless SymInt-safe grid."""
    step = 2048 // num_warps
    return rows + (step - 1 - (rows % step)) // (step - 1)


@triton.jit
def pack4_i8_u32_amd(v0, v1, v2, v3, inv_scale):
    """Scale, round-nearest-even, saturate to ``[-128, 127]``, and pack 4 INT8s into u32."""
    i0 = tl.clamp(libdevice.rint(v0 * inv_scale), -128.0, 127.0).to(tl.int32)
    i1 = tl.clamp(libdevice.rint(v1 * inv_scale), -128.0, 127.0).to(tl.int32)
    i2 = tl.clamp(libdevice.rint(v2 * inv_scale), -128.0, 127.0).to(tl.int32)
    i3 = tl.clamp(libdevice.rint(v3 * inv_scale), -128.0, 127.0).to(tl.int32)
    packed, _ = tl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000400;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000400;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[i0, i1, i2, i3],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@triton.jit
def dot4_i8_s32_amd(a_u32, b_u32, acc_i32):
    """Accumulate signed 4xINT8 dot product via RDNA4 ``v_dot4_i32_i8``."""
    return tl.inline_asm_elementwise(
        asm="v_dot4_i32_i8 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[a_u32, b_u32, acc_i32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


__all__ = ["bperm_bfly4_f32", "dot4_i8_s32_amd", "pack4_i8_u32_amd", "rdna4_wave32_grid_x"]
