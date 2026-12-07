"""AMD RDNA4 wave32 ``ds_bpermute_b32`` ISA primitive and grid helper."""

# Triton's inline-asm helpers lack complete type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import torch
import triton
import triton.language as tl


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


__all__ = ["bperm_bfly4_f32", "rdna4_wave32_grid_x"]
