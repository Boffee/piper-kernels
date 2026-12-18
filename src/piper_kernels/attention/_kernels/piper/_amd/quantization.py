"""Shared AMD RDNA4 Gluon quantization constants and Hadamard sign mask for Piper."""

# Gluon constexpr layouts and device helpers are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    SIGNED_HADAMARD_MASK,
)

TILE_ROWS = 64

GL_TILE_ROWS = gl.constexpr(TILE_ROWS)
GL_TILE_ROWS_F32 = gl.constexpr(float(TILE_ROWS))
_GL_HADAMARD_W0 = gl.constexpr(SIGNED_HADAMARD_MASK[0])
_GL_HADAMARD_W1 = gl.constexpr(SIGNED_HADAMARD_MASK[1])
_GL_HADAMARD_W2 = gl.constexpr(SIGNED_HADAMARD_MASK[2])
_GL_HADAMARD_W3 = gl.constexpr(SIGNED_HADAMARD_MASK[3])
_GL_HADAMARD_W4 = gl.constexpr(SIGNED_HADAMARD_MASK[4])
_GL_HADAMARD_W5 = gl.constexpr(SIGNED_HADAMARD_MASK[5])
_GL_HADAMARD_W6 = gl.constexpr(SIGNED_HADAMARD_MASK[6])
_GL_HADAMARD_W7 = gl.constexpr(SIGNED_HADAMARD_MASK[7])
GL_LOG2_E = gl.constexpr(1.4426950408889634)
GL_VALUE_MEAN_SCALE_FLOOR = gl.constexpr(2.0**-80)
GL_P_UINT8_RANGE = gl.constexpr(255.0)
GL_D256_NORM = gl.constexpr(0.0625)
GL_D128_NORM = gl.constexpr(0.08838834764831845)
GL_D64_NORM = gl.constexpr(0.125)

VALUE_STORE_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0]))


@gluon.jit
def compute_hadamard_signs(column_offsets, head_dim: gl.constexpr = 128):
    """Return ``+1.0``/``-1.0`` signs for ``column_offsets`` in ``[0, head_dim)``."""
    word_group = column_offsets // 32
    words = gl.where(
        word_group == 0,
        _GL_HADAMARD_W0,
        gl.where(
            word_group == 1,
            _GL_HADAMARD_W1,
            gl.where(word_group == 2, _GL_HADAMARD_W2, _GL_HADAMARD_W3),
        ),
    )
    if head_dim == 256:
        words_hi = gl.where(
            word_group == 4,
            _GL_HADAMARD_W4,
            gl.where(
                word_group == 5,
                _GL_HADAMARD_W5,
                gl.where(word_group == 6, _GL_HADAMARD_W6, _GL_HADAMARD_W7),
            ),
        )
        words = gl.where(word_group < 4, words, words_hi)
    words = words.to(gl.uint32)
    return gl.where(((words >> (column_offsets % 32).to(gl.uint32)) & 1) != 0, 1.0, -1.0)


__all__ = [
    "GL_D64_NORM",
    "GL_D128_NORM",
    "GL_D256_NORM",
    "GL_LOG2_E",
    "GL_P_UINT8_RANGE",
    "GL_TILE_ROWS",
    "GL_TILE_ROWS_F32",
    "GL_VALUE_MEAN_SCALE_FLOOR",
    "TILE_ROWS",
    "VALUE_STORE_LAYOUT",
    "compute_hadamard_signs",
]
