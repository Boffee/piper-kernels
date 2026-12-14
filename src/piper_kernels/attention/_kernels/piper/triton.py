"""Shared vendor-neutral Triton primitives for dense and sparse Piper Attention."""

# Triton device-function signatures are not Python runtime values.
# pyright: reportArgumentType=false, reportOperatorIssue=false

import triton


@triton.jit
def pack_amd_wmma_token(token):
    """Exchange token bits 3 and 4 within a K64 tile for RDNA4 WMMA reduction order."""
    return (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)


@triton.jit
def piper_int8_scale(maximum):
    """Map a group's absolute maximum onto symmetric INT8 with ``1e-7`` epsilon."""
    return maximum / 127.0 + 1e-7
