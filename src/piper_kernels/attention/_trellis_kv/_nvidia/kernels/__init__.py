"""Pure NVIDIA SM8x/SM12x Gluon GPU compute kernels for Trellis V=1 L=11 KV attention.

All modules in this package are pure GPU compute/ISA primitives with zero imports from ``tuning/``.
"""

from __future__ import annotations

from . import (
    attention_helpers,
    decode,
    encoder,
    isa,
    prefill,
    prefill_helpers,
    prefill_ws,
    sparse_union,
)
from .decode import trellis_decode_m0_nvidia_kernel
from .encoder import v1_viterbi_encode_paged_nvidia_kernel
from .prefill import trellis_prefill_m1_nvidia_kernel
from .prefill_ws import trellis_prefill_m1_ws_sm12x_nvidia_kernel
from .sparse_union import build_sparse_union_hash_nvidia_kernel

__all__ = [
    "attention_helpers",
    "build_sparse_union_hash_nvidia_kernel",
    "decode",
    "encoder",
    "isa",
    "prefill",
    "prefill_helpers",
    "prefill_ws",
    "sparse_union",
    "trellis_decode_m0_nvidia_kernel",
    "trellis_prefill_m1_nvidia_kernel",
    "trellis_prefill_m1_ws_sm12x_nvidia_kernel",
    "v1_viterbi_encode_paged_nvidia_kernel",
]
