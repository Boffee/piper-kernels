"""Pure AMD gfx1200/gfx1201 Gluon GPU compute kernels for Trellis V=1 L=11 KV attention.

All modules in this package are pure GPU compute/ISA primitives with zero imports from ``tuning/``.
"""

from __future__ import annotations

from . import attention_helpers, decode, encoder, prefill, sparse_union
from .decode import trellis_decode_m0_amd_kernel
from .encoder import v1_viterbi_encode_paged_amd_kernel
from .prefill import trellis_prefill_m1_amd_kernel
from .sparse_union import build_sparse_union_hash_amd_kernel

__all__ = [
    "attention_helpers",
    "build_sparse_union_hash_amd_kernel",
    "decode",
    "encoder",
    "prefill",
    "sparse_union",
    "trellis_decode_m0_amd_kernel",
    "trellis_prefill_m1_amd_kernel",
    "v1_viterbi_encode_paged_amd_kernel",
]
