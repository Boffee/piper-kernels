"""Pure AMD gfx1200/gfx1201 Gluon GPU compute kernels for Trellis V=1 L=11 KV attention.

All modules in this package are pure GPU compute/ISA primitives with zero imports from ``tuning/``.
"""

from __future__ import annotations

from . import attention_helpers, decode, encoder, prefill, sparse_union
from .decode import _trellis_decode_m0_amd_kernel
from .encoder import _v1_viterbi_encode_paged_amd_kernel, launch_viterbi_encode_amd
from .prefill import _trellis_prefill_m1_amd_kernel
from .sparse_union import _build_sparse_union_hash_amd_kernel

__all__ = [
    "_build_sparse_union_hash_amd_kernel",
    "_trellis_decode_m0_amd_kernel",
    "_trellis_prefill_m1_amd_kernel",
    "_v1_viterbi_encode_paged_amd_kernel",
    "attention_helpers",
    "decode",
    "encoder",
    "launch_viterbi_encode_amd",
    "prefill",
    "sparse_union",
]
