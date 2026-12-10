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
from .decode import _trellis_decode_m0_nvidia_kernel
from .encoder import _v1_viterbi_encode_paged_nvidia_kernel, launch_viterbi_encode_nvidia
from .prefill import _trellis_prefill_m1_nvidia_kernel
from .prefill_ws import _trellis_prefill_m1_ws_sm12x_nvidia_kernel
from .sparse_union import _build_sparse_union_hash_nvidia_kernel

__all__ = [
    "_build_sparse_union_hash_nvidia_kernel",
    "_trellis_decode_m0_nvidia_kernel",
    "_trellis_prefill_m1_nvidia_kernel",
    "_trellis_prefill_m1_ws_sm12x_nvidia_kernel",
    "_v1_viterbi_encode_paged_nvidia_kernel",
    "attention_helpers",
    "decode",
    "encoder",
    "isa",
    "launch_viterbi_encode_nvidia",
    "prefill",
    "prefill_helpers",
    "prefill_ws",
    "sparse_union",
]
