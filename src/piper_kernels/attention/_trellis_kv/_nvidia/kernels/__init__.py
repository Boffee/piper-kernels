"""Pure NVIDIA CUDA Gluon GPU compute kernels for Trellis V=1 L=11 KV attention.

All modules in this package are pure GPU compute/ISA primitives with zero imports from ``tuning/``.
"""

from __future__ import annotations

from .decode import trellis_kv_decode_m0_nvidia_kernel
from .encoder import trellis_kv_viterbi_encode_paged_nvidia_kernel
from .prefill import trellis_kv_prefill_m1_nvidia_kernel
from .prefill_ws import trellis_kv_prefill_m1_ws_nvidia_kernel
from .sparse_union import trellis_kv_sparse_union_hash_nvidia_kernel

__all__ = [
    "trellis_kv_decode_m0_nvidia_kernel",
    "trellis_kv_prefill_m1_nvidia_kernel",
    "trellis_kv_prefill_m1_ws_nvidia_kernel",
    "trellis_kv_sparse_union_hash_nvidia_kernel",
    "trellis_kv_viterbi_encode_paged_nvidia_kernel",
]
