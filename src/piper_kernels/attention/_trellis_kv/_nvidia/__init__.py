"""NVIDIA SM8x/SM12x Gluon backend for paged and 4-token sparse Trellis KV caches.

Module map:
- ``policy.py``: target eligibility, Viterbi/decode schedules, and wave-aligned Split-KV sizing.
- ``isa.py``: PTX inline-asm wrappers (tensor-core MMAs, cache-streaming burst loads, shuffles).
- ``encoder.py``: native ``f16x2`` Viterbi forward kernel and encoder plan builder.
- ``attention_helpers.py``: shared Gluon device helpers (token resolution, windows, softmax, PV).
- ``decode_kernel.py``: MODE 0 (low-M decode) Split-N / Split-D Gluon attention kernel.
- ``prefill_helpers.py``: shared MODE 1 (64-token) KV staging, QK, softmax, and PV Gluon helpers.
- ``prefill_kernel.py``: MODE 1 (cooperative prefill / MTP) Gluon attention kernel.
- ``prefill_ws_kernel.py``: SM12x warp-specialized ping-pong MODE 1 Gluon attention kernel.
- ``sparse_union.py``: SM80+ lock-free SMEM hash-table sparse block union Gluon kernel.
- ``attention.py``: NVIDIA attention plan builder, stage configuration, and stage-1 reduce.
- ``backend.py``: single NVIDIA front door imported by shared ``dispatch.py``.
"""

from . import attention, backend, encoder, policy, sparse_union
from .attention import plan_attention_nvidia
from .backend import BACKEND
from .encoder import plan_encoder_nvidia

__all__ = [
    "BACKEND",
    "attention",
    "backend",
    "encoder",
    "plan_attention_nvidia",
    "plan_encoder_nvidia",
    "policy",
    "sparse_union",
]
