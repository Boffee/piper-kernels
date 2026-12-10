"""AMD RDNA4 (gfx1200/gfx1201) Trellis V=1 L=11 uncentered paged & sparse KV backend.

Module map:
- ``policy.py``: Triton-free RDNA4 target support and decode/Split-KV/sparse-union schedules.
- ``encoder.py``: RDNA4 fused circular Viterbi + paged traceback Gluon kernel and plan builder.
- ``attention_helpers.py``: Shared RDNA4 Gluon ISA, codebook decode, transpose, and VOPD helpers.
- ``decode_kernel.py``: RDNA4 MODE 0 (Split-N 4-warp) decode/MTP/overflow-fallback kernel.
- ``prefill_kernel.py``: RDNA4 MODE 1 (cooperative multi-warp) prefill kernel.
- ``sparse_union.py``: RDNA4 lock-free LDS hash-table sparse block union Gluon kernel.
- ``attention.py``: RDNA4 attention plan builder and stage configuration.
- ``backend.py``: single RDNA4 front door imported by shared ``dispatch.py``.
"""

from __future__ import annotations

from . import attention, backend, decode_kernel, encoder, policy, prefill_kernel, sparse_union
from .attention import plan_attention_rdna4
from .backend import BACKEND
from .encoder import plan_encoder_rdna4

__all__ = [
    "BACKEND",
    "attention",
    "backend",
    "decode_kernel",
    "encoder",
    "plan_attention_rdna4",
    "plan_encoder_rdna4",
    "policy",
    "prefill_kernel",
    "sparse_union",
]
