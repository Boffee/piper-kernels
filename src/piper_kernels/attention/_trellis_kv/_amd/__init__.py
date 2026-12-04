"""AMD RDNA4 (gfx1200/gfx1201) Trellis V=1 L=11 uncentered paged & sparse KV backend.

Module map:
- ``policy.py``: Triton-free RDNA4 target support and decode/Split-KV schedule selection.
- ``encoder.py``: RDNA4 Viterbi forward Gluon kernel and encoder plan builder.
- ``attention.py``: RDNA4 paged/sparse Gluon attention kernel and attention plan builder.
- ``sparse_union.py``: RDNA4 lock-free LDS hash-table sparse block union Gluon kernel.
"""

from __future__ import annotations

from . import attention, encoder, policy, sparse_union
from .attention import plan_attention_rdna4
from .encoder import plan_encoder_rdna4

__all__ = [
    "attention",
    "encoder",
    "plan_attention_rdna4",
    "plan_encoder_rdna4",
    "policy",
    "sparse_union",
]
