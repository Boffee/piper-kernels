"""Dense, KV-decode, sparse, and fused projected attention operators."""

from __future__ import annotations

from ._ops import ProjectedAttentionBackend, projected_attention
from ._piper._lse_merge import merge_attention_lse
from ._piper.dispatch import piper_attention
from ._sparse_piper.coarse import sparse_piper_coarse_residual
from ._sparse_piper.dispatch import SparsePiperAttention
from ._trellis_kv import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention_decode,
    trellis_kv_storage_specs,
)

__all__ = [
    "ProjectedAttentionBackend",
    "SparsePiperAttention",
    "TrellisKVPagePool",
    "freeze_trellis_kv_pages_",
    "merge_attention_lse",
    "piper_attention",
    "projected_attention",
    "sparse_piper_coarse_residual",
    "trellis_attention_decode",
    "trellis_kv_storage_specs",
]
