"""Dense, KV-decode, sparse, and fused projected attention operators."""

from __future__ import annotations

from ._ops import ProjectedAttentionBackend, projected_attention
from ._piper.dispatch import piper_attention
from ._piper.kv_cache import (
    PiperKVChunkPool,
    freeze_kv_chunks_,
    kv_chunk_storage_specs,
    merge_attention_lse,
    piper_attention_decode,
)
from ._sparse_piper.coarse import sparse_piper_coarse_residual
from ._sparse_piper.dispatch import SparsePiperAttention
from ._trellis_kv import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention_decode,
    trellis_kv_storage_specs,
)

__all__ = [
    "PiperKVChunkPool",
    "ProjectedAttentionBackend",
    "SparsePiperAttention",
    "TrellisKVPagePool",
    "freeze_kv_chunks_",
    "freeze_trellis_kv_pages_",
    "kv_chunk_storage_specs",
    "merge_attention_lse",
    "piper_attention",
    "piper_attention_decode",
    "projected_attention",
    "sparse_piper_coarse_residual",
    "trellis_attention_decode",
    "trellis_kv_storage_specs",
]
