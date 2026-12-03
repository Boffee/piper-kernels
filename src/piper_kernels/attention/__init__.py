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

__all__ = [
    "PiperKVChunkPool",
    "ProjectedAttentionBackend",
    "SparsePiperAttention",
    "freeze_kv_chunks_",
    "kv_chunk_storage_specs",
    "merge_attention_lse",
    "piper_attention",
    "piper_attention_decode",
    "projected_attention",
    "sparse_piper_coarse_residual",
]
