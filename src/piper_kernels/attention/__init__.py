"""Dense, KV-decode, sparse, and fused projected attention operators."""

from __future__ import annotations

from ._ops import ProjectedAttentionBackend, projected_attention
from ._piper._lse_merge import merge_attention_lse
from ._piper.dispatch import piper_attention
from ._qkv_prepare import prepare_attention_qkv
from ._sparse_indexer import (
    SparseIndexerKeyCache,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)
from ._sparse_piper._contracts import SparseRouting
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
    "SparseIndexerKeyCache",
    "SparsePiperAttention",
    "SparseRouting",
    "TrellisKVPagePool",
    "freeze_trellis_kv_pages_",
    "merge_attention_lse",
    "piper_attention",
    "prepare_attention_qkv",
    "projected_attention",
    "sparse_indexer_topk",
    "sparse_piper_coarse_residual",
    "trellis_attention_decode",
    "trellis_kv_storage_specs",
    "update_sparse_indexer_keys_",
]
