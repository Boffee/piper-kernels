"""Dense, KV-decode, sparse, and fused projected attention operators."""

from __future__ import annotations

from ._lse_merge import merge_attention_lse
from ._piper import (
    SparsePiperConfig,
    SparseRouting,
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from ._projected import AttentionStream, joint_projected_attention, projected_attention
from ._qkv_prepare import prepare_attention_qkv
from ._ring_kv import ring_kv_attention
from ._sparse_indexer import (
    SparseIndexerKeyCache,
    sparse_indexer_storage_specs,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)
from ._trellis_kv import (
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    trellis_attention,
    trellis_kv_storage_specs,
)

__all__ = [
    "AttentionStream",
    "SparseIndexerKeyCache",
    "SparsePiperConfig",
    "SparseRouting",
    "TrellisKVPagePool",
    "freeze_trellis_kv_pages_",
    "joint_projected_attention",
    "merge_attention_lse",
    "piper_attention",
    "prepare_attention_qkv",
    "projected_attention",
    "ring_kv_attention",
    "sparse_indexer_storage_specs",
    "sparse_indexer_topk",
    "sparse_piper_attention",
    "sparse_piper_coarse_residual",
    "trellis_attention",
    "trellis_kv_storage_specs",
    "update_sparse_indexer_keys_",
]
