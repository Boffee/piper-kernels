"""Reusable PyTorch inference operators and optimized kernels."""

from __future__ import annotations

from .attention import projected_attention
from .attention.piper_attention import (
    PiperKVChunkPool,
    freeze_kv_chunks_,
    kv_chunk_storage_specs,
    merge_attention_lse,
    piper_attention,
    piper_attention_decode,
)
from .attention.sparse_piper_attention import (
    SparsePiperAttention,
    apply_coarse_attention_residual,
    coarse_attention,
    coarse_attention_residual,
    mean_pool_block_values,
    sparse_piper_coarse_residual,
)
from .recurrent import causal_conv1d, gated_delta_net, rms_norm, softplus_decay_gates

__all__ = [
    "PiperKVChunkPool",
    "SparsePiperAttention",
    "apply_coarse_attention_residual",
    "causal_conv1d",
    "coarse_attention",
    "coarse_attention_residual",
    "freeze_kv_chunks_",
    "gated_delta_net",
    "kv_chunk_storage_specs",
    "mean_pool_block_values",
    "merge_attention_lse",
    "piper_attention",
    "piper_attention_decode",
    "projected_attention",
    "rms_norm",
    "softplus_decay_gates",
    "sparse_piper_coarse_residual",
]
