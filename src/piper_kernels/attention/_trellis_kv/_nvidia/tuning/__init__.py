"""Triton-free per-architecture tuning tables for NVIDIA SM8x/SM12x Trellis KV kernels.

Module map:
- ``_common.py``: NVIDIA kernel configs, encoder matcher, and wave-aligned Split-KV math.
- ``sm80.py``: Ampere datacenter (A100) complete tuning table.
- ``sm86.py``: Ampere consumer / default SM8x (RTX 3090) complete tuning table.
- ``sm89.py``: Ada Lovelace (RTX 4090) complete tuning table.
- ``sm120.py``: Blackwell consumer (RTX 5090) complete tuning table.
- ``sm121.py``: Blackwell GB10 (DGX Spark) complete tuning table.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from piper_kernels._triton.targets import AcceleratorTarget

from . import sm80, sm86, sm89, sm120, sm121
from ._common import (
    NVIDIA_SPARSE_UNION_HASH_CAP_32K,
    NVIDIA_SPARSE_UNION_HASH_CAP_64K,
    NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    NVIDIA_SPARSE_UNION_HASH_WARPS,
    DecodeM0Config,
    EncoderConfig,
    EncoderRule,
    EncoderTuning,
    FrozenConfig,
    FrozenTuning,
    NvidiaArchTuning,
    PrefillM1Config,
    PrefillM1WSConfig,
    ReduceConfig,
    ReduceRule,
    ReduceTuning,
    Rule,
    SparseUnionBitonicConfig,
    SparseUnionConfig,
    SparseUnionHashConfig,
    SparseUnionRule,
    SparseUnionSharedConfig,
    SparseUnionTuning,
    TailConfig,
    TailTuning,
    clamp_sparse_union,
    match_encoder_rule,
    match_reduce_rule,
    match_rule,
    match_sparse_union,
    match_throughput_encoder,
    select_split_k,
    smem_bytes_for_1pair_bp,
)

_ARCH_TUNING: Mapping[str, NvidiaArchTuning] = MappingProxyType(
    {
        "sm80": sm80.TUNING,
        "sm86": sm86.TUNING,
        "sm89": sm89.TUNING,
        "sm120": sm120.TUNING,
        "sm121": sm121.TUNING,
    }
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native NVIDIA SM8x/SM12x Trellis KV kernels."""
    return target.supports_uint8_int8_mma


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning:
    """Resolve the self-contained tuning table for an NVIDIA SM8x/SM12x target."""
    if target.is_cuda_capability(12, 1):
        return _ARCH_TUNING["sm121"]
    if target.is_sm12x:
        return _ARCH_TUNING["sm120"]
    if target.is_cuda_capability(8, 9):
        return _ARCH_TUNING["sm89"]
    if target.is_cuda_capability(8, 0):
        return _ARCH_TUNING["sm80"]
    return _ARCH_TUNING["sm86"]


__all__ = [
    "NVIDIA_SPARSE_UNION_HASH_CAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_CAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_DUPS",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K",
    "NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K",
    "NVIDIA_SPARSE_UNION_HASH_WARPS",
    "DecodeM0Config",
    "EncoderConfig",
    "EncoderRule",
    "EncoderTuning",
    "FrozenConfig",
    "FrozenTuning",
    "NvidiaArchTuning",
    "PrefillM1Config",
    "PrefillM1WSConfig",
    "ReduceConfig",
    "ReduceRule",
    "ReduceTuning",
    "Rule",
    "SparseUnionBitonicConfig",
    "SparseUnionConfig",
    "SparseUnionHashConfig",
    "SparseUnionRule",
    "SparseUnionSharedConfig",
    "SparseUnionTuning",
    "TailConfig",
    "TailTuning",
    "clamp_sparse_union",
    "match_encoder_rule",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "match_throughput_encoder",
    "resolve_arch_tuning",
    "select_split_k",
    "sm80",
    "sm86",
    "sm89",
    "sm120",
    "sm121",
    "smem_bytes_for_1pair_bp",
    "supports_target",
]
