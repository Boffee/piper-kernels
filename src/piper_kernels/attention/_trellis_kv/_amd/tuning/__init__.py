"""Triton-free per-architecture tuning tables for AMD gfx1200/gfx1201 Trellis KV kernels.

Module map:
- ``_common.py``: AMD kernel configs, reduce selector, and WGP wave-aligned Split-KV math.
- ``gfx1200.py``: Navi 44 (RX 9060 XT) complete tuning table.
- ``gfx1201.py``: Navi 48 (RX 9070 / RX 9070 XT) complete tuning table.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from types import MappingProxyType

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget

from . import gfx1200, gfx1201
from ._common import (
    AMD_SPARSE_UNION_HASH_CAP,
    AMD_SPARSE_UNION_HASH_MAX_DUPS,
    AMD_SPARSE_UNION_HASH_MAX_UCAP,
    AMD_SPARSE_UNION_HASH_WARPS,
    AmdArchTuning,
    DecodeM0Config,
    EncoderTuning,
    FrozenConfig,
    FrozenTuning,
    PrefillM1Config,
    QuantTuning,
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
    match_reduce_rule,
    match_rule,
    match_sparse_union,
    select_split_k,
)

_ARCH_TUNING: Mapping[str, AmdArchTuning] = MappingProxyType(
    {
        "gfx1200": gfx1200.TUNING,
        "gfx1201": gfx1201.TUNING,
    }
)


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` supports native AMD gfx1200/gfx1201 Trellis KV kernels."""
    return sys.platform in ("linux", "win32") and target.is_hip_architecture(*GFX120X_ARCHITECTURES)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning:
    """Resolve the self-contained tuning table for an AMD gfx1200/gfx1201 target."""
    if target.is_hip_architecture("gfx1200"):
        return _ARCH_TUNING["gfx1200"]
    return _ARCH_TUNING["gfx1201"]


__all__ = [
    "AMD_SPARSE_UNION_HASH_CAP",
    "AMD_SPARSE_UNION_HASH_MAX_DUPS",
    "AMD_SPARSE_UNION_HASH_MAX_UCAP",
    "AMD_SPARSE_UNION_HASH_WARPS",
    "AmdArchTuning",
    "DecodeM0Config",
    "EncoderTuning",
    "FrozenConfig",
    "FrozenTuning",
    "PrefillM1Config",
    "QuantTuning",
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
    "gfx1200",
    "gfx1201",
    "match_reduce_rule",
    "match_rule",
    "match_sparse_union",
    "resolve_arch_tuning",
    "select_split_k",
    "supports_target",
]
