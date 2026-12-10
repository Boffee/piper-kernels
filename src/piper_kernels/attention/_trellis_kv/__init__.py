"""Uncentered paged & 4-token sparse Trellis V=1 L=11 KV pool, kernels, and operators.

Module map:
- ``_pool.py``: ``TrellisKVPagePool`` container, storage specs, and target capability checks.
- ``_ops.py``: public ``freeze_trellis_kv_pages_`` / ``trellis_attention_decode`` entrypoints,
  validation, and custom_op registrations.
- ``dispatch.py``: shared vendor-neutral host orchestration (chunking, scratch buffers, windows,
  live tail, Split-KV reduction) and NVIDIA/AMD backend routing.
- ``contracts.py``: 1-shot backend plan and input contracts plus shared codebook constants.
- ``_planning.py``: shared Triton-free pure integer geometry and stage preparation.
- ``_tuning.py``: shared Triton-free rule types, matchers, and physical sparse-union clamps.
- ``_overlap.py``: aliasing / storage-overlap guards shared with ``_ops.py``.
- ``triton.py``: vendor-neutral Triton helpers (RHT pack, query prep, live tail, Split-KV reduce).
- ``reference.py``: PyTorch reference encoder and paged/sparse attention oracle.
- ``_nvidia/``: NVIDIA SM8x/SM12x 4-role backend (``tuning.py`` + ``tuning.json``, ``backend.py``,
  ``launch.py``, ``kernels/``).
- ``_amd/``: AMD gfx1200/gfx1201 4-role backend (``tuning.py`` + ``tuning.json``, ``backend.py``,
  ``launch.py``, ``kernels/``).
"""

from __future__ import annotations

from ._ops import freeze_trellis_kv_pages_, trellis_attention_decode
from ._pool import (
    TRELLIS_KV_DEFAULT_PAGE_TOKENS,
    TRELLIS_KV_SPARSE_BLOCK_TOKENS,
    TRELLIS_KV_STATE_BITS,
    TrellisKVPagePool,
    trellis_kv_storage_specs,
)

__all__ = [
    "TRELLIS_KV_DEFAULT_PAGE_TOKENS",
    "TRELLIS_KV_SPARSE_BLOCK_TOKENS",
    "TRELLIS_KV_STATE_BITS",
    "TrellisKVPagePool",
    "freeze_trellis_kv_pages_",
    "trellis_attention_decode",
    "trellis_kv_storage_specs",
]
