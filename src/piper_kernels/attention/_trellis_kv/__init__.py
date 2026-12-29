"""Uncentered paged & block-sparse Trellis V=1 L=11 KV pool, kernels, and operators.

Module map:
- ``_pool.py``: ``TrellisKVPagePool`` container, storage specs, and target capability checks.
- ``ops.py``: public ``freeze_trellis_kv_pages_`` / ``trellis_attention`` entrypoints
  and ``torch.library.custom_op`` registrations.
- ``validation.py``: pure-Python boundary validation for freeze and attention operators.
- ``dispatch.py``: shared vendor-neutral host orchestration (windows, empty-input fast path,
  output allocation) and NVIDIA/AMD backend routing.
- ``_launch.py``: shared mechanical Triton kernel launchers and scratch/route descriptors for
  page encoding, query prep, frozen KV, sparse union, live tail, and Split-KV reduction.
- ``contracts.py``: 1-shot backend plan and input contracts plus shared codebook constants.
- ``_planning.py``: shared Triton-free pure integer geometry and stage preparation.
- ``_overlap.py``: alignment and slot-strided layout guards shared with ``_pool.py`` and
  ``validation.py``.
- ``kernels/``: pure GPU shared Triton and Gluon compute kernels (RHT pack, query prep,
  live tail, Split-KV reduce, sparse union helpers).
- ``reference.py``: PyTorch reference encoder and paged/sparse attention oracle.
- ``_nvidia/``: NVIDIA CUDA 4-role backend (``tuning.py`` + ``tuning.json``, ``backend.py``,
  ``launch.py``, ``kernels/``).
- ``_amd/``: AMD gfx1200/gfx1201 4-role backend (``tuning.py`` + ``tuning.json``, ``backend.py``,
  ``launch.py``, ``kernels/``).
"""

from __future__ import annotations

from ._pool import (
    TRELLIS_KV_DEFAULT_PAGE_TOKENS,
    TRELLIS_KV_STATE_BITS,
    TRELLIS_KV_SUPPORTED_BLOCK_TOKENS,
    TrellisKVPagePool,
    trellis_kv_storage_specs,
)
from .ops import freeze_trellis_kv_pages_, trellis_attention

__all__ = [
    "TRELLIS_KV_DEFAULT_PAGE_TOKENS",
    "TRELLIS_KV_STATE_BITS",
    "TRELLIS_KV_SUPPORTED_BLOCK_TOKENS",
    "TrellisKVPagePool",
    "freeze_trellis_kv_pages_",
    "trellis_attention",
    "trellis_kv_storage_specs",
]
