"""NVIDIA SM8x/SM12x V2 autotuning stages for ``ring_kv_attention``."""

from __future__ import annotations

from piper_kernels.attention._ring_kv._nvidia import backend as nv_backend
from piper_kernels.attention._ring_kv._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

ATTN_D64, ATTN_D128, ATTN_D256, REDUCE = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = ["ATTN_D64", "ATTN_D128", "ATTN_D256", "REDUCE"]
