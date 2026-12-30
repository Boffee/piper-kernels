"""AMD RDNA4 V2 autotuning stages for ``ring_kv_attention``."""

from __future__ import annotations

from piper_kernels.attention._ring_kv._amd import backend as amd_backend
from piper_kernels.attention._ring_kv._amd import tuning as amd_tuning

from ._harness import register_shared_stages

ATTN_D64, ATTN_D128, ATTN_D256, REDUCE = register_shared_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
)

__all__ = ["ATTN_D64", "ATTN_D128", "ATTN_D256", "REDUCE"]
