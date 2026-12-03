"""AMD RDNA4 (gfx1200/gfx1201) Trellis V=1 L=11 uncentered paged & sparse KV kernels."""

from __future__ import annotations

from .attention import run_trellis_kv_attention_rdna4
from .encoder import freeze_trellis_kv_pages_rdna4

__all__ = [
    "freeze_trellis_kv_pages_rdna4",
    "run_trellis_kv_attention_rdna4",
]
