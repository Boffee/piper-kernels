"""AMD RDNA4 (gfx1200/gfx1201) front door for Trellis V=1 L=11 KV dispatch."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import TrellisKVBackend
from .attention import plan_attention_rdna4
from .encoder import plan_encoder_rdna4
from .policy import select_sparse_union_schedule


def _select_sparse_union_rdna4(
    device: torch.device,
    *,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
) -> tuple[int, int, int] | None:
    """Resolve RDNA4 sparse-union ``(group_q, block_m, max_union_ratio)``."""
    return select_sparse_union_schedule(
        AcceleratorTarget.from_device(device),
        head_dim=head_dim,
        gqa=gqa,
        seq_q=seq_q,
        max_blocks=max_blocks,
        per_query=per_query,
    )


BACKEND = TrellisKVBackend(
    plan_encoder=plan_encoder_rdna4,
    plan_attention=plan_attention_rdna4,
    select_sparse_union_schedule=_select_sparse_union_rdna4,
)

__all__ = [
    "BACKEND",
    "plan_attention_rdna4",
    "plan_encoder_rdna4",
]
