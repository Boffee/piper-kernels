"""AMD RDNA4 (gfx1200/gfx1201) attention backend plan for Trellis KV decode and prefill."""

from __future__ import annotations

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from .._pool import TRELLIS_KV_STATE_BITS
from ..driver import AttentionPlan, SparseUnionHashConfig
from .decode_kernel import _trellis_decode_m0_rdna4_kernel
from .policy import select_decode_schedule, select_reduce_config, select_split_k
from .prefill_kernel import _trellis_prefill_m1_rdna4_kernel
from .sparse_union import (
    RDNA4_SPARSE_UNION_HASH_CAP,
    RDNA4_SPARSE_UNION_HASH_MAX_DUPS,
    RDNA4_SPARSE_UNION_HASH_MAX_UCAP,
    RDNA4_SPARSE_UNION_HASH_WARPS,
    _build_sparse_union_hash_rdna4_kernel,
)


def plan_attention_rdna4(
    device: torch.device,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> AttentionPlan:
    """Build the RDNA4 attention plan for ``driver.run_trellis_kv_attention_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_decode_schedule(
        target, head_dim=head_dim, m_real=m_real, tail_m_real=tail_m_real
    )
    num_wgps = device_sm_count(device)

    def _split_k(base_ctas: int, total_tiles: int, bytes_per_split: int) -> int:
        return select_split_k(
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_wgps=num_wgps,
            bytes_per_split=bytes_per_split,
            schedule=schedule,
        )

    def _reduce_cfg(has_frozen: bool, eff_split_k: int) -> tuple[int, int]:
        return select_reduce_config(has_frozen, eff_split_k, schedule=schedule)

    return AttentionPlan(
        block_m=schedule.block_m,
        tile_tokens=schedule.tile_tokens,
        select_split_k=_split_k,
        tail_block_m=schedule.tail_block_m,
        tail_block_n=schedule.tail_block_n,
        tail_target_ctas=max(1, num_wgps * 4),
        tail_num_warps=schedule.tail_num_warps,
        tail_num_stages=None,
        reduce_config=_reduce_cfg,
        frozen_kernel=(
            _trellis_decode_m0_rdna4_kernel
            if schedule.mode == 0
            else _trellis_prefill_m1_rdna4_kernel
        ),
        frozen_kwargs={
            "L_BITS": TRELLIS_KV_STATE_BITS,
            "num_warps": schedule.num_warps,
            "num_stages": 1,
            **lds_only_fence_options(True),
        },
        sparse_union_hash=SparseUnionHashConfig(
            kernel=_build_sparse_union_hash_rdna4_kernel,
            max_ucap=RDNA4_SPARSE_UNION_HASH_MAX_UCAP,
            max_dups=RDNA4_SPARSE_UNION_HASH_MAX_DUPS,
            kwargs={
                "HASH_CAP": RDNA4_SPARSE_UNION_HASH_CAP,
                "NUM_WARPS": RDNA4_SPARSE_UNION_HASH_WARPS,
                "num_warps": RDNA4_SPARSE_UNION_HASH_WARPS,
                "num_stages": 1,
                **lds_only_fence_options(True),
            },
        ),
    )


__all__ = [
    "_trellis_decode_m0_rdna4_kernel",
    "_trellis_prefill_m1_rdna4_kernel",
    "plan_attention_rdna4",
]
