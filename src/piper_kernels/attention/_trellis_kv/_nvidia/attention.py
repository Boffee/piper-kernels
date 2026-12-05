"""NVIDIA SM8x/SM12x attention backend plan for Trellis KV decode and prefill."""

from __future__ import annotations

import torch

from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..driver import AttentionPlan, SparseUnionHashConfig
from .decode_kernel import _trellis_decode_m0_nvidia_kernel
from .policy import (
    NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    select_decode_schedule,
    select_split_k,
)
from .prefill_kernel import _trellis_prefill_m1_nvidia_kernel
from .prefill_ws_kernel import _trellis_prefill_m1_ws_sm12x_nvidia_kernel
from .sparse_union import (
    _build_sparse_union_hash_nvidia_kernel,
    select_nvidia_sparse_union_hash_kwargs,
)


def _reduce_config_nvidia(has_frozen: bool, eff_split_k: int) -> tuple[int, int]:
    if (not has_frozen) or eff_split_k < 4:
        return 1, 1
    if eff_split_k > 16:
        return 32, 4
    if eff_split_k > 8:
        return 16, 4
    return 8, 2


def plan_attention_nvidia(
    device: torch.device,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> AttentionPlan:
    """Build the NVIDIA SM8x/SM12x attention plan for ``driver.run_trellis_kv_attention_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_decode_schedule(
        target, head_dim=head_dim, m_real=m_real, tail_m_real=tail_m_real
    )
    num_sms = device_sm_count(device)

    def _split_k(base_ctas: int, total_tiles: int, bytes_per_split: int) -> int:
        return select_split_k(
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_sms=num_sms,
            bytes_per_split=bytes_per_split,
            schedule=schedule,
        )

    def _stage1_chunk_s(has_frozen: bool, eff_split_k: int, total_rows: int) -> int:
        # Parallelize reduction across split chunks when row count under-saturates SMs.
        if (
            has_frozen
            and eff_split_k > 64
            and (total_rows <= (num_sms // 2) or (total_rows < num_sms and eff_split_k >= 192))
        ):
            return 32
        return 0

    frozen_kwargs: dict[str, object] = {
        "NUM_WARPS": schedule.num_warps,
        "num_warps": schedule.num_warps,
    }
    if schedule.mode == 0:
        frozen_kwargs["COMPACT_M_OUT"] = True
    if schedule.maxnreg is not None:
        frozen_kwargs["maxnreg"] = schedule.maxnreg

    return AttentionPlan(
        block_m=schedule.block_m,
        tile_tokens=schedule.tile_tokens,
        select_split_k=_split_k,
        tail_block_m=schedule.tail_block_m,
        tail_block_n=schedule.tail_block_n,
        tail_target_ctas=max(1, num_sms * 2),
        tail_num_warps=schedule.tail_num_warps,
        tail_num_stages=schedule.tail_num_stages,
        reduce_config=_reduce_config_nvidia,
        frozen_kernel=(
            _trellis_decode_m0_nvidia_kernel
            if schedule.mode == 0
            else (
                _trellis_prefill_m1_ws_sm12x_nvidia_kernel
                if schedule.warp_specialized
                else _trellis_prefill_m1_nvidia_kernel
            )
        ),
        frozen_kwargs=frozen_kwargs,
        sparse_union_hash=SparseUnionHashConfig(
            kernel=_build_sparse_union_hash_nvidia_kernel,
            max_ucap=NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
            max_dups=NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
            kwargs=select_nvidia_sparse_union_hash_kwargs,
        ),
        compact_m_out=schedule.mode == 0,
        reduce_stage1_chunk_s=_stage1_chunk_s,
    )


__all__ = [
    "_trellis_decode_m0_nvidia_kernel",
    "_trellis_prefill_m1_nvidia_kernel",
    "_trellis_prefill_m1_ws_sm12x_nvidia_kernel",
    "plan_attention_nvidia",
]
