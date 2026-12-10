"""AMD RDNA4 (gfx1200/gfx1201) attention backend plan for Trellis KV decode and prefill."""

from __future__ import annotations

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    TRELLIS_KV_STATE_BITS,
    AttentionPlan,
    AttentionStageConfig,
    AttentionStageInputs,
    SparseUnionHashConfig,
)
from .decode_kernel import _trellis_decode_m0_rdna4_kernel
from .policy import select_decode_schedule, select_split_k
from .prefill_kernel import _trellis_prefill_m1_rdna4_kernel
from .sparse_union import (
    RDNA4_SPARSE_UNION_HASH_CAP,
    RDNA4_SPARSE_UNION_HASH_MAX_DUPS,
    RDNA4_SPARSE_UNION_HASH_MAX_UCAP,
    RDNA4_SPARSE_UNION_HASH_WARPS,
    _build_sparse_union_hash_rdna4_kernel,
)

_RDNA4_FUSED_TAIL_MAX_CAP_M1 = 64
_RDNA4_FUSED_TAIL_MAX_CAP = 16
_RDNA4_LAST_CTA_QUANT_MAX_TOKENS = 16
_RDNA4_SPARSE_UNION_MAX_WARPS = 8


def _select_reduce_config_rdna4(
    has_frozen: bool,
    eff_split_k: int,
    *,
    use_last_cta_quant: bool,
) -> tuple[int, int]:
    """Select ``(BLOCK_S, num_warps)`` for RDNA4 Split-KV unrotate reduction."""
    # num_warps=8 at BLOCK_S=16/32 keeps D=256 reduce zero-spill on gfx1200/gfx1201.
    if (not has_frozen) or eff_split_k <= 4:
        return 4, 4 if use_last_cta_quant else 1
    if eff_split_k > 16:
        return 32, 8
    if eff_split_k > 8:
        return 16, 8
    return 8, 4 if use_last_cta_quant else 2


def _configure_rdna4_stages(inputs: AttentionStageInputs) -> AttentionStageConfig:
    """Resolve RDNA4 stage switches, LDS fence options, and reciprocal-scale kwargs."""
    max_fused_tail_cap = (
        _RDNA4_FUSED_TAIL_MAX_CAP_M1 if inputs.seq_q == 1 else _RDNA4_FUSED_TAIL_MAX_CAP
    )
    use_fused_small_tail = (
        inputs.has_tail and (inputs.seq_q <= 8) and (inputs.tail_cap <= max_fused_tail_cap)
    )
    use_last_cta_quant = inputs.needs_rot_buf and (
        inputs.total_tokens <= _RDNA4_LAST_CTA_QUANT_MAX_TOKENS
    )
    reduce_block_s, reduce_num_warps = _select_reduce_config_rdna4(
        inputs.has_frozen,
        inputs.eff_split_k,
        use_last_cta_quant=use_last_cta_quant,
    )
    fence_opts = lds_only_fence_options(True)

    return AttentionStageConfig(
        use_fused_small_tail=use_fused_small_tail,
        use_last_cta_quant=use_last_cta_quant,
        sparse_union_max_warps=_RDNA4_SPARSE_UNION_MAX_WARPS,
        prep_kwargs={},
        frozen_launch_kwargs={},
        tail_launch_kwargs={},
        reduce_kwargs={
            "BLOCK_S": reduce_block_s,
            "num_warps": reduce_num_warps,
            "ACCEL_BACKEND": "hip",
            "RECIP_SCALE": True,
            **fence_opts,
        },
        quant_stride64_kwargs={
            "ACCEL_BACKEND": "hip",
            "RECIP_SCALE": True,
            **fence_opts,
        },
        quant_groups_kwargs={
            "ACCEL_BACKEND": "hip",
            "RECIP_SCALE": True,
        },
        run_pre_reduce=None,
    )


def plan_attention_rdna4(
    device: torch.device,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> AttentionPlan:
    """Build the RDNA4 attention plan for shared Trellis KV dispatch."""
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

    return AttentionPlan(
        block_m=schedule.block_m,
        tile_tokens=schedule.tile_tokens,
        select_split_k=_split_k,
        tail_block_m=schedule.tail_block_m,
        tail_block_n=schedule.tail_block_n,
        tail_target_ctas=max(1, num_wgps * 4),
        tail_num_warps=schedule.tail_num_warps,
        tail_num_stages=schedule.tail_num_stages,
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
        configure_stages=_configure_rdna4_stages,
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
