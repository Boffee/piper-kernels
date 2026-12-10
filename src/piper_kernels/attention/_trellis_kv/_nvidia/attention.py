"""NVIDIA SM8x/SM12x attention backend plan for Trellis KV decode and prefill."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from functools import partial

import torch
import triton

from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    AttentionPlan,
    AttentionStageConfig,
    AttentionStageInputs,
    PreReduceInputs,
    SparseUnionHashConfig,
)
from ..triton import _split_kv_reduce_stage1_kernel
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

_NVIDIA_STAGE1_CHUNK_S = 32
_NVIDIA_SPARSE_UNION_MAX_WARPS = 16


def _select_reduce_config_nvidia(has_frozen: bool, reduce_split_k: int) -> tuple[int, int]:
    """Select ``(BLOCK_S, num_warps)`` for NVIDIA Split-KV unrotate reduction."""
    if (not has_frozen) or reduce_split_k <= 4:
        return 4, 1
    if reduce_split_k > 16:
        return 32, 4
    if reduce_split_k > 8:
        return 16, 4
    return 8, 2


def _run_nvidia_reduce_stage1(
    inputs: PreReduceInputs,
    *,
    pdl_launch_dependents: bool,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Run NVIDIA two-stage Split-KV reduction stage 1 for large ``eff_split_k``."""
    num_chunks = triton.cdiv(inputs.eff_split_k, _NVIDIA_STAGE1_CHUNK_S)
    dev = inputs.out_rot.device
    mid_out = torch.empty(
        (inputs.total_rows, num_chunks, inputs.head_dim), dtype=torch.float32, device=dev
    )
    mid_lse = torch.empty((inputs.total_rows, num_chunks), dtype=torch.float32, device=dev)
    with device_context(dev):
        _split_kv_reduce_stage1_kernel[(inputs.total_rows, num_chunks)](
            inputs.out_rot,
            inputs.lse,
            mid_out,
            mid_lse,
            inputs.q_heads,
            inputs.kv_heads,
            inputs.seq_q,
            inputs.m_out,
            inputs.eff_split_k,
            num_chunks,
            GQA=inputs.gqa,
            PACK_GQA=inputs.pack_gqa,
            D=inputs.head_dim,
            CHUNK_S=_NVIDIA_STAGE1_CHUNK_S,
            FROZEN_PER_QUERY=inputs.frozen_per_query,
            M_PAD_PER_Q=inputs.m_pad_per_q,
            FROZEN_GROUP_Q=inputs.frozen_group_q,
            PDL_LAUNCH_DEPENDENTS=pdl_launch_dependents,
            num_warps=4,
        )
    return mid_out, mid_lse, num_chunks


def _configure_nvidia_stages(
    inputs: AttentionStageInputs,
    *,
    supports_pdl: bool,
    supports_decode_pdl: bool,
    reduce_stage1_max_rows: int,
) -> AttentionStageConfig:
    """Resolve NVIDIA SM8x/SM12x stage switches, PDL wiring, and two-stage reduction."""
    use_fused_small_tail = inputs.has_tail and (inputs.seq_q <= 8) and (inputs.tail_cap <= 16)
    launch_separate_tail = inputs.has_tail and (not use_fused_small_tail)
    use_decode_pdl = (
        inputs.has_frozen
        and supports_decode_pdl
        and (not inputs.use_sparse_union)
        and (not inputs.needs_fallback)
    )
    needs_stage1 = (
        inputs.has_frozen
        and (inputs.eff_split_k > 64)
        and (inputs.total_rows <= reduce_stage1_max_rows)
    )
    decode_pdl_to_reduce = use_decode_pdl and (not launch_separate_tail) and (not needs_stage1)
    stage1_pdl = needs_stage1 and supports_pdl
    reduce_pdl_wait = stage1_pdl or decode_pdl_to_reduce

    reduce_split_k = (
        triton.cdiv(inputs.eff_split_k, _NVIDIA_STAGE1_CHUNK_S)
        if needs_stage1
        else inputs.eff_split_k
    )
    reduce_block_s, reduce_num_warps = _select_reduce_config_nvidia(
        inputs.has_frozen, reduce_split_k
    )

    prep_kwargs: dict[str, object] = (
        {"PDL_LAUNCH_DEPENDENTS": True, "PDL_MAX_GRID_X": 256} if use_decode_pdl else {}
    )
    frozen_launch_kwargs: dict[str, object] = (
        {
            "PDL_WAIT": True,
            "PDL_LAUNCH_DEPENDENTS": launch_separate_tail or decode_pdl_to_reduce,
            "launch_pdl": True,
        }
        if use_decode_pdl
        else {}
    )
    tail_launch_kwargs: dict[str, object] = {"launch_pdl": True} if use_decode_pdl else {}

    reduce_kwargs: dict[str, object] = {
        "BLOCK_S": reduce_block_s,
        "num_warps": reduce_num_warps,
        "ACCEL_BACKEND": "cuda",
        "RECIP_SCALE": False,
    }
    if reduce_pdl_wait:
        reduce_kwargs["PDL_WAIT"] = True
        reduce_kwargs["launch_pdl"] = True
    if inputs.use_fused_convrot and supports_pdl:
        reduce_kwargs["PDL_LAUNCH_DEPENDENTS"] = True
        reduce_kwargs["PDL_MAX_GRID_X"] = 8 * inputs.q_heads

    quant_stride64_kwargs: dict[str, object] = {
        "ACCEL_BACKEND": "cuda",
        "RECIP_SCALE": False,
    }
    quant_groups_kwargs: dict[str, object] = {
        "ACCEL_BACKEND": "cuda",
        "RECIP_SCALE": False,
    }
    if supports_pdl:
        quant_stride64_kwargs.update(
            PDL_WAIT=True,
            PDL_LAUNCH_DEPENDENTS=True,
            PDL_MAX_GRID_X=8,
            launch_pdl=True,
        )
        quant_groups_kwargs.update(
            PDL_WAIT=True,
            PDL_LAUNCH_DEPENDENTS=True,
            PDL_MAX_GRID_X=8 * inputs.q_heads,
            launch_pdl=True,
        )

    return AttentionStageConfig(
        use_fused_small_tail=use_fused_small_tail,
        use_last_cta_quant=False,
        sparse_union_max_warps=_NVIDIA_SPARSE_UNION_MAX_WARPS,
        prep_kwargs=prep_kwargs,
        frozen_launch_kwargs=frozen_launch_kwargs,
        tail_launch_kwargs=tail_launch_kwargs,
        reduce_kwargs=reduce_kwargs,
        quant_stride64_kwargs=quant_stride64_kwargs,
        quant_groups_kwargs=quant_groups_kwargs,
        run_pre_reduce=(
            partial(_run_nvidia_reduce_stage1, pdl_launch_dependents=stage1_pdl)
            if needs_stage1
            else None
        ),
    )


def plan_attention_nvidia(
    device: torch.device,
    head_dim: int,
    m_real: int,
    tail_m_real: int | None = None,
) -> AttentionPlan:
    """Build the NVIDIA SM8x/SM12x attention plan for shared Trellis KV dispatch."""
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

    frozen_kwargs: dict[str, object] = {
        "NUM_WARPS": schedule.num_warps,
        "num_warps": schedule.num_warps,
    }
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
        configure_stages=partial(
            _configure_nvidia_stages,
            supports_pdl=target.supports_pdl,
            supports_decode_pdl=target.supports_pdl and (schedule.mode == 0),
            reduce_stage1_max_rows=num_sms // 2,
        ),
        sparse_union_hash=SparseUnionHashConfig(
            kernel=_build_sparse_union_hash_nvidia_kernel,
            max_ucap=NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
            max_dups=NVIDIA_SPARSE_UNION_HASH_MAX_DUPS,
            kwargs=select_nvidia_sparse_union_hash_kwargs,
        ),
    )


__all__ = [
    "_trellis_decode_m0_nvidia_kernel",
    "_trellis_prefill_m1_nvidia_kernel",
    "_trellis_prefill_m1_ws_sm12x_nvidia_kernel",
    "plan_attention_nvidia",
]
