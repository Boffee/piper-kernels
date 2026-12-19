"""Shared Triton-free plan builders bridging recurrent tuning rules to launch plans."""

from __future__ import annotations

from collections.abc import Sequence

from ._tuning import (
    Conv1dRule,
    GdnChunkRule,
    GdnRecurrentRule,
    match_conv1d_config,
    match_gdn_chunk_config,
    match_gdn_recurrent_config,
)
from .contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)


def build_conv1d_plan(
    rules: Sequence[Conv1dRule],
    inputs: CausalConv1dInputs,
) -> CausalConv1dPlan:
    """Resolve a ``CausalConv1dPlan`` from ordered ``Conv1dRule`` rows."""
    cfg = match_conv1d_config(rules, channels=inputs.channels)
    return CausalConv1dPlan(
        block_c=cfg.block_c,
        step_warps=cfg.step_warps,
        prefill_block_t=cfg.prefill_block_t,
        prefill_warps=cfg.prefill_warps,
    )


def build_gdn_recurrent_plan(
    rules: Sequence[GdnRecurrentRule],
    inputs: GdnRecurrentInputs,
    *,
    lds_only_fences: bool,
) -> GdnRecurrentPlan:
    """Resolve a ``GdnRecurrentPlan`` from ordered ``GdnRecurrentRule`` rows."""
    cfg = match_gdn_recurrent_config(
        rules,
        block_k=inputs.block_k,
        d_v=inputs.d_v,
        has_rms_norm=inputs.has_rms_norm,
        seq_len=inputs.seq_len,
        n_h=inputs.n_h,
    )
    split_v_norm = cfg.fuse_norm_split_v and inputs.has_rms_norm and cfg.block_v < inputs.d_v <= 256
    return GdnRecurrentPlan(
        block_v=cfg.block_v,
        num_warps=cfg.num_warps,
        lds_only_fences=lds_only_fences,
        fuse_norm_split_v=split_v_norm,
    )


def build_gdn_chunk_plan(
    rules: Sequence[GdnChunkRule],
    inputs: GdnChunkInputs,
    *,
    lds_only_fences: bool,
) -> GdnChunkPlan:
    """Resolve a ``GdnChunkPlan`` from ordered ``GdnChunkRule`` rows."""
    cfg = match_gdn_chunk_config(
        rules,
        dtype=inputs.dtype,
        block_k=inputs.block_k,
        d_v=inputs.d_v,
        n_h=inputs.n_h,
    )
    return GdnChunkPlan(
        prep_block_t=cfg.prep_block_t,
        tril_warps=cfg.tril_warps,
        wy_block_d=cfg.wy_block_d,
        wy_warps=cfg.wy_warps,
        scan_block_v=cfg.scan_block_v,
        scan_warps=cfg.scan_warps,
        scan_stages=cfg.scan_stages,
        out_pre_decay_q=cfg.out_pre_decay_q,
        out_block_k=cfg.out_block_k,
        out_block_v=cfg.out_block_v,
        out_warps=cfg.out_warps,
        out_stages=cfg.out_stages,
        lds_only_fences=lds_only_fences,
    )


__all__ = ["build_conv1d_plan", "build_gdn_chunk_plan", "build_gdn_recurrent_plan"]
