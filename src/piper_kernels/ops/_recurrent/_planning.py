"""Shared Triton-free V2 plan builders bridging closed L0 configs to recurrent launch plans."""

from __future__ import annotations

from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    TraitTable,
    clamp_pow2_block_size,
)

from .contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnDtypeKey,
    GdnPrecisionKey,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` for positive integer ``n``."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def resolve_recurrent_head_dim_bucket(block_k: int) -> int:
    """Map padded ``block_k`` onto the canonical recurrent ``head_dim`` bucket (64/128/256)."""
    if block_k <= 64:
        return 64
    if block_k <= 128:
        return 128
    return 256


def resolve_chunk_head_dim_bucket(block_k: int) -> int:
    """Map padded ``block_k`` onto the canonical chunked ``head_dim`` bucket (64/128)."""
    return 64 if block_k <= 64 else 128


def resolve_chunk_precision_key(dtype: GdnDtypeKey) -> GdnPrecisionKey:
    """Map chunked GDN operand dtype onto 32-bit vs 16-bit precision bucket."""
    return "float32" if dtype == "float32" else "bfloat16"


def build_conv1d_plan(
    step_cfg: BlockConfig,
    prefill_cfg: TileConfig,
    inputs: CausalConv1dInputs,
    *,
    eff_cus: int,
) -> CausalConv1dPlan:
    """Resolve occupancy-clamped ``causal_conv1d`` step and prefill launch plans."""
    eff_batch = max(1, inputs.batch)
    step_block_c = max(
        64,
        clamp_pow2_block_size(
            step_cfg.block_size,
            items=inputs.channels,
            parallel_groups=eff_batch,
            num_multiprocessors=eff_cus,
            target_ctas_per_mp=1,
        ),
    )
    step_scale = max(1, step_cfg.block_size // step_block_c)
    step_warps = max(1, step_cfg.num_warps // step_scale)

    t_tiles = max(1, (max(1, inputs.seq_len) + prefill_cfg.block_m - 1) // prefill_cfg.block_m)
    prefill_block_c = max(
        64,
        clamp_pow2_block_size(
            prefill_cfg.block_n,
            items=inputs.channels,
            parallel_groups=eff_batch * t_tiles,
            num_multiprocessors=eff_cus,
            target_ctas_per_mp=1,
        ),
    )
    return CausalConv1dPlan(
        block_c=step_block_c,
        step_warps=step_warps,
        prefill_block_c=prefill_block_c,
        prefill_block_t=prefill_cfg.block_m,
        prefill_warps=prefill_cfg.num_warps,
    )


def build_gdn_recurrent_plan(
    recurrent_table: TraitTable[BlockConfig],
    split_v_norm_max_seq_len: DispatchThreshold,
    inputs: GdnRecurrentInputs,
    *,
    eff_cus: int,
    min_block_v: int,
    lds_only_fences: bool,
) -> GdnRecurrentPlan:
    """Resolve occupancy-clamped recurrent GDN V-tiling and split-V RMSNorm crossover."""
    head_dim_bucket = resolve_recurrent_head_dim_bucket(inputs.block_k)
    cfg = recurrent_table.select(head_dim=head_dim_bucket)
    floor_v = min(cfg.block_size, max(min_block_v, 32 if inputs.d_v <= 32 else min_block_v))
    block_v = max(
        floor_v,
        clamp_pow2_block_size(
            cfg.block_size,
            items=max(floor_v, inputs.d_v),
            parallel_groups=max(1, inputs.parallel_heads),
            num_multiprocessors=max(1, eff_cus // 2),
            target_ctas_per_mp=1,
        ),
    )
    # Honor AMD's block_size < 128 => num_warps <= 8 invariant while preserving register budget.
    num_warps = min(cfg.num_warps, 8) if block_v < 128 else cfg.num_warps
    split_v_norm = (
        inputs.has_rms_norm
        and block_v < inputs.d_v <= 256
        and inputs.seq_len <= split_v_norm_max_seq_len.limit
    )
    return GdnRecurrentPlan(
        block_v=block_v,
        num_warps=num_warps,
        lds_only_fences=lds_only_fences,
        fuse_norm_split_v=split_v_norm,
    )


def build_gdn_chunk_plan(
    wy_table: TraitTable[BlockConfig],
    scan_table: TraitTable[BlockConfig],
    output_table: TraitTable[TileConfig],
    inputs: GdnChunkInputs,
    *,
    lds_only_fences: bool,
) -> GdnChunkPlan:
    """Resolve per-kernel chunked GDN WY, state-scan, and output launch plans."""
    precision_key = resolve_chunk_precision_key(inputs.dtype)
    head_dim_bucket = resolve_chunk_head_dim_bucket(inputs.block_k)

    wy_cfg = wy_table.select(dtype=precision_key)
    wy_block_d = min(wy_cfg.block_size, max(64, next_pow2(max(inputs.block_k, inputs.d_v))))

    scan_cfg = scan_table.select(dtype=precision_key, head_dim=head_dim_bucket)
    out_cfg = output_table.select(dtype=inputs.dtype)
    out_block_k = min(out_cfg.block_k, max(16, inputs.block_k))
    out_block_v = min(out_cfg.block_n, max(32, next_pow2(inputs.d_v)))

    return GdnChunkPlan(
        wy_block_d=wy_block_d,
        wy_warps=wy_cfg.num_warps,
        wy_stages=wy_cfg.num_stages,
        scan_block_v=scan_cfg.block_size,
        scan_warps=scan_cfg.num_warps,
        scan_stages=scan_cfg.num_stages,
        out_pre_decay_q=out_cfg.variant == "pre_decay_q",
        out_block_k=out_block_k,
        out_block_v=out_block_v,
        out_warps=out_cfg.num_warps,
        out_stages=out_cfg.num_stages,
        lds_only_fences=lds_only_fences,
    )


__all__ = [
    "build_conv1d_plan",
    "build_gdn_chunk_plan",
    "build_gdn_recurrent_plan",
    "next_pow2",
    "resolve_chunk_head_dim_bucket",
    "resolve_chunk_precision_key",
    "resolve_recurrent_head_dim_bucket",
]
