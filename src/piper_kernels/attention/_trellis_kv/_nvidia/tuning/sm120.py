"""NVIDIA SM120 (Blackwell consumer, e.g. RTX 5090) complete Trellis KV tuning table."""

from __future__ import annotations

from ._common import (
    NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    DecodeM0Config,
    EncoderConfig,
    EncoderRule,
    EncoderTuning,
    FrozenConfig,
    FrozenTuning,
    NvidiaArchTuning,
    PrefillM1WSConfig,
    ReduceConfig,
    ReduceRule,
    ReduceTuning,
    Rule,
    SparseUnionBitonicConfig,
    SparseUnionHashConfig,
    SparseUnionRule,
    SparseUnionSharedConfig,
    SparseUnionTuning,
    TailConfig,
    TailTuning,
)

_U64K = NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K

# 99 KB SMEM/SM, 256 MiB L2 budget, SM12x PDL chains, 6 CTAs/SM MODE 0 (maxnreg=168),
# warp-specialized MODE 1 (maxnreg=128 at D=128 bm=64), 16x32 tail up to M=128 at D=256.
ENCODER_RULES: tuple[EncoderRule, ...] = (
    EncoderRule(
        bpw=2, d=128, max_pps=2, cfg=EncoderConfig(thr=128, st=4, ctas=2, smem_bp=True, dbuf=True)
    ),
    EncoderRule(
        bpw=2, d=256, max_pps=1, cfg=EncoderConfig(thr=128, st=4, ctas=1, smem_bp=True, dbuf=True)
    ),
    EncoderRule(bpw=2, max_pps=4, cfg=EncoderConfig(thr=128, st=4, ctas=6, dbuf=True)),
    EncoderRule(bpw=2, cfg=EncoderConfig(thr=128, st=4, ctas=4, pairs=4, dbuf=True)),
    EncoderRule(
        bpw=3, d=128, max_pps=2, cfg=EncoderConfig(thr=128, st=2, ctas=2, smem_bp=True, dbuf=True)
    ),
    EncoderRule(
        bpw=3, d=256, max_pps=1, cfg=EncoderConfig(thr=128, st=2, ctas=1, smem_bp=True, dbuf=True)
    ),
    EncoderRule(bpw=3, max_pps=24, cfg=EncoderConfig(thr=64, st=4, ctas=8)),
    EncoderRule(bpw=3, cfg=EncoderConfig(thr=64, st=4, ctas=6, pairs=4)),
    EncoderRule(
        bpw=4, d=128, max_pps=3, cfg=EncoderConfig(thr=64, st=2, ctas=3, smem_bp=True, dbuf=True)
    ),
    EncoderRule(
        bpw=4, d=256, max_pps=2, cfg=EncoderConfig(thr=64, st=2, ctas=2, smem_bp=True, dbuf=True)
    ),
    EncoderRule(bpw=4, max_pps=8, cfg=EncoderConfig(thr=32, st=4, ctas=12)),
    EncoderRule(bpw=4, max_pps=50, cfg=EncoderConfig(thr=32, st=4, ctas=10, grps=4)),
    EncoderRule(bpw=4, cfg=EncoderConfig(thr=32, st=4, ctas=5, grps=4, pairs=4)),
    EncoderRule(
        bpw=5, d=128, max_pps=3, cfg=EncoderConfig(thr=64, st=1, ctas=3, smem_bp=True, dbuf=True)
    ),
    EncoderRule(
        bpw=5, d=256, max_pps=2, cfg=EncoderConfig(thr=64, st=1, ctas=2, smem_bp=True, dbuf=True)
    ),
    EncoderRule(bpw=5, max_pps=8, cfg=EncoderConfig(thr=32, st=2, ctas=12)),
    EncoderRule(bpw=5, max_pps=50, cfg=EncoderConfig(thr=32, st=2, ctas=10, grps=4)),
    EncoderRule(bpw=5, cfg=EncoderConfig(thr=32, st=2, ctas=6, grps=4, pairs=4)),
    EncoderRule(bpw=6, d=128, max_pps=5, cfg=EncoderConfig(thr=32, st=1, ctas=5, smem_bp=True)),
    EncoderRule(bpw=6, d=256, max_pps=3, cfg=EncoderConfig(thr=32, st=1, ctas=3, smem_bp=True)),
    EncoderRule(bpw=6, max_pps=8, cfg=EncoderConfig(thr=32, st=1, ctas=12)),
    EncoderRule(bpw=6, cfg=EncoderConfig(thr=32, st=1, ctas=8, grps=4, pairs=4)),
)

SPARSE_UNION_RULES: tuple[SparseUnionRule, ...] = (
    SparseUnionRule(
        per_query=True,
        d=256,
        min_gqa=8,
        max_gqa=12,
        min_seq_q=16,
        max_blocks=1024,
        cfg=SparseUnionHashConfig(bm=128, max_gq=16, max_ratio=5, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        d=256,
        min_gqa=13,
        max_gqa=16,
        min_seq_q=16,
        max_blocks=1024,
        cfg=SparseUnionHashConfig(bm=128, max_gq=16, max_ratio=4, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=6,
        min_seq_q=16,
        max_blocks=2560,
        cfg=SparseUnionHashConfig(bm=64, max_gq=32, max_ratio=5, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=8,
        min_seq_q=16,
        max_blocks=2560,
        cfg=SparseUnionHashConfig(bm=64, max_gq=32, max_ratio=4, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=10,
        min_seq_q=16,
        max_blocks=2560,
        cfg=SparseUnionHashConfig(bm=64, max_gq=32, max_ratio=3, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=16,
        min_seq_q=16,
        max_blocks=2560,
        cfg=SparseUnionHashConfig(bm=64, max_gq=32, max_ratio=2, max_ucap=_U64K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=16,
        min_seq_q=16,
        max_blocks=4096,
        cfg=SparseUnionBitonicConfig(bm=64, max_gq=16, max_ratio=2, max_pad=8192),
    ),
    SparseUnionRule(
        per_query=False,
        max_gqa=16,
        min_seq_q=128,
        max_blocks=8192,
        cfg=SparseUnionSharedConfig(bm=128, max_gq=32),
    ),
    SparseUnionRule(
        per_query=False,
        max_gqa=16,
        min_seq_q=2,
        max_blocks=8192,
        cfg=SparseUnionSharedConfig(bm=64, max_gq=32),
    ),
)

FROZEN_RULES: tuple[Rule[FrozenConfig], ...] = (
    Rule(
        d=128, max_m=16, cfg=DecodeM0Config(bm=16, warps=2, tile=64, ctas=6, maxnreg=168, pdl=True)
    ),
    Rule(d=128, max_m=64, cfg=PrefillM1WSConfig(bm=64, warps=4, tile=64, ctas=2, maxnreg=128)),
    Rule(d=128, cfg=PrefillM1WSConfig(bm=128, warps=8, tile=64, ctas=1)),
    Rule(
        d=256, max_m=16, cfg=DecodeM0Config(bm=16, warps=2, tile=32, ctas=6, maxnreg=168, pdl=True)
    ),
    Rule(d=256, max_m=64, cfg=PrefillM1WSConfig(bm=64, warps=8, tile=64, ctas=1)),
    Rule(d=256, cfg=PrefillM1WSConfig(bm=128, warps=8, tile=64, ctas=1)),
)

TAIL_RULES: tuple[Rule[TailConfig], ...] = (
    Rule(d=128, max_m=128, cfg=TailConfig(bm=16, bn=32, warps=4, stages=2)),
    Rule(d=128, cfg=TailConfig(bm=64, bn=64, warps=8, stages=2)),
    Rule(d=256, max_m=128, cfg=TailConfig(bm=16, bn=32, warps=4, stages=2)),
    Rule(d=256, cfg=TailConfig(bm=32, bn=32, warps=4, stages=2)),
)

REDUCE_RULES: tuple[ReduceRule[ReduceConfig], ...] = (
    ReduceRule(max_split_k=4, cfg=ReduceConfig(block_s=4, warps=1)),
    ReduceRule(max_split_k=8, cfg=ReduceConfig(block_s=8, warps=2)),
    ReduceRule(max_split_k=16, cfg=ReduceConfig(block_s=16, warps=4)),
    ReduceRule(cfg=ReduceConfig(block_s=32, warps=4)),
)

TUNING = NvidiaArchTuning(
    pdl_epilogue=True,
    pdl_max_prep_grid_x=256,
    pdl_max_epilogue_tokens=8,
    encoder=EncoderTuning(rht_num_warps=4, l2_budget_mb=256, rules=ENCODER_RULES),
    sparse_union=SparseUnionTuning(max_warps=16, rules=SPARSE_UNION_RULES),
    frozen=FrozenTuning(split_k_workspace_bytes=64 * 1024 * 1024, rules=FROZEN_RULES),
    tail=TailTuning(fused_max_seq_q=8, fused_max_cap=16, ctas_per_sm=2, rules=TAIL_RULES),
    reduce=ReduceTuning(stage1_min_split_k=64, stage1_chunk_s=32, rules=REDUCE_RULES),
)
