"""AMD gfx1201 (RX 9070 / RX 9070 XT, 32-WGP Navi 48) complete Trellis KV tuning table."""

from __future__ import annotations

from ._common import (
    AMD_SPARSE_UNION_HASH_MAX_UCAP,
    AmdArchTuning,
    DecodeM0Config,
    EncoderTuning,
    FrozenConfig,
    FrozenTuning,
    PrefillM1Config,
    QuantTuning,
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

_U32K = AMD_SPARSE_UNION_HASH_MAX_UCAP

# Wave32, 2 CUs/WGP: MODE 0 (<=168 VGPRs, 0 epilogue barriers), MODE 1 (32/64 KB LDS),
# 32 KB LDS hash union (u_cap <= 2560), 8-warp BLOCK_S=16/32 reduce, last-CTA quant <= 16 tok.
SPARSE_UNION_RULES: tuple[SparseUnionRule, ...] = (
    SparseUnionRule(
        per_query=True,
        max_gqa=4,
        min_seq_q=256,
        max_blocks=256,
        cfg=SparseUnionHashConfig(bm=128, max_gq=32, max_ratio=4, max_ucap=_U32K),
    ),
    SparseUnionRule(
        per_query=True,
        d=128,
        min_gqa=7,
        max_gqa=16,
        min_seq_q=16,
        max_seq_q=64,
        max_blocks=256,
        cfg=SparseUnionHashConfig(bm=64, max_gq=16, max_ratio=5, max_ucap=_U32K),
    ),
    SparseUnionRule(
        per_query=True,
        max_gqa=6,
        min_seq_q=16,
        max_blocks=1280,
        cfg=SparseUnionHashConfig(bm=64, max_gq=16, max_ratio=8, max_ucap=_U32K),
    ),
    SparseUnionRule(
        per_query=True,
        min_gqa=7,
        max_gqa=16,
        min_seq_q=16,
        max_blocks=1280,
        cfg=SparseUnionHashConfig(bm=128, max_gq=16, max_ratio=8, max_ucap=_U32K),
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
        min_seq_q=256,
        max_blocks=8192,
        cfg=SparseUnionSharedConfig(bm=256, max_gq=32),
    ),
    SparseUnionRule(
        per_query=False,
        max_gqa=16,
        min_seq_q=128,
        max_blocks=8192,
        cfg=SparseUnionSharedConfig(bm=128, max_gq=16),
    ),
    SparseUnionRule(
        per_query=False,
        max_gqa=16,
        min_seq_q=2,
        max_blocks=8192,
        cfg=SparseUnionSharedConfig(bm=64, max_gq=16),
    ),
)

FROZEN_RULES: tuple[Rule[FrozenConfig], ...] = (
    Rule(d=128, max_m=16, cfg=DecodeM0Config(bm=16, warps=1, tile=32, ctas_per_wgp=8)),
    Rule(d=128, max_m=64, cfg=PrefillM1Config(bm=64, warps=4, tile=64, ctas_per_wgp=4)),
    Rule(d=128, max_m=128, cfg=PrefillM1Config(bm=128, warps=8, tile=64, ctas_per_wgp=2)),
    Rule(d=128, cfg=PrefillM1Config(bm=256, warps=16, tile=64, ctas_per_wgp=1)),
    Rule(d=256, max_m=16, cfg=DecodeM0Config(bm=16, warps=2, tile=32, ctas_per_wgp=8)),
    Rule(d=256, max_m=64, cfg=PrefillM1Config(bm=64, warps=4, tile=64, ctas_per_wgp=4)),
    Rule(d=256, max_m=128, cfg=PrefillM1Config(bm=128, warps=8, tile=64, ctas_per_wgp=2)),
    Rule(d=256, cfg=PrefillM1Config(bm=256, warps=16, tile=64, ctas_per_wgp=1)),
)

TAIL_RULES: tuple[Rule[TailConfig], ...] = (
    Rule(d=128, max_m=128, cfg=TailConfig(bm=16, bn=32, warps=8, stages=1)),
    Rule(d=128, cfg=TailConfig(bm=32, bn=32, warps=4, stages=1)),
    Rule(d=256, cfg=TailConfig(bm=16, bn=16, warps=4, stages=1)),
)

REDUCE_RULES: tuple[ReduceRule[ReduceConfig], ...] = (
    ReduceRule(max_split_k=4, cfg=ReduceConfig(block_s=4, warps=1, last_cta_warps=4)),
    ReduceRule(max_split_k=8, cfg=ReduceConfig(block_s=8, warps=2, last_cta_warps=4)),
    ReduceRule(max_split_k=16, cfg=ReduceConfig(block_s=16, warps=8, last_cta_warps=8)),
    ReduceRule(cfg=ReduceConfig(block_s=32, warps=8, last_cta_warps=8)),
)

TUNING = AmdArchTuning(
    encoder=EncoderTuning(rht_num_warps=4, wgp_lds_bytes=65536, l2_budget_mb=32),
    sparse_union=SparseUnionTuning(max_warps=8, rules=SPARSE_UNION_RULES),
    frozen=FrozenTuning(
        split_k_workspace_bytes=64 * 1024 * 1024,
        cus_per_wgp=2,
        rules=FROZEN_RULES,
    ),
    tail=TailTuning(
        fused_max_seq_q=8,
        fused_max_cap_m1=64,
        fused_max_cap=16,
        ctas_per_wgp=4,
        rules=TAIL_RULES,
    ),
    reduce=ReduceTuning(rules=REDUCE_RULES),
    quant=QuantTuning(last_cta_max_tokens=16),
)
