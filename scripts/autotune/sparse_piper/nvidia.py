"""NVIDIA SM8x and SM12x Model C autotuning stages for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_piper._nvidia.kernels import (
    sparse_piper_attention_nvidia_kernel,
)
from piper_kernels.attention._sparse_piper._tuning import (
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
)
from piper_kernels.attention._sparse_piper.kernels import (
    sparse_piper_minmax_scores_kernel,
    sparse_piper_quantize_query_with_summary_kernel,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    register_stage,
    triton_spills,
)
from ._harness import (
    AttentionFixture,
    AttentionWorkloadSpec,
    build_attention_harness,
    build_minmax_score_harness,
    build_prep_harness,
    run_attention_fixture,
)

type NvidiaAttentionShape = tuple[int, bool, bool, int, int]

_NV_MINMAX_SHAPES: tuple[int, ...] = (16, 64, 128, 256)

_SM8X_ATTENTION_SHAPES: tuple[NvidiaAttentionShape, ...] = (
    (64, False, False, 8192, 1024),
    (128, False, False, 8192, 1024),
)

_SM12X_ATTENTION_SHAPES: tuple[NvidiaAttentionShape, ...] = (
    (64, True, False, 8192, 8192),
    (64, True, False, 32768, 32768),
    (64, True, True, 32768, 32768),
    (64, False, False, 4096, 1024),
    (64, False, False, 8192, 512),
    (64, False, False, 8192, 1024),
    (128, False, False, 8192, 1024),
)

_NV_PREP_WORKLOADS: tuple[AttentionWorkloadSpec, ...] = (
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=512, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=64, keep_ratio=1.0),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=2048, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=4096, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=256, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=512, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=2048, head_dim=128, keep_ratio=0.5),
)

_NV_PREP_SPARSE_PROBES: tuple[AttentionWorkloadSpec, ...] = (
    _NV_PREP_WORKLOADS[4],  # D64 seq=4096 sparse (exercises fused prep across 0..4096 thresholds)
    _NV_PREP_WORKLOADS[8],  # D128 seq=2048 sparse (exercises fused prep across 0..2048 thresholds)
)

_NV_PREP_ATTENTION_PROBES: tuple[AttentionWorkloadSpec, ...] = (
    _NV_PREP_WORKLOADS[0],  # D64 sparse
    _NV_PREP_WORKLOADS[2],  # D64 full-keep (exercises skip_dense_routing_d64)
)


def _attention_shapes_for_target(target: AcceleratorTarget) -> tuple[NvidiaAttentionShape, ...]:
    return _SM12X_ATTENTION_SHAPES if target.supports_tma else _SM8X_ATTENTION_SHAPES


def _attention_workloads(shape: NvidiaAttentionShape) -> tuple[AttentionWorkloadSpec, ...]:
    head_dim, skip_dense, has_coarse, seq, selected_rows = shape
    keep_ratio = 1.0 if skip_dense else selected_rows / seq
    return (
        AttentionWorkloadSpec(
            batch=1,
            heads=2,
            kv_heads=1,
            seq=seq,
            head_dim=head_dim,
            keep_ratio=keep_ratio,
            skip_dense_routing=skip_dense,
            has_coarse_residual=has_coarse,
        ),
    )


def _nv_minmax_candidate_rule(
    shape: int,
    cfg: MinmaxScoreConfig | None,
) -> MinmaxScoreRule:
    return MinmaxScoreRule(max_query_blocks=shape, cfg=cfg)


def _build_nv_minmax_rules(
    rep: StageReport[int, MinmaxScoreConfig | None],
) -> tuple[MinmaxScoreRule, ...]:
    runs = collapse_runs([(r.shape, r.winner) for r in rep.results])
    return tuple(MinmaxScoreRule(max_query_blocks=bound, cfg=cfg) for bound, cfg in runs)


def _nv_attention_candidate_rule(
    shape: NvidiaAttentionShape,
    cfg: nv_tuning.NvidiaAttentionConfig,
) -> nv_tuning.NvidiaAttentionRule:
    head_dim, skip_dense, has_coarse, seq, selected = shape
    if head_dim == 128:
        return nv_tuning.NvidiaAttentionRule(d=128, cfg=cfg)
    return nv_tuning.NvidiaAttentionRule(
        d=head_dim,
        skip_dense_routing=skip_dense,
        has_coarse_residual=has_coarse,
        min_seq=seq,
        min_selected_key_rows=selected,
        cfg=cfg,
    )


def _build_nv_attention_rules(
    rep: StageReport[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig],
) -> tuple[nv_tuning.NvidiaAttentionRule, ...]:
    by_shape = {r.shape: r.winner for r in rep.results}
    if len(by_shape) == 2:
        w64 = next(w for s, w in by_shape.items() if s[0] == 64)
        w128 = next(w for s, w in by_shape.items() if s[0] == 128)
        return (
            nv_tuning.NvidiaAttentionRule(d=64, cfg=w64),
            nv_tuning.NvidiaAttentionRule(d=128, cfg=w128),
        )
    rules: list[nv_tuning.NvidiaAttentionRule] = []
    w_skip_long = by_shape[(64, True, False, 32768, 32768)]
    w_skip_coarse = by_shape[(64, True, True, 32768, 32768)]
    w_skip_base = by_shape[(64, True, False, 8192, 8192)]
    if w_skip_long != w_skip_base:
        rules.append(
            nv_tuning.NvidiaAttentionRule(
                d=64,
                skip_dense_routing=True,
                has_coarse_residual=False,
                min_seq=32768,
                cfg=w_skip_long,
            )
        )
    if w_skip_coarse != w_skip_base or w_skip_base.block_m == 128:
        rules.append(
            nv_tuning.NvidiaAttentionRule(
                d=64,
                skip_dense_routing=True,
                has_coarse_residual=True,
                cfg=w_skip_coarse,
            )
        )
    rules.append(
        nv_tuning.NvidiaAttentionRule(
            d=64,
            skip_dense_routing=True,
            has_coarse_residual=False if w_skip_base.block_m == 128 else None,
            cfg=w_skip_base,
        )
    )

    w_routed_long = by_shape[(64, False, False, 8192, 1024)]
    w_routed_tiny = by_shape[(64, False, False, 8192, 512)]
    w_routed_base = by_shape[(64, False, False, 4096, 1024)]
    if w_routed_long != w_routed_tiny or w_routed_long != w_routed_base:
        rules.append(
            nv_tuning.NvidiaAttentionRule(
                d=64,
                skip_dense_routing=False,
                min_seq=8192,
                min_selected_key_rows=1024,
                cfg=w_routed_long,
            )
        )
    if w_routed_tiny != w_routed_base:
        rules.append(
            nv_tuning.NvidiaAttentionRule(
                d=64,
                skip_dense_routing=False,
                min_seq=8192,
                cfg=w_routed_tiny,
            )
        )
    rules.append(nv_tuning.NvidiaAttentionRule(d=64, cfg=w_routed_base))
    rules.append(
        nv_tuning.NvidiaAttentionRule(d=128, cfg=by_shape[(128, False, False, 8192, 1024)])
    )
    return tuple(rules)


def _prepare_nv_minmax(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, MinmaxScoreConfig | None]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(
        lambda cfg: nv_backend.make_backend(
            replace(prod, minmax_score=MinmaxScoreTuning(rules=(MinmaxScoreRule(cfg=cfg),)))
        )
    )
    return build_minmax_score_harness(
        dev,
        target,
        kernel=sparse_piper_minmax_scores_kernel,
        make_be=make_be,
        seed_base=110,
    )


def _prepare_nv_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    def _make_be_for(cfg: nv_tuning.NvidiaAttentionConfig) -> nv_backend.NvidiaBackend:
        d64_rule = nv_tuning.NvidiaAttentionRule(
            d=64,
            skip_dense_routing=True if cfg.block_m == 128 else None,
            has_coarse_residual=False if cfg.block_m == 128 else None,
            cfg=cfg,
        )
        fallback64 = nv_tuning.NvidiaAttentionRule(
            d=64,
            cfg=nv_tuning.NvidiaAttentionConfig(
                block_m=64,
                num_warps=cfg.num_warps,
                max_registers=cfg.max_registers,
            ),
        )
        d128_rule = nv_tuning.NvidiaAttentionRule(
            d=128,
            cfg=nv_tuning.NvidiaAttentionConfig(
                block_m=64,
                num_warps=4,
                max_registers=cfg.max_registers,
            ),
        )
        rules = (d64_rule, fallback64, d128_rule) if cfg.block_m == 128 else (d64_rule, d128_rule)
        return nv_backend.make_backend(
            replace(prod, attention=replace(prod.attention, rules=rules))
        )

    make_be = cache(_make_be_for)
    return build_attention_harness(
        dev,
        target,
        base_backend=nv_backend.BACKEND,
        workloads_for_shape=_attention_workloads,
        kernel=sparse_piper_attention_nvidia_kernel,
        make_be=make_be,
        seed_base=210,
    )


def _prepare_nv_prep(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[str, nv_tuning.NvidiaPrepConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, prep=cfg)))

    def _spills(
        _shape: str,
        cfg: nv_tuning.NvidiaPrepConfig,
        get_fixture: Callable[[AttentionWorkloadSpec], AttentionFixture],
    ) -> int:
        be = make_be(cfg)
        attn_probes: list[Callable[[], object]] = []
        for spec in _NV_PREP_ATTENTION_PROBES:
            fix = get_fixture(spec)
            attn_probes.append(lambda _fix=fix, _be=be: run_attention_fixture(_fix, _be))
        worst = triton_spills(sparse_piper_attention_nvidia_kernel, attn_probes)
        fused_probes: list[Callable[[], object]] = []
        for spec in _NV_PREP_SPARSE_PROBES:
            if nv_tuning.match_use_fused_prep(
                cfg,
                head_dim=spec.head_dim,
                sequence_length=spec.seq,
            ):
                fix = get_fixture(spec)
                fused_probes.append(lambda _fix=fix, _be=be: run_attention_fixture(_fix, _be))
        if fused_probes:
            worst = max(
                worst, triton_spills(sparse_piper_quantize_query_with_summary_kernel, fused_probes)
            )
        return worst

    return build_prep_harness(
        dev,
        workloads=_NV_PREP_WORKLOADS,
        make_be=make_be,
        spills_fn=_spills,
        seed_base=310,
    )


MINMAX_SCORE = register_stage(
    StageDefinition[int, MinmaxScoreConfig | None](
        stage_id="sparse_piper.minmax_score",
        backends=("cuda",),
        description=(
            "Tune NVIDIA FP32 min/max routing-score tiles across query-block regimes "
            "(Blackwell fused kernel; SM8x stays disabled on PyTorch fallback)."
        ),
        tuning=nv_tuning,
        rules_field="minmax_score",
        shapes=_NV_MINMAX_SHAPES,
        space=(
            FixedCandidate(
                None,
                reason="SM8x uses PyTorch minmax score path",
                when=Guard(
                    "SM8x does not enable fused minmax score kernel",
                    lambda t, _s: not t.supports_tma,
                ),
            ),
            CandidateFamily(
                MinmaxScoreConfig,
                name="MinmaxScoreConfig[blackwell]",
                when=Guard("Blackwell fused FP32 minmax scores", lambda t, _s: t.supports_tma),
                axes={
                    "block_m": (32, 64, 128),
                    "block_n": (32, 64),
                    "block_k": (16, 32),
                    "lds_only_fences": False,
                },
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, q_blocks: nv_tuning.match_minmax_score_config(
            arch.minmax_score, query_blocks=q_blocks
        ),
        build_rules=_build_nv_minmax_rules,
        candidate_rule=_nv_minmax_candidate_rule,
        prepare=_prepare_nv_minmax,
        coarse_anchor_only=False,
    )
)

ATTENTION = register_stage(
    StageDefinition[NvidiaAttentionShape, nv_tuning.NvidiaAttentionConfig](
        stage_id="sparse_piper.attention",
        backends=("cuda",),
        description=(
            "Tune NVIDIA paired-K128 Gluon attention tile size, warp count, and register cap "
            "across SM8x cp.async and SM12x TMA regimes."
        ),
        tuning=nv_tuning,
        rules_field="attention",
        shapes=_attention_shapes_for_target,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[cp_async]",
                when=Guard("SM8x cp.async recurrence", lambda t, _s: not t.supports_tma),
                axes={
                    "block_m": 64,
                    "num_warps": 4,
                    "max_registers": (None, 128, 168, 192),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[tma_d64_skip]",
                when=Guard(
                    "SM12x TMA D64 full-keep without coarse residual",
                    lambda t, s: t.supports_tma and s[0] == 64 and s[1] and not s[2],
                ),
                axes={
                    "block_m": (64, 128),
                    "num_warps": 4,
                    "max_registers": (None, 168),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[tma_d64_coarse]",
                when=Guard(
                    "SM12x TMA D64 full-keep with coarse residual",
                    lambda t, s: t.supports_tma and s[0] == 64 and s[1] and s[2],
                ),
                axes={
                    "block_m": 64,
                    "num_warps": (2, 4),
                    "max_registers": (None, 168),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[tma_d64_routed]",
                when=Guard(
                    "SM12x TMA D64 routed attention",
                    lambda t, s: t.supports_tma and s[0] == 64 and not s[1],
                ),
                axes={
                    "block_m": 64,
                    "num_warps": (2, 4),
                    "max_registers": (None, 168),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[tma_d128]",
                when=Guard(
                    "SM12x TMA D128 split-accumulator recurrence",
                    lambda t, s: t.supports_tma and s[0] == 128,
                ),
                axes={
                    "block_m": 64,
                    "num_warps": 4,
                    "max_registers": (None, 168),
                },
            ),
        ),
        spill_key=lambda s, c: (s[0], s[1], s[2], c),
        prod_cfg=lambda arch, s: nv_tuning.match_attention_rule(
            arch.attention,
            head_dim=s[0],
            query_rows=s[3],
            key_rows=s[3],
            skip_dense_routing=s[1],
            has_coarse_residual=s[2],
            selected_key_rows=s[4],
        ),
        build_rules=_build_nv_attention_rules,
        candidate_rule=_nv_attention_candidate_rule,
        prepare=_prepare_nv_attention,
        coarse_anchor_only=False,
    )
)

PREP = register_stage(
    StageDefinition[str, nv_tuning.NvidiaPrepConfig](
        stage_id="sparse_piper.prep",
        backends=("cuda",),
        description=(
            "Tune NVIDIA D64 full-keep routing bypass and fused Q/K summary sequence crossovers."
        ),
        tuning=nv_tuning,
        patch_field="prep",
        shapes=("prep",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaPrepConfig,
                name="NvidiaPrepConfig[sm12x]",
                when=Guard("SM12x TMA fused-prep crossovers", lambda t, _s: t.supports_tma),
                axes={
                    "skip_dense_routing_d64": (True, False),
                    "fused_prep_min_seq_d64": (0, 1024, 2048, 4096),
                    "fused_prep_min_seq_d128": (0, 512, 1024, 2048),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaPrepConfig,
                name="NvidiaPrepConfig[sm8x]",
                when=Guard("SM8x cp.async fused-prep crossovers", lambda t, _s: not t.supports_tma),
                axes={
                    "skip_dense_routing_d64": (True, False),
                    "fused_prep_min_seq_d64": (0, 1024, 2048),
                    "fused_prep_min_seq_d128": (0, 512, 1024),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.skip_dense_routing_d64,
            c.fused_prep_min_seq_d64 <= 4096,
            c.fused_prep_min_seq_d128 <= 2048,
        ),
        prod_cfg=lambda arch, _s: arch.prep,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_prep,
        coarse_anchor_only=False,
    )
)

__all__ = ["ATTENTION", "MINMAX_SCORE", "PREP"]
