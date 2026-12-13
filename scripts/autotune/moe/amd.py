"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import kernels as amd_kernels
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
    match_int8_prefill_config,
)
from piper_kernels.ops._moe.kernels import (
    int8_moe_down_fused_kernel,
    int8_moe_gemv_kernel,
    int8_moe_grouped_gemm_kernel,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    StageDefinition,
    StageHarness,
    StageReport,
    compress_rules,
    register_stage,
    triton_spills,
)
from ._harness import (
    EPILOGUE_SPACE,
    MoEWorkloadSpec,
    build_epilogue_harness,
    build_int8_prefill_rules,
    build_moe_stage_harness,
    make_moe_fixture,
    make_moe_runner,
)

_RDNA4_LDS_CAP_BYTES = 65_536

_AMD_INT8_PREFILL_SHAPES: tuple[int, ...] = (16, 48, 128)

_AMD_INT8_GEMV_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=2,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=2,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=4,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=4,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=8,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
)

type _AmdTrellisGemvShape = tuple[bool, int, int]

_AMD_TRELLIS_GEMV_SHAPES: tuple[_AmdTrellisGemvShape, ...] = (
    (False, 256, 4),
    (True, 256, 1),
    (True, 256, 4),
    (True, 256, 8),
    (True, 256, 5),
    (True, 128, 4),
    (True, 64, 4),
)

type _AmdTrellisGluonShape = tuple[bool, int]

_AMD_TRELLIS_GLUON_SHAPES: tuple[_AmdTrellisGluonShape, ...] = tuple(
    (div128, avg_m) for div128 in (True, False) for avg_m in (0, 24, 192, 256)
)

_AMD_COOP_DECODE_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=512,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=512,
        top_k=4,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=768,
        top_k=4,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=4,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=768,
        top_k=8,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=8,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=8,
        num_slots=2,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=12,
        num_slots=2,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
)

_AMD_ACCUM_SEED_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=64,
        num_slots=4,
        hidden_size=4096,
        intermediate_size=2048,
        top_k=2,
        weight_kind="convrot_int8",
    ),
)


# ---------------------------------------------------------------------------
# AMD INT8 grouped prefill (writable -> int8_prefill.rules)
# ---------------------------------------------------------------------------


def _amd_int8_prefill_workloads(avg_m: int) -> tuple[MoEWorkloadSpec, ...]:
    rows = avg_m * 4
    return (
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_int8",
        ),
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=4096,
            intermediate_size=2048,
            top_k=2,
            weight_kind="convrot_int8",
        ),
    )


def _prepare_amd_int8_prefill(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, Int8PrefillConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(cfg: Int8PrefillConfig) -> amd_backend.AmdMoEBackend:
        return amd_backend.make_backend(
            replace(
                prod, int8_prefill=replace(prod.int8_prefill, rules=(Int8PrefillRule(cfg=cfg),))
            )
        )

    spill_fix = make_moe_fixture(dev, _amd_int8_prefill_workloads(48)[0], seed=801)

    def spills(_avg_m: int, cfg: Int8PrefillConfig) -> int:
        be = make_be(cfg)
        return triton_spills(
            int8_moe_grouped_gemm_kernel,
            [lambda: moe_dispatch.run_moe_ffn(spill_fix.operands, backend=be)],
            include_amd_sgpr=True,
        )

    def runners(avg_m: int) -> list[Callable[[Int8PrefillConfig], torch.Tensor]]:
        return [
            make_moe_runner(make_be, make_moe_fixture(dev, spec, seed=100 + avg_m + idx))
            for idx, spec in enumerate(_amd_int8_prefill_workloads(avg_m))
        ]

    return StageHarness(runners=runners, spills=spills)


INT8_PREFILL = register_stage(
    StageDefinition[int, Int8PrefillConfig](
        stage_id="moe.int8_prefill",
        backends=("hip",),
        description="Tune AMD RDNA4 INT8 grouped MoE prefill GEMM tiles across avg_m=16..128.",
        tuning=amd_tuning,
        rules_field="int8_prefill",
        shapes=_AMD_INT8_PREFILL_SHAPES,
        space=(
            CandidateFamily(
                Int8PrefillConfig,
                axes={
                    "block_m": (16, 32, 64, 128),
                    "block_n": (64, 128),
                    "block_k": (128, 256),
                    "num_warps": (4, 8),
                    "num_stages": (1, 2),
                    "lds_only_fences": True,
                    "use_iterative_ilp": True,
                },
                where=(
                    Guard(
                        "block_m <= avg_m (avoid over-padded M-tiles)",
                        lambda _t, m, c: c.block_m <= m,
                    ),
                    Guard(
                        "LDS fits within 64 KiB RDNA4 budget",
                        lambda _t, _m, c: (
                            c.num_stages * (c.block_m + c.block_n) * c.block_k
                            <= _RDNA4_LDS_CAP_BYTES
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda _m, c: c,
        prod_cfg=lambda arch, avg_m: match_int8_prefill_config(arch.int8_prefill, avg_m=avg_m),
        build_rules=build_int8_prefill_rules,
        candidate_rule=lambda avg_m, cfg: Int8PrefillRule(max_avg_m=avg_m, cfg=cfg),
        prepare=_prepare_amd_int8_prefill,
    )
)


# ---------------------------------------------------------------------------
# AMD INT8 decode GEMV (writable -> int8_gemv)
# ---------------------------------------------------------------------------


def _prepare_amd_int8_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdInt8GemvConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, int8_gemv=cfg)))
    return build_moe_stage_harness(
        dev,
        target,
        workloads=_AMD_INT8_GEMV_WORKLOADS,
        spill_pairs=(
            (int8_moe_gemv_kernel, (_AMD_INT8_GEMV_WORKLOADS[3],)),
            (int8_moe_down_fused_kernel, (_AMD_INT8_GEMV_WORKLOADS[0],)),
        ),
        make_be=make_be,
        seed_base=200,
        include_amd_sgpr=True,
    )


INT8_GEMV = register_stage(
    StageDefinition[str, amd_tuning.AmdInt8GemvConfig](
        stage_id="moe.int8_gemv",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 INT8 MoE decode GEMV batch cutoffs, warp width, fused-down rpw, "
            "and pair-ratio threshold."
        ),
        tuning=amd_tuning,
        patch_field="int8_gemv",
        shapes=("int8_gemv",),
        space=(
            CandidateFamily(
                amd_tuning.AmdInt8GemvConfig,
                axes={
                    "max_batched_rows": (2, 4, 8),
                    "unbatched_max_rows": (1, 2, 4),
                    "fused_down_max_pair_ratio_denom": (2, 4, 8),
                    "warps_n": (2, 4, 8),
                    "fused_down_rows_per_warp": (1, 2),
                    "batched_block_m": (4, 8),
                },
                where=(
                    Guard(
                        "unbatched_max_rows <= max_batched_rows",
                        lambda _t, _s, c: c.unbatched_max_rows <= c.max_batched_rows,
                    ),
                    Guard(
                        "batched_block_m fixed to 4 when batched INT8 GEMV is unreachable",
                        lambda _t, _s, c: (
                            c.unbatched_max_rows < c.max_batched_rows or c.batched_block_m == 4
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: (c.warps_n, c.fused_down_rows_per_warp, c.batched_block_m),
        prod_cfg=lambda arch, _s: arch.int8_gemv,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_int8_gemv,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# AMD Trellis W8A8 decode GEMV (writable -> trellis_gemv.rules)
# ---------------------------------------------------------------------------


def _amd_trellis_gemv_candidate_rule(
    shape: _AmdTrellisGemvShape,
    cfg: amd_tuning.AmdTrellisGemvConfig,
) -> amd_tuning.AmdTrellisGemvRule:
    batched, bs, bpr = shape
    if not batched:
        return amd_tuning.AmdTrellisGemvRule(batched=False, cfg=cfg)
    if bs == 256 and bpr == 1:
        return amd_tuning.AmdTrellisGemvRule(
            batched=True, block_size=256, bpr_values=(1, 2, 3), cfg=cfg
        )
    if bs == 256 and bpr == 4:
        return amd_tuning.AmdTrellisGemvRule(batched=True, block_size=256, bpr_values=(4,), cfg=cfg)
    if bs == 256 and bpr == 8:
        return amd_tuning.AmdTrellisGemvRule(
            batched=True, block_size=256, bpr_values=(8, 12, 16), cfg=cfg
        )
    return amd_tuning.AmdTrellisGemvRule(batched=True, block_size=bs, cfg=cfg)


def build_amd_trellis_gemv_rules(
    report: StageReport[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig],
) -> tuple[amd_tuning.AmdTrellisGemvRule, ...]:
    """Emit ordered AMD Trellis GEMV bucket rules plus the unconditional ``1w`` catch-all."""
    by_shape = {r.shape: r.winner for r in report.results}
    rules = [
        _amd_trellis_gemv_candidate_rule(shape, by_shape[shape])
        for shape in _AMD_TRELLIS_GEMV_SHAPES
        if shape in by_shape
    ]
    unbatched_cfg = by_shape.get(
        (False, 256, 4),
        amd_tuning.AmdTrellisGemvConfig(kind="1w", num_warps=1, rows_per_warp=1, unroll_k=1),
    )
    rules.append(amd_tuning.AmdTrellisGemvRule(cfg=unbatched_cfg))
    return tuple(rules)


def _amd_trellis_gemv_workloads(shape: _AmdTrellisGemvShape) -> tuple[MoEWorkloadSpec, ...]:
    batched, bs, bpr = shape
    rows = 4 if batched else 1
    width = bs * bpr
    return (
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=width,
            intermediate_size=max(bs, width // 2) if (width // 2) % bs == 0 else width,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=bs,
        ),
    )


def _prepare_amd_trellis_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(
        shape: _AmdTrellisGemvShape, cfg: amd_tuning.AmdTrellisGemvConfig
    ) -> amd_backend.AmdMoEBackend:
        rule = _amd_trellis_gemv_candidate_rule(shape, cfg)
        return amd_backend.make_backend(
            replace(
                prod,
                trellis_gemv=replace(prod.trellis_gemv, rules=(rule, *prod.trellis_gemv.rules)),
            )
        )

    spill_fixtures = {
        shape: make_moe_fixture(
            dev,
            _amd_trellis_gemv_workloads(shape)[0],
            seed=820 + idx,
        )
        for idx, shape in enumerate(_AMD_TRELLIS_GEMV_SHAPES)
    }
    kernel_by_kind = {
        "1w": amd_kernels.trellis_moe_int8_dot4_gemv_kernel,
        "batched_short": amd_kernels.trellis_moe_int8_batched_kernel,
        "batched_lds": amd_kernels.trellis_moe_int8_batched_kernel,
        "batched_general": amd_kernels.trellis_moe_int8_batched_kernel,
    }

    def spills(shape: _AmdTrellisGemvShape, cfg: amd_tuning.AmdTrellisGemvConfig) -> int:
        be = make_be(shape, cfg)
        fix = spill_fixtures[shape]
        return triton_spills(
            kernel_by_kind[cfg.kind],
            [lambda: moe_dispatch.run_moe_ffn(fix.operands, backend=be)],
            include_amd_sgpr=True,
        )

    def runners(
        shape: _AmdTrellisGemvShape,
    ) -> list[Callable[[amd_tuning.AmdTrellisGemvConfig], torch.Tensor]]:
        return [
            make_moe_runner(
                lambda cfg, s=shape: make_be(s, cfg),
                make_moe_fixture(dev, spec, seed=300 + shape[1] + shape[2] + idx),
            )
            for idx, spec in enumerate(_amd_trellis_gemv_workloads(shape))
        ]

    return StageHarness(runners=runners, spills=spills)


TRELLIS_GEMV = register_stage(
    StageDefinition[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig](
        stage_id="moe.trellis_gemv",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Trellis W8A8 MoE GEMV kernel selection (1w/batched_short/"
            "batched_lds/batched_general) and unroll_k across block sizes and bpr buckets."
        ),
        tuning=amd_tuning,
        rules_field="trellis_gemv",
        shapes=_AMD_TRELLIS_GEMV_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[1w]",
                axes={
                    "kind": "1w",
                    "num_warps": 1,
                    "rows_per_warp": 1,
                    "unroll_k": (1, 2, 4),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_short]",
                when=Guard(
                    "batched bs=256 short bpr in (1, 2, 3)",
                    lambda _t, s: s == (True, 256, 1),
                ),
                axes={
                    "kind": "batched_short",
                    "num_warps": 4,
                    "rows_per_warp": 4,
                    "unroll_k": (1, 2),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_lds_4w]",
                when=Guard(
                    "batched bs=256 LDS-eligible bpr in (4, 8, 12, 16)",
                    lambda _t, s: s in ((True, 256, 4), (True, 256, 8)),
                ),
                axes={
                    "kind": "batched_lds",
                    "num_warps": 4,
                    "rows_per_warp": 1,
                    "unroll_k": (1, 2),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_lds_8w]",
                when=Guard(
                    "batched bs=256 deep LDS bpr in (8, 12, 16)",
                    lambda _t, s: s == (True, 256, 8),
                ),
                axes={
                    "kind": "batched_lds",
                    "num_warps": 8,
                    "rows_per_warp": 1,
                    "unroll_k": (1, 2),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_general]",
                when=Guard("batched decode bs in (64, 128, 256)", lambda _t, s: s[0]),
                axes={
                    "kind": "batched_general",
                    "num_warps": 4,
                    "rows_per_warp": 1,
                    "unroll_k": (1, 2),
                },
            ),
        ),
        spill_key=lambda s, c: (s, c),
        prod_cfg=lambda arch, s: amd_tuning.match_trellis_gemv_config(
            arch.trellis_gemv, batched=s[0], block_size=s[1], blocks_per_row=s[2]
        ),
        build_rules=build_amd_trellis_gemv_rules,
        candidate_rule=_amd_trellis_gemv_candidate_rule,
        prepare=_prepare_amd_trellis_gemv,
    )
)


# ---------------------------------------------------------------------------
# AMD Trellis Gluon LDS W8A8 WMMA prefill (writable -> trellis_gluon.rules)
# ---------------------------------------------------------------------------


def build_amd_trellis_gluon_rules(
    report: StageReport[_AmdTrellisGluonShape, amd_tuning.AmdTrellisGluonConfig],
) -> tuple[amd_tuning.AmdTrellisGluonRule, ...]:
    """Losslessly emit fallback (max_avg_m=0) + compressed ``(div128, avg_m)`` WMMA rules."""
    by_shape = {r.shape: r.winner for r in report.results}
    rules: list[amd_tuning.AmdTrellisGluonRule] = []
    for div128 in (True, False):
        if (div128, 0) in by_shape:
            rules.append(
                amd_tuning.AmdTrellisGluonRule(
                    div128=div128, max_avg_m=0, cfg=by_shape[(div128, 0)]
                )
            )
        pos_results = [r for r in report.results if r.shape[0] is div128 and r.shape[1] > 0]
        compressed = compress_rules(
            pos_results,
            exact_key=lambda s: s[0],
            range_key=lambda s: s[1],
        )
        for _key, bound, cfg in compressed:
            rules.append(amd_tuning.AmdTrellisGluonRule(div128=div128, max_avg_m=bound, cfg=cfg))
    return tuple(rules)


def _amd_trellis_gluon_candidate_rule(
    shape: _AmdTrellisGluonShape,
    cfg: amd_tuning.AmdTrellisGluonConfig,
) -> amd_tuning.AmdTrellisGluonRule:
    div128, avg_m = shape
    bound = 0 if avg_m == 0 else (None if avg_m == 256 else avg_m)
    return amd_tuning.AmdTrellisGluonRule(div128=div128, max_avg_m=bound, cfg=cfg)


def _amd_trellis_gluon_prod(
    arch: amd_tuning.AmdArchTuning, shape: _AmdTrellisGluonShape
) -> amd_tuning.AmdTrellisGluonConfig:
    div128, avg_m = shape
    cfg = amd_tuning.match_trellis_gluon_config(
        arch.trellis_gluon, avg_m=avg_m, block_size=256 if div128 else 64
    )
    assert cfg is not None
    return cfg


def _amd_trellis_gluon_workloads(shape: _AmdTrellisGluonShape) -> tuple[MoEWorkloadSpec, ...]:
    div128, avg_m = shape
    bs = 256 if div128 else 64
    rows = max(16, avg_m) * 2
    return (
        MoEWorkloadSpec(
            rows=rows,
            num_slots=4,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=bs,
        ),
    )


def _prepare_amd_trellis_gluon(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_AmdTrellisGluonShape, amd_tuning.AmdTrellisGluonConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(
        shape: _AmdTrellisGluonShape, cfg: amd_tuning.AmdTrellisGluonConfig
    ) -> amd_backend.AmdMoEBackend:
        div128 = shape[0]
        return amd_backend.make_backend(
            replace(
                prod,
                trellis_gluon=replace(
                    prod.trellis_gluon,
                    rules=(
                        amd_tuning.AmdTrellisGluonRule(div128=div128, cfg=cfg),
                        amd_tuning.AmdTrellisGluonRule(div128=not div128, cfg=cfg),
                    ),
                ),
            )
        )

    spill_fixtures = {
        div128: make_moe_fixture(
            dev, _amd_trellis_gluon_workloads((div128, 24))[0], seed=860 + int(div128)
        )
        for div128 in (True, False)
    }

    def spills(shape: _AmdTrellisGluonShape, cfg: amd_tuning.AmdTrellisGluonConfig) -> int:
        be = make_be(shape, cfg)
        fix = spill_fixtures[shape[0]]
        return triton_spills(
            amd_kernels.amd_trellis_moe_gluon_w8a8_kernel,
            [lambda: moe_dispatch.run_moe_ffn(fix.operands, backend=be)],
            include_amd_sgpr=True,
        )

    def runners(
        shape: _AmdTrellisGluonShape,
    ) -> list[Callable[[amd_tuning.AmdTrellisGluonConfig], torch.Tensor]]:
        return [
            make_moe_runner(
                lambda cfg, s=shape: make_be(s, cfg),
                make_moe_fixture(dev, spec, seed=400 + int(shape[0]) * 100 + shape[1] + idx),
            )
            for idx, spec in enumerate(_amd_trellis_gluon_workloads(shape))
        ]

    return StageHarness(runners=runners, spills=spills)


TRELLIS_GLUON = register_stage(
    StageDefinition[_AmdTrellisGluonShape, amd_tuning.AmdTrellisGluonConfig](
        stage_id="moe.trellis_gluon",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Gluon LDS W8A8 WMMA grouped MoE prefill tiles across "
            "div128/non-div128 and fallback/24/192/256 avg_m tiers."
        ),
        tuning=amd_tuning,
        rules_field="trellis_gluon",
        shapes=_AMD_TRELLIS_GLUON_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdTrellisGluonConfig,
                name="AmdTrellisGluonConfig[fallback_m16]",
                when=Guard("fallback bucket_block_m=16 tier (avg_m == 0)", lambda _t, s: s[1] == 0),
                axes={
                    "block_m": 16,
                    "block_n": (32, 64),
                    ("num_warps", "warps_m"): ((4, 1), (8, 1)),
                    "block_k": (64, 128),
                    "num_stages": (1, 2),
                },
                where=(
                    Guard(
                        "block_k matches div128 tier (128 vs 64)",
                        lambda _t, s, c: c.block_k == (128 if s[0] else 64),
                    ),
                    Guard(
                        "WMMA warp grid & 64 KiB LDS budget",
                        lambda _t, _s, c: (
                            c.block_n >= max(16, 4 * c.num_warps)
                            and c.num_stages * (c.block_m + c.block_n) * c.block_k
                            <= _RDNA4_LDS_CAP_BYTES
                        ),
                    ),
                ),
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGluonConfig,
                name="AmdTrellisGluonConfig[prefill]",
                when=Guard("normal prefill avg_m > 0 tiers", lambda _t, s: s[1] > 0),
                axes={
                    "block_m": (32, 64, 128, 256),
                    "block_n": (32, 64, 128),
                    ("num_warps", "warps_m"): ((4, 2), (8, 2), (8, 4), (16, 4), (16, 8)),
                    "block_k": (64, 128),
                    "num_stages": (1, 2),
                },
                where=(
                    Guard(
                        "block_k matches div128 tier (128 vs 64)",
                        lambda _t, s, c: c.block_k == (128 if s[0] else 64),
                    ),
                    Guard(
                        "block_m <= max(32, avg_m)",
                        lambda _t, s, c: c.block_m <= max(32, s[1]),
                    ),
                    Guard(
                        "WMMA warp grid & 64 KiB LDS budget",
                        lambda _t, _s, c: (
                            c.block_m >= 16 * c.warps_m
                            and c.block_n >= max(16, 4 * c.num_warps)
                            and c.num_stages * (c.block_m + c.block_n) * c.block_k
                            <= _RDNA4_LDS_CAP_BYTES
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda s, c: (s[0], c),
        prod_cfg=_amd_trellis_gluon_prod,
        build_rules=build_amd_trellis_gluon_rules,
        candidate_rule=_amd_trellis_gluon_candidate_rule,
        prepare=_prepare_amd_trellis_gluon,
    )
)


# ---------------------------------------------------------------------------
# AMD epilogue & scratch budget (writable -> epilogue)
# ---------------------------------------------------------------------------


def _prepare_amd_epilogue(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, EpilogueConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, epilogue=cfg)))
    return build_epilogue_harness(dev, target, make_be=make_be, include_amd_sgpr=True)


EPILOGUE = register_stage(
    StageDefinition[str, EpilogueConfig](
        stage_id="moe.epilogue",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 MoE prefill weighted-reduce warps, narrow activate-quant warps, "
            "and Trellis prefill scratch budget."
        ),
        tuning=amd_tuning,
        patch_field="epilogue",
        shapes=("epilogue",),
        space=EPILOGUE_SPACE,
        spill_key=lambda _s, c: (c.weighted_reduce_prefill_warps, c.activate_prefill_narrow_warps),
        prod_cfg=lambda arch, _s: arch.epilogue,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_epilogue,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# AMD cooperative decode thresholds & cliff padding (writable -> coop_decode)
# ---------------------------------------------------------------------------


def _prepare_amd_coop_decode(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdCoopDecodeConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, coop_decode=cfg)))
    return build_moe_stage_harness(
        dev,
        target,
        workloads=_AMD_COOP_DECODE_WORKLOADS,
        spill_pairs=(
            (amd_kernels.trellis_moe_int8_dot4_up_swiglu_kernel, (_AMD_COOP_DECODE_WORKLOADS[2],)),
            (
                amd_kernels.trellis_moe_int8_dot4_down_fused_coop_kernel,
                (_AMD_COOP_DECODE_WORKLOADS[2],),
            ),
        ),
        make_be=make_be,
        seed_base=600,
        include_amd_sgpr=True,
    )


COOP_DECODE = register_stage(
    StageDefinition[str, amd_tuning.AmdCoopDecodeConfig](
        stage_id="moe.coop_decode",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 cooperative Trellis decode max_avg_m, grid cliff padding, "
            "and fused-down min_top_k / max_bpr cutoffs."
        ),
        tuning=amd_tuning,
        patch_field="coop_decode",
        shapes=("coop_decode",),
        space=(
            CandidateFamily(
                amd_tuning.AmdCoopDecodeConfig,
                axes={
                    "max_avg_m": (4, 8, 16),
                    "coop_grid_pad_ctas": (1, 4, 8),
                    "fused_down_coop_min_top_k": (2, 4, 8),
                    "fused_down_coop_max_bpr": (2, 3, 4),
                },
            ),
        ),
        spill_key=lambda _s, c: c.coop_grid_pad_ctas,
        prod_cfg=lambda arch, _s: arch.coop_decode,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_coop_decode,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# AMD GFX1201 INT8 accumulator seed (writable -> use_accumulator_seed)
# ---------------------------------------------------------------------------


def _prepare_amd_accum_seed(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, bool]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda on: amd_backend.make_backend(replace(prod, use_accumulator_seed=on)))
    return build_moe_stage_harness(
        dev,
        target,
        workloads=_AMD_ACCUM_SEED_WORKLOADS,
        spill_pairs=((int8_moe_grouped_gemm_kernel, _AMD_ACCUM_SEED_WORKLOADS),),
        make_be=make_be,
        seed_base=700,
        include_amd_sgpr=True,
    )


USE_ACCUMULATOR_SEED = register_stage(
    StageDefinition[str, bool](
        stage_id="moe.use_accumulator_seed",
        backends=("hip",),
        description="Tune AMD RDNA4 INT8 grouped GEMM accumulator carry seed workaround.",
        tuning=amd_tuning,
        patch_field="use_accumulator_seed",
        shapes=("use_accumulator_seed",),
        space=(
            FixedCandidate(False, reason="zero accumulator seed (no RDNA4 carry workaround)"),
            FixedCandidate(True, reason="GFX1201 INT8 accumulator seed on K>=4096 grouped prefill"),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.use_accumulator_seed,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=_prepare_amd_accum_seed,
        coarse_anchor_only=False,
    )
)


__all__ = [
    "COOP_DECODE",
    "EPILOGUE",
    "INT8_GEMV",
    "INT8_PREFILL",
    "TRELLIS_GEMV",
    "TRELLIS_GLUON",
    "USE_ACCUMULATOR_SEED",
    "build_amd_trellis_gemv_rules",
    "build_amd_trellis_gluon_rules",
]
