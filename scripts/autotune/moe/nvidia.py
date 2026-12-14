"""NVIDIA SM80..SM121 Model C autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._input_activations import InputActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import kernels as nv_kernels
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe._tuning import (
    EpilogueConfig,
    Int8PrefillConfig,
    Int8PrefillRule,
    match_int8_prefill_config,
)
from piper_kernels.ops._moe.kernels import (
    moe_int8_down_fused_kernel,
    moe_int8_gemv_kernel,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    compress_rules,
    register_stage,
    triton_spills,
)
from ._harness import (
    EPILOGUE_SPACE,
    TRELLIS_SCRATCH_SPACE,
    MoEFixture,
    MoEWorkloadSpec,
    build_epilogue_harness,
    build_int8_prefill_harness,
    build_int8_prefill_rules,
    build_moe_stage_harness,
    build_trellis_gluon_harness,
    build_trellis_scratch_harness,
    make_moe_fixture,
    make_moe_runner,
)

_NV_INT8_PREFILL_SHAPES: tuple[int, ...] = (16, 32, 128)

_NV_INT8_GEMV_WORKLOADS: tuple[MoEWorkloadSpec, ...] = tuple(
    MoEWorkloadSpec(
        rows=rows,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    )
    for rows in (1, 8, 16, 32)
)

type _NvTrellisGemvShape = tuple[bool, bool, int]

_NV_TRELLIS_GEMV_SHAPES: tuple[_NvTrellisGemvShape, ...] = tuple(
    (batched, is_down, bs)
    for batched in (False, True)
    for is_down in (True, False)
    for bs in (256, 128, 64)
)

type _NvTrellisGluonShape = tuple[bool, int]

_NV_TRELLIS_GLUON_SHAPES: tuple[_NvTrellisGluonShape, ...] = tuple(
    (is_bs256, avg_m) for is_bs256 in (True, False) for avg_m in (16, 32, 64, 128)
)

_NV_PDL_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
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
        rows=4,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
)


def _require_nv_prod(target: AcceleratorTarget) -> nv_tuning.NvidiaArchTuning:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    return prod


# ---------------------------------------------------------------------------
# NVIDIA INT8 grouped prefill (writable -> int8_prefill.rules)
# ---------------------------------------------------------------------------


def _prepare_nv_int8_prefill(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, Int8PrefillConfig]:
    prod = _require_nv_prod(target)
    make_be = cache(
        lambda cfg: nv_backend.make_backend(
            replace(
                prod, int8_prefill=replace(prod.int8_prefill, rules=(Int8PrefillRule(cfg=cfg),))
            )
        )
    )
    return build_int8_prefill_harness(dev, make_be=make_be, spill_avg_m=32, seed_spill=701)


INT8_PREFILL = register_stage(
    StageDefinition[int, Int8PrefillConfig](
        stage_id="moe.int8_prefill",
        backends=("cuda",),
        description="Tune NVIDIA INT8 grouped MoE prefill GEMM tiles across avg_m=16..128.",
        tuning=nv_tuning,
        rules_field="int8_prefill",
        shapes=_NV_INT8_PREFILL_SHAPES,
        space=(
            CandidateFamily(
                Int8PrefillConfig,
                axes={
                    "block_m": (16, 32, 64, 128),
                    "block_n": (64, 128),
                    "block_k": Refine((64, 128), coarse=128),
                    "num_warps": (4, 8),
                    "num_stages": Refine((2, 3), coarse=3),
                    "lds_only_fences": False,
                    "use_iterative_ilp": False,
                },
                where=(
                    Guard(
                        "block_m <= avg_m (avoid over-padded M-tiles)",
                        lambda _t, m, c: c.block_m <= m,
                    ),
                ),
            ),
        ),
        spill_key=lambda _m, c: c,
        prod_cfg=lambda arch, avg_m: match_int8_prefill_config(arch.int8_prefill, avg_m=avg_m),
        build_rules=build_int8_prefill_rules,
        candidate_rule=lambda avg_m, cfg: Int8PrefillRule(max_avg_m=avg_m, cfg=cfg),
        prepare=_prepare_nv_int8_prefill,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA INT8 decode GEMV (writable -> int8_gemv)
# ---------------------------------------------------------------------------


def _prepare_nv_int8_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaInt8GemvConfig]:
    prod = _require_nv_prod(target)
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, int8_gemv=cfg)))
    return build_moe_stage_harness(
        dev,
        target,
        workloads=_NV_INT8_GEMV_WORKLOADS,
        spill_pairs=(
            (moe_int8_gemv_kernel, (_NV_INT8_GEMV_WORKLOADS[0], _NV_INT8_GEMV_WORKLOADS[1])),
            (moe_int8_down_fused_kernel, (_NV_INT8_GEMV_WORKLOADS[0],)),
        ),
        make_be=make_be,
        seed_base=200,
    )


INT8_GEMV = register_stage(
    StageDefinition[str, nv_tuning.NvidiaInt8GemvConfig](
        stage_id="moe.int8_gemv",
        backends=("cuda",),
        description="Tune NVIDIA INT8 MoE decode GEMV warp widths, block_m, and avg_m cutoff.",
        tuning=nv_tuning,
        patch_field="int8_gemv",
        shapes=("int8_gemv",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaInt8GemvConfig,
                axes={
                    "m1_warps_n": (2, 4, 8),
                    "batched_max_avg_m": (2, 4, 8),
                    "batched_block_m": (4, 8),
                    "batched_warps_n": (2, 4, 8),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.m1_warps_n, c.batched_block_m, c.batched_warps_n),
        prod_cfg=lambda arch, _s: arch.int8_gemv,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_int8_gemv,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Trellis W8A8 decode GEMV (writable -> trellis_gemv.rules)
# ---------------------------------------------------------------------------


def build_nvidia_trellis_gemv_rules(
    report: StageReport[_NvTrellisGemvShape, nv_tuning.NvidiaTrellisGemvConfig],
) -> tuple[nv_tuning.NvidiaTrellisGemvRule, ...]:
    """Emit exact per-``(batched, is_down, block_size)`` rules plus an unconditional catch-all."""
    by_shape = {r.shape: r.winner for r in report.results}
    ordered_shapes = [s for s in _NV_TRELLIS_GEMV_SHAPES if s in by_shape]
    if not ordered_shapes:
        raise ValueError("build_nvidia_trellis_gemv_rules received empty results")
    last_shape = ordered_shapes[-1]
    rules = [
        nv_tuning.NvidiaTrellisGemvRule(
            batched=batched, is_down=is_down, block_size=bs, cfg=by_shape[(batched, is_down, bs)]
        )
        for batched, is_down, bs in ordered_shapes[:-1]
    ]
    rules.append(nv_tuning.NvidiaTrellisGemvRule(cfg=by_shape[last_shape]))
    return tuple(rules)


def _nv_trellis_gemv_candidate_rule(
    shape: _NvTrellisGemvShape,
    cfg: nv_tuning.NvidiaTrellisGemvConfig,
) -> nv_tuning.NvidiaTrellisGemvRule:
    batched, is_down, bs = shape
    return nv_tuning.NvidiaTrellisGemvRule(batched=batched, is_down=is_down, block_size=bs, cfg=cfg)


def _nv_trellis_gemv_workloads(shape: _NvTrellisGemvShape) -> tuple[MoEWorkloadSpec, ...]:
    batched, is_down, bs = shape
    if batched:
        specs: tuple[tuple[int, int, int, int, InputActivation], ...] = (
            (4, 2048, 1024, 2, "swiglu"),
            (4, 4096, 2048, 2, "swiglu"),
        )
    elif not is_down:
        # Unbatched up_proj: gelu_tanh runs moe_trellis_dp4a_w8a8_gemv_nvidia_kernel (num_warps,
        # rows_per_warp, maxnreg) while swiglu runs moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel
        # (fused_maxnreg).
        specs = (
            (1, 2048, 1024, 4, "gelu_tanh"),
            (1, 2048, 1024, 4, "swiglu"),
            (1, 4096, 2048, 4, "swiglu"),
        )
    else:
        # Unbatched down_proj: top_k=1 disables use_fused_down so down_proj runs the unfused
        # kernel moe_trellis_dp4a_w8a8_gemv_nvidia_kernel (num_warps, rows_per_warp, maxnreg),
        # while top_k=4 runs moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel (fused_maxnreg).
        specs = (
            (1, 2048, 1024, 1, "swiglu"),
            (1, 2048, 1024, 4, "swiglu"),
            (1, 4096, 2048, 4, "swiglu"),
        )
    return tuple(
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=h,
            intermediate_size=inter,
            top_k=tk,
            weight_kind="convrot_trellis",
            block_size=bs,
            activation_fn=act,
        )
        for rows, h, inter, tk, act in specs
    )


def _prepare_nv_trellis_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_NvTrellisGemvShape, nv_tuning.NvidiaTrellisGemvConfig]:
    prod = _require_nv_prod(target)

    @cache
    def make_be(
        shape: _NvTrellisGemvShape, cfg: nv_tuning.NvidiaTrellisGemvConfig
    ) -> nv_backend.NvidiaMoEBackend:
        rule = _nv_trellis_gemv_candidate_rule(shape, cfg)
        return nv_backend.make_backend(
            replace(
                prod,
                trellis_gemv=replace(prod.trellis_gemv, rules=(rule, *prod.trellis_gemv.rules)),
            )
        )

    fixture_by_spec: dict[MoEWorkloadSpec, MoEFixture] = {}

    def _get_spill_fixture(spec: MoEWorkloadSpec) -> MoEFixture:
        if spec not in fixture_by_spec:
            fixture_by_spec[spec] = make_moe_fixture(dev, spec, seed=720 + len(fixture_by_spec))
        return fixture_by_spec[spec]

    spill_fixtures = {
        shape: tuple(
            _get_spill_fixture(spec)
            for spec in _nv_trellis_gemv_workloads(shape)[: (1 if shape[0] else 2)]
        )
        for shape in _NV_TRELLIS_GEMV_SHAPES
    }

    def spills(shape: _NvTrellisGemvShape, cfg: nv_tuning.NvidiaTrellisGemvConfig) -> int:
        batched, is_down, _bs = shape
        be = make_be(shape, cfg)
        fixes = spill_fixtures[shape]
        if batched:
            fix = fixes[0]
            return triton_spills(
                nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
                [lambda: moe_dispatch.run_moe_ffn(fix.operands, backend=be)],
            )
        unfused_fix, fused_fix = fixes
        fused_kernel = (
            nv_kernels.moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel
            if is_down
            else nv_kernels.moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel
        )
        return max(
            triton_spills(
                nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
                [lambda: moe_dispatch.run_moe_ffn(unfused_fix.operands, backend=be)],
            ),
            triton_spills(
                fused_kernel,
                [lambda: moe_dispatch.run_moe_ffn(fused_fix.operands, backend=be)],
            ),
        )

    def runners(
        shape: _NvTrellisGemvShape,
    ) -> list[Callable[[nv_tuning.NvidiaTrellisGemvConfig], torch.Tensor]]:
        return [
            make_moe_runner(
                lambda cfg, s=shape: make_be(s, cfg),
                make_moe_fixture(
                    dev, spec, seed=300 + int(shape[0]) * 50 + int(shape[1]) * 17 + shape[2] + idx
                ),
            )
            for idx, spec in enumerate(_nv_trellis_gemv_workloads(shape))
        ]

    return StageHarness(runners=runners, spills=spills)


TRELLIS_GEMV = register_stage(
    StageDefinition[_NvTrellisGemvShape, nv_tuning.NvidiaTrellisGemvConfig](
        stage_id="moe.trellis_gemv",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Trellis W8A8 MoE GEMV warps, rows_per_warp, and maxnreg across "
            "unbatched/batched x up/down x bs=256/128/64."
        ),
        tuning=nv_tuning,
        rules_field="trellis_gemv",
        shapes=_NV_TRELLIS_GEMV_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaTrellisGemvConfig,
                name="NvidiaTrellisGemvConfig[unbatched_fused]",
                when=Guard(
                    "M=1 unbatched GEMV where fused_maxnreg applies (up or bs>=128 down)",
                    lambda _t, s: (not s[0]) and ((not s[1]) or s[2] != 64),
                ),
                axes={
                    "num_warps": (1, 2, 4),
                    "rows_per_warp": (1, 2, 4),
                    "maxnreg": Refine((None, 64, 128), coarse=None),
                    "fused_maxnreg": (None, 64, 128),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaTrellisGemvConfig,
                name="NvidiaTrellisGemvConfig[plain]",
                when=Guard(
                    "batched GEMV or bs=64 down (no fused_maxnreg override)",
                    lambda _t, s: s[0] or (s[1] and s[2] == 64),
                ),
                axes={
                    "num_warps": (1, 2, 4),
                    "rows_per_warp": (1, 2, 4),
                    "maxnreg": Refine((None, 64, 128), coarse=None),
                    "fused_maxnreg": None,
                },
            ),
        ),
        spill_key=lambda s, c: (s, c),
        prod_cfg=lambda arch, s: nv_tuning.match_trellis_gemv_config(
            arch.trellis_gemv, batched=s[0], is_down=s[1], block_size=s[2]
        ),
        build_rules=build_nvidia_trellis_gemv_rules,
        candidate_rule=_nv_trellis_gemv_candidate_rule,
        prepare=_prepare_nv_trellis_gemv,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Trellis Gluon W8A8 grouped GEMM prefill (writable -> trellis_gluon.rules)
# ---------------------------------------------------------------------------


def build_nvidia_trellis_gluon_rules(
    report: StageReport[_NvTrellisGluonShape, nv_tuning.NvidiaTrellisGluonConfig],
) -> tuple[nv_tuning.NvidiaTrellisGluonRule, ...]:
    """Losslessly compress winning ``(is_bs256, avg_m)`` Gluon prefill configs into rules."""
    compressed = compress_rules(
        report.results,
        exact_key=lambda s: s[0],
        range_key=lambda s: s[1],
    )
    ordered = sorted(
        compressed,
        key=lambda row: (not row[0], row[1] is None, row[1] or 0),
    )
    return tuple(
        nv_tuning.NvidiaTrellisGluonRule(is_bs256=is_bs256, max_avg_m=bound, cfg=cfg)
        for is_bs256, bound, cfg in ordered
    )


def _nv_trellis_gluon_candidate_rule(
    shape: _NvTrellisGluonShape,
    cfg: nv_tuning.NvidiaTrellisGluonConfig,
) -> nv_tuning.NvidiaTrellisGluonRule:
    is_bs256, avg_m = shape
    return nv_tuning.NvidiaTrellisGluonRule(
        is_bs256=is_bs256, max_avg_m=None if avg_m == 128 else avg_m, cfg=cfg
    )


def _nv_trellis_gluon_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: _NvTrellisGluonShape
) -> nv_tuning.NvidiaTrellisGluonConfig:
    is_bs256, avg_m = shape
    cfg = nv_tuning.match_trellis_gluon_config(
        arch.trellis_gluon, avg_m=avg_m, block_size=256 if is_bs256 else 128
    )
    assert cfg is not None
    return cfg


def _nv_trellis_gluon_workloads(shape: _NvTrellisGluonShape) -> tuple[MoEWorkloadSpec, ...]:
    is_bs256, avg_m = shape
    bs = 256 if is_bs256 else 128
    rows = avg_m * 4
    return (
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=bs,
        ),
        MoEWorkloadSpec(
            rows=rows,
            num_slots=8,
            hidden_size=4096,
            intermediate_size=2048,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=bs,
        ),
    )


def _prepare_nv_trellis_gluon(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_NvTrellisGluonShape, nv_tuning.NvidiaTrellisGluonConfig]:
    prod = _require_nv_prod(target)

    @cache
    def make_be(
        shape: _NvTrellisGluonShape, cfg: nv_tuning.NvidiaTrellisGluonConfig
    ) -> nv_backend.NvidiaMoEBackend:
        is_bs256 = shape[0]
        return nv_backend.make_backend(
            replace(
                prod,
                trellis_gluon=replace(
                    prod.trellis_gluon,
                    rules=(
                        nv_tuning.NvidiaTrellisGluonRule(is_bs256=is_bs256, cfg=cfg),
                        nv_tuning.NvidiaTrellisGluonRule(is_bs256=not is_bs256, cfg=cfg),
                    ),
                ),
            )
        )

    return build_trellis_gluon_harness(
        dev,
        kernel=nv_kernels.moe_trellis_w8a8_gemm_nvidia_kernel,
        make_be=make_be,
        workloads_for_shape=_nv_trellis_gluon_workloads,
        spill_avg_m=32,
        seed_spill=760,
    )


TRELLIS_GLUON = register_stage(
    StageDefinition[_NvTrellisGluonShape, nv_tuning.NvidiaTrellisGluonConfig](
        stage_id="moe.trellis_gluon",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Trellis Gluon W8A8 grouped GEMM tiles and maxnreg across "
            "bs=256/128 and avg_m=16..128."
        ),
        tuning=nv_tuning,
        rules_field="trellis_gluon",
        shapes=_NV_TRELLIS_GLUON_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaTrellisGluonConfig,
                axes={
                    "block_m": (16, 32, 64, 128),
                    "block_n": (32, 64, 128),
                    ("warps_m", "warps_n"): ((1, 4), (2, 2), (2, 4), (4, 2), (4, 4)),
                    "maxnreg": (None, 128),
                },
                where=(
                    Guard(
                        "block_m <= avg_m (avoid over-padded M-tiles)",
                        lambda _t, s, c: c.block_m <= s[1],
                    ),
                    Guard(
                        "MMA warp grid fits tile (block_m >= 16*warps_m, block_n >= 8*warps_n)",
                        lambda _t, _s, c: (
                            c.block_m >= 16 * c.warps_m and c.block_n >= 8 * c.warps_n
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda s, c: (s[0], c),
        prod_cfg=_nv_trellis_gluon_prod,
        build_rules=build_nvidia_trellis_gluon_rules,
        candidate_rule=_nv_trellis_gluon_candidate_rule,
        prepare=_prepare_nv_trellis_gluon,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA epilogue warps (writable -> epilogue)
# ---------------------------------------------------------------------------


def _prepare_nv_epilogue(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, EpilogueConfig]:
    prod = _require_nv_prod(target)
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, epilogue=cfg)))
    return build_epilogue_harness(dev, target, make_be=make_be)


EPILOGUE = register_stage(
    StageDefinition[str, EpilogueConfig](
        stage_id="moe.epilogue",
        backends=("cuda",),
        description="Tune NVIDIA MoE prefill weighted-reduce and narrow activate-quant warps.",
        tuning=nv_tuning,
        patch_field="epilogue",
        shapes=("epilogue",),
        space=EPILOGUE_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.epilogue,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_epilogue,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Trellis prefill INT8 scratch budget (writable -> trellis_scratch_bytes)
# ---------------------------------------------------------------------------

# avg_m = 576 > TRELLIS_GLUON_W8A8_MAX_AVG_M (512) exercises long-context bs=256 fallback.
_NV_TRELLIS_SCRATCH_EXTRA_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=576,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=2048,
        top_k=8,
        weight_kind="convrot_trellis",
        block_size=256,
    ),
)


def _prepare_nv_trellis_scratch_bytes(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, int]:
    prod = _require_nv_prod(target)
    make_be = cache(
        lambda scratch: nv_backend.make_backend(replace(prod, trellis_scratch_bytes=scratch))
    )
    return build_trellis_scratch_harness(
        dev,
        target,
        make_be=make_be,
        extra_workloads=_NV_TRELLIS_SCRATCH_EXTRA_WORKLOADS,
    )


TRELLIS_SCRATCH_BYTES = register_stage(
    StageDefinition[str, int](
        stage_id="moe.trellis_scratch_bytes",
        backends=("cuda",),
        description=(
            "Tune NVIDIA MoE Trellis prefill INT8 scratch decode window budget on "
            "chunked fallback workloads."
        ),
        tuning=nv_tuning,
        patch_field="trellis_scratch_bytes",
        shapes=("trellis_scratch_bytes",),
        space=TRELLIS_SCRATCH_SPACE,
        spill_key=lambda _s, _v: True,
        prod_cfg=lambda arch, _s: arch.trellis_scratch_bytes,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, v: v,
        prepare=_prepare_nv_trellis_scratch_bytes,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Programmatic Dependent Launch (writable -> use_pdl)
# ---------------------------------------------------------------------------


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    prod = _require_nv_prod(target)
    make_be = cache(lambda on: nv_backend.make_backend(replace(prod, use_pdl=on)))
    return build_moe_stage_harness(
        dev,
        target,
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=(
            (nv_kernels.moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel, (_NV_PDL_WORKLOADS[0],)),
            (nv_kernels.moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel, (_NV_PDL_WORKLOADS[0],)),
        ),
        make_be=make_be,
        seed_base=600,
    )


USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="moe.use_pdl",
        backends=("cuda",),
        description="Tune NVIDIA Programmatic Dependent Launch (PDL) overlap for MoE decode.",
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("use_pdl",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL decode overlap across routing, Trellis GEMV, and reduce",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.use_pdl,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=_prepare_nv_use_pdl,
        coarse_anchor_only=False,
    )
)


__all__ = [
    "EPILOGUE",
    "INT8_GEMV",
    "INT8_PREFILL",
    "TRELLIS_GEMV",
    "TRELLIS_GLUON",
    "TRELLIS_SCRATCH_BYTES",
    "USE_PDL",
    "build_nvidia_trellis_gemv_rules",
    "build_nvidia_trellis_gluon_rules",
]
