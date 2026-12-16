"""NVIDIA SM80..SM121 Model C autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from collections.abc import Callable

import torch

from piper_kernels._input_activations import InputActivation
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import kernels as nv_kernels
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe._tuning import Int8PrefillConfig
from piper_kernels.ops._moe.kernels import (
    moe_int8_down_fused_kernel,
    moe_int8_gemv_kernel,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    compress_rules,
    max_kernel_spills,
    register_stage,
)
from ._harness import (
    INT8_PREFILL_BLOCK_M_GUARD,
    MoEFixture,
    MoEWorkloadSpec,
    make_moe_field_prepare,
    make_moe_fixture,
    make_moe_runner,
    make_trellis_gluon_prepare,
    register_epilogue_stage,
    register_int8_prefill_stage,
    register_trellis_scratch_stage,
)

_NV = VendorPlugin(
    ("cuda",),
    nv_tuning,
    nv_tuning.resolve_arch_tuning,
    nv_backend.make_backend,
)

_NV_INT8_PREFILL_SHAPES: tuple[int, ...] = (16, 32, 128)

_NV_INT8_GEMV_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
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
        rows=4,
        num_slots=32,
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
    MoEWorkloadSpec(
        rows=16,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
    MoEWorkloadSpec(
        rows=32,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=2,
        weight_kind="convrot_int8",
    ),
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


# ---------------------------------------------------------------------------
# NVIDIA INT8 grouped prefill (writable -> int8_prefill.rules)
# ---------------------------------------------------------------------------

INT8_PREFILL = register_int8_prefill_stage(
    _NV,
    description="Tune NVIDIA INT8 grouped MoE prefill GEMM tiles across avg_m=16..128.",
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
            where=(INT8_PREFILL_BLOCK_M_GUARD,),
        ),
    ),
    spill_avg_m=32,
    seed_spill=701,
)


# ---------------------------------------------------------------------------
# NVIDIA INT8 decode GEMV (writable -> int8_gemv)
# ---------------------------------------------------------------------------

INT8_GEMV = _NV.register_field_stage(
    stage_id="moe.int8_gemv",
    description="Tune NVIDIA INT8 MoE decode GEMV warp widths, block_m, and avg_m cutoff.",
    patch_field="int8_gemv",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaInt8GemvConfig,
            axes={
                "m1_warps_n": (2, 4, 8),
                "batched_max_avg_m": (2, 4, 8),
                "batched_block_m": (4, 8),
                "batched_warps_n": (2, 4, 8),
                "unbatched_max_rows": (1, 2, 4),
                "fused_down_max_pair_ratio_denom": (0, 4),
                "fused_down_rows_per_warp": (1, 2),
            },
        ),
    ),
    spill_key=lambda _s, c: (
        c.m1_warps_n,
        c.batched_block_m,
        c.batched_warps_n,
        c.fused_down_rows_per_warp,
    ),
    prepare=make_moe_field_prepare(
        _NV,
        "int8_gemv",
        workloads=_NV_INT8_GEMV_WORKLOADS,
        spill_pairs=(
            (moe_int8_gemv_kernel, (_NV_INT8_GEMV_WORKLOADS[0], _NV_INT8_GEMV_WORKLOADS[3])),
            (moe_int8_down_fused_kernel, (_NV_INT8_GEMV_WORKLOADS[0],)),
        ),
        seed_base=200,
    ),
    # Cold-L2 CUDA Graph eliminates Python dispatch gaps while reading cold weights from DRAM.
    use_cuda_graph=True,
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
    make_be = _NV.rules_backend(
        target, "trellis_gemv", _nv_trellis_gemv_candidate_rule, prepend=True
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
            probes = (
                (
                    nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
                    [lambda: moe_dispatch.run_moe_ffn(fix.operands, backend=be)],
                ),
            )
        else:
            unfused_fix, fused_fix = fixes
            fused_kernel = (
                nv_kernels.moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel
                if is_down
                else nv_kernels.moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel
            )
            probes = (
                (
                    nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,
                    [lambda: moe_dispatch.run_moe_ffn(unfused_fix.operands, backend=be)],
                ),
                (
                    fused_kernel,
                    [lambda: moe_dispatch.run_moe_ffn(fused_fix.operands, backend=be)],
                ),
            )
        return max_kernel_spills(target, probes)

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
        # Cold-L2 CUDA Graph eliminates Python dispatch gaps while reading cold weights from DRAM.
        use_cuda_graph=True,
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
        prepare=make_trellis_gluon_prepare(
            _NV,
            kernel=nv_kernels.moe_trellis_w8a8_gemm_nvidia_kernel,
            build_probe_rules=lambda shape, cfg: (
                nv_tuning.NvidiaTrellisGluonRule(is_bs256=shape[0], cfg=cfg),
                nv_tuning.NvidiaTrellisGluonRule(is_bs256=not shape[0], cfg=cfg),
            ),
            workloads_for_shape=_nv_trellis_gluon_workloads,
            spill_avg_m=32,
            seed_spill=760,
        ),
    )
)


# ---------------------------------------------------------------------------
# NVIDIA epilogue warps (writable -> epilogue)
# ---------------------------------------------------------------------------

EPILOGUE = register_epilogue_stage(
    _NV,
    description="Tune NVIDIA MoE prefill weighted-reduce and narrow activate-quant warps.",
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

TRELLIS_SCRATCH_BYTES = register_trellis_scratch_stage(
    _NV,
    description=(
        "Tune NVIDIA MoE Trellis prefill INT8 scratch decode window budget on "
        "chunked fallback workloads."
    ),
    extra_workloads=_NV_TRELLIS_SCRATCH_EXTRA_WORKLOADS,
)


# ---------------------------------------------------------------------------
# NVIDIA Programmatic Dependent Launch (writable -> use_pdl)
# ---------------------------------------------------------------------------

USE_PDL = _NV.register_pdl_stage(
    stage_id="moe.use_pdl",
    description="Tune NVIDIA Programmatic Dependent Launch (PDL) overlap for MoE decode.",
    enable_reason="PDL decode overlap across routing, Trellis GEMV, and reduce",
    prepare=make_moe_field_prepare(
        _NV,
        "use_pdl",
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=(
            (nv_kernels.moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel, (_NV_PDL_WORKLOADS[0],)),
            (nv_kernels.moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel, (_NV_PDL_WORKLOADS[0],)),
        ),
        seed_base=600,
    ),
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
