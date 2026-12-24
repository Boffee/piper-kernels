"""NVIDIA SM80..SM121 Model C autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from piper_kernels._input_activations import InputActivation
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe._tuning import Int8PrefillConfig
from piper_kernels.ops._moe.contracts import TrellisGluonLaunchFn, TrellisGluonPrefillInputs

from ..engine import (
    CandidateFamily,
    ColdWeightRing,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    build_shaped_workload_harness,
    normalize_tile_cta_costs,
    prune_subsumed_rules,
    register_stage,
    run_cold_weight_ring,
)
from ._harness import (
    INT8_PREFILL_BLOCK_M_GUARD,
    MoEWorkloadSpec,
    make_moe_field_prepare,
    make_moe_fixture,
    make_trellis_gluon_operands,
    register_epilogue_stage,
    register_int8_prefill_stage,
    register_trellis_scratch_stage,
    run_moe_fixture,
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

# Canonical Gluon SMEM W8A8 MoE prefill tile geometries; wave-cost selector picks at runtime.
_NV_TRELLIS_GLUON_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 32),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (128, 64),
)
_GLUON_CALIB_SLOTS = 4
_GLUON_CALIB_K = 2048
_GLUON_CALIB_BLOCK_SIZE = 256
_GLUON_SPILL_BLOCK_SIZES = (256, 128, 64)
_GLUON_SPILL_DIMS = (64, 2, 512, 1024)  # (block_m, num_slots, out_features, in_features)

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
        spill_workloads=(_NV_INT8_GEMV_WORKLOADS[0], _NV_INT8_GEMV_WORKLOADS[3]),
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
    """Losslessly compress winning ``(batched, is_down, bs)`` GEMV configs into rules."""
    by_shape = {r.shape: r.winner for r in report.results}
    ordered_shapes = [s for s in _NV_TRELLIS_GEMV_SHAPES if s in by_shape]
    if not ordered_shapes:
        raise ValueError("build_nvidia_trellis_gemv_rules received empty results")
    default_batched = ordered_shapes[-1][0]
    default_is_down_by_batched = {batched: is_down for batched, is_down, _ in ordered_shapes}
    default_bs_by_pair = {(batched, is_down): bs for batched, is_down, bs in ordered_shapes}
    raw = [
        nv_tuning.NvidiaTrellisGemvRule(
            batched=None if batched is default_batched else batched,
            is_down=None if is_down is default_is_down_by_batched[batched] else is_down,
            block_size=None if bs == default_bs_by_pair[(batched, is_down)] else bs,
            cfg=by_shape[(batched, is_down, bs)],
        )
        for batched, is_down, bs in ordered_shapes
    ]
    return tuple(
        prune_subsumed_rules(
            raw,
            exact=lambda r: (r.batched, r.is_down, r.block_size),
            bounds=lambda _r: (),
            cfg=lambda r: r.cfg,
        )
    )


def _nv_trellis_gemv_candidate_rule(
    shape: _NvTrellisGemvShape,
    cfg: nv_tuning.NvidiaTrellisGemvConfig,
) -> nv_tuning.NvidiaTrellisGemvRule:
    batched, is_down, bs = shape
    return nv_tuning.NvidiaTrellisGemvRule(batched=batched, is_down=is_down, block_size=bs, cfg=cfg)


def _nv_trellis_gemv_workloads(shape: _NvTrellisGemvShape) -> tuple[MoEWorkloadSpec, ...]:
    batched, is_down, bs = shape
    if batched:
        # num_pairs = 4 * 4 = 16 == 2 * num_slots (8): max legal batched decode density
        # (active_m = 2 tokens per slot) under _use_trellis_batched_decode().
        specs: tuple[tuple[int, int, int, int, InputActivation], ...] = (
            (4, 2048, 1024, 4, "swiglu"),
            (4, 4096, 2048, 4, "swiglu"),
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
    return build_shaped_workload_harness(
        target,
        workloads=_nv_trellis_gemv_workloads,
        spill_workloads=lambda shape, _cfg: _nv_trellis_gemv_workloads(shape)[
            : (1 if shape[0] else 2)
        ],
        make_be=make_be,
        make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
        run_fixture=run_moe_fixture,
        seed_base=220,
        runner_seed=lambda shape, _spec, idx: (
            300 + int(shape[0]) * 50 + int(shape[1]) * 17 + shape[2] + idx
        ),
    )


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
# NVIDIA Trellis Gluon W8A8 grouped GEMM tile palette (writable -> trellis_gluon.tiles)
# ---------------------------------------------------------------------------


def _nv_trellis_gluon_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int]
) -> nv_tuning.NvidiaTrellisGluonTileConfig:
    for tile in arch.trellis_gluon.tiles:
        if (tile.block_m, tile.block_n) == shape:
            return replace(tile, cta_cost=1.0)
    raise ValueError(f"NVIDIA trellis_gluon.tiles is missing canonical shape {shape}")


def _build_nv_trellis_gluon_tiles_patch(
    report: StageReport[tuple[int, int], nv_tuning.NvidiaTrellisGluonTileConfig],
) -> dict[str, tuple[nv_tuning.NvidiaTrellisGluonTileConfig, ...]]:
    """Attach normalized per-CTA relative costs measured on exact-wave MoE workloads."""
    # Every shape runs E=4 exact full tiles (rows=4*block_m, N=64*num_sms, K=2048, bs=256),
    # so per-CTA time scales directly with winner_ms * block_n with zero wave-tail bias.
    return normalize_tile_cta_costs(
        report,
        work_scale=lambda tile: float(tile.block_n),
        label="_build_nv_trellis_gluon_tiles_patch",
    )


def _prepare_nv_trellis_gluon(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], nv_tuning.NvidiaTrellisGluonTileConfig]:
    prod = _NV.resolve_prod(target)
    num_sms = max(1, device_multiprocessor_count(dev))
    # Derive exact-wave output width directly from the widest palette tile (no wave-tail bias).
    n_wide = max(bn for _, bn in _NV_TRELLIS_GLUON_SHAPES) * num_sms

    def _launch_for(cfg: nv_tuning.NvidiaTrellisGluonTileConfig, bs: int) -> TrellisGluonLaunchFn:
        be = _NV.make_backend(
            replace(prod, trellis_gluon=replace(prod.trellis_gluon, tiles=(cfg,)))
        )
        plan = be.plan_trellis_gluon_prefill(
            TrellisGluonPrefillInputs(
                target=target,
                chunk_rows=cfg.block_m,
                top_k=1,
                num_slots=1,
                active_slots_hint=0,
                fallback_block_m=cfg.block_m,
                hidden_size=bs,
                intermediate_size=bs,
                gate_up_out=bs,
                up_block_size=bs,
                down_block_size=bs,
            )
        )
        assert plan is not None
        assert plan.up_plan is not None
        return plan.up_plan.launch

    spill_bm, spill_slots, spill_out, spill_in = _GLUON_SPILL_DIMS
    spill_ops = {
        (bs, hro): make_trellis_gluon_operands(
            dev,
            block_m=spill_bm,
            num_slots=spill_slots,
            out_features=spill_out,
            in_features=spill_in,
            block_size=bs,
            has_row_offsets=hro,
        )
        for bs in _GLUON_SPILL_BLOCK_SIZES
        for hro in (True, False)
    }
    spill_out_fp32 = torch.empty_like(next(iter(spill_ops.values())).output, dtype=torch.float32)

    def spills(_shape: tuple[int, int], cfg: nv_tuning.NvidiaTrellisGluonTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        for bs in _GLUON_SPILL_BLOCK_SIZES:
            launch = _launch_for(cfg, bs)
            for hro in (True, False):
                base_ops = spill_ops[(bs, hro)]
                # Match runtime dtypes: up_proj (gather_free=True, bf16) and down_proj
                # (gather_free=False, fp32).
                for gf in (False, True):
                    ops = replace(
                        base_ops,
                        gather_free=gf,
                        output=base_ops.output if gf else spill_out_fp32,
                    )
                    probes.append(lambda o=ops, fn=launch: fn(o))
        return all_launched_spills(target, probes)

    ring = ColdWeightRing(dev, dtype=torch.uint8)

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[nv_tuning.NvidiaTrellisGluonTileConfig], torch.Tensor]]:
        bm, _bn = shape
        sat_ops = make_trellis_gluon_operands(
            dev,
            block_m=bm,
            num_slots=_GLUON_CALIB_SLOTS,
            out_features=n_wide,
            in_features=_GLUON_CALIB_K,
            block_size=_GLUON_CALIB_BLOCK_SIZE,
            has_row_offsets=True,
        )
        views = ring.views(sat_ops.weight.qdata)

        def _run(cfg: nv_tuning.NvidiaTrellisGluonTileConfig) -> torch.Tensor:
            launch = _launch_for(cfg, _GLUON_CALIB_BLOCK_SIZE)

            def _step(w: torch.Tensor) -> torch.Tensor:
                ops = replace(sat_ops, weight=replace(sat_ops.weight, qdata=w))
                launch(ops)
                return ops.output

            return run_cold_weight_ring(views, _step)

        return [_run]

    return StageHarness(runners=runners, spills=spills)


TRELLIS_GLUON = register_stage(
    StageDefinition[tuple[int, int], nv_tuning.NvidiaTrellisGluonTileConfig](
        stage_id="moe.trellis_gluon",
        backends=("cuda",),
        description=(
            "Tune NVIDIA MoE trellis_gluon.tiles warp layouts and cta_cost under cold-L2 CUDA "
            "Graphs."
        ),
        tuning=nv_tuning,
        patch_field="trellis_gluon",
        shapes=_NV_TRELLIS_GLUON_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaTrellisGluonTileConfig,
                name="NvidiaTrellisGluonTileConfig",
                axes={
                    "block_m": lambda _t, s: (s[0],),
                    "block_n": lambda _t, s: (s[1],),
                    ("warps_m", "warps_n"): ((1, 4), (2, 2), (2, 4), (4, 2), (4, 4)),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_m, c.block_n, c.warps_m, c.warps_n),
        prod_cfg=_nv_trellis_gluon_prod,
        build_patch=_build_nv_trellis_gluon_tiles_patch,
        candidate_patch=lambda _s, c: {"tiles": (c,)},
        prepare=_prepare_nv_trellis_gluon,
        coarse_anchor_only=False,
        use_cuda_graph=True,
        cold_l2=False,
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
        spill_workloads=(_NV_PDL_WORKLOADS[0],),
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
]
