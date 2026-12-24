"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv_tuning

from ..engine import (
    CandidateFamily,
    ColdWeightRing,
    FixedCandidate,
    Guard,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    normalize_tile_cta_costs,
    register_stage,
    run_cold_weight_ring,
)
from ._harness import (
    PreparedLinearFixture,
    build_gemm_spill_probe,
    build_multi_gemm_harness,
    make_prepared_fixture,
)

_NV = VendorPlugin(
    backends=("cuda",),
    tuning=nv_tuning,
    resolve=nv_tuning.resolve_arch_tuning,
    make_backend=nv_backend.make_backend,
)


def _resolve_no_gemv(target: AcceleratorTarget) -> nv_tuning.NvidiaArchTuning:
    # Disable dp4a GEMV interception so GEMM and multi-GEMM sweeps measure pure GEMM kernels.
    prod = _NV.resolve_prod(target)
    return replace(prod, gemv=replace(prod.gemv, max_rows=0))


_NV_NO_GEMV = replace(_NV, resolve=_resolve_no_gemv)

# Canonical INT8 GEMM tile geometries; the wave-cost selector picks among them at runtime.
_NVIDIA_TRITON_TILE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("triton", 16, 32),
    ("triton", 16, 64),
    ("triton", 32, 64),
    ("triton", 64, 64),
    ("triton", 64, 128),
    ("triton", 128, 128),
)
_GEMM_WIDE_TILE_SHAPE: tuple[int, int] = (128, 256)
_GEMM_CALIB_M_WAVES = 4
_GEMM_CALIB_K = 2048
_SPILL_GLUON_M = 256
_SPILL_MIN_TRITON_M = 32
_SPILL_ALIGNED_NK = (512, 256)
_SPILL_TAIL_NK = (513, 272)
_SPILL_SEED_BASE = 700


def _nvidia_gemm_tile_shapes(target: AcceleratorTarget) -> tuple[tuple[str, int, int], ...]:
    wide_kernel = "gluon_tma" if target.supports_tma else "gluon_async_copy"
    return (*_NVIDIA_TRITON_TILE_SHAPES, (wide_kernel, *_GEMM_WIDE_TILE_SHAPE))


def _match_nv_gemm_tile_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[str, int, int]
) -> nv_tuning.NvidiaGemmConfig:
    for tile in arch.gemm.tiles:
        if (tile.kernel, tile.block_m, tile.block_n) == shape:
            return replace(tile, cta_cost=1.0)
    raise ValueError(f"NVIDIA gemm.tiles is missing canonical shape {shape}")


def _build_nv_gemm_tiles_patch(
    report: StageReport[tuple[str, int, int], nv_tuning.NvidiaGemmConfig],
) -> dict[str, tuple[nv_tuning.NvidiaGemmConfig, ...]]:
    """Attach normalized per-CTA relative costs measured on exact-wave saturated workloads."""
    # Every shape runs the same exact-wave matrix, so per-CTA time scales with block_m * block_n.
    return normalize_tile_cta_costs(
        report,
        work_scale=lambda t: t.block_m * t.block_n,
        label="_build_nv_gemm_tiles_patch",
    )


def _nvidia_spill_shapes(
    cfg: nv_tuning.NvidiaGemmConfig,
) -> tuple[Sequence[tuple[int, int, int]], bool]:
    if cfg.kernel == "gluon_tma":
        return ((_SPILL_GLUON_M, *_SPILL_ALIGNED_NK),), False
    if cfg.kernel == "gluon_async_copy":
        return (
            (_SPILL_GLUON_M, *_SPILL_ALIGNED_NK),
            (_SPILL_GLUON_M, _SPILL_ALIGNED_NK[0], _SPILL_TAIL_NK[1]),
        ), False
    m_vals = (
        (cfg.block_m, cfg.block_m + 1)
        if cfg.specialize_m
        else (max(_SPILL_MIN_TRITON_M, cfg.block_m),)
    )
    shapes = tuple((m, n, k) for m in m_vals for n, k in (_SPILL_ALIGNED_NK, _SPILL_TAIL_NK))
    return shapes, True


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], nv_tuning.NvidiaGemmConfig]:
    prod = _resolve_no_gemv(target)
    num_sms = max(1, device_multiprocessor_count(dev))
    # Derive exact-wave calibration dims directly from the widest palette tiles (no wave-tail bias).
    tile_shapes = _nvidia_gemm_tile_shapes(target)
    m_sat = _GEMM_CALIB_M_WAVES * max(bm for _, bm, _ in tile_shapes)
    n_sat = max(bn for _, _, bn in tile_shapes) * num_sms

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemmConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, gemm=replace(prod.gemm, tiles=(cfg,))))

    spills = build_gemm_spill_probe(
        dev,
        target,
        make_backend_for_cfg=make_be,
        spill_probe_shapes=_nvidia_spill_shapes,
        num_sms=num_sms,
        spill_seed_base=_SPILL_SEED_BASE,
    )

    ring = ColdWeightRing(dev, dtype=torch.int8)
    sat_fix = make_prepared_fixture(dev, rows=m_sat, out_features=n_sat, in_features=_GEMM_CALIB_K)
    sat_views = ring.views(sat_fix.operands.weight_qdata)

    def runners(
        _shape: tuple[str, int, int],
    ) -> list[Callable[[nv_tuning.NvidiaGemmConfig], torch.Tensor]]:
        def _run(cfg: nv_tuning.NvidiaGemmConfig) -> torch.Tensor:
            be = make_be(cfg)
            plan = be.select_execution_plan(target, in_features=_GEMM_CALIB_K)

            def _step(w: torch.Tensor) -> torch.Tensor:
                ops = replace(sat_fix.operands, weight_qdata=w, second_weight=w)
                be.launch_prepared_linear(
                    ops, logical_dtype=sat_fix.dtype, execution_plan=plan, target=target
                )
                return ops.output

            return run_cold_weight_ring(sat_views, _step)

        return [_run]

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[str, int, int], nv_tuning.NvidiaGemmConfig](
        stage_id="convrot_int8_linear.gemm",
        backends=("cuda",),
        description=(
            "Tune NVIDIA ConvRot INT8 gemm.tiles configs and cta_cost under cold-L2 CUDA Graphs."
        ),
        tuning=nv_tuning,
        patch_field="gemm",
        shapes=_nvidia_gemm_tile_shapes,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[triton]",
                when=Guard("triton tile shape", lambda _t, s: s[0] == "triton"),
                axes={
                    "kernel": "triton",
                    "block_m": lambda _t, s: (s[1],),
                    "block_n": lambda _t, s: (s[2],),
                    "block_k": (64, 128),
                    "num_warps": (4, 8),
                    "num_stages": (3, 4),
                    "group_m": lambda _t, s: (0,) if s[1] < 128 else (8, 16),
                    "specialize_m": lambda t, _s: (True,) if t.supports_tma else (False,),
                },
                derive={
                    "explicit_bias_fma": lambda _t, _s, f: (
                        bool(f["group_m"]) or not f["specialize_m"]
                    ),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[gluon_async_copy]",
                when=Guard("gluon_async_copy tile shape", lambda _t, s: s[0] == "gluon_async_copy"),
                axes={
                    "kernel": "gluon_async_copy",
                    "block_m": lambda _t, s: (s[1],),
                    "block_n": lambda _t, s: (s[2],),
                    "block_k": 64,
                    "num_warps": 8,
                    "num_stages": (3, 4),
                    "group_m": (8, 16),
                    "specialize_m": False,
                    "explicit_bias_fma": True,
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[gluon_tma]",
                when=Guard(
                    "gluon_tma tile shape", lambda t, s: t.supports_tma and s[0] == "gluon_tma"
                ),
                axes={
                    "kernel": "gluon_tma",
                    "block_m": 128,
                    "block_n": 256,
                    "block_k": 64,
                    "num_warps": 8,
                    "num_stages": 3,
                    "group_m": (0, 8, 16),
                    "specialize_m": False,
                    "explicit_bias_fma": True,
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.kernel,
            c.block_m,
            c.block_n,
            c.block_k,
            c.num_warps,
            c.num_stages,
            c.group_m > 0,
            c.specialize_m if c.kernel == "triton" else False,
            c.explicit_bias_fma if c.kernel == "triton" else True,
        ),
        prod_cfg=_match_nv_gemm_tile_prod,
        build_patch=_build_nv_gemm_tiles_patch,
        candidate_patch=lambda _s, c: {"tiles": (c,)},
        prepare=_prepare_nv_gemm,
        coarse_anchor_only=False,
        use_cuda_graph=True,
        cold_l2=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Non-TMA dp4a Decode GEMV Thresholds (writable -> gemv)
# ---------------------------------------------------------------------------

_NVIDIA_GEMV_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1, 1024, 4096),
    (1, 2048, 4096),
    (1, 4096, 4096),
    (1, 4096, 14336),
    (2, 2048, 4096),
    (2, 4096, 14336),
    (4, 4096, 4096),
)


def _prepare_nv_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaGemvTuning]:
    make_vendor = _NV.field_backend(target, "gemv")

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemvTuning) -> int8_dispatch.LinearBackend:
        return int8_dispatch.LinearBackend(make_vendor(cfg))

    spill_fix = make_prepared_fixture(dev, rows=1, out_features=4096, in_features=4096, seed=760)

    def spills(_shape: str, cfg: nv_tuning.NvidiaGemvTuning) -> int:
        if cfg.max_rows <= 0:
            return 0
        probes: list[Callable[[], object]] = [
            lambda ops=o: nv_launch.launch_dp4a_gemv(ops, use_pdl=target.supports_pdl)
            for o in (spill_fix.operands, spill_fix.bias_operands)
        ]
        return all_launched_spills(target, probes)

    live_sms = device_multiprocessor_count(dev) or None

    def runners(_shape: str) -> list[Callable[[nv_tuning.NvidiaGemvTuning], torch.Tensor]]:
        ring = ColdWeightRing(dev, dtype=torch.int8, seed=699)
        out: list[Callable[[nv_tuning.NvidiaGemvTuning], torch.Tensor]] = []
        for idx, (rows, n, k) in enumerate(_NVIDIA_GEMV_WORKLOADS):
            fix = make_prepared_fixture(
                dev, rows=rows, out_features=n, in_features=k, seed=640 + idx
            )
            w_views = ring.views(fix.operands.weight_qdata, max_slots=64)

            def _run(
                cfg: nv_tuning.NvidiaGemvTuning,
                f: PreparedLinearFixture = fix,
                weights: tuple[torch.Tensor, ...] = w_views,
                m: int = rows,
                out_f: int = n,
                in_f: int = k,
            ) -> torch.Tensor:
                be = make_be(cfg)
                plan = be.vendor.select_execution_plan(
                    target, in_features=in_f, rows=m, out_features=out_f, num_sms=live_sms
                )
                return run_cold_weight_ring(
                    weights,
                    lambda w: be.execute_prepared_linear(
                        f.operands.input_qdata,
                        f.operands.input_scale,
                        w,
                        f.operands.weight_scale,
                        None,
                        f.dtype,
                        plan,
                        target=target,
                    ),
                )

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills)


GEMV = _NV.register_field_stage(
    stage_id="convrot_int8_linear.gemv",
    description=(
        "Tune NVIDIA zero-SMEM Gluon dp4a decode GEMV activation thresholds with spill checks."
    ),
    patch_field="gemv",
    space=(
        FixedCandidate(
            nv_tuning.NvidiaGemvTuning(
                max_rows=0, min_out_features=2048, min_weight_bytes=8 * 1024 * 1024
            ),
            reason="dp4a GEMV disabled (use GEMM schedule)",
        ),
        CandidateFamily(
            nv_tuning.NvidiaGemvTuning,
            axes={
                "max_rows": (1, 2, 4),
                "min_out_features": (1024, 2048, 4096),
                "min_weight_bytes": (4 * 1024 * 1024, 8 * 1024 * 1024, 16 * 1024 * 1024),
            },
        ),
    ),
    spill_key=lambda _s, c: c.max_rows > 0,
    prepare=_prepare_nv_gemv,
    # Cold-weight rotating ring + hot shared activation inside unrolled CUDA Graph mirrors decode.
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# NVIDIA Decode dp4a GEMV PDL Overlap (writable -> use_pdl)
# ---------------------------------------------------------------------------

_NVIDIA_PDL_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1, 4096, 4096),
    (2, 4096, 4096),
    (4, 4096, 4096),
    (1, 2048, 4096),
)


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    make_vendor = _NV.field_backend(target, "use_pdl")

    @cache
    def make_be(use_pdl: bool) -> int8_dispatch.LinearBackend:
        return int8_dispatch.LinearBackend(make_vendor(use_pdl))

    spill_fix = make_prepared_fixture(dev, rows=1, out_features=4096, in_features=4096, seed=770)

    def spills(_shape: str, use_pdl: bool) -> int:
        probes: list[Callable[[], object]] = [
            lambda ops=o: nv_launch.launch_dp4a_gemv(ops, use_pdl=use_pdl)
            for o in (spill_fix.operands, spill_fix.bias_operands)
        ]
        return all_launched_spills(target, probes)

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (rows, n, k) in enumerate(_NVIDIA_PDL_WORKLOADS):
            gen = torch.Generator(device=dev).manual_seed(660 + idx)
            x = torch.randn((rows, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
            fix = make_prepared_fixture(
                dev, rows=rows, out_features=n, in_features=k, seed=670 + idx
            )

            def _run(
                use_pdl: bool,
                inp_x: torch.Tensor = x,
                f: PreparedLinearFixture = fix,
            ) -> torch.Tensor:
                return make_be(use_pdl).linear(
                    inp_x,
                    f.operands.weight_qdata,
                    f.operands.weight_scale,
                    None,
                    256,
                )

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills)


USE_PDL = _NV.register_pdl_stage(
    stage_id="convrot_int8_linear.use_pdl",
    description=(
        "Tune NVIDIA top-level use_pdl flag for unprepared prepare_input -> dp4a_gemv overlap."
    ),
    shape="decode",
    enable_reason="PDL gdc_wait + gdc_launch_dependents on dp4a decode GEMV",
    prepare=_prepare_nv_use_pdl,
)


# ---------------------------------------------------------------------------
# NVIDIA Multi-Projection Small-Batch GEMM (writable -> multi_gemm)
# ---------------------------------------------------------------------------


MULTI_GEMM = _NV_NO_GEMV.register_field_stage(
    stage_id="convrot_int8_linear.multi_gemm",
    description="Tune NVIDIA 2..4-projection INT8 small-batch multi_gemm tiles with spill checks.",
    patch_field="multi_gemm",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaMultiGemmTuning,
            axes={
                "block_m": (16, 32),
                "block_n": (32, 64, 128),
                "block_k": (64, 128),
                "num_warps": (2, 4, 8),
                "num_stages": (2, 3, 4),
                "explicit_bias_fma": lambda t, _s: (False,) if t.supports_tma else (True,),
            },
        ),
    ),
    prepare=_NV_NO_GEMV.prepare_field(
        "multi_gemm",
        lambda dev, target, make_be: build_multi_gemm_harness(
            dev, target, make_backend_for_cfg=make_be, seed_base=800
        ),
    ),
)

__all__ = [
    "GEMM",
    "GEMV",
    "MULTI_GEMM",
    "USE_PDL",
]
