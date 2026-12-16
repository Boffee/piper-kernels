"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import kernels as shared_kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv_tuning

from ..engine import (
    CandidateFamily,
    ColdWeightRing,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    cap_tier_keys,
    collapse_interior_ties,
    collapse_runs,
    enforce_monotonic_key,
    max_kernel_spills,
    prune_identical_tiers,
    register_stage,
    run_cold_weight_ring,
)
from ._harness import (
    KernelProbeGroup,
    PreparedLinearFixture,
    build_gemm_harness,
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

# (rows, max_out_features) 2-D sweep grid:
# - finite max_out_features tiers cover narrow routers (64), GQA K/V (1024), and hidden (4096)
# - None catch-all tier covers wide FFN / large-model outputs (8192, 14336)
_NVIDIA_ROW_TIERS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_NVIDIA_OUT_TIERS: tuple[int | None, ...] = (64, 1024, 4096, None)
_NVIDIA_GEMM_SHAPES: tuple[tuple[int, int | None], ...] = tuple(
    (rows, out_tier) for out_tier in _NVIDIA_OUT_TIERS for rows in _NVIDIA_ROW_TIERS
)


def _nvidia_gemm_workloads(
    out_tier: int | None, *, non_tma: bool = False
) -> tuple[tuple[int, int], ...]:
    """Return representative ``(out_features, in_features)`` pairs for one output-width tier."""
    if out_tier is None:
        return ((14336, 4096), (8192, 8192))
    if out_tier == 4096:
        return ((4096, 4096), (4096, 12288))
    if out_tier == 1024:
        return ((1024, 4096), (1024, 8192))
    if non_tma and out_tier == 64:
        return ((64, 4096), (128, 8192))
    return ((out_tier, 4096), (out_tier, 8192))


def _match_nv_gemm_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int | None]
) -> nv_tuning.NvidiaGemmConfig:
    rows, out_tier = shape
    probe_n = 14336 if out_tier is None else out_tier
    return nv_tuning.match_gemm_config(arch, rows=rows, out_features=probe_n)


def _cap_tier_configs(
    rows: list[int], cfgs: list[nv_tuning.NvidiaGemmConfig], *, limit: int = 3
) -> None:
    """Collapse same-``block_m`` sub-variants in place until ``len(set(cfgs)) <= limit``."""
    while len(set(cfgs)) > limit:
        by_bm: dict[int, list[int]] = {}
        for idx, cfg in enumerate(cfgs):
            by_bm.setdefault(cfg.block_m, []).append(idx)
        multi_slices = [idxs for idxs in by_bm.values() if len({cfgs[i] for i in idxs}) > 1]
        if not multi_slices:
            break
        idxs = multi_slices[0]
        protected = {cfgs[-1]}
        distinct_in_slice = list(dict.fromkeys(cfgs[i] for i in idxs))
        candidates = [c for c in distinct_in_slice if c not in protected and c != cfgs[0]] or [
            c for c in distinct_in_slice if c not in protected
        ]
        drop_cfg = min(
            candidates,
            key=lambda c: (
                sum(rows[i] for i in idxs if cfgs[i] == c),
                max(i for i in idxs if cfgs[i] == c),
            ),
        )
        for i in list(idxs):
            if cfgs[i] == drop_cfg:
                nearest = min(
                    (j for j in idxs if cfgs[j] != drop_cfg),
                    key=lambda j: (abs(j - i), -j),
                )
                cfgs[i] = cfgs[nearest]


def _smooth_nvidia_tier(
    entries: list[tuple[int, nv_tuning.NvidiaGemmConfig]],
    *,
    cap_distinct_configs: bool = False,
) -> list[tuple[int, nv_tuning.NvidiaGemmConfig]]:
    """Enforce monotonic ``block_m`` (<=3 tiles) and remove wave-cliff or 1-point flip-flops."""
    if len(entries) <= 1:
        return entries
    rows = [r for r, _ in entries]
    cfgs = [c for _, c in entries]

    # 1. Once a tier enters a native Gluon pipeline that wins steady-state large-M, keep it
    #    instead of dipping back to Triton on an intermediate wave-cliff point (which silently
    #    disables fused Gluon SwiGLU epilogues for that exact prefill length).
    steady = cfgs[-1]
    if steady.kernel != "triton":
        first_steady = next(i for i, c in enumerate(cfgs) if c.kernel == steady.kernel)
        for i in range(first_steady + 1, len(cfgs) - 1):
            if cfgs[i].kernel == "triton":
                cfgs[i] = steady

    # 2. Enforce monotonically non-decreasing block_m as rows grow while preserving steady
    #    cfgs[-1] (clamping any intermediate overshoot > steady.block_m first).
    cfgs = enforce_monotonic_key(cfgs, key=lambda c: c.block_m, preserve_last=True)

    # 3. Collapse isolated 1-point A -> B -> A ties (e.g. w=4/2/4 or group_m=16/0/16 noise).
    cfgs = collapse_interior_ties(cfgs)

    # 4. Cap distinct block_m tiles per output-width tier at <= 3 to bound compiled kernel cache.
    cfgs = cap_tier_keys(
        rows,
        cfgs,
        key=lambda c: c.block_m,
        limit=3,
        can_promote=lambda r, cur, nxt: r >= nxt.block_m and nxt.kernel == cur.kernel,
    )

    if cap_distinct_configs:
        _cap_tier_configs(rows, cfgs, limit=3)

    return list(zip(rows, cfgs, strict=True))


def build_nvidia_gemm_rules(
    report: StageReport[tuple[int, int | None], nv_tuning.NvidiaGemmConfig],
) -> tuple[nv_tuning.NvidiaGemmRule, ...]:
    """Compress 2-D ``(rows, max_out_features)`` winners into minimal first-match rules."""
    raw_by_tier: dict[int | None, list[tuple[int, nv_tuning.NvidiaGemmConfig]]] = {}
    for res in report.results:
        rows, out_tier = res.shape
        raw_by_tier.setdefault(out_tier, []).append((rows, res.winner))

    non_tma = bool(report.results) and all(
        not r.winner.specialize_m and r.winner.kernel != "gluon_tma" for r in report.results
    )
    by_tier = {
        out_tier: collapse_runs(
            _smooth_nvidia_tier(
                sorted(entries, key=lambda item: item[0]),
                cap_distinct_configs=non_tma,
            )
        )
        for out_tier, entries in raw_by_tier.items()
    }

    rules: list[nv_tuning.NvidiaGemmRule] = []
    for tier in prune_identical_tiers(by_tier):
        rule_out_features = 128 if (non_tma and tier == 64) else tier
        for max_rows, cfg in by_tier[tier]:
            rules.append(
                nv_tuning.NvidiaGemmRule(
                    max_rows=max_rows,
                    max_out_features=rule_out_features,
                    cfg=cfg,
                )
            )
    if not rules:
        raise ValueError("build_nvidia_gemm_rules received empty results")
    # Promote the final rule to the unconditional catch-all required by validate_tuning().
    rules[-1] = nv_tuning.NvidiaGemmRule(cfg=rules[-1].cfg)
    return tuple(rules)


def _nvidia_spill_groups(
    cfg: nv_tuning.NvidiaGemmConfig,
) -> tuple[Sequence[KernelProbeGroup], bool]:
    if cfg.kernel == "gluon_tma":
        return ((nv_kernels.int8_tma_gemm_nvidia_kernel, ((256, 512, 256),)),), False
    if cfg.kernel == "gluon_async_copy":
        return (
            (nv_kernels.int8_async_copy_gemm_nvidia_kernel, ((256, 512, 256), (256, 512, 272))),
        ), False
    kernel = (
        shared_kernels.int8_gemm_kernel
        if cfg.specialize_m
        else shared_kernels.int8_dynamic_m_gemm_kernel
    )
    # Probe both aligned and ragged M/N/K plus biased/unbiased specializations.
    m_vals = (cfg.block_m, cfg.block_m + 1) if cfg.specialize_m else (max(32, cfg.block_m),)
    shapes = tuple((m, n, k) for m in m_vals for n, k in ((512, 256), (513, 272)))
    return ((kernel, shapes),), True


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int | None], nv_tuning.NvidiaGemmConfig]:
    make_be = _NV_NO_GEMV.rules_backend(
        target, "gemm", lambda cfg: nv_tuning.NvidiaGemmRule(cfg=cfg)
    )

    return build_gemm_harness(
        dev,
        target,
        make_backend_for_cfg=make_be,
        spill_probe_groups=_nvidia_spill_groups,
        workloads_for_shape=lambda s: [
            (s[0], n, k) for n, k in _nvidia_gemm_workloads(s[1], non_tma=not target.supports_tma)
        ],
        runner_seed_base=100,
        spill_seed_base=700,
    )


GEMM = register_stage(
    StageDefinition[tuple[int, int | None], nv_tuning.NvidiaGemmConfig](
        stage_id="convrot_int8_linear.gemm",
        backends=("cuda",),
        description=(
            "Tune NVIDIA ConvRot INT8 gemm.rules (Triton, Gluon async-copy, Gluon TMA) "
            "across (rows, out_features) regimes with zero-spill verification."
        ),
        tuning=nv_tuning,
        rules_field="gemm",
        shapes=_NVIDIA_GEMM_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[triton]",
                axes={
                    "kernel": "triton",
                    "block_m": (16, 32, 64, 128),
                    "block_n": (32, 64, 128, 256),
                    "block_k": (64, 128),
                    "num_warps": (2, 4, 8),
                    "num_stages": Refine((2, 3, 4), coarse=3),
                    "group_m": Refine(
                        (0, 8, 16),
                        coarse=lambda t, s, _v: 16 if (not t.supports_tma and s[0] == 8192) else 0,
                    ),
                    "specialize_m": lambda t, _s: (True,) if t.supports_tma else (False,),
                },
                derive={
                    "explicit_bias_fma": lambda _t, _s, f: (
                        bool(f["group_m"]) or not f["specialize_m"]
                    ),
                },
                where=(
                    Guard(
                        "L2 tile swizzling (group_m > 0) only applies to large 128-row tiles",
                        lambda _t, _s, c: c.group_m == 0 or c.block_m >= 128,
                    ),
                    Guard(
                        "non-TMA unbounded-M catch-all rules use L2 tile swizzling (group_m > 0)",
                        lambda t, s, c: t.supports_tma or s[0] != 8192 or c.group_m > 0,
                    ),
                ),
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[gluon_async_copy]",
                axes={
                    "kernel": "gluon_async_copy",
                    ("block_m", "block_n", "num_warps"): (
                        (128, 128, 4),
                        (256, 128, 8),
                        (128, 256, 8),
                    ),
                    "block_k": 64,
                    "num_stages": (3, 4),
                    "group_m": Refine((0, 8, 16), coarse=16),
                    "specialize_m": False,
                    "explicit_bias_fma": True,
                },
                where=(
                    Guard(
                        "non-TMA unbounded-M catch-all rules use L2 tile swizzling (group_m > 0)",
                        lambda t, s, c: t.supports_tma or s[0] != 8192 or c.group_m > 0,
                    ),
                ),
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[gluon_tma]",
                when=Guard("gluon_tma requires TMA hardware", lambda t, _s: t.supports_tma),
                axes={
                    "kernel": "gluon_tma",
                    "block_m": 128,
                    "block_n": 256,
                    "block_k": 64,
                    "num_warps": 8,
                    "num_stages": 3,
                    "group_m": Refine((0, 8, 16), coarse=16),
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
        prod_cfg=_match_nv_gemm_prod,
        build_rules=build_nvidia_gemm_rules,
        candidate_rule=lambda s, c: nv_tuning.NvidiaGemmRule(
            max_rows=s[0], max_out_features=s[1], cfg=c
        ),
        prepare=_prepare_nv_gemm,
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
        return max_kernel_spills(target, [(nv_kernels.int8_dp4a_gemv_nvidia_kernel, probes)])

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
            ) -> torch.Tensor:
                be = make_be(cfg)
                return run_cold_weight_ring(
                    weights,
                    lambda w: be.linear_prepared(
                        f.operands.input_qdata,
                        f.operands.input_scale,
                        w,
                        f.operands.weight_scale,
                        None,
                        f.dtype,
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
        return max_kernel_spills(target, [(nv_kernels.int8_dp4a_gemv_nvidia_kernel, probes)])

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
    "build_nvidia_gemm_rules",
]
