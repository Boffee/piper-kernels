"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.int8 import triton as shared_triton
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.int8._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nv_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
    resolve_tuning_arch,
    triton_spills,
)
from ._harness import PreparedLinearFixture, make_prepared_fixture

# (rows, max_out_features) 2-D sweep grid:
# - finite max_out_features tiers cover narrow routers (64), GQA K/V (1024), and hidden (4096)
# - None catch-all tier covers wide FFN / large-model outputs (8192, 14336)
_NVIDIA_ROW_TIERS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_NVIDIA_OUT_TIERS: tuple[int | None, ...] = (64, 1024, 4096, None)
_NVIDIA_GEMM_SHAPES: tuple[tuple[int, int | None], ...] = tuple(
    (rows, out_tier) for out_tier in _NVIDIA_OUT_TIERS for rows in _NVIDIA_ROW_TIERS
)


def _nvidia_gemm_workloads(
    out_tier: int | None, *, is_sm8x: bool = False
) -> tuple[tuple[int, int], ...]:
    """Return representative ``(out_features, in_features)`` pairs for one output-width tier."""
    if out_tier is None:
        return ((14336, 4096), (8192, 8192))
    if out_tier == 4096:
        return ((4096, 4096), (4096, 12288))
    if out_tier == 1024:
        return ((1024, 4096), (1024, 8192))
    if is_sm8x and out_tier == 64:
        return ((64, 4096), (128, 8192))
    return ((out_tier, 4096), (out_tier, 8192))


def _match_nv_gemm_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int | None]
) -> nv_tuning.NvidiaGemmConfig:
    rows, out_tier = shape
    probe_n = 14336 if out_tier is None else out_tier
    return nv_tuning.match_gemm_config(arch, rows=rows, out_features=probe_n)


def _cap_tier_block_m(
    rows: list[int], cfgs: list[nv_tuning.NvidiaGemmConfig], *, limit: int = 3
) -> None:
    """Drop lowest-row-weight interior ``block_m`` tiles in place until ``<= limit`` remain."""
    while len({c.block_m for c in cfgs}) > limit:
        distinct = sorted({c.block_m for c in cfgs})
        interior = distinct[1:-1]
        drop_bm = min(
            interior,
            key=lambda bm: (sum(rows[i] for i, c in enumerate(cfgs) if c.block_m == bm), bm),
        )
        old = list(cfgs)
        for i, c in enumerate(old):
            if c.block_m != drop_bm:
                continue
            prev_cfg = next(
                (old[j] for j in range(i - 1, -1, -1) if old[j].block_m != drop_bm), None
            )
            next_cfg = next(
                (old[j] for j in range(i + 1, len(old)) if old[j].block_m != drop_bm), None
            )
            if next_cfg is not None and rows[i] >= next_cfg.block_m and next_cfg.kernel == c.kernel:
                cfgs[i] = next_cfg
            elif prev_cfg is not None:
                cfgs[i] = prev_cfg
            elif next_cfg is not None:
                cfgs[i] = next_cfg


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
    for i in range(len(cfgs) - 1):
        if cfgs[i].block_m > steady.block_m:
            cfgs[i] = steady
    for i in range(1, len(cfgs) - 1):
        if cfgs[i].block_m < cfgs[i - 1].block_m:
            cfgs[i] = cfgs[i - 1]

    # 3. Collapse isolated 1-point A -> B -> A ties (e.g. w=4/2/4 or group_m=16/0/16 noise).
    for i in range(1, len(cfgs) - 1):
        if cfgs[i - 1] == cfgs[i + 1] and cfgs[i] != cfgs[i - 1]:
            cfgs[i] = cfgs[i - 1]

    # 4. Cap distinct block_m tiles per output-width tier at <= 3 to bound compiled kernel cache.
    _cap_tier_block_m(rows, cfgs, limit=3)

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

    is_sm8x = bool(report.results) and all(
        not r.winner.specialize_m and r.winner.kernel != "gluon_tma" for r in report.results
    )
    by_tier: dict[int | None, list[tuple[int | None, nv_tuning.NvidiaGemmConfig]]] = {}
    for out_tier, entries in raw_by_tier.items():
        smoothed = _smooth_nvidia_tier(
            sorted(entries, key=lambda item: item[0]),
            cap_distinct_configs=is_sm8x,
        )
        runs: list[tuple[int, nv_tuning.NvidiaGemmConfig]] = []
        for bound, cfg in smoothed:
            if runs and runs[-1][1] == cfg:
                runs[-1] = (bound, cfg)
            else:
                runs.append((bound, cfg))
        by_tier[out_tier] = [
            (None if idx == len(runs) - 1 else bound, cfg) for idx, (bound, cfg) in enumerate(runs)
        ]

    ordered_tiers = sorted(
        by_tier,
        key=lambda t: (1 if t is None else 0, 0 if t is None else t),
    )
    # Drop any finite out_features tier whose entire (max_rows, cfg) staircase matches the next
    # wider tier identically (first-match lookup falls straight through to the wider tier).
    kept_tiers: list[int | None] = []
    for idx, tier in enumerate(ordered_tiers):
        if (
            tier is not None
            and idx + 1 < len(ordered_tiers)
            and by_tier[tier] == by_tier[ordered_tiers[idx + 1]]
        ):
            continue
        kept_tiers.append(tier)

    rules: list[nv_tuning.NvidiaGemmRule] = []
    for tier in kept_tiers:
        rule_out_features = 128 if (is_sm8x and tier == 64) else tier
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


def _validate_nv_gemm_cand(
    target: AcceleratorTarget,
    shape: tuple[int, int | None],
    cfg: nv_tuning.NvidiaGemmConfig,
) -> None:
    base = nv_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    arch_name = resolve_tuning_arch(nv_tuning, target)
    rows, out_tier = shape
    rule = nv_tuning.NvidiaGemmRule(max_rows=rows, max_out_features=out_tier, cfg=cfg)
    nv_tuning.validate_tuning(
        replace(base, gemm=replace(base.gemm, rules=(rule, base.gemm.rules[-1]))),
        arch=arch_name,
    )


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int | None], nv_tuning.NvidiaGemmConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemmConfig) -> nv_backend.NvidiaBackend:
        # Disable SM8x dp4a GEMV interception so GEMM sweeps measure pure GEMM configs.
        return nv_backend.make_backend(
            replace(
                prod,
                gemv=replace(prod.gemv, max_rows=0),
                gemm=replace(prod.gemm, rules=(nv_tuning.NvidiaGemmRule(cfg=cfg),)),
            )
        )

    @cache
    def resolve_plan(cfg: nv_tuning.NvidiaGemmConfig, in_features: int) -> LinearExecutionPlan:
        return make_be(cfg).select_execution_plan(target, in_features=in_features)

    @cache
    def _spill_fixture(m: int, n: int, k: int) -> PreparedLinearFixture:
        return make_prepared_fixture(
            dev, rows=m, out_features=n, in_features=k, seed=700 + m + n + k
        )

    num_sms = device_sm_count(dev)

    def spills(_shape: tuple[int, int | None], cfg: nv_tuning.NvidiaGemmConfig) -> int:
        be = make_be(cfg)
        if cfg.kernel == "gluon_tma":
            fix = _spill_fixture(256, 512, 256)
            plan = resolve_plan(cfg, 256)
            probes: list[Callable[[], object]] = [
                lambda ops=ops: be.launch_prepared_linear(
                    ops, logical_dtype=fix.dtype, execution_plan=plan, target=target
                )
                for ops in (fix.operands, fix.bias_operands)
            ]
            return triton_spills(nv_kernels.int8_tma_gemm_kernel, probes)

        if cfg.kernel == "gluon_async_copy":
            probes = []
            for k in (256, 272):
                fix = _spill_fixture(256, 512, k)
                plan = resolve_plan(cfg, k)
                for ops in (fix.operands, fix.bias_operands):
                    probes.append(
                        lambda f=fix, o=ops, p=plan: be.launch_prepared_linear(
                            o, logical_dtype=f.dtype, execution_plan=p, target=target
                        )
                    )
            return triton_spills(nv_kernels.int8_async_copy_gemm_kernel, probes)

        kernel = (
            shared_triton.int8_gemm_kernel
            if cfg.specialize_m
            else shared_triton.dynamic_m_int8_gemm_kernel
        )
        # Probe both aligned and ragged M/N/K plus biased/unbiased specializations.
        m_vals = (cfg.block_m, cfg.block_m + 1) if cfg.specialize_m else (max(32, cfg.block_m),)
        probes = []
        for m in m_vals:
            for n, k in ((512, 256), (513, 272)):
                fix = _spill_fixture(m, n, k)
                plan = resolve_plan(cfg, k)
                for ops in (fix.operands, fix.bias_operands):
                    probes.append(
                        lambda f=fix, o=ops, p=plan: be.launch_prepared_linear(
                            o, logical_dtype=f.dtype, execution_plan=p, target=target
                        )
                    )
        gemm_spills = triton_spills(kernel, probes)
        splitk_spills = 0
        if (
            cfg.block_m <= 16
            and cfg.group_m == 0
            and shared_triton.select_int8_split_k(
                num_sms,
                rows=1,
                out_features=512,
                in_features=16384,
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                group_m=0,
            )
            > 1
        ):
            fix_sk = _spill_fixture(1, 512, 16384)
            plan_sk = resolve_plan(cfg, 16384)
            sk_probes: list[Callable[[], object]] = [
                lambda f=fix_sk, o=ops, p=plan_sk: be.launch_prepared_linear(
                    o, logical_dtype=f.dtype, execution_plan=p, target=target
                )
                for ops in (fix_sk.operands, fix_sk.bias_operands)
            ]
            splitk_spills = triton_spills(shared_triton.int8_gemm_splitk_kernel, sk_probes)
        return max(gemm_spills, splitk_spills)

    def runners(
        shape: tuple[int, int | None],
    ) -> list[Callable[[nv_tuning.NvidiaGemmConfig], torch.Tensor]]:
        rows, out_tier = shape
        out: list[Callable[[nv_tuning.NvidiaGemmConfig], torch.Tensor]] = []
        for n, k in _nvidia_gemm_workloads(out_tier, is_sm8x=not target.is_sm12x):
            fix = make_prepared_fixture(
                dev, rows=rows, out_features=n, in_features=k, seed=100 + rows + n + k
            )

            def _make_runner(
                f: PreparedLinearFixture = fix, width: int = k
            ) -> Callable[[nv_tuning.NvidiaGemmConfig], torch.Tensor]:
                def _run(cfg: nv_tuning.NvidiaGemmConfig) -> torch.Tensor:
                    make_be(cfg).launch_prepared_linear(
                        f.operands,
                        logical_dtype=f.dtype,
                        execution_plan=resolve_plan(cfg, width),
                        target=target,
                    )
                    return f.operands.output

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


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
                        coarse=lambda t, s, _v: 16 if (not t.is_sm12x and s[0] == 8192) else 0,
                    ),
                    "specialize_m": lambda t, _s: (True,) if t.is_sm12x else (False,),
                },
                derive={
                    "explicit_bias_fma": lambda _t, _s, f: (
                        bool(f["group_m"]) or not f["specialize_m"]
                    ),
                },
                where=(
                    Guard(
                        "16-row tiles target SM8x or narrow N<=64 routers",
                        lambda t, s, c: c.block_m != 16 or (not t.is_sm12x) or s[1] == 64,
                    ),
                    Guard(
                        "L2 tile swizzling (group_m > 0) only applies to large 128-row tiles",
                        lambda _t, _s, c: c.group_m == 0 or c.block_m >= 128,
                    ),
                    Guard(
                        "SM8x unbounded-M catch-all rules use L2 tile swizzling (group_m > 0)",
                        lambda t, s, c: t.is_sm12x or s[0] != 8192 or c.group_m > 0,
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
                        "SM8x unbounded-M catch-all rules use L2 tile swizzling (group_m > 0)",
                        lambda t, s, c: t.is_sm12x or s[0] != 8192 or c.group_m > 0,
                    ),
                ),
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemmConfig,
                name="NvidiaGemmConfig[gluon_tma]",
                when=Guard("gluon_tma requires SM12x hardware", lambda t, _s: t.is_sm12x),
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
        validate_candidate=_validate_nv_gemm_cand,
        prepare=_prepare_nv_gemm,
    )
)
