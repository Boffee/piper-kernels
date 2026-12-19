"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._tuning import Int8PrefillConfig

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    build_shaped_workload_harness,
    collapse_interior_ties,
    compress_rules,
    register_stage,
)
from ._harness import (
    INT8_PREFILL_BLOCK_M_GUARD,
    MoEWorkloadSpec,
    make_moe_field_prepare,
    make_moe_fixture,
    make_trellis_gluon_prepare,
    register_epilogue_stage,
    register_int8_prefill_stage,
    register_trellis_scratch_stage,
    run_moe_fixture,
)

_AMD = VendorPlugin(
    ("hip",),
    amd_tuning,
    amd_tuning.resolve_arch_tuning,
    amd_backend.make_backend,
)

_RDNA4_LDS_CAP_BYTES = 65_536

_AMD_INT8_PREFILL_SHAPES: tuple[int, ...] = (16, 48, 128)

_AMD_INT8_GEMV_WORKLOADS: tuple[MoEWorkloadSpec, ...] = tuple(
    MoEWorkloadSpec(
        rows=rows,
        num_slots=slots,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=top_k,
        weight_kind="convrot_int8",
    )
    for rows, slots, top_k in (
        (1, 16, 2),
        (2, 4, 4),
        (2, 16, 2),
        (2, 16, 4),
        (4, 8, 2),
        (8, 8, 2),
    )
)


@dataclass(frozen=True, slots=True)
class _AmdTrellisGemvShape:
    """Declarative autotune shape + matching rule template for AMD Trellis MoE GEMV."""

    batched: bool
    block_size: int
    rep_bpr: int
    min_bpr: int | None = None
    max_bpr: int | None = None
    max_total_rows: int | None = None
    is_down: bool | None = None

    def rule(self, cfg: amd_tuning.AmdTrellisGemvConfig) -> amd_tuning.AmdTrellisGemvRule:
        bs = self.block_size if (self.batched or self.min_bpr is not None) else None
        return amd_tuning.AmdTrellisGemvRule(
            batched=self.batched,
            is_down=self.is_down,
            block_size=bs,
            min_bpr=self.min_bpr,
            max_bpr=self.max_bpr,
            max_total_rows=self.max_total_rows,
            cfg=cfg,
        )


_UNBATCHED_FALLBACK_SHAPE = _AmdTrellisGemvShape(False, 256, 20)

_AMD_TRELLIS_GEMV_SHAPES: tuple[_AmdTrellisGemvShape, ...] = (
    *(
        _AmdTrellisGemvShape(False, 256, bpr, bpr, bpr, max_tr, is_down=False)
        for bpr in range(amd_tuning.M1_UP_LDS_MIN_BPR, amd_tuning.M1_UP_LDS_MAX_BPR + 1)
        for max_tr in (2047, 4095, None)
    ),
    _UNBATCHED_FALLBACK_SHAPE,
    *(_AmdTrellisGemvShape(True, 256, bpr, bpr, bpr) for bpr in range(1, 17)),
    _AmdTrellisGemvShape(True, 256, 20),
    _AmdTrellisGemvShape(True, 128, 4),
    _AmdTrellisGemvShape(True, 64, 4),
)

type _AmdTrellisGluonShape = tuple[bool, int]

_AMD_TRELLIS_GLUON_SHAPES: tuple[_AmdTrellisGluonShape, ...] = tuple(
    (div128, avg_m) for div128 in (True, False) for avg_m in (0, 24, 192, 256)
)

_AMD_COOP_DECODE_WORKLOADS: tuple[MoEWorkloadSpec, ...] = tuple(
    MoEWorkloadSpec(
        rows=rows,
        num_slots=slots,
        hidden_size=2048,
        intermediate_size=inter,
        top_k=top_k,
        weight_kind="convrot_trellis",
        block_size=256,
    )
    for rows, slots, inter, top_k in (
        (1, 8, 256, 2),
        (1, 8, 256, 4),
        (1, 8, 256, 8),
        (1, 8, 512, 8),
        (1, 8, 768, 8),
        (1, 8, 1024, 8),
        (8, 2, 1024, 2),
        (12, 2, 1024, 2),
    )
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

INT8_PREFILL = register_int8_prefill_stage(
    _AMD,
    description="Tune AMD RDNA4 INT8 grouped MoE prefill GEMM tiles across avg_m=16..128.",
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
                INT8_PREFILL_BLOCK_M_GUARD,
                Guard(
                    "LDS fits within 64 KiB RDNA4 budget",
                    lambda _t, _m, c: (
                        c.num_stages * (c.block_m + c.block_n) * c.block_k <= _RDNA4_LDS_CAP_BYTES
                    ),
                ),
            ),
        ),
    ),
    spill_avg_m=48,
    seed_spill=801,
)


# ---------------------------------------------------------------------------
# AMD INT8 decode GEMV (writable -> int8_gemv)
# ---------------------------------------------------------------------------

# [0] (rows=1, slots=16, top_k=2) always runs unbatched GEMV + down_fused;
# [1] (rows=2, slots=4, top_k=4 -> pairs=8 > slots=4) always runs batched GEMV for every cutoff.
INT8_GEMV = _AMD.register_field_stage(
    stage_id="moe.int8_gemv",
    description=(
        "Tune AMD RDNA4 INT8 MoE decode GEMV batch cutoffs, warp width, fused-down rpw, "
        "and pair-ratio threshold."
    ),
    patch_field="int8_gemv",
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
            ),
        ),
    ),
    spill_key=lambda _s, c: (c.warps_n, c.fused_down_rows_per_warp, c.batched_block_m),
    use_cuda_graph=True,
    prepare=make_moe_field_prepare(
        _AMD,
        "int8_gemv",
        workloads=_AMD_INT8_GEMV_WORKLOADS,
        spill_workloads=(_AMD_INT8_GEMV_WORKLOADS[0], _AMD_INT8_GEMV_WORKLOADS[1]),
        seed_base=200,
    ),
)


# ---------------------------------------------------------------------------
# AMD Trellis W8A8 decode GEMV (writable -> trellis_gemv.rules)
# ---------------------------------------------------------------------------


type _RuleBand = tuple[
    tuple[bool | None, bool | None, int | None],
    int | None,
    int | None,
    list[tuple[int | None, amd_tuning.AmdTrellisGemvConfig]],
]


def _is_legal_trellis_gemv_rule(
    shape: _AmdTrellisGemvShape,
    cfg: amd_tuning.AmdTrellisGemvConfig,
) -> bool:
    """Return True if ``shape.rule(cfg)`` satisfies AMD Trellis GEMV schema invariants."""
    catchall = amd_tuning.AmdTrellisGemvRule(
        cfg=amd_tuning.AmdTrellisGemvConfig(kind="1w", num_warps=1)
    )
    arch = next(iter(amd_tuning.ARCH_TUNINGS.values()))
    try:
        amd_tuning.validate_tuning(
            replace(
                arch,
                trellis_gemv=amd_tuning.AmdTrellisGemvTuning(rules=(shape.rule(cfg), catchall)),
            )
        )
    except ValueError:
        return False
    return True


def _denoise_trellis_gemv_winners(
    by_shape: dict[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig],
) -> dict[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig]:
    """Collapse isolated 1-point interior jitter flips along contiguous ``bpr`` runs."""
    out = dict(by_shape)
    slices: dict[
        tuple[bool | None, bool | None, int | None, int | None], list[_AmdTrellisGemvShape]
    ] = {}
    for shape in _AMD_TRELLIS_GEMV_SHAPES:
        if shape not in out or shape.min_bpr is None or shape.max_bpr is None:
            continue
        key = (shape.batched, shape.is_down, shape.block_size, shape.max_total_rows)
        slices.setdefault(key, []).append(shape)

    for shapes in slices.values():
        runs: list[list[_AmdTrellisGemvShape]] = []
        for s in shapes:
            if (
                runs
                and runs[-1][-1].max_bpr is not None
                and s.min_bpr is not None
                and runs[-1][-1].max_bpr + 1 == s.min_bpr
            ):
                runs[-1].append(s)
            else:
                runs.append([s])
        for run in runs:
            if len(run) < 3:
                continue
            denoised = collapse_interior_ties([out[s] for s in run])
            for s, cfg in zip(run, denoised, strict=True):
                if cfg != out[s] and _is_legal_trellis_gemv_rule(s, cfg):
                    out[s] = cfg
    return out


def build_amd_trellis_gemv_rules(
    report: StageReport[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig],
) -> tuple[amd_tuning.AmdTrellisGemvRule, ...]:
    """Emit ordered compressed AMD Trellis GEMV rules plus the unconditional ``1w`` catch-all."""
    by_shape = _denoise_trellis_gemv_winners({r.shape: r.winner for r in report.results})
    groups: list[_RuleBand] = []
    for shape in _AMD_TRELLIS_GEMV_SHAPES:
        if shape not in by_shape:
            continue
        r = shape.rule(by_shape[shape])
        prefix = (r.batched, r.is_down, r.block_size)
        if groups and groups[-1][:3] == (prefix, r.min_bpr, r.max_bpr):
            groups[-1][3].append((r.max_total_rows, r.cfg))
        else:
            groups.append((prefix, r.min_bpr, r.max_bpr, [(r.max_total_rows, r.cfg)]))

    merged: list[_RuleBand] = []
    for prefix, lo, hi, raw_tiers in groups:
        denoised_cfgs = collapse_interior_ties([cfg for _, cfg in raw_tiers])
        tiers: list[tuple[int | None, amd_tuning.AmdTrellisGemvConfig]] = []
        for (max_tr, _), cfg in zip(raw_tiers, denoised_cfgs, strict=True):
            if tiers and tiers[-1][1] == cfg:
                tiers[-1] = (max_tr, cfg)
            else:
                tiers.append((max_tr, cfg))
        if tiers[-1][0] is not None:
            tiers[-1] = (None, tiers[-1][1])
        if (
            merged
            and lo is not None
            and hi is not None
            and merged[-1][0] == prefix
            and merged[-1][2] is not None
            and merged[-1][2] + 1 == lo
            and merged[-1][3] == tiers
        ):
            merged[-1] = (prefix, merged[-1][1], hi, tiers)
        else:
            merged.append((prefix, lo, hi, tiers))

    rules = [
        amd_tuning.AmdTrellisGemvRule(
            batched=batched,
            is_down=is_down,
            block_size=bs,
            min_bpr=lo,
            max_bpr=hi,
            max_total_rows=max_tr,
            cfg=cfg,
        )
        for (batched, is_down, bs), lo, hi, tiers in merged
        for max_tr, cfg in tiers
    ]
    unbatched_cfg = by_shape.get(
        _UNBATCHED_FALLBACK_SHAPE,
        amd_tuning.AmdTrellisGemvConfig(kind="1w", num_warps=1, rows_per_warp=1, unroll_k=1),
    )
    rules.append(amd_tuning.AmdTrellisGemvRule(cfg=unbatched_cfg))
    return tuple(rules)


def _amd_trellis_gemv_workloads(shape: _AmdTrellisGemvShape) -> tuple[MoEWorkloadSpec, ...]:
    width = shape.block_size * shape.rep_bpr

    def _spec(
        rows: int,
        num_slots: int,
        inter: int,
        top_k: int,
        *,
        hidden_size: int = width,
        group_size: int = 256,
        activation_fn: Literal["relu2", "swiglu"] = "swiglu",
    ) -> MoEWorkloadSpec:
        return MoEWorkloadSpec(
            rows=rows,
            num_slots=num_slots,
            hidden_size=hidden_size,
            intermediate_size=inter,
            top_k=top_k,
            weight_kind="convrot_trellis",
            block_size=shape.block_size,
            group_size=group_size,
            activation_fn=activation_fn,
        )

    if not shape.batched and shape.is_down is False:
        # 1-input M=1 shapes covering total_rows=1024 (<=2047), 2048 (<=4095), and 4096/6144.
        if shape.max_total_rows == 2047:
            return (_spec(1, 8, 256, 4, activation_fn="relu2"),)
        if shape.max_total_rows == 4095:
            return (_spec(1, 8, 256, 8, activation_fn="relu2"),)
        return (
            _spec(1, 8, 512, 8, activation_fn="relu2"),
            _spec(1, 8, 768, 8, activation_fn="relu2"),
        )
    if shape.batched:
        # Keep output width >= 1024 so every batched shape saturates the GPU (for narrow
        # width < 1024, exercise down_proj at in_features=width with hidden=2048).
        if width < 1024:
            hidden, inter = 2048, width
        else:
            hidden = width
            inter = max(shape.block_size, (width // (2 * shape.block_size)) * shape.block_size)
        group_size = 256 if (hidden % 256 == 0 and inter % 256 == 0) else 64
        # Exercise both M=4 single-pass (active_m=4) and M=8 wide/split-two (active_m=8) across
        # 4 active expert slots (avg_m = 4 and 8 <= max_avg_m).
        return (
            _spec(4, 4, inter, 4, hidden_size=hidden, group_size=group_size),
            _spec(8, 4, inter, 4, hidden_size=hidden, group_size=group_size),
        )
    inter = max(shape.block_size, (width // (2 * shape.block_size)) * shape.block_size)
    group_size = 256 if (width % 256 == 0 and inter % 256 == 0) else 64
    # Unbatched (False, 256, 20) keeps up_proj on 1w dot4_gemv (bpr=20 > 16) and down_proj on
    # down_fused with fast_bpr2=False (bpr=10 != 2, top_k=2 < 4) for unroll_k.
    return (_spec(1, 8, inter, 2, group_size=group_size),)


def _prepare_amd_trellis_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig]:
    make_be = _AMD.rules_backend(target, "trellis_gemv", _AmdTrellisGemvShape.rule, prepend=True)
    return build_shaped_workload_harness(
        target,
        workloads=_amd_trellis_gemv_workloads,
        spill_workloads=lambda shape, _cfg: _amd_trellis_gemv_workloads(shape),
        make_be=make_be,
        make_fixture=lambda spec, seed: make_moe_fixture(dev, spec, seed=seed),
        run_fixture=run_moe_fixture,
        seed_base=320,
        runner_seed=lambda s, _spec, idx: (
            300 + s.block_size + s.rep_bpr + (s.max_total_rows or 0) + idx
        ),
    )


TRELLIS_GEMV = register_stage(
    StageDefinition[_AmdTrellisGemvShape, amd_tuning.AmdTrellisGemvConfig](
        stage_id="moe.trellis_gemv",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Trellis W8A8 MoE GEMV kernel selection (1w/m1_up_lds/batched_short/"
            "batched_lds/batched_general), rows_per_warp, and unroll_k across block sizes & bpr."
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
                name="AmdTrellisGemvConfig[m1_up_lds]",
                when=Guard(
                    "M=1 bs=256 up_proj LDS-eligible bpr in 3..16",
                    lambda _t, s: (not s.batched) and s.is_down is False,
                ),
                axes={
                    "kind": "m1_up_lds",
                    "num_warps": 4,
                    "rows_per_warp": (1, 2, 4),
                    "unroll_k": 1,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_short]",
                when=Guard(
                    "batched bs=256 short bpr in 1..3",
                    lambda _t, s: (
                        s.batched
                        and s.block_size == 256
                        and s.max_bpr is not None
                        and s.max_bpr <= 3
                    ),
                ),
                axes={
                    "kind": "batched_short",
                    "num_warps": 4,
                    "rows_per_warp": 4,
                    "unroll_k": 1,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_lds_4w]",
                when=Guard(
                    "batched bs=256 LDS-eligible bpr in 4..16",
                    lambda _t, s: (
                        s.batched
                        and s.block_size == 256
                        and s.min_bpr is not None
                        and s.min_bpr >= 4
                    ),
                ),
                axes={
                    "kind": "batched_lds",
                    "num_warps": 4,
                    "rows_per_warp": 1,
                    "unroll_k": 1,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_lds_8w]",
                when=Guard(
                    "batched bs=256 deep LDS bpr in 5..16",
                    lambda _t, s: (
                        s.batched
                        and s.block_size == 256
                        and s.min_bpr is not None
                        and s.min_bpr >= 5
                    ),
                ),
                axes={
                    "kind": "batched_lds",
                    "num_warps": 8,
                    "rows_per_warp": 1,
                    "unroll_k": 1,
                },
            ),
            CandidateFamily(
                amd_tuning.AmdTrellisGemvConfig,
                name="AmdTrellisGemvConfig[batched_general]",
                when=Guard("batched decode bs in (64, 128, 256)", lambda _t, s: s.batched),
                axes={
                    "kind": "batched_general",
                    "num_warps": 4,
                    "rows_per_warp": 1,
                    "unroll_k": 1,
                },
            ),
        ),
        spill_key=lambda s, c: (s, c),
        prod_cfg=lambda arch, s: amd_tuning.match_trellis_gemv_config(
            arch.trellis_gemv,
            batched=s.batched,
            is_down=bool(s.is_down),
            block_size=s.block_size,
            blocks_per_row=s.rep_bpr,
            total_rows=(s.max_total_rows if s.max_total_rows is not None else 8192),
        ),
        build_rules=build_amd_trellis_gemv_rules,
        candidate_rule=_AmdTrellisGemvShape.rule,
        prepare=_prepare_amd_trellis_gemv,
        coarse_anchor_only=False,
        use_cuda_graph=True,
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
    return (
        MoEWorkloadSpec(
            rows=max(16, avg_m) * 2,
            num_slots=4,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=2,
            weight_kind="convrot_trellis",
            block_size=256 if div128 else 64,
        ),
    )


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
        prepare=make_trellis_gluon_prepare(
            _AMD,
            build_probe_rules=lambda shape, cfg: (
                amd_tuning.AmdTrellisGluonRule(div128=shape[0], cfg=cfg),
                amd_tuning.AmdTrellisGluonRule(div128=not shape[0], cfg=cfg),
            ),
            workloads_for_shape=_amd_trellis_gluon_workloads,
            spill_avg_m=24,
            seed_spill=860,
        ),
    )
)


# ---------------------------------------------------------------------------
# AMD epilogue warps (writable -> epilogue)
# ---------------------------------------------------------------------------

EPILOGUE = register_epilogue_stage(
    _AMD,
    description="Tune AMD RDNA4 MoE prefill weighted-reduce and narrow activate-quant warps.",
)


# ---------------------------------------------------------------------------
# AMD Trellis prefill INT8 scratch budget (writable -> trellis_scratch_bytes)
# ---------------------------------------------------------------------------

TRELLIS_SCRATCH_BYTES = register_trellis_scratch_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 MoE Trellis prefill INT8 scratch decode window budget on "
        "chunked fallback workloads."
    ),
)


# ---------------------------------------------------------------------------
# AMD cooperative decode thresholds & cliff padding (writable -> coop_decode)
# ---------------------------------------------------------------------------

# Workload [2] (inter=256 -> bpr=1, top_k=8) satisfies every candidate's coop gate.
COOP_DECODE = _AMD.register_field_stage(
    stage_id="moe.coop_decode",
    description=(
        "Tune AMD RDNA4 cooperative Trellis decode max_avg_m, grid cliff padding, "
        "and fused-down min_top_k / max_bpr cutoffs."
    ),
    patch_field="coop_decode",
    space=(
        CandidateFamily(
            amd_tuning.AmdCoopDecodeConfig,
            axes={
                "max_avg_m": (4, 8, 16),
                "coop_grid_pad_ctas": (1, 4, 8),
                "fused_down_coop_min_top_k": (2, 4, 8),
                "fused_down_coop_max_bpr": (1, 2, 3),
            },
        ),
    ),
    spill_key=lambda _s, c: c.coop_grid_pad_ctas,
    use_cuda_graph=True,
    prepare=make_moe_field_prepare(
        _AMD,
        "coop_decode",
        workloads=_AMD_COOP_DECODE_WORKLOADS,
        spill_workloads=(_AMD_COOP_DECODE_WORKLOADS[2],),
        seed_base=600,
    ),
)


# ---------------------------------------------------------------------------
# AMD gfx1200/gfx1201 INT8 accumulator seed (writable -> use_int8_accumulator_seed)
# ---------------------------------------------------------------------------

USE_INT8_ACCUMULATOR_SEED = _AMD.register_field_stage(
    stage_id="moe.use_int8_accumulator_seed",
    description=(
        "Tune AMD gfx1200/gfx1201 INT8 zero-crossing accumulator seed for sustained "
        "matrix clocks on wide K."
    ),
    patch_field="use_int8_accumulator_seed",
    space=(
        FixedCandidate(False, reason="zero accumulator seed (default)"),
        FixedCandidate(
            True,
            reason="gfx1200/gfx1201 INT8 zero-crossing accumulator seed on wide K",
        ),
    ),
    prepare=make_moe_field_prepare(
        _AMD,
        "use_int8_accumulator_seed",
        workloads=_AMD_ACCUM_SEED_WORKLOADS,
        spill_workloads=_AMD_ACCUM_SEED_WORKLOADS,
        seed_base=700,
    ),
)


__all__ = [
    "COOP_DECODE",
    "EPILOGUE",
    "INT8_GEMV",
    "INT8_PREFILL",
    "TRELLIS_GEMV",
    "TRELLIS_GLUON",
    "TRELLIS_SCRATCH_BYTES",
    "USE_INT8_ACCUMULATOR_SEED",
    "build_amd_trellis_gemv_rules",
    "build_amd_trellis_gluon_rules",
]
