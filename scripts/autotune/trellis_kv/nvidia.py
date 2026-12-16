"""NVIDIA Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from typing import Any

import torch

from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._nvidia import backend as nv_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as nv_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_tuning
from piper_kernels.attention._trellis_kv._tuning import Rule, TailConfig

from ..engine import (
    PDL_SUPPORT_GUARD,
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    build_workload_stage_harness,
    collapse_runs,
    max_kernel_spills,
    register_stage,
    unaligned_spills,
)
from ._harness import (
    KV_HEADS,
    build_dm_rules,
    build_reduce_rules,
    make_encoder_runner,
    make_frozen_spill_probe,
    make_pool,
    prepare_frozen_stage,
    register_reduce_stage,
    register_sparse_union_stage,
    register_tail_stage,
    run_attn,
)

_NV = VendorPlugin(
    backends=("cuda",),
    tuning=nv_tuning,
    resolve=nv_tuning.resolve_arch_tuning,
    make_backend=nv_backend.make_backend,
)

_ENCODER_SHAPES: tuple[tuple[str, int, int], ...] = (
    tuple(("smem", bpw, d) for bpw in (2, 3, 4, 5, 6) for d in (128, 256))
    + tuple(("small_1pair", bpw, 128) for bpw in (2, 3, 4, 5, 6))
    + tuple(("medium_1pair", bpw, 128) for bpw in (2, 3, 4, 5, 6))
    + tuple(("throughput", bpw, 128) for bpw in (2, 3, 4, 5, 6))
)


def _bitonic_pad(target: AcceleratorTarget) -> int:
    return 4096 if target.architecture == "sm80" else 8192


def _encoder_smem_cap(target: AcceleratorTarget) -> int:
    return target.max_shared_mem_bytes or 98_304


# ---------------------------------------------------------------------------
# NVIDIA frozen attention (writable -> frozen.rules)
# ---------------------------------------------------------------------------


def _frozen_kernel(cfg: nv_tuning.NvidiaFrozenConfig) -> object:
    if isinstance(cfg, nv_tuning.NvidiaDecodeM0Config):
        return nv_kernels.trellis_kv_decode_m0_nvidia_kernel
    if isinstance(cfg, nv_tuning.NvidiaPrefillM1WSConfig):
        return nv_kernels.trellis_kv_prefill_m1_ws_nvidia_kernel
    return nv_kernels.trellis_kv_prefill_m1_nvidia_kernel


def _prepare_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], nv_tuning.NvidiaFrozenConfig]:
    make_be = _NV.rules_backend(target, "frozen", lambda d, cfg: Rule(d=d, cfg=cfg))
    spills = make_frozen_spill_probe(dev, target, kernel_for_cfg=_frozen_kernel, make_be=make_be)
    return prepare_frozen_stage(dev, make_be=make_be, spills_fn=spills)


_PREFILL_AXES: Mapping[str | tuple[str, ...], Any] = {
    "bm": (64, 128),
    "tile": 64,
    "maxnreg": (None, 128, 168, 255),
    "ctas": Refine((1, 2, 4), coarse=lambda _t, s, _v: 2 if s[0] == 128 else 1),
    "min_tiles_per_split": Refine((1, 2), coarse=1),
}
_PREFILL_DERIVE: Mapping[str, Any] = {
    "warps": lambda _t, s, f: 4 if (s[0] == 128 and f["bm"] == 64) else 8
}


FROZEN = register_stage(
    StageDefinition(
        stage_id="trellis_kv.frozen",
        backends=("cuda",),
        description="Tune NVIDIA frozen.rules across 2k/8k/32k x bpw=(4,6) with bpw=6 spills.",
        tuning=nv_tuning,
        rules_field="frozen",
        shapes=tuple((d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256, 512)),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaDecodeM0Config,
                when=Guard("decode kernel targets small M (<=32)", lambda _t, s: s[1] <= 32),
                axes={
                    "bm": 16,
                    "warps": (2, 4),
                    "maxnreg": (128, 168, 255),
                    "pdl": lambda t, _s: (False, True) if t.supports_pdl else (False,),
                    "ctas": Refine(
                        (4, 6, 8),
                        coarse=lambda t, _s, _v: 6 if t.supports_tma else 4,
                    ),
                },
                derive={"tile": lambda _t, s, f: 32 if s[0] == 256 else f["warps"] * 32},
            ),
            CandidateFamily(
                nv_tuning.NvidiaPrefillM1Config,
                when=Guard("prefill kernel targets M >= 16", lambda _t, s: s[1] >= 16),
                axes=_PREFILL_AXES,
                derive=_PREFILL_DERIVE,
            ),
            CandidateFamily(
                nv_tuning.NvidiaPrefillM1WSConfig,
                when=Guard(
                    "warp-specialized TMA prefill requires TMA hardware and M >= 16",
                    lambda t, s: t.supports_tma and s[1] >= 16,
                ),
                axes=_PREFILL_AXES,
                derive=_PREFILL_DERIVE,
            ),
        ),
        spill_key=lambda s, c: (
            s[0],
            type(c),
            c.bm,
            c.warps,
            c.tile,
            c.maxnreg,
            getattr(c, "pdl", False),
        ),
        prod_cfg=lambda arch, s: nv_tuning.match_rule(arch.frozen.rules, head_dim=s[0], m=s[1]),
        build_rules=build_dm_rules,
        candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
        prepare=_prepare_frozen,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA live-tail, Split-KV reduction, and sparse block union
# ---------------------------------------------------------------------------

TAIL = register_tail_stage(
    _NV,
    vendor_name="NVIDIA",
    space=(
        CandidateFamily(
            TailConfig,
            axes={
                "bm": (16, 32, 64),
                "bn": lambda _t, s: (32, 64) if s[0] == 128 else (16, 32),
                "warps": (4, 8),
                "stages": (2, 3),
            },
            where=(
                Guard(
                    "tile area <=4096 (D=128) or <=1024 (D=256) to fit SMEM budget",
                    lambda _t, s, c: c.bm * c.bn <= (4096 if s[0] == 128 else 1024),
                ),
            ),
        ),
    ),
    spill_key=lambda s, c: (s[0], s[1] <= 64, c),
    tail_overrides={"fused_max_cap": 0},
)

REDUCE = register_reduce_stage(
    _NV,
    description="Tune NVIDIA reduce.rules across decode+prefill and D=128/256 with spills.",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaReduceConfig,
            axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
        ),
    ),
)

SPARSE_UNION = register_sparse_union_stage(
    _NV,
    vendor_name="NVIDIA",
    allowed_bms=(64, 128),
    max_hash_ucap=nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K,
    bitonic_max_pad=_bitonic_pad,
    bitonic_pad_label="4096 SM80 / 8192 other",
)


# ---------------------------------------------------------------------------
# NVIDIA Viterbi KV encoder (writable -> encoder.rules)
# ---------------------------------------------------------------------------


def _encoder_batch_tier(tier: str, bpw: int) -> tuple[int, int | None, int]:
    """Return ``(anchor_pps, max_pps, min_pages)`` for a non-SMEM encoder batch tier."""
    if tier == "small_1pair":
        return (4, 4, 4) if bpw == 2 else (7, 8, 4)
    if tier == "medium_1pair":
        return (30, 50, 16)
    if tier == "throughput":
        return (100, None, 64)
    raise ValueError(f"Unknown encoder batch tier {tier!r}")


def build_encoder_rules(
    report: StageReport[tuple[str, int, int], nv_tuning.NvidiaEncoderConfig],
) -> tuple[nv_tuning.NvidiaEncoderRule, ...]:
    """Compress NVIDIA Viterbi encoder tier winners into minimal ``NvidiaEncoderRule`` rows."""
    by_shape = {r.shape: r.winner for r in report.results}
    rules: list[nv_tuning.NvidiaEncoderRule] = []
    for bpw in (2, 3, 4, 5, 6):
        for d in (128, 256):
            smem_cfg = by_shape.get(("smem", bpw, d))
            if smem_cfg is not None:
                rules.append(
                    nv_tuning.NvidiaEncoderRule(bpw=bpw, d=d, max_pps=smem_cfg.ctas, cfg=smem_cfg)
                )
        entries: list[tuple[int | None, nv_tuning.NvidiaEncoderConfig]] = []
        for tier in ("small_1pair", "medium_1pair", "throughput"):
            tier_cfg = by_shape.get((tier, bpw, 128))
            if tier_cfg is not None:
                _, max_pps, _ = _encoder_batch_tier(tier, bpw)
                entries.append((max_pps, tier_cfg))
        for max_pps, cfg in collapse_runs(entries):
            rules.append(nv_tuning.NvidiaEncoderRule(bpw=bpw, max_pps=max_pps, cfg=cfg))
    return tuple(rules)


def _encoder_prod_cfg(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[str, int, int]
) -> nv_tuning.NvidiaEncoderConfig:
    tier, bpw, d = shape
    if tier == "smem":
        return nv_tuning.match_encoder_rule(
            arch.encoder, bpw=bpw, head_dim=d, total_pairs=128, num_sms=170
        )
    anchor_pps, max_pps, _ = _encoder_batch_tier(tier, bpw)
    if max_pps is None:
        return nv_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)
    return nv_tuning.match_encoder_rule(
        arch.encoder, bpw=bpw, head_dim=256, total_pairs=anchor_pps * 170, num_sms=170
    )


def _validate_encoder_cand(
    target: AcceleratorTarget,
    shape: tuple[str, int, int],
    cfg: nv_tuning.NvidiaEncoderConfig,
) -> None:
    tier, bpw, d = shape
    base = _NV.resolve_prod(target)
    if tier == "smem":
        rules = (
            nv_tuning.NvidiaEncoderRule(bpw=bpw, d=d, max_pps=cfg.ctas, cfg=cfg),
            *base.encoder.rules,
        )
    else:
        _, max_pps, _ = _encoder_batch_tier(tier, bpw)
        if max_pps is not None:
            rules = (
                nv_tuning.NvidiaEncoderRule(bpw=bpw, max_pps=max_pps, cfg=cfg),
                *base.encoder.rules,
            )
        else:
            rules = tuple(
                replace(r, cfg=cfg) if (r.bpw == bpw and r.d is None and r.max_pps is None) else r
                for r in base.encoder.rules
            )
    candidate = replace(base, encoder=replace(base.encoder, rules=rules))
    nv_tuning.validate_tuning(candidate, arch=target.architecture)


_ENCODER_I64_EXTRA = frozenset({"num_grps_per_side", "total_tokens", "grid_slots"})


def _prepare_encoder(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], nv_tuning.NvidiaEncoderConfig]:
    make_be = _NV.rules_backend(
        target, "encoder", lambda bpw, cfg: nv_tuning.NvidiaEncoderRule(bpw=bpw, cfg=cfg)
    )
    sms = max(1, device_sm_count(dev))

    def _pages_for_pps(pps: int, floor: int) -> int:
        return max(floor, (pps * sms + 127) // 128)

    def _runner(
        num_pages: int, d: int, bpw: int
    ) -> Callable[[nv_tuning.NvidiaEncoderConfig], torch.Tensor]:
        return make_encoder_runner(
            dev,
            num_pages=num_pages,
            d=d,
            bpw=bpw,
            seed_base=500,
            make_be=lambda cfg, b=bpw: make_be(b, cfg),
        )

    @cache
    def _spill_runner(d: int, bpw: int) -> Callable[[nv_tuning.NvidiaEncoderConfig], torch.Tensor]:
        return _runner(1, d, bpw)

    def runners(
        shape: tuple[str, int, int],
    ) -> list[Callable[[nv_tuning.NvidiaEncoderConfig], torch.Tensor]]:
        tier, bpw, d = shape
        if tier == "smem":
            return [_runner(1, d, bpw)]
        anchor_pps, _, min_pages = _encoder_batch_tier(tier, bpw)
        pages = _pages_for_pps(anchor_pps, min_pages)
        return [_runner(pages, hd, bpw) for hd in (128, 256)]

    def spills(shape: tuple[str, int, int], cfg: nv_tuning.NvidiaEncoderConfig) -> int:
        tier, bpw, d = shape
        head_dims = (d,) if tier == "smem" else (128, 256)
        rt = max_kernel_spills(
            target,
            [
                (
                    nv_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel,
                    lambda hd=hd: _spill_runner(hd, bpw)(cfg),
                )
                for hd in head_dims
            ],
        )
        i64 = max(
            unaligned_spills(
                target,
                lambda hd=hd: _spill_runner(hd, bpw)(cfg),
                kernels=(nv_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel,),
                keep_ptr_div16=True,
                widen_i64=lambda n: n in _ENCODER_I64_EXTRA or n.endswith(("_stride", "_s0")),
                variants=(({}, {"is_value": True}),),
            )
            for hd in head_dims
        )
        return max(rt, i64)

    return StageHarness(
        runners=runners,
        spills=spills,
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = register_stage(
    StageDefinition(
        stage_id="trellis_kv.encoder",
        backends=("cuda",),
        description="Tune NVIDIA Viterbi encoder.rules across SMEM, 1-pair, and 4-pair tiers.",
        tuning=nv_tuning,
        rules_field="encoder",
        shapes=_ENCODER_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaEncoderConfig,
                name="NvidiaEncoderConfig[smem]",
                when=Guard("1-pair in-SMEM backpointer tier", lambda _t, s: s[0] == "smem"),
                axes={
                    "pairs": 1,
                    "smem_bp": True,
                    "grps": 1,
                    "thr": (32, 64, 128),
                    "dbuf": (False, True),
                },
                derive={
                    "st": lambda _t, s, f: (1 << (11 - s[1])) // f["thr"],
                    "ctas": lambda t, s, f: (
                        _encoder_smem_cap(t)
                        // nv_tuning.smem_bytes_for_1pair_bp(s[1], s[2], f["dbuf"])
                    ),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaEncoderConfig,
                name="NvidiaEncoderConfig[1pair]",
                when=Guard(
                    "1-pair non-SMEM small/medium batch tiers",
                    lambda _t, s: s[0] in ("small_1pair", "medium_1pair"),
                ),
                axes={
                    "pairs": 1,
                    "smem_bp": False,
                    "thr": (32, 64, 128),
                    "grps": (1, 2, 4),
                    "dbuf": (False, True),
                    "ctas": Refine((6, 8, 10, 12), coarse=8),
                },
                derive={"st": lambda _t, s, f: (1 << (11 - s[1])) // f["thr"]},
            ),
            CandidateFamily(
                nv_tuning.NvidiaEncoderConfig,
                name="NvidiaEncoderConfig[throughput]",
                when=Guard(
                    "4-pair kernel competes on medium_1pair and throughput tiers",
                    lambda _t, s: s[0] in ("medium_1pair", "throughput"),
                ),
                axes={
                    "pairs": 4,
                    "smem_bp": False,
                    "thr": (32, 64, 128),
                    "grps": (1, 2, 4),
                    "dbuf": (False, True),
                    "ctas": Refine((4, 5, 6, 8), coarse=6),
                },
                derive={"st": lambda _t, s, f: (1 << (11 - s[1])) // f["thr"]},
            ),
        ),
        spill_key=lambda s, c: (
            s[1],
            s[2],
            c.thr,
            c.st,
            c.grps,
            c.pairs,
            c.smem_bp,
            c.dbuf,
        ),
        prod_cfg=_encoder_prod_cfg,
        build_rules=build_encoder_rules,
        validate_candidate=_validate_encoder_cand,
        prepare=_prepare_encoder,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA PDL epilogue & grid-cap thresholds (writable -> vendor PDL fields)
# ---------------------------------------------------------------------------

_NV_PDL_EPILOGUE_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1, 128, 32),
    (1, 128, 512),
    (4, 256, 128),
    (8, 128, 128),
)
_NV_PDL_PREP_BATCHES: tuple[int, ...] = (1, 2, 4, 8, 16)


def _make_nv_pdl_q(dev: torch.device, seq_q: int, seed: int, *, batch: int = 1) -> torch.Tensor:
    gen = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn(
        (batch, seq_q, KV_HEADS * 8, 128), generator=gen, device=dev, dtype=torch.bfloat16
    )


def _prepare_pdl_epilogue(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    pools = {pages: make_pool(dev, 128, pages) for pages in (32, 128, 512)}
    np_by_pages = {
        pages: torch.tensor([pages], dtype=torch.int32, device=dev) for pages in (32, 128, 512)
    }
    return build_workload_stage_harness(
        target,
        workloads=_NV_PDL_EPILOGUE_WORKLOADS,
        spill_pairs=lambda on: (
            (
                (
                    trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,
                    ((1, 128, 32), (1, 256, 32)),
                ),
            )
            if on
            else ()
        ),
        make_be=_NV.field_backend(target, "pdl_epilogue"),
        make_fixture=lambda spec, seed: (_make_nv_pdl_q(dev, spec[0], seed), spec[1], spec[2]),
        run_fixture=lambda fix, be: run_attn(
            fix[0],
            backend=be,
            pool=pools[fix[2]],
            pages=(None, np_by_pages[fix[2]], fix[2]),
            convrot_group_size=fix[1],
        ),
        seed_base=710,
    )


PDL_EPILOGUE = _NV.register_pdl_stage(
    stage_id="trellis_kv.pdl_epilogue",
    description="Tune NVIDIA pdl_epilogue flag for Split-KV reduce -> ConvRot quant overlap.",
    patch_field="pdl_epilogue",
    disable_reason="standard epilogue launch (PDL disabled)",
    enable_reason="PDL gdc_wait + gdc_launch_dependents epilogue",
    prepare=_prepare_pdl_epilogue,
    max_spill_bytes=8,
)


def _prepare_pdl_max_prep_grid_x(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, int]:
    pool = make_pool(dev, 128, 64)
    np_by_batch = {
        batch: torch.full((batch,), 64, dtype=torch.int32, device=dev)
        for batch in _NV_PDL_PREP_BATCHES
    }
    return build_workload_stage_harness(
        target,
        workloads=_NV_PDL_PREP_BATCHES,
        spill_pairs=(
            ((trellis_kernels.trellis_kv_prep_query_int8_kernel, (1,)),)
            if target.supports_pdl
            else ()
        ),
        make_be=_NV.field_backend(target, "pdl_max_prep_grid_x"),
        make_fixture=lambda batch, seed: (
            _make_nv_pdl_q(dev, 1, seed, batch=batch),
            np_by_batch[batch],
        ),
        run_fixture=lambda fix, be: run_attn(
            fix[0], backend=be, pool=pool, pages=(None, fix[1], 64)
        ),
        seed_base=750,
    )


PDL_MAX_PREP_GRID_X = _NV.register_field_stage(
    stage_id="trellis_kv.pdl_max_prep_grid_x",
    description="Tune NVIDIA pdl_max_prep_grid_x cutoff for query-prep PDL overlap.",
    patch_field="pdl_max_prep_grid_x",
    space=(
        FixedCandidate(256, reason="default single-wave prep PDL grid cap"),
        *(
            FixedCandidate(v, reason=f"prep PDL grid cap {v}", when=PDL_SUPPORT_GUARD)
            for v in (64, 128, 512)
        ),
    ),
    spill_key=lambda _s, _v: True,
    prepare=_prepare_pdl_max_prep_grid_x,
    use_cuda_graph=True,
)


def _prepare_pdl_max_epilogue_tokens(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, int]:
    pool = make_pool(dev, 128, 64)
    np_ = torch.tensor([64], dtype=torch.int32, device=dev)
    return build_workload_stage_harness(
        target,
        workloads=(1, 4, 8, 16, 32),
        spill_pairs=(
            ((trellis_kernels.trellis_kv_split_reduce_unrotate_kernel, (1,)),)
            if target.supports_pdl
            else ()
        ),
        make_be=_NV.field_backend(target, "pdl_max_epilogue_tokens"),
        make_fixture=lambda seq_q, seed: _make_nv_pdl_q(dev, seq_q, seed),
        run_fixture=lambda q_in, be: run_attn(
            q_in, backend=be, pool=pool, pages=(None, np_, 64), convrot_group_size=128
        ),
        seed_base=790,
    )


PDL_MAX_EPILOGUE_TOKENS = _NV.register_field_stage(
    stage_id="trellis_kv.pdl_max_epilogue_tokens",
    description="Tune NVIDIA pdl_max_epilogue_tokens cutoff for ConvRot epilogue PDL overlap.",
    patch_field="pdl_max_epilogue_tokens",
    space=(
        FixedCandidate(8, reason="default decode/MTP epilogue PDL token cap"),
        *(
            FixedCandidate(v, reason=f"epilogue PDL token cap {v}", when=PDL_SUPPORT_GUARD)
            for v in (4, 16, 32)
        ),
    ),
    spill_key=lambda _s, _v: True,
    prepare=_prepare_pdl_max_epilogue_tokens,
    use_cuda_graph=True,
)

__all__ = [
    "ENCODER",
    "FROZEN",
    "PDL_EPILOGUE",
    "PDL_MAX_EPILOGUE_TOKENS",
    "PDL_MAX_PREP_GRID_X",
    "REDUCE",
    "SPARSE_UNION",
    "TAIL",
    "build_encoder_rules",
    "build_reduce_rules",
]
