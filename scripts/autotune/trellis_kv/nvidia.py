"""NVIDIA Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from typing import Any

import torch

from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv import kernels as trellis_kernels
from piper_kernels.attention._trellis_kv._nvidia import backend as nv_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as nv_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    ReduceRule,
    Rule,
    SparseUnionConfig,
    TailConfig,
)
from piper_kernels.attention._trellis_kv.dispatch import freeze_trellis_kv_pages_dispatch

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    register_stage,
    triton_spills,
)
from ._harness import (
    KV_HEADS,
    REDUCE_SHAPES,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_dm_rules,
    build_reduce_rules,
    build_sparse_union_rules,
    build_sparse_union_space,
    make_frozen_spill_probe,
    make_pool,
    match_sparse_union_prod,
    prepare_frozen_stage,
    prepare_reduce_stage,
    prepare_sparse_union_stage,
    prepare_tail_stage,
    run_attn,
)

_HASH_UCAP = nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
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
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None

    @cache
    def make_be(d: int, cfg: nv_tuning.NvidiaFrozenConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(prod, frozen=replace(prod.frozen, rules=(Rule(d=d, cfg=cfg),)))
        )

    spills = make_frozen_spill_probe(dev, kernel_for_cfg=_frozen_kernel, make_be=make_be)
    return prepare_frozen_stage(dev, make_be=make_be, spills_fn=spills)


_PREFILL_AXES: Mapping[str | tuple[str, ...], Any] = {
    "bm": (64, 128),
    "tile": 64,
    "maxnreg": (None, 128, 168, 255),
    "ctas": Refine((1, 2, 4), coarse=lambda _t, s, _v: 2 if s[0] == 128 else 1),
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
# NVIDIA live-tail attention (writable -> tail.rules)
# ---------------------------------------------------------------------------


def _prepare_tail(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TailConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    return prepare_tail_stage(
        dev,
        target,
        make_be=cache(
            lambda d, cfg: nv_backend.make_backend(
                replace(prod, tail=replace(prod.tail, fused_max_cap=0, rules=(Rule(d=d, cfg=cfg),)))
            )
        ),
    )


TAIL = register_stage(
    StageDefinition(
        stage_id="trellis_kv.tail",
        backends=("cuda",),
        description="Tune NVIDIA tail.rules across tail_len=64/256 with 3-regime spill checks.",
        tuning=nv_tuning,
        rules_field="tail",
        shapes=TAIL_SHAPES,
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
        prod_cfg=lambda arch, s: nv_tuning.match_rule(arch.tail.rules, head_dim=s[0], m=s[1]),
        build_rules=build_dm_rules,
        candidate_rule=lambda s, c: Rule(d=s[0], max_m=s[1], cfg=c),
        prepare=_prepare_tail,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Split-KV reduction (writable -> reduce.rules)
# ---------------------------------------------------------------------------


REDUCE = register_stage(
    StageDefinition(
        stage_id="trellis_kv.reduce",
        backends=("cuda",),
        description="Tune NVIDIA reduce.rules across decode+prefill and D=128/256 with spills.",
        tuning=nv_tuning,
        rules_field="reduce",
        shapes=REDUCE_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, sk: nv_tuning.match_split_k_rule(
            arch.reduce.rules, has_frozen=True, split_k=sk
        ),
        build_rules=build_reduce_rules,
        candidate_rule=lambda sk, c: ReduceRule(max_split_k=sk, cfg=c),
        prepare=prepare_reduce_stage,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA sparse block union (writable -> sparse_union.rules)
# ---------------------------------------------------------------------------


def _prepare_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[bool, int, int, int, int], SparseUnionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    return prepare_sparse_union_stage(
        dev,
        make_be=cache(
            lambda pq, cfg: nv_backend.make_backend(
                replace(
                    prod,
                    sparse_union=replace(
                        prod.sparse_union,
                        rules=(nv_tuning.SparseUnionRule(per_query=pq, cfg=cfg),),
                    ),
                )
            )
        ),
    )


SPARSE_UNION = register_stage(
    StageDefinition(
        stage_id="trellis_kv.sparse_union",
        backends=("cuda",),
        description="Tune NVIDIA per-query and shared sparse_union.rules across gqa=4/8/16.",
        tuning=nv_tuning,
        rules_field="sparse_union",
        shapes=SPARSE_UNION_SHAPES,
        space=build_sparse_union_space(
            vendor="NVIDIA",
            allowed_bms=(64, 128),
            max_hash_ucap=_HASH_UCAP,
            bitonic_max_pad=_bitonic_pad,
            bitonic_pad_label="4096 SM80 / 8192 other",
        ),
        prod_cfg=match_sparse_union_prod,
        build_rules=build_sparse_union_rules,
        candidate_rule=lambda s, c: nv_tuning.SparseUnionRule(per_query=s[0], cfg=c),
        prepare=_prepare_sparse_union,
    )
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
    base = nv_tuning.resolve_arch_tuning(target)
    assert base is not None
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


def _prepare_encoder(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], nv_tuning.NvidiaEncoderConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    sms = max(1, device_sm_count(dev))

    def _pages_for_pps(pps: int, floor: int) -> int:
        return max(floor, (pps * sms + 127) // 128)

    @cache
    def make_be(bpw: int, cfg: nv_tuning.NvidiaEncoderConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(
                prod,
                encoder=replace(
                    prod.encoder, rules=(nv_tuning.NvidiaEncoderRule(bpw=bpw, cfg=cfg),)
                ),
            )
        )

    def _runner(
        num_pages: int, d: int, bpw: int
    ) -> Callable[[nv_tuning.NvidiaEncoderConfig], torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(500 + num_pages + d + bpw)
        k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
        pool = TrellisKVPagePool.empty(
            num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
        )

        def _run(cfg: nv_tuning.NvidiaEncoderConfig) -> torch.Tensor:
            freeze_trellis_kv_pages_dispatch(
                k,
                v,
                pids,
                pool.key_bitstreams,
                pool.key_scale,
                pool.value_bitstreams,
                pool.value_scale,
                key_bpw=bpw,
                value_bpw=bpw,
                backend=make_be(bpw, cfg),
            )
            return pool.key_bitstreams

        return _run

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
        run = _spill_runner(shape[2], shape[1])
        return triton_spills(
            nv_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel, lambda: run(cfg)
        )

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
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    pools = {pages: make_pool(dev, 128, pages) for pages in (32, 128, 512)}
    np_by_pages = {
        pages: torch.tensor([pages], dtype=torch.int32, device=dev) for pages in (32, 128, 512)
    }

    @cache
    def make_be(on: bool) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, pdl_epilogue=on))

    q_probe = _make_nv_pdl_q(dev, 1, 700)

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (seq_q, gs, pages) in enumerate(_NV_PDL_EPILOGUE_WORKLOADS):
            q = _make_nv_pdl_q(dev, seq_q, 710 + idx)

            def _make_runner(
                q_in: torch.Tensor = q,
                group_size: int = gs,
                num_pages: int = pages,
            ) -> Callable[[bool], torch.Tensor]:
                def _run(on: bool) -> torch.Tensor:
                    return run_attn(
                        q_in,
                        backend=make_be(on),
                        pool=pools[num_pages],
                        pages=(None, np_by_pages[num_pages], num_pages),
                        convrot_group_size=group_size,
                    )

                return _run

            out.append(_make_runner())
        return out

    def spills(_shape: str, on: bool) -> int:
        if not on:
            return 0
        be = make_be(True)
        probes: list[Callable[[], object]] = [
            lambda group_size=gs: run_attn(
                q_probe,
                backend=be,
                pool=pools[32],
                pages=(None, np_by_pages[32], 32),
                convrot_group_size=group_size,
            )
            for gs in (128, 256)
        ]
        return triton_spills(trellis_kernels.trellis_kv_split_reduce_unrotate_kernel, probes)

    return StageHarness(runners=runners, spills=spills)


PDL_EPILOGUE = register_stage(
    StageDefinition[str, bool](
        stage_id="trellis_kv.pdl_epilogue",
        backends=("cuda",),
        description="Tune NVIDIA pdl_epilogue flag for Split-KV reduce -> ConvRot quant overlap.",
        tuning=nv_tuning,
        patch_field="pdl_epilogue",
        shapes=("pdl_epilogue",),
        space=(
            FixedCandidate(False, reason="standard epilogue launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL gdc_wait + gdc_launch_dependents epilogue",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.pdl_epilogue,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=_prepare_pdl_epilogue,
        coarse_anchor_only=False,
    )
)


def _prepare_pdl_max_prep_grid_x(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, int]:
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    pool = make_pool(dev, 128, 64)
    np_by_batch = {
        batch: torch.full((batch,), 64, dtype=torch.int32, device=dev)
        for batch in _NV_PDL_PREP_BATCHES
    }

    @cache
    def make_be(cap: int) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, pdl_max_prep_grid_x=cap))

    q_probe = _make_nv_pdl_q(dev, 1, 740)

    def runners(_shape: str) -> list[Callable[[int], torch.Tensor]]:
        out: list[Callable[[int], torch.Tensor]] = []
        for idx, batch in enumerate(_NV_PDL_PREP_BATCHES):
            q = _make_nv_pdl_q(dev, 1, 750 + idx, batch=batch)
            np_ = np_by_batch[batch]

            def _make_runner(
                q_in: torch.Tensor = q,
                np_in: torch.Tensor = np_,
            ) -> Callable[[int], torch.Tensor]:
                def _run(cap: int) -> torch.Tensor:
                    return run_attn(q_in, backend=make_be(cap), pool=pool, pages=(None, np_in, 64))

                return _run

            out.append(_make_runner())
        return out

    def spills(_shape: str, cap: int) -> int:
        if not target.supports_pdl:
            return 0
        be = make_be(cap)
        return triton_spills(
            trellis_kernels.trellis_kv_prep_query_int8_kernel,
            lambda: run_attn(q_probe, backend=be, pool=pool, pages=(None, np_by_batch[1], 64)),
        )

    return StageHarness(runners=runners, spills=spills)


PDL_MAX_PREP_GRID_X = register_stage(
    StageDefinition[str, int](
        stage_id="trellis_kv.pdl_max_prep_grid_x",
        backends=("cuda",),
        description="Tune NVIDIA pdl_max_prep_grid_x cutoff for query-prep PDL overlap.",
        tuning=nv_tuning,
        patch_field="pdl_max_prep_grid_x",
        shapes=("pdl_max_prep_grid_x",),
        space=(
            FixedCandidate(256, reason="default single-wave prep PDL grid cap"),
            *(
                FixedCandidate(
                    v,
                    reason=f"prep PDL grid cap {v}",
                    when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
                )
                for v in (64, 128, 512)
            ),
        ),
        spill_key=lambda _s, _v: True,
        prod_cfg=lambda arch, _s: arch.pdl_max_prep_grid_x,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, v: v,
        prepare=_prepare_pdl_max_prep_grid_x,
        coarse_anchor_only=False,
    )
)


def _prepare_pdl_max_epilogue_tokens(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, int]:
    prod = nv_tuning.resolve_arch_tuning(target)
    assert prod is not None
    pool = make_pool(dev, 128, 64)
    np_ = torch.tensor([64], dtype=torch.int32, device=dev)

    @cache
    def make_be(cap: int) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, pdl_max_epilogue_tokens=cap))

    q_probe = _make_nv_pdl_q(dev, 1, 780)

    def runners(_shape: str) -> list[Callable[[int], torch.Tensor]]:
        out: list[Callable[[int], torch.Tensor]] = []
        for idx, seq_q in enumerate((1, 4, 8, 16, 32)):
            q = _make_nv_pdl_q(dev, seq_q, 790 + idx)

            def _make_runner(q_in: torch.Tensor = q) -> Callable[[int], torch.Tensor]:
                def _run(cap: int) -> torch.Tensor:
                    return run_attn(
                        q_in,
                        backend=make_be(cap),
                        pool=pool,
                        pages=(None, np_, 64),
                        convrot_group_size=128,
                    )

                return _run

            out.append(_make_runner())
        return out

    def spills(_shape: str, cap: int) -> int:
        if not target.supports_pdl:
            return 0
        be = make_be(cap)
        return triton_spills(
            trellis_kernels.trellis_kv_split_reduce_unrotate_kernel,
            lambda: run_attn(
                q_probe,
                backend=be,
                pool=pool,
                pages=(None, np_, 64),
                convrot_group_size=128,
            ),
        )

    return StageHarness(runners=runners, spills=spills)


PDL_MAX_EPILOGUE_TOKENS = register_stage(
    StageDefinition[str, int](
        stage_id="trellis_kv.pdl_max_epilogue_tokens",
        backends=("cuda",),
        description="Tune NVIDIA pdl_max_epilogue_tokens cutoff for ConvRot epilogue PDL overlap.",
        tuning=nv_tuning,
        patch_field="pdl_max_epilogue_tokens",
        shapes=("pdl_max_epilogue_tokens",),
        space=(
            FixedCandidate(8, reason="default decode/MTP epilogue PDL token cap"),
            *(
                FixedCandidate(
                    v,
                    reason=f"epilogue PDL token cap {v}",
                    when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
                )
                for v in (4, 16, 32)
            ),
        ),
        spill_key=lambda _s, _v: True,
        prod_cfg=lambda arch, _s: arch.pdl_max_epilogue_tokens,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, v: v,
        prepare=_prepare_pdl_max_epilogue_tokens,
        coarse_anchor_only=False,
    )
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
]
