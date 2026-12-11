"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import cache
from typing import Any

import torch

from piper_kernels._triton.runtime import device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import TrellisKVPagePool
from piper_kernels.attention._trellis_kv._nvidia import backend as nv_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as nv_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as nv_tuning
from piper_kernels.attention._trellis_kv._tuning import (
    Rule,
    SparseUnionConfig,
    TailConfig,
    validate_sparse_union_tuning,
)
from piper_kernels.attention._trellis_kv.dispatch import freeze_trellis_kv_pages_dispatch

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
    triton_spills,
)
from ._harness import (
    REDUCE_SHAPES,
    SPARSE_UNION_MIN_GROUP_GUARD,
    SPARSE_UNION_SHAPES,
    TAIL_SHAPES,
    build_reduce_rules,
    make_frozen_spill_probe,
    match_sparse_union_prod,
    prepare_frozen_stage,
    prepare_reduce_stage,
    prepare_sparse_union_stage,
    prepare_tail_stage,
)

_HASH_UCAP = nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
_ENCODER_SHAPES: tuple[tuple[str, int, int], ...] = (
    tuple(("smem", bpw, d) for bpw in (2, 3, 4, 5, 6) for d in (128, 256))
    + tuple(("small_1pair", bpw, 128) for bpw in (2, 3, 4, 5, 6))
    + tuple(("medium_1pair", bpw, 128) for bpw in (2, 3, 4, 5, 6))
    + tuple(("throughput", bpw, 128) for bpw in (2, 3, 4, 5, 6))
)


def _bitonic_pad(target: AcceleratorTarget) -> int:
    return 4096 if target.is_cuda_capability(8, 0) else 8192


def _encoder_smem_cap(target: AcceleratorTarget) -> int:
    return 163_840 if target.is_cuda_capability(8, 0) else 98_304


# ---------------------------------------------------------------------------
# NVIDIA frozen attention (writable -> frozen.rules)
# ---------------------------------------------------------------------------


def _frozen_kernel(cfg: nv_tuning.NvidiaFrozenConfig) -> object:
    if isinstance(cfg, nv_tuning.NvidiaDecodeM0Config):
        return nv_kernels.trellis_decode_m0_nvidia_kernel
    if isinstance(cfg, nv_tuning.NvidiaPrefillM1WSConfig):
        return nv_kernels.trellis_prefill_m1_ws_sm12x_nvidia_kernel
    return nv_kernels.trellis_prefill_m1_nvidia_kernel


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
                    "pdl": lambda t, _s: (False, True) if t.is_sm12x else (False,),
                    "ctas": Refine((4, 6, 8), coarse=lambda t, _s, _v: 6 if t.is_sm12x else 4),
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
                    "warp-specialized TMA prefill requires SM12x and M >= 16",
                    lambda t, s: t.is_sm12x and s[1] >= 16,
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
        prepare=prepare_reduce_stage,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA sparse block union (report-only)
# ---------------------------------------------------------------------------


def _validate_sparse_cand(
    _target: AcceleratorTarget,
    shape: tuple[bool, int, int, int, int],
    cfg: SparseUnionConfig,
) -> None:
    validate_sparse_union_tuning(
        nv_tuning.SparseUnionTuning(
            max_warps=16, rules=(nv_tuning.SparseUnionRule(per_query=shape[0], cfg=cfg),)
        ),
        allowed_bms=(64, 128),
        max_hash_ucap=_HASH_UCAP,
        vendor="NVIDIA",
    )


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
        description="Tune NVIDIA per-query and shared sparse_union across gqa=4/8/16.",
        tuning=nv_tuning,
        rules_field=None,
        shapes=SPARSE_UNION_SHAPES,
        space=(
            FixedCandidate(None, reason="baseline without sparse block union"),
            CandidateFamily(
                nv_tuning.SparseUnionHashConfig,
                when=Guard(
                    "per-query hash requires >=2x block budget within NVIDIA u_cap (5120) "
                    "and >=2 grouped queries",
                    lambda _t, s: (
                        s[0] and s[4] * 2 <= _HASH_UCAP and min(32, 128 // s[2], s[3]) >= 2
                    ),
                ),
                axes={
                    "bm": (64, 128),
                    "max_gq": (16, 32),
                    "max_ucap": _HASH_UCAP,
                    "max_ratio": Refine(
                        lambda _t, s: tuple(
                            r for r in (2, 3, 4, 5, 6, 8) if r * s[4] <= _HASH_UCAP
                        ),
                        coarse=lambda _t, _s, vals: vals[-1],
                    ),
                },
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
            CandidateFamily(
                nv_tuning.SparseUnionBitonicConfig,
                when=Guard(
                    "per-query bitonic requires >=2x block budget within pad cap "
                    "(4096 SM80 / 8192 other) and >=2 grouped queries",
                    lambda t, s: (
                        s[0] and s[4] * 2 <= _bitonic_pad(t) and min(16, 64 // s[2], s[3]) >= 2
                    ),
                ),
                axes={
                    "bm": 64,
                    "max_gq": 16,
                    "max_ratio": 2,
                    "max_pad": lambda t, _s: (_bitonic_pad(t),),
                },
            ),
            CandidateFamily(
                nv_tuning.SparseUnionSharedConfig,
                when=Guard(
                    "shared-mask union applies when per_query=False with >=2 grouped queries",
                    lambda _t, s: (not s[0]) and min(32, 128 // s[2], s[3]) >= 2,
                ),
                axes={"bm": (64, 128), "max_gq": (16, 32)},
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
        ),
        prod_cfg=match_sparse_union_prod,
        validate_candidate=_validate_sparse_cand,
        prepare=_prepare_sparse_union,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Viterbi KV encoder (report-only across SMEM, 1-pair small/med, & 4-pair tiers)
# ---------------------------------------------------------------------------


def _encoder_prod_cfg(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[str, int, int]
) -> nv_tuning.NvidiaEncoderConfig:
    tier, bpw, d = shape
    if tier == "smem":
        return nv_tuning.match_encoder_rule(
            arch.encoder, bpw=bpw, head_dim=d, total_pairs=128, num_sms=170
        )
    if tier == "small_1pair":
        pps = 4 if bpw == 2 else 7
        return nv_tuning.match_encoder_rule(
            arch.encoder, bpw=bpw, head_dim=256, total_pairs=pps * 170, num_sms=170
        )
    if tier == "medium_1pair":
        return nv_tuning.match_encoder_rule(
            arch.encoder, bpw=bpw, head_dim=256, total_pairs=30 * 170, num_sms=170
        )
    return nv_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)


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
    elif tier in ("small_1pair", "medium_1pair"):
        max_pps = 8 if tier == "small_1pair" else 50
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
        if tier == "small_1pair":
            pages = _pages_for_pps(4 if bpw == 2 else 7, 4)
        elif tier == "medium_1pair":
            pages = _pages_for_pps(30, 16)
        else:
            pages = _pages_for_pps(100, 64)
        return [_runner(pages, hd, bpw) for hd in (128, 256)]

    def spills(shape: tuple[str, int, int], cfg: nv_tuning.NvidiaEncoderConfig) -> int:
        run = _spill_runner(shape[2], shape[1])
        return triton_spills(nv_kernels.v1_viterbi_encode_paged_nvidia_kernel, lambda: run(cfg))

    return StageHarness(
        runners=runners,
        spills=spills,
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = register_stage(
    StageDefinition(
        stage_id="trellis_kv.encoder",
        backends=("cuda",),
        description="Tune NVIDIA Viterbi encoder SMEM, 1-pair small/med, and 4-pair tiers.",
        tuning=nv_tuning,
        rules_field=None,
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
        validate_candidate=_validate_encoder_cand,
        prepare=_prepare_encoder,
    )
)
