"""NVIDIA SM8x/SM12x Model C autotuning stage definitions for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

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
    make_pool,
    make_q,
    match_sparse_union_prod,
    prepare_frozen_stage,
    prepare_reduce_stage,
    prepare_sparse_union_stage,
    prepare_tail_stage,
    run_attn,
)

_HASH_UCAP = nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
_ENCODER_SHAPES: tuple[tuple[str, int, int], ...] = tuple(
    ("smem", bpw, d) for bpw in (2, 3, 4, 5, 6) for d in (128, 256)
) + tuple(("throughput", bpw, 128) for bpw in (2, 3, 4, 5, 6))


def _bitonic_pad(target: AcceleratorTarget) -> int:
    return 4096 if target.is_cuda_capability(8, 0) else 8192


def _encoder_smem_cap(target: AcceleratorTarget) -> int:
    return 163_840 if target.is_cuda_capability(8, 0) else 98_304


# ---------------------------------------------------------------------------
# NVIDIA frozen attention (writable -> frozen.rules)
# ---------------------------------------------------------------------------


def _frozen_kernel(cfg: nv_tuning.FrozenConfig) -> object:
    if isinstance(cfg, nv_tuning.DecodeM0Config):
        return nv_kernels._trellis_decode_m0_nvidia_kernel
    if isinstance(cfg, nv_tuning.PrefillM1WSConfig):
        return nv_kernels._trellis_prefill_m1_ws_sm12x_nvidia_kernel
    return nv_kernels._trellis_prefill_m1_nvidia_kernel


def _prepare_frozen(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], nv_tuning.FrozenConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    pools_bpw6 = {d: make_pool(dev, d, 2, bpw=6) for d in (128, 256)}
    probe_pages = (
        torch.arange(2, dtype=torch.int32, device=dev).unsqueeze(0),
        torch.tensor([2], dtype=torch.int32, device=dev),
        2,
    )
    probe_q = {d: make_q(dev, d, 64, 150) for d in (128, 256)}

    def make_be(d: int, cfg: nv_tuning.FrozenConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(prod, frozen=replace(prod.frozen, rules=(Rule(d=d, cfg=cfg),)))
        )

    def spills(shape: tuple[int, int], cfg: nv_tuning.FrozenConfig) -> int:
        d = shape[0]
        return triton_spills(
            _frozen_kernel(cfg),
            lambda: run_attn(
                probe_q[d],
                pool=pools_bpw6[d],
                pages=probe_pages,
                window=(64, 0),
                bpw=6,
                backend=make_be(d, cfg),
            ),
        )

    return prepare_frozen_stage(dev, make_be=make_be, spills_fn=spills)


FROZEN = register_stage(
    StageDefinition(
        stage_id="trellis_kv.frozen",
        backends=("cuda",),
        description="Tune NVIDIA frozen.rules across 2k/8k/32k with bpw=6 windowed spill checks.",
        tuning=nv_tuning,
        rules_field="frozen",
        shapes=tuple((d, m) for d in (128, 256) for m in (1, 8, 16, 32, 64, 128, 256, 512)),
        space=(
            CandidateFamily(
                nv_tuning.DecodeM0Config,
                when=Guard("decode kernel targets small M (<=32)", lambda _t, s: s[1] <= 32),
                axes={
                    "bm": 16,
                    "warps": 2,
                    "tile": lambda _t, s: (64 if s[0] == 128 else 32,),
                    "ctas": Refine((4, 6, 8), coarse=lambda t, _s, _v: 6 if t.is_sm12x else 4),
                    ("maxnreg", "pdl"): lambda t, _s: (
                        ((168, True),) if t.is_sm12x else ((255, False),)
                    ),
                },
            ),
            CandidateFamily(
                nv_tuning.PrefillM1Config,
                axes={
                    ("bm", "warps", "maxnreg"): lambda _t, s: (
                        ((64, 4, 255), (128, 8, None))
                        if s[0] == 128
                        else ((64, 8, None), (128, 8, None))
                    ),
                    "tile": 64,
                    "ctas": Refine((1, 2, 4), coarse=lambda _t, s, _v: 2 if s[0] == 128 else 1),
                },
            ),
            CandidateFamily(
                nv_tuning.PrefillM1WSConfig,
                when=Guard("warp-specialized TMA prefill requires SM12x", lambda t, _s: t.is_sm12x),
                axes={
                    ("bm", "warps", "maxnreg"): lambda _t, s: (
                        ((64, 4, 128), (128, 8, None))
                        if s[0] == 128
                        else ((64, 8, None), (128, 8, None))
                    ),
                    "tile": 64,
                    "ctas": Refine((1, 2, 4), coarse=lambda _t, s, _v: 2 if s[0] == 128 else 1),
                },
            ),
        ),
        spill_key=lambda s, c: (s[0], c),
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
    return prepare_tail_stage(
        dev,
        make_be=lambda d, cfg: nv_backend.make_backend(
            replace(
                prod,
                tail=replace(prod.tail, fused_max_cap=0, rules=(Rule(d=d, cfg=cfg),)),
            )
        ),
    )


TAIL = register_stage(
    StageDefinition(
        stage_id="trellis_kv.tail",
        backends=("cuda",),
        description="Tune NVIDIA tail.rules with worst-case 3-regime sparse+window spill checks.",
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
        spill_key=lambda s, c: (s[0], c),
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
        description="Tune NVIDIA reduce.rules (BLOCK_S, warps) across split_k=4..32 (D=128/256).",
        tuning=nv_tuning,
        rules_field="reduce",
        shapes=REDUCE_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.ReduceConfig,
                axes={"block_s": (4, 8, 16, 32), "warps": (1, 2, 4, 8)},
            ),
        ),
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
    _shape: tuple[int, int, int, int],
    cfg: SparseUnionConfig,
) -> None:
    validate_sparse_union_tuning(
        nv_tuning.SparseUnionTuning(
            max_warps=16, rules=(nv_tuning.SparseUnionRule(per_query=True, cfg=cfg),)
        ),
        allowed_bms=(64, 128),
        max_hash_ucap=_HASH_UCAP,
        vendor="NVIDIA",
    )


def _prepare_sparse_union(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int, int], SparseUnionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    return prepare_sparse_union_stage(
        dev,
        make_be=lambda cfg: nv_backend.make_backend(
            replace(
                prod,
                sparse_union=replace(
                    prod.sparse_union,
                    rules=(nv_tuning.SparseUnionRule(per_query=True, cfg=cfg),),
                ),
            )
        ),
    )


SPARSE_UNION = register_stage(
    StageDefinition(
        stage_id="trellis_kv.sparse_union",
        backends=("cuda",),
        description="Tune NVIDIA per-query sparse_union across low- and moderate-drift regimes.",
        tuning=nv_tuning,
        rules_field=None,
        shapes=SPARSE_UNION_SHAPES,
        space=(
            FixedCandidate(None, reason="baseline without sparse block union"),
            CandidateFamily(
                nv_tuning.SparseUnionHashConfig,
                when=Guard(
                    "requires >=2x block budget within NVIDIA hash u_cap (5120) "
                    "and >=2 grouped queries",
                    lambda _t, s: s[3] * 2 <= _HASH_UCAP and min(32, 128 // s[1], s[2]) >= 2,
                ),
                axes={
                    "bm": (64, 128),
                    "max_gq": (16, 32),
                    "max_ucap": _HASH_UCAP,
                    "max_ratio": Refine(
                        lambda _t, s: tuple(
                            r for r in (2, 3, 4, 5, 6, 8) if r * s[3] <= _HASH_UCAP
                        ),
                        coarse=lambda _t, _s, vals: vals[-1],
                    ),
                },
                where=(SPARSE_UNION_MIN_GROUP_GUARD,),
            ),
            CandidateFamily(
                nv_tuning.SparseUnionBitonicConfig,
                when=Guard(
                    "requires >=2x block budget within bitonic pad cap (4096 SM80 / 8192 other) "
                    "and >=2 grouped queries",
                    lambda t, s: s[3] * 2 <= _bitonic_pad(t) and min(16, 64 // s[1], s[2]) >= 2,
                ),
                axes={
                    "bm": 64,
                    "max_gq": 16,
                    "max_ratio": 2,
                    "max_pad": lambda t, _s: (_bitonic_pad(t),),
                },
            ),
        ),
        prod_cfg=match_sparse_union_prod,
        validate_candidate=_validate_sparse_cand,
        prepare=_prepare_sparse_union,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Viterbi KV encoder (report-only across SMEM 1-pair & 4-pair throughput tiers)
# ---------------------------------------------------------------------------


def _encoder_prod_cfg(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[str, int, int]
) -> nv_tuning.EncoderConfig:
    tier, bpw, d = shape
    if tier == "smem":
        return nv_tuning.match_encoder_rule(
            arch.encoder, bpw=bpw, head_dim=d, total_pairs=128, num_sms=170
        )
    return nv_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)


def _validate_encoder_cand(
    target: AcceleratorTarget,
    shape: tuple[str, int, int],
    cfg: nv_tuning.EncoderConfig,
) -> None:
    tier, bpw, d = shape
    base = nv_tuning.resolve_arch_tuning(target)
    if tier == "smem":
        rules = (
            nv_tuning.EncoderRule(bpw=bpw, d=d, max_pps=cfg.ctas, cfg=cfg),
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
) -> StageHarness[tuple[str, int, int], nv_tuning.EncoderConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    sms = max(1, device_sm_count(dev))
    tp_pages = max(64, (100 * sms + 127) // 128)

    def _runner(
        num_pages: int, d: int, bpw: int
    ) -> Callable[[nv_tuning.EncoderConfig], torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(500 + num_pages + d + bpw)
        k = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        v = torch.randn((num_pages, 64, 2, d), generator=gen, device=dev, dtype=torch.bfloat16)
        pids = torch.arange(num_pages, dtype=torch.int32, device=dev)
        pool = TrellisKVPagePool.empty(
            num_pages, 2, d, page_tokens=64, key_bpw=bpw, value_bpw=bpw, device=dev
        )

        def _run(cfg: nv_tuning.EncoderConfig) -> torch.Tensor:
            be = nv_backend.make_backend(
                replace(
                    prod,
                    encoder=replace(prod.encoder, rules=(nv_tuning.EncoderRule(bpw=bpw, cfg=cfg),)),
                )
            )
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
                backend=be,
            )
            return pool.key_bitstreams

        return _run

    def runners(
        shape: tuple[str, int, int],
    ) -> list[Callable[[nv_tuning.EncoderConfig], torch.Tensor]]:
        tier, bpw, d = shape
        return (
            [_runner(1, d, bpw)]
            if tier == "smem"
            else [_runner(tp_pages, hd, bpw) for hd in (128, 256)]
        )

    def spills(shape: tuple[str, int, int], cfg: nv_tuning.EncoderConfig) -> int:
        run = _runner(1, shape[2], shape[1])
        return triton_spills(nv_kernels._v1_viterbi_encode_paged_nvidia_kernel, lambda: run(cfg))

    return StageHarness(
        runners=runners,
        spills=spills,
        check=lambda ref, out: bool(torch.equal(ref, out)),
    )


ENCODER = register_stage(
    StageDefinition(
        stage_id="trellis_kv.encoder",
        backends=("cuda",),
        description="Tune NVIDIA Viterbi encoder SMEM 1-pair and 4-pair throughput tiers.",
        tuning=nv_tuning,
        rules_field=None,
        shapes=_ENCODER_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.EncoderConfig,
                name="EncoderConfig[smem]",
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
                nv_tuning.EncoderConfig,
                name="EncoderConfig[throughput]",
                when=Guard(
                    "4-pair large-batch throughput tier", lambda _t, s: s[0] == "throughput"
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
        spill_key=lambda s, c: (s[1], s[2], c),
        prod_cfg=_encoder_prod_cfg,
        validate_candidate=_validate_encoder_cand,
        prepare=_prepare_encoder,
    )
)
